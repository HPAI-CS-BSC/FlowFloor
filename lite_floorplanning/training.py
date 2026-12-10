"""
Training loop for lite floorplanning.

The objective is a weighted sum of six terms: the flow-matching velocity MSE
plus five differentiable proxies for what makes a floorplan good (per-block
area, bounding-box area, overlap, wirelength, placement constraints). The terms
live on wildly different scales, so each is divided by its own value at step 0
(``initial_losses``, measured once by ``_compute_initial_state``). After that
division every term starts at 1.0 and the configured weights mean what they
look like they mean.

Supports DDP, gradient accumulation, an EMA copy of the weights (which is what
gets validated, checkpointed and returned), and curriculum-style resumes where
a new loss term is introduced on top of an already converged checkpoint.

The base distribution ``x_0`` (``base_noise_mode``, see
``geometry_utils.sample_flow_base_noise``) is recorded in every checkpoint so
inference can sample from the same prior the model was trained on.
"""

import contextlib
import copy
import math
import os
import time
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from .geometry_utils import (
    rect_area,
    compute_rect_overlap_loss_batched,
    compute_hpwl_batched,
    compute_hpwl_p2b_batched,
    global_area_loss,
    sample_flow_base_noise,
)
from .dataset import FEAT_CONSTRAINTS
from .inference_utils import checkpoint_base_noise_mode
from .models import FloorplanFlowModel

# Loss components, in reporting order. ``loss_weights`` maps each to its weight;
# a weight of 0 switches the component off entirely (not even computed).
LOSS_COMPONENTS = ("velocity", "area", "global_area", "overlap", "hpwl", "constraints")

# swanlab is the experiment tracker used while training; it is optional so that
# importing this package (which the inference entrypoint does) does not require
# it. Every call site guards on `swanlab.get_run()`, so the no-op stub simply
# means "no run is active" and metric logging is skipped.
try:
    import swanlab
except ImportError:  # pragma: no cover - depends on the environment
    class _SwanLabStub:
        @staticmethod
        def get_run():
            return None

        @staticmethod
        def log(*args, **kwargs):
            pass

    swanlab = _SwanLabStub()


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    """Step the EMA model towards the current model: ema = decay*ema + (1-decay)*model."""
    for p_ema, p_model in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p_model.detach(), 1 - decay)

    # Buffers are copied, not averaged — they carry state, not learned values.
    for b_ema, b_model in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b_model.detach())


def _cosine_warmup_lr(step: int, warmup_steps: int, total_steps: int, min_lr_ratio: float) -> float:
    """LR multiplier: linear warmup to 1.0, then cosine decay to ``min_lr_ratio``."""
    if step < warmup_steps:
        return (step + 1) / max(warmup_steps, 1)
    step = min(step, total_steps)
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    coef = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr_ratio + coef * (1.0 - min_lr_ratio)


def reduce_dict_metrics(metrics_dict: dict, device: torch.device, is_distributed: bool) -> dict:
    """
    Averages a dictionary of metrics across all DDP processes.
    """
    if not is_distributed or not metrics_dict:
        return metrics_dict

    # Sorted keys, so every rank packs the same metric into the same slot.
    keys = sorted(metrics_dict.keys())
    values = [float(metrics_dict[k]) for k in keys]

    # One all_reduce over the packed vector beats one call per metric.
    tensor = torch.tensor(values, dtype=torch.float32, device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return {k: v.item() for k, v in zip(keys, tensor)}


def predict_velocity(
    model,
    x_0,
    x_1,
    padd_mask,
    att_gsa_mask,
    att_rca_mask,
    device,
    block_features,
    grad_mask,
    generator=None,
):
    """Draw a random time t per sample, interpolate x_0 -> x_1 along the CondOT
    path, and return the model's predicted velocity at that point.

    The interpolation x_t = (1 - t) x_0 + t x_1 is written so that masked
    (immutable, ``grad_mask == 0``) coordinates stay pinned at their x_1 value
    for every t, instead of travelling from x_0 and only arriving at t=1."""
    bs = x_1.size(0)

    t = torch.rand(bs, generator=generator, device=device)
    t_expanded = t.view(bs, 1, 1)

    noise = (x_0 - x_1)
    x_t = x_1 + noise * (1 - t_expanded) * grad_mask

    return model(x_t, t, padd_mask, att_gsa_mask, att_rca_mask, block_features, grad_mask)


def velocity_loss(pred_velocity, dx_t, padd_mask, grad_mask):
    """
    Per-sample MSE over mutable, non-padded coords, then mean across the batch.
    Per-sample averaging keeps gradient scale comparable across samples regardless
    of how many blocks/coords are masked out.
    """
    diff_sq = (pred_velocity - dx_t) ** 2  # (B, N, C)

    mask = padd_mask.unsqueeze(-1).to(diff_sq.dtype) * grad_mask  # (B, N, C)

    per_sample_sum = (diff_sq * mask).sum(dim=(-2, -1))     # (B,)
    per_sample_denom = mask.sum(dim=(-2, -1)).clamp(min=1.0)
    return (per_sample_sum / per_sample_denom).mean()


def area_loss(pred_rects, area_targets, valid):
    """Mean fraction of each block's area budget left unmet."""
    pred_areas = rect_area(pred_rects)  # (B, N)
    pred_flat = pred_areas[valid]
    target_flat = torch.cat(area_targets).to(pred_flat.device).float()
    denom = target_flat.detach().clamp(min=1e-6)

    # Only penalize undersize. Oversize is penalized via global area (and overlap)
    violations = torch.clamp(target_flat - pred_flat, min=0.0)
    return (violations / denom).mean()


def hpwl_loss(pred_rects, b2b_connectivity, p2b_connectivity, pins_pos_batched):
    """
    HPWL-like L1 penalty over:
      - b2b edges: block <-> block
      - p2b edges: pin <-> block

    Both edge sets are expected to include a per-edge weight in column 2.
    Edges are used as-is (no -1 padding filter): FloorSet-Lite training shards
    store every layout unpadded, and padded block slots never appear in them.
    """
    # ---- b2b term (blocks only) ----
    block_centroids = pred_rects[:, :, 0:2]  # (B, N, 2), 0-indexed block ids
    hpwl_b2b = compute_hpwl_batched(block_centroids, b2b_connectivity)

    # ---- p2b term (pins -> blocks) ----
    hpwl_p2b = compute_hpwl_p2b_batched(
        block_centroids=block_centroids,
        p2b_connectivity=p2b_connectivity,
        pins_pos_batched=pins_pos_batched,
    )
    return hpwl_b2b + hpwl_p2b


def constraints_loss(pred_rects, target_rects, padd_mask, placement_constraints):
    """
    Differentiable proxies for FloorSet placement constraints (rectangular setting).

    placement_constraints: (B, N, 5) = [fixed, preplaced, mib_group_id, cluster_group_id, boundary_mask]

    The boundary constraint has no term here: the noise prior already snaps
    boundary blocks onto their edge and ``grad_mask`` keeps fixed/preplaced
    coordinates frozen, so those are satisfied by construction rather than
    learned. The fixed/preplaced terms below matter only for the samples where
    constraint dropout has released the mask.
    """
    # MIB dominates: it is the only one of the four with nothing in the
    # prior or the mask enforcing it.
    weights = {'fixed': 0.1, 'pre': 0.1, 'mib': 0.6, 'cluster': 0.2}

    device = pred_rects.device
    pc = placement_constraints

    valid = padd_mask.bool()
    fixed = pc[..., 0] > 0.5
    preplaced = pc[..., 1] > 0.5
    mib_ids = pc[..., 2].round().long()
    cluster_ids = pc[..., 3].round().long()
    # pc[..., 4] (the boundary bitmask) is unused here — see the docstring.

    # Common tensors
    cx = pred_rects[..., 0]
    cy = pred_rects[..., 1]
    w = pred_rects[..., 2].clamp(min=1e-6)
    h = pred_rects[..., 3].clamp(min=1e-6)

    cx_t = target_rects[..., 0]
    cy_t = target_rects[..., 1]
    w_t = target_rects[..., 2].clamp(min=1e-6)
    h_t = target_rects[..., 3].clamp(min=1e-6)

    # ---- fixed: match shape only (w,h) ----
    fixed_mask = valid & fixed
    if fixed_mask.any():
        diff_fixed = F.smooth_l1_loss(w, w_t, reduction='none') + \
                     F.smooth_l1_loss(h, h_t, reduction='none')
        L_fixed = diff_fixed[fixed_mask].mean()
    else:
        L_fixed = torch.tensor(0.0, device=device)

    # ---- preplaced: match full rect params ----
    pre_mask = valid & preplaced
    if pre_mask.any():
        diff_pre = (F.smooth_l1_loss(cx, cx_t, reduction='none') +
                    F.smooth_l1_loss(cy, cy_t, reduction='none') +
                    F.smooth_l1_loss(w, w_t, reduction='none') +
                    F.smooth_l1_loss(h, h_t, reduction='none'))
        L_pre = diff_pre[pre_mask].mean()
    else:
        L_pre = torch.tensor(0.0, device=device)

    # ---- mib: within-group shape similarity ----
    valid_mib = valid & (mib_ids > 0)
    # Broadcast to find all pairs in the same group across the batch
    same_mib = mib_ids.unsqueeze(2) == mib_ids.unsqueeze(1)  # (B, N, N)
    mib_mask = same_mib & valid_mib.unsqueeze(2) & valid_mib.unsqueeze(1)

    mib_sizes = mib_mask.sum(dim=2)  # (B, N)
    valid_mib_items = mib_sizes > 1

    if valid_mib_items.any():
        # Compute mean w and h by summing valid peers and dividing by group size
        w_sum = (w.unsqueeze(1) * mib_mask).sum(dim=2)
        h_sum = (h.unsqueeze(1) * mib_mask).sum(dim=2)

        w_mu = w_sum / mib_sizes.clamp(min=1)
        h_mu = h_sum / mib_sizes.clamp(min=1)

        # Instead of variance use Smooth L1 absolute deviation
        dev_wh = F.smooth_l1_loss(w, w_mu, reduction='none') + \
                 F.smooth_l1_loss(h, h_mu, reduction='none')

        L_mib = dev_wh[valid_mib_items].mean()
    else:
        L_mib = torch.zeros((), device=device, dtype=pred_rects.dtype)

    # ---- cluster: encourage touching/connectedness ----
    left = cx - 0.5 * w
    right = cx + 0.5 * w
    bottom = cy - 0.5 * h
    top = cy + 0.5 * h

    valid_cluster = valid & (cluster_ids > 0)
    same_cluster = cluster_ids.unsqueeze(2) == cluster_ids.unsqueeze(1)
    cluster_mask = same_cluster & valid_cluster.unsqueeze(2) & valid_cluster.unsqueeze(1)

    cluster_sizes = cluster_mask.sum(dim=2)  # (B, N)
    valid_cluster_items = cluster_sizes > 1

    if valid_cluster_items.any():
        N_items = pred_rects.size(1)

        # Compute all pairwise gaps: max(L_i - R_j, L_j - R_i)
        # Broadcasting: result in (B, N, N)
        diff1_x = left.unsqueeze(2) - right.unsqueeze(1)
        diff2_x = left.unsqueeze(1) - right.unsqueeze(2)
        # Only one is correct, the one max
        # If overlap, both are negative, so relu keeps them at 0
        gap_x = torch.relu(torch.maximum(diff1_x, diff2_x))

        diff1_y = bottom.unsqueeze(2) - top.unsqueeze(1)
        diff2_y = bottom.unsqueeze(1) - top.unsqueeze(2)
        gap_y = torch.relu(torch.maximum(diff1_y, diff2_y))

        gap = gap_x + gap_y

        # Exclude self-comparisons (diagonal) and non-cluster pairs; zeroing
        # them keeps the sum below untouched.
        diag_mask = torch.eye(N_items, device=gap.device, dtype=torch.bool).unsqueeze(0)
        valid_pairs_mask = cluster_mask & ~diag_mask
        gap = gap.masked_fill(~valid_pairs_mask, 0.0)

        # Compute mean gap per item, then mean across all items
        valid_peers_per_item = (cluster_sizes - 1).clamp(min=1).float()
        avg_gap_per_item = gap.sum(dim=2) / valid_peers_per_item
        # NOTE: this is just a proxy of the actual clustering condition
        # It unfairly penalizes cluster chains, as extremes could be very far away
        L_cluster = avg_gap_per_item[valid_cluster_items].mean()
    else:
        L_cluster = torch.zeros((), device=device, dtype=pred_rects.dtype)

    total_loss = (weights['fixed'] * L_fixed +
                  weights['pre'] * L_pre +
                  weights['mib'] * L_mib +
                  weights['cluster'] * L_cluster)

    return total_loss


def _component(weight, compute_fn, initial_loss):
    """Evaluate one loss term, returning (raw, normalized). Skips compute when weight==0."""
    if weight > 0:
        raw = compute_fn()
        return raw, raw / initial_loss
    return 0.0, 0.0


def _s(v):
    return v.item() if torch.is_tensor(v) else v


def compute_loss_for_batch(model, batch, loss_weights, initial_losses, device, generator=None,
                           cfg_dropout_prob: float = 0.0, constraint_dropout_prob: float = 0.0,
                           base_noise_mode: str = "informative"):
    """Weighted, initial-loss-normalized training objective for one batch.

    Returns ``(total_loss, details)`` where ``details`` holds the raw and
    normalized value of every component (``raw_<c>`` / ``norm_<c>``)."""
    x_1 = batch["rects"].to(device)
    area_targets = batch["area_targets"]
    padd_mask = batch["padd_mask"].to(device)
    att_gsa_mask = batch["att_gsa_mask"].to(device)
    att_rca_mask = batch["att_rca_mask"].to(device)
    block_features = batch["block_features"].to(device)
    grad_mask = batch["grad_mask"].to(device)
    # Keep the un-dropped features for the noise prior: CFG only swaps what the
    # model attends to, the geometric prior should always see real centroids.
    block_features_orig = block_features
    block_features_noise = block_features
    unwrapped = model.module if hasattr(model, "module") else model
    # Conditioning dropout, two mutually exclusive modes per sample:
    #   - CFG null dropout: replace block_features with the hand-crafted null
    #     token so the model also learns the unconditional velocity.
    #   - Constraint dropout: zero the placement-constraint features so
    #     the model also learns a constraint-blind velocity. Unlike CFG null,
    #     this reaches the geometric prior and frees fixed/preplaced coords.
    # Only active during training.
    if (cfg_dropout_prob > 0.0 or constraint_dropout_prob > 0.0) and model.training:
        bsz = block_features.size(0)
        # the two dropout modes are mutually exclusive per sample.
        u = torch.rand(bsz, 1, 1, device=device)
        drop_null = u < cfg_dropout_prob
        drop_const = (u >= cfg_dropout_prob) & (u < cfg_dropout_prob + constraint_dropout_prob)

        null = unwrapped.null_features.expand_as(block_features)
        zeroed = block_features_orig.clone()
        zeroed[..., FEAT_CONSTRAINTS:] = 0.0  # hide placement constraints; keep conn stats, p2b centroid, area

        block_features = torch.where(drop_null, null, block_features_orig)
        block_features = torch.where(drop_const, zeroed, block_features)

        block_features_noise = torch.where(drop_const, zeroed, block_features_orig)
        grad_mask = torch.where(drop_const, torch.ones_like(grad_mask), grad_mask)
    b2b_connectivity = batch["b2b_connectivity"]
    p2b_connectivity = batch["p2b_connectivity"]
    pins_pos_batched = batch["pins_pos_norm_batched"]
    placement_constraints = batch["placement_constraints"].to(device)

    velocity_weight = loss_weights["velocity"]
    area_weight = loss_weights["area"]
    global_area_weight = loss_weights["global_area"]
    overlap_weight = loss_weights["overlap"]
    hpwl_weight = loss_weights["hpwl"]
    constraints_weight = loss_weights["constraints"]

    # Use block_features_noise, so no contamination of cfg dropout
    x_0 = sample_flow_base_noise(
        padd_mask=padd_mask,
        block_features=block_features_noise,
        grad_mask=grad_mask,
        target_rects=x_1,
        base_noise_mode=base_noise_mode,
        generator=generator,
        dtype=x_1.dtype,
        device=device,
    )

    # Target velocity, zero on immutable coordinates (only mutable ones are learned).
    dx_t = (x_1 - x_0) * grad_mask

    pred_velocity = predict_velocity(
        model,
        x_0,
        x_1,
        padd_mask,
        att_gsa_mask,
        att_rca_mask,
        device,
        block_features,
        grad_mask,
        generator=generator,
    )

    # Predicted end-point. Along the CondOT path the target velocity x_1 - x_0
    # is the same at every t, so x_0 + v_pred estimates x_1 whatever t was drawn.
    # The geometric losses below score this estimate.
    pred_velocity = pred_velocity * grad_mask
    pred_x1 = x_0 + pred_velocity
    # Ensure immutable features stay exactly as x_1
    pred_x1 = torch.where(grad_mask > 0.5, pred_x1, x_1)

    raw_loss_velocity = velocity_loss(pred_velocity, dx_t, padd_mask, grad_mask)
    norm_loss_velocity = raw_loss_velocity / initial_losses["velocity"]

    valid = padd_mask.bool()
    raw_loss_area,        norm_loss_area        = _component(area_weight, lambda: area_loss(pred_x1, area_targets, valid), initial_losses["area"])
    raw_loss_global_area, norm_loss_global_area = _component(global_area_weight, lambda: global_area_loss(pred_x1, valid), initial_losses["global_area"])
    raw_loss_overlap,     norm_loss_overlap     = _component(overlap_weight, lambda: compute_rect_overlap_loss_batched(pred_x1, padd_mask), initial_losses["overlap"])
    raw_loss_hpwl,        norm_loss_hpwl        = _component(hpwl_weight, lambda: hpwl_loss(pred_x1, b2b_connectivity, p2b_connectivity, pins_pos_batched), initial_losses["hpwl"])
    raw_loss_constraints, norm_loss_constraints = _component(constraints_weight, lambda: constraints_loss(pred_x1, x_1, padd_mask, placement_constraints), initial_losses["constraints"])

    total_loss = (
        velocity_weight    * norm_loss_velocity
        + area_weight      * norm_loss_area
        + global_area_weight * norm_loss_global_area
        + overlap_weight   * norm_loss_overlap
        + hpwl_weight      * norm_loss_hpwl
        + constraints_weight * norm_loss_constraints
    )

    loss_details = {
        "raw_velocity":    _s(raw_loss_velocity),    "norm_velocity":    _s(norm_loss_velocity),
        "raw_area":        _s(raw_loss_area),         "norm_area":        _s(norm_loss_area),
        "raw_global_area": _s(raw_loss_global_area),  "norm_global_area": _s(norm_loss_global_area),
        "raw_overlap":     _s(raw_loss_overlap),      "norm_overlap":     _s(norm_loss_overlap),
        "raw_hpwl":        _s(raw_loss_hpwl),         "norm_hpwl":        _s(norm_loss_hpwl),
        "raw_constraints": _s(raw_loss_constraints),  "norm_constraints": _s(norm_loss_constraints),
    }
    return total_loss, loss_details


def _validate(model, val_loader, loss_weights, initial_losses, device, base_noise_mode,
              max_batches=None):
    """One validation pass of ``model`` (at most ``max_batches`` batches). A
    fixed-seed generator draws the noise and timesteps, so every pass sees the
    same ones. Returns ``(loss_sum, detail_sums, n_batches)``: the summed total
    loss and the summed ``raw_<c>`` / ``norm_<c>`` details."""
    val_gen = torch.Generator(device=device).manual_seed(0)
    loss_sum, detail_sums, n_batches = 0.0, {}, 0
    with torch.no_grad():
        for batch_idx, batch in enumerate(val_loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            loss, details = compute_loss_for_batch(
                model, batch, loss_weights, initial_losses, device, generator=val_gen,
                base_noise_mode=base_noise_mode,
            )
            loss_sum += loss.item()
            for k in details:
                detail_sums[k] = detail_sums.get(k, 0.0) + details[k]
            n_batches += 1
    return loss_sum, detail_sums, n_batches


def _compute_initial_state(
    model, train_loader, val_loader, loss_weights,
    device, is_distributed, rank0, scheduler, global_learning_epoch,
    initial_state_max_batches: int,
    base_noise_mode: str,
):
    """Train+val forward pass with the untrained (or resumed) model. Returns
    ``initial_losses`` — each active component's mean raw value, the divisor
    that normalizes it to 1.0 for the rest of the run — and logs step-0 metrics.

    initial_state_max_batches > 0 caps the number of batches used to estimate
    initial losses (cheap mitigation for cold-disk first-epoch I/O cost).
    """
    model.eval()
    raw_sums = {c: 0.0 for c in LOSS_COMPONENTS}
    # Only compute initial losses for active components (weight > 0). Inactive ones
    # short-circuit inside _component and never need a normalization denominator.
    active_ones = {c: (1.0 if loss_weights[c] > 0 else 0.0) for c in LOSS_COMPONENTS}
    cap = initial_state_max_batches if initial_state_max_batches > 0 else None
    train_count = 0
    with torch.no_grad():
        t_train_pass = time.time()
        for batch_idx, train_batch in enumerate(train_loader):
            if cap is not None and batch_idx >= cap:
                break
            _, details = compute_loss_for_batch(
                model, train_batch, active_ones, active_ones, device,
                base_noise_mode=base_noise_mode,
            )
            for c in LOSS_COMPONENTS:
                raw_sums[c] += details[f"raw_{c}"]
            train_count += 1
        if rank0:
            print(f"  initial train pass: {time.time() - t_train_pass:.1f}s, {train_count} batches", flush=True)
        raw_sums = reduce_dict_metrics(raw_sums, device, is_distributed)
        # Placeholder 1.0 for inactive components. The floor guards an active
        # component that happens to start at exactly 0 (e.g. no constraints in
        # the estimation batches) against a division by zero.
        initial_losses = {
            c: (max(raw_sums[c] / max(train_count, 1), 1e-8) if loss_weights[c] > 0 else 1.0)
            for c in LOSS_COMPONENTS
        }
    # Val pass with proper normalization (deterministic noise/t)
    t_val_pass = time.time()
    val_loss_sum, val_loss_sums_comp, val_count = _validate(
        model, val_loader, loss_weights, initial_losses, device, base_noise_mode, max_batches=cap)
    if rank0:
        print(f"  initial val pass:   {time.time() - t_val_pass:.1f}s, {val_count} batches", flush=True)
    val_loss_sums_comp = reduce_dict_metrics(val_loss_sums_comp, device, is_distributed)
    avg_val_loss = reduce_dict_metrics(
        {"val": val_loss_sum / max(val_count, 1)}, device, is_distributed)["val"]
    # Derive avg_train_loss analytically: no second pass needed
    avg_train_loss = sum(
        loss_weights[c] * (raw_sums[c] / max(train_count, 1)) / initial_losses[c]
        for c in LOSS_COMPONENTS
    )
    if rank0 and swanlab.get_run():
        avg_val_details = {k: v / max(val_count, 1) for k, v in val_loss_sums_comp.items()}
        metrics = {
            "val/loss": avg_val_loss,
            "epoch/avg_train_loss": avg_train_loss,
            "epoch/avg_val_loss": avg_val_loss,
            "epoch/learning_rate": scheduler.get_last_lr()[0],
            "epoch": 0,
            "global_epoch": global_learning_epoch,
        }
        for c in LOSS_COMPONENTS:
            if loss_weights[c] <= 0:
                continue
            metrics[f"val/norm_{c}"] = avg_val_details[f"norm_{c}"]
            metrics[f"val/raw_{c}"] = avg_val_details[f"raw_{c}"]
        swanlab.log(metrics, step=0)
    return initial_losses


def train_floorplan_flow(
    model: FloorplanFlowModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    max_epochs: int,
    early_stopping_patience: int,
    peak_lr: float,
    min_lr: float,
    device: str,
    print_every: int,
    is_distributed: bool,
    grad_clip: float,
    warmup_lr_proportion: float,
    loss_weights: dict,
    checkpoint_path: Optional[str],
    reset_optimizer: bool,
    resume_peak_lr: Optional[float],
    new_skills: Optional[list],
    cfg_dropout_prob: float,
    constraint_dropout_prob: float,
    initial_state_max_batches: int,
    best_checkpoint_path: Optional[str],
    ema_decay: float,
    gradient_accumulation_steps: int,
    n_checkpoints_to_save: int,
    checkpoint_dir: Optional[str],
    base_noise_mode: str,
) -> Tuple[FloorplanFlowModel, List[float], List[float], dict]:
    """
    Train a flow matching model on floorplan data.

    Uses the conditional optimal transport (CondOT) path:
        x_t = (1 - t) * x_0 + t * x_1
        dx_t = x_1 - x_0
    with base samples x_0 from ``sample_flow_base_noise``. ``base_noise_mode``
    picks the prior: "informative" (the paper's constraint-aware prior:
    boundary/p2b-aware positions, area-based sizing), or "uniform" / "gaussian"
    (conditioning-free ablation arms). Immutable coords are pinned to x_1 in
    every mode. The mode is recorded in every saved checkpoint.

    The model learns to predict the velocity dx_t given the current
    position x_t and time t.

    ``checkpoint_path`` resumes from a previous run (curriculum phase): the
    weights are loaded, the optimizer state optionally (``reset_optimizer``),
    and a fresh warmup + cosine LR cycle peaks at ``resume_peak_lr``.
    """
    device = torch.device(device)
    # Only one process prints, plots and checkpoints: rank 0 under DDP.
    rank0 = dist.get_rank() == 0 if is_distributed else True

    loss_weights = {c: float(loss_weights.get(c, 0.0)) for c in LOSS_COMPONENTS}

    checkpoint = None
    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        global_learning_epoch = checkpoint["epoch"]  # Only for reporting purposes
        if rank0:
            print(f"Resuming training from epoch {global_learning_epoch}")
            ckpt_mode = checkpoint_base_noise_mode(checkpoint)
            if ckpt_mode != base_noise_mode:
                print(f"  [warn] resumed checkpoint was trained from the {ckpt_mode!r} "
                      f"base distribution, this run uses {base_noise_mode!r}. Saved "
                      f"checkpoints will record {base_noise_mode!r}.", flush=True)
    else:
        global_learning_epoch = 0

    if is_distributed:
        model = DDP(model, device_ids=[device], output_device=device)
    unwrapped_model = model.module if is_distributed else model

    # Exponential moving average (EMA) of the weights: a second model copy stepped
    # toward the live (unwrapped, non-DDP) module after each optimizer step.
    # Validation, checkpointing and the returned model all use the EMA weights.
    ema_model = (copy.deepcopy(unwrapped_model).requires_grad_(False).eval()
                 if ema_decay > 0.0 else None)
    if ema_model is not None and rank0:
        print(f"  EMA enabled (decay={ema_decay}).", flush=True)

    train_batches_per_epoch = len(train_loader) # per device if distributed
    val_batches_per_epoch = len(val_loader)
    # Gradient accumulation: an optimizer step fires every `accum` micro-batches,
    # so the LR schedule horizon is measured in optimizer steps, not micro-batches.
    accum = max(1, gradient_accumulation_steps)
    optimizer_steps_per_epoch = math.ceil(train_batches_per_epoch / accum)
    total_steps = max_epochs * optimizer_steps_per_epoch

    # Set how many logs to store for the final visualization of the loss
    # Denominator is the number of logs we want to keep per epoch
    train_log_every_n_batches = max(1, int(math.ceil(train_batches_per_epoch / 12)))

    # No weight decay on biases and normalization gains (the parameters with ndim < 2).
    decay_params, no_decay_params = [], []
    for p in model.parameters():
        (no_decay_params if p.ndim < 2 else decay_params).append(p)
    # Warm-restart peak LR. When resuming we optionally restart the cosine cycle from a
    # *reduced* peak (continual-learning best practice) instead of the from-scratch
    # peak_lr. Hitting a converged model with the full peak_lr (here 10x the min_lr the
    # base run ended at) kicks it out of its minimum (catastrophic forgetting), so the
    # loss grows for several epochs until early stopping trips. A reduced peak still
    # leaves enough headroom to learn a new skill (e.g. HPWL).
    effective_peak_lr = peak_lr
    if checkpoint is not None and resume_peak_lr is not None:
        effective_peak_lr = resume_peak_lr
        if rank0:
            print(
                f"  Resuming with reduced peak LR: {effective_peak_lr:.2e} "
                f"(from-scratch peak is {peak_lr:.2e})",
                flush=True,
            )

    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.01},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=effective_peak_lr,
    )
    if checkpoint and "optimizer_state_dict" in checkpoint and not reset_optimizer:
        # Skip when curriculum stage changed and we want fresh AdamW moments.
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        except (ValueError, KeyError) as e:
            if rank0:
                print(
                    f"  [warn] Could not restore optimizer state ({e}); starting AdamW fresh.",
                    flush=True,
                )
    elif reset_optimizer and rank0:
        print("  Resetting optimizer state (reset_optimizer=True).", flush=True)

    # LambdaLR uses each param group's `initial_lr` (falling back to `lr`) as the base it
    # scales. After load_state_dict the groups carry the *base run's* initial_lr (= old
    # peak_lr), so pin both here to effective_peak_lr before building the scheduler,
    # otherwise the warmup would still climb back to the from-scratch peak.
    for group in optimizer.param_groups:
        group["lr"] = effective_peak_lr
        group["initial_lr"] = effective_peak_lr

    warmup_lr_steps = int(warmup_lr_proportion * total_steps)
    min_lr_ratio = min_lr / effective_peak_lr
    # Fresh cosine cycle over this run's horizon: warmup -> effective_peak_lr -> min_lr.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda s: _cosine_warmup_lr(s, warmup_lr_steps, total_steps, min_lr_ratio),
    )

    train_losses = []
    val_losses = []
    # Only components with a non-zero weight are tracked/logged; an inactive
    # component would otherwise be recorded as a constant 0, which is noise.
    _active_comp_keys = tuple(c for c in LOSS_COMPONENTS if loss_weights[c] > 0)
    # Components introduced in this (resume) phase. Their val loss keeps the run alive
    # (resets early-stopping patience), so a curriculum step is not cut while the new
    # skill is still descending and the total is still rising. Supports more than one
    # skill added at once.
    _new_skills = tuple(c for c in (new_skills or ()) if c in _active_comp_keys)
    if rank0 and _new_skills:
        print(f"Tracking newly-added skill(s) for early stopping: {list(_new_skills)}", flush=True)

    plot_train_epoch: List[int] = []
    plot_train_batch_idx: List[int] = []
    plot_val_epoch: List[int] = []
    plot_val_batch_idx: List[int] = []
    batch_train_loss: List[float] = []
    batch_val_loss: List[float] = []
    train_component_history = {k: [] for k in _active_comp_keys}
    val_component_history = {k: [] for k in _active_comp_keys}

    best_val_loss = float("inf")
    best_skill_val = {c: float("inf") for c in _new_skills}
    epochs_no_improve = 0
    start_time = time.time()
    global_step = 0

    if rank0:
        print(f"Device: {device}", flush=True)
        print(
            f"Epochs: {max_epochs} | Batches/epoch: {train_batches_per_epoch} | "
            f"Total steps: {total_steps} | LR warmup: {warmup_lr_steps} steps",
            flush=True,
        )
        print(f"Base noise: {base_noise_mode}", flush=True)

    initial_losses = _compute_initial_state(
        model, train_loader, val_loader, loss_weights,
        device, is_distributed, rank0, scheduler, global_learning_epoch,
        initial_state_max_batches=initial_state_max_batches,
        base_noise_mode=base_noise_mode,
    )
    if rank0:
        print(f"Initial losses: {initial_losses}", flush=True)
        print(f"Initial loss computed in {(time.time() - start_time):.2f} seconds", flush=True)

    def _save_checkpoint(path: str, epochs_done: int):
        # Persist the EMA weights as model_state_dict when EMA is active — those
        # are what we sample from, and a resume continues from them (re-deriving
        # the EMA companion by deepcopy). The scheduler state is stored for
        # reference only: a resume always starts a fresh LR cycle.
        save_model = ema_model if ema_model is not None else unwrapped_model
        torch.save({
            'epoch': epochs_done,
            'model_state_dict': save_model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            # The prior x_0 is drawn from. Inference reads it back
            # (inference_utils.checkpoint_base_noise_mode) to sample from it.
            'base_noise': {'mode': base_noise_mode},
        }, path)

    def _fmt_details(d):
        return " | ".join(
            f"{label}={d[f'raw_{c}']:.4f} (norm={d[f'norm_{c}']:.4f})"
            for c, label in zip(LOSS_COMPONENTS, ("vel", "area", "garea", "ovlp", "hpwl", "const"))
        )

    # Epochs at which to drop a periodic checkpoint: the i-th of n lands at
    # i/n of max_epochs, so the last one coincides with the final epoch.
    periodic_ckpt_epochs = set()
    if rank0 and checkpoint_dir and n_checkpoints_to_save > 0:
        periodic_ckpt_epochs = {
            min(max_epochs, max(1, round((i + 1) * max_epochs / n_checkpoints_to_save))) - 1
            for i in range(n_checkpoints_to_save)
        }

    for epoch in range(max_epochs):
        if is_distributed:
            train_loader.sampler.set_epoch(epoch)

        model.train()
        train_loss_sum = 0.0

        epoch_loss_sums = {}
        epoch_start = time.time()

        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(train_loader):
            # An optimizer step fires every `accum` micro-batches (and on the last
            # batch of the epoch, to flush a partial window).
            is_sync = ((batch_idx + 1) % accum == 0) or (batch_idx + 1 == train_batches_per_epoch)

            # If distributed and not syncing, block DDP communication to save time
            # (gradients accumulate locally on each GPU); otherwise let DDP all-reduce
            # normally. DDP decides whether to sync based on a flag it reads during the
            # forward pass, so the forward must run inside this context too
            sync_ctx = model.no_sync() if (is_distributed and not is_sync) else contextlib.nullcontext()
            with sync_ctx:
                loss, loss_details = compute_loss_for_batch(
                    model, batch, loss_weights, initial_losses, device,
                    cfg_dropout_prob=cfg_dropout_prob,
                    constraint_dropout_prob=constraint_dropout_prob,
                    base_noise_mode=base_noise_mode,
                )

                if rank0 and batch_idx % train_log_every_n_batches == 0:
                    plot_train_epoch.append(epoch)
                    plot_train_batch_idx.append(batch_idx)
                    batch_train_loss.append(loss.item())
                    metrics = {
                        "train/step_loss": loss.item(),
                        "train/learning_rate": scheduler.get_last_lr()[0],
                    }
                    for c in _active_comp_keys:
                        norm_val = loss_details[f"norm_{c}"]
                        raw_val = loss_details[f"raw_{c}"]
                        train_component_history[c].append(norm_val)
                        metrics[f"train/step_norm_loss_{c}"] = norm_val
                        metrics[f"train/step_raw_loss_{c}"] = raw_val
                    if swanlab.get_run():
                        swanlab.log(metrics, step=global_step)

                (loss / accum).backward()

            if is_sync:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
                optimizer.step()
                scheduler.step()
                if ema_model is not None:
                    update_ema(ema_model, unwrapped_model, decay=ema_decay)
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

            train_loss_sum += loss.item()

            for k in loss_details:
                epoch_loss_sums[k] = epoch_loss_sums.get(k, 0.0) + loss_details[k]

        epoch_loss_sums = reduce_dict_metrics(epoch_loss_sums, device, is_distributed)

        if rank0:
            avg_details = {k: v / train_batches_per_epoch for k, v in epoch_loss_sums.items()}
            print(f"  [Losses] Epoch {epoch+1} avg (train):  {_fmt_details(avg_details)}", flush=True)

        # --------------------------
        # ---- Validation phase ----
        # --------------------------
        # Validate on the EMA weights: that is what we sample from at inference,
        # so the selection metric should match. (eval_model is the bare module;
        # compute_loss_for_batch handles that and keeps CFG dropout off in eval.)
        eval_model = ema_model if ema_model is not None else model
        eval_model.eval()
        val_loss_sum, val_loss_sums_comp, _ = _validate(
            eval_model, val_loader, loss_weights, initial_losses, device, base_noise_mode)

        val_loss_sums_comp = reduce_dict_metrics(val_loss_sums_comp, device, is_distributed)
        if rank0:
            avg_val_details = {k: v / val_batches_per_epoch for k, v in val_loss_sums_comp.items()}
            print(f"  [Losses] Epoch {epoch+1} avg (val):    {_fmt_details(avg_val_details)}", flush=True)

        avg_losses = reduce_dict_metrics({"train": train_loss_sum / train_batches_per_epoch,
                                          "val": val_loss_sum / val_batches_per_epoch},
                                         device, is_distributed)
        avg_train_loss, avg_val_loss = avg_losses["train"], avg_losses["val"]

        if rank0:
            plot_val_epoch.append(epoch)
            plot_val_batch_idx.append(0)  # Only one validation point per epoch
            batch_val_loss.append(avg_val_loss)
            metrics = {"val/loss": avg_val_loss}
            for c in _active_comp_keys:
                norm_val = avg_val_details[f"norm_{c}"]
                raw_val = avg_val_details[f"raw_{c}"]
                val_component_history[c].append(norm_val)
                metrics[f"val/norm_{c}"] = norm_val
                metrics[f"val/raw_{c}"] = raw_val
            if swanlab.get_run():
                swanlab.log(metrics, step=global_step)

                swanlab.log({
                    "epoch/avg_train_loss": avg_train_loss,
                    "epoch/avg_val_loss": avg_val_loss,
                    "epoch/learning_rate": scheduler.get_last_lr()[0],
                    "epoch": epoch + 1,
                    "global_epoch": global_learning_epoch + epoch + 1,
                }, step=global_step)

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)

        # The run continues (patience resets) if the total improves OR any newly-added
        # skill improves -- so a curriculum phase is not cut while the new skill is still
        # descending (its introduction pushes the total up at first). Decisions use the
        # all-reduced metrics so every rank stays in lockstep.
        improved = False
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            improved = True
            if rank0:
                print('New best (total) model found! Saving checkpoint.\n', flush=True)
                _save_checkpoint(best_checkpoint_path, epoch + 1)
        # A still-improving new skill keeps early stopping alive (resets patience),
        # but no longer earns its own checkpoint file — only best-by-total is saved.
        for c in _new_skills:
            skill_val = val_loss_sums_comp[f"norm_{c}"] / val_batches_per_epoch
            if skill_val < best_skill_val[c]:
                best_skill_val[c] = skill_val
                improved = True
        if improved:
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        # On the final epoch an improvement already wrote best_checkpoint.pt above.
        if epoch in periodic_ckpt_epochs and (epoch < max_epochs - 1 or not improved):
            _save_checkpoint(os.path.join(checkpoint_dir, f"checkpoint_epoch_{epoch + 1}.pt"), epoch + 1)

        if rank0 and (epoch % print_every == 0 or epoch == max_epochs - 1):
            elapsed = time.time() - start_time
            epoch_time = time.time() - epoch_start
            current_lr = scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch + 1:4d}/{max_epochs} | "
                f"Train: {avg_train_loss:.6f} | "
                f"Val: {avg_val_loss:.6f} | "
                f"Best Val: {best_val_loss:.6f} | "
                f"LR: {current_lr:.2e} | "
                f"Epoch: {epoch_time:.1f}s | "
                f"Total: {elapsed:.1f}s",
                flush=True,
            )

        if epochs_no_improve >= early_stopping_patience:
            if rank0:
                skills_note = f" or skill(s) {list(_new_skills)}" if _new_skills else ""
                print(
                    f"  Early stopping at epoch {epoch + 1} — no improvement in "
                    f"total val loss{skills_note} for {early_stopping_patience} epochs.",
                    flush=True,
                )
            break

    loss_info = {
        "batch_train_loss": batch_train_loss,
        "batch_val_loss": batch_val_loss,
        "plot_train_epoch": plot_train_epoch,
        "plot_train_batch_idx": plot_train_batch_idx,
        "plot_val_epoch": plot_val_epoch,
        "plot_val_batch_idx": plot_val_batch_idx,
        "plot_shard_train_batches": train_batches_per_epoch,
        "plot_shard_val_batches": val_batches_per_epoch,
        "train_components": train_component_history,
        "val_components": val_component_history,
        "last_epoch": epoch + 1,
    }

    returned_model = ema_model if ema_model is not None else unwrapped_model
    return returned_model, train_losses, val_losses, loss_info

"""
Sampling (inference) for lite floorplanning models: integrate the learned
velocity field from the base distribution ``x_0`` to a finished layout.

``sample_floorplan_batch`` integrates several candidates of ONE sample as a
single batch.
"""

from typing import Tuple, List

import torch

from .dataset import build_grad_mask
from .geometry_utils import sample_flow_base_noise
from .guidance import make_floorplan_guidance_fn
from .models import FloorplanFlowModel


def _get_padd_and_att_masks(adj_matrix: torch.Tensor, max_blocks: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-sample counterpart of ``FloorplanCollate``'s masking: the padding
    mask plus the two attention masks (``True`` = blocked), padded to
    ``max_blocks``. ``gsa`` blocks only padding; ``rca`` additionally blocks
    non-neighbours. ``adj_matrix`` is a prepared sample's ``adj``, whose diagonal
    is already set, so a block always sees itself."""
    n = adj_matrix.size(0)

    padd_mask = torch.zeros(max_blocks, dtype=torch.float32)
    padd_mask[:n] = 1.0

    att_gsa_mask = torch.ones((max_blocks, max_blocks), dtype=torch.bool)
    att_gsa_mask[:n, :n] = False

    att_rca_mask = torch.ones((max_blocks, max_blocks), dtype=torch.bool)
    att_rca_mask[:n, :n] = ~adj_matrix

    return padd_mask, att_gsa_mask, att_rca_mask


def _additive_mask(mask: torch.Tensor) -> torch.Tensor:
    """Bool mask (``True`` = blocked) -> the additive float form
    ``FloorplanFlowModel`` passes straight through (see ``_prepare_mask``)."""
    return mask.float().masked_fill(mask, -1e9)


def _batch_edges(edges: torch.Tensor, device: str):
    """FloorSet connectivity ``(E, 3)`` -> the 1-element list the batched penalties
    expect, with the -1 padding rows removed. ``None`` when nothing is left.

    Stripping is not optional: ``compute_hpwl_batched`` indexes ``centroids`` with the
    raw ids, so a -1 would silently wrap to the LAST block and invent an edge.
    Returning None for an empty result trips the guidance factory's "term needs
    connectivity" check (only if that term is active) instead of averaging over
    zero edges and turning the layout into NaN.
    """
    e = edges.to(device=device, dtype=torch.float32)
    if e.numel() == 0:
        return None
    e = e[(e[:, 0] >= 0) & (e[:, 1] >= 0)]
    return [e] if e.numel() else None


def _build_guidance_fn(guidance: dict, guidance_scale: float, guidance_inputs: dict,
                       padd_mask: torch.Tensor, grad_mask: torch.Tensor,
                       num_blocks: int, max_blocks: int, device: str,
                       batch_size: int):
    """Turn the ``sampling.guidance`` config block into the closure ``model.step``
    consumes, or ``None`` when guidance is off (no block, or a zero scale), so the
    sampling loop pays nothing.

    The closure is handed the same ``padd_mask`` and effective ``grad_mask`` the
    model applies to its own velocity, so guidance cannot drag pinned coordinates.
    One closure per call, i.e. per trajectory, which is the scope the "first_step"
    normalisation reference assumes.

    ``batch_size`` candidates of the SAME sample are integrated together, so the
    per-sample inputs are replicated across the batch: one connectivity list entry
    per batch element, pin/area tensors expanded.
    """
    if not guidance or guidance_scale == 0.0:
        return None

    # Area targets must align elementwise with the padded state, so pad to max_blocks;
    # the padd_mask drops those slots from the mean anyway.
    area_padded = torch.zeros(1, max_blocks, dtype=torch.float32, device=device)
    area_padded[0, :num_blocks] = guidance_inputs["area_target_norm"][:num_blocks].float().to(device)
    pins = guidance_inputs["pins_pos_norm"].float().to(device)

    def _replicate(edges):
        """One (E, 3) edge tensor -> the length-``batch_size`` list the batched
        penalties read as "one sample per batch element"."""
        batched = _batch_edges(edges, device)
        return batched * batch_size if batched is not None else None

    return make_floorplan_guidance_fn(
        padd_mask=padd_mask,
        grad_mask=grad_mask,
        terms=guidance.get("terms"),
        eval_point=guidance.get("eval_point", "x1"),
        guide_sizes=bool(guidance.get("guide_sizes", False)),
        b2b_connectivity=_replicate(guidance_inputs["b2b_connectivity"]),
        p2b_connectivity=_replicate(guidance_inputs["p2b_connectivity"]),
        pins_pos_batched=pins.unsqueeze(0).expand(batch_size, -1, -1),
        area_targets=area_padded.expand(batch_size, -1),
        normalize_terms=guidance.get("normalize_terms", "first_step"),
        normalize_total=bool(guidance.get("normalize_total", False)),
        max_term_norm=float(guidance.get("max_term_norm", 10.0)),
        debug=bool(guidance.get("debug", False)),
    )


def sample_floorplan_batch(
    model: FloorplanFlowModel,
    adj_matrix: torch.Tensor,
    num_blocks: int,
    n_draws: int = 1,
    n_steps: int = 50,
    device: str = "cpu",
    block_features: torch.Tensor = None,
    rects_gt: torch.Tensor = None,
    placement_constraints: torch.Tensor = None,
    solver: str = "midpoint",
    cfg_scale: float = 0.0,
    base_noise_mode: str = "informative",
    keep_trajectory: bool = True,
    guidance: dict = None,
    guidance_scale: float = 0.0,
    guidance_inputs: dict = None,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    """Integrate ``n_draws`` candidate layouts of ONE sample as a single batch.

    Each candidate seeds ``x_0`` from the base distribution (``base_noise_mode``,
    which must match the one the model was trained with), then takes
    ``n_steps`` solver steps from t=0 to t=1. The randomness is entirely in the
    ``x_0`` draw, which is what makes best-of-K sampling worthwhile.

    Every candidate is conditioned on identical inputs, so the whole pool rides
    one set of forward passes: ``n_steps * evals_per_step`` model evaluations
    instead of ``n_draws`` times that. The base noise is still drawn one
    candidate at a time and stacked, so draw k consumes exactly the RNG it would
    in a sequential run. (Batched matmuls reassociate their reductions, so
    results match a sequential run up to float rounding, not bit for bit.)

    ``rects_gt`` supplies the *constraint spec* (not a reference solution): the
    prior reads the frozen coordinates of fixed/preplaced blocks from it.

    Returns ``(trajectory, time_steps)``: ``n_steps + 1`` CPU tensors of shape
    ``(n_draws, num_blocks, 4)``, so ``trajectory[-1]`` holds the results. With
    ``keep_trajectory=False`` only ``[x_0, x_1]`` are kept (each retained step
    costs a device-to-host copy); ``trajectory[0]`` / ``trajectory[-1]`` keep
    their meaning either way.

    ``guidance`` (the ``sampling.guidance`` config block) with a non-zero
    ``guidance_scale`` steers every solver evaluation downhill on analytic
    geometry penalties (see ``guidance.py``); ``guidance_inputs`` comes from
    ``guidance.guidance_inputs_from_prep``. Guidance draws no random numbers, so
    the base noise is the same with and without it.
    """
    model.eval()

    max_blocks = model.max_blocks
    num_blocks = int(num_blocks)
    B = int(n_draws)

    padd_mask, att_gsa_mask, att_rca_mask = _get_padd_and_att_masks(adj_matrix, max_blocks)

    pc_padded = torch.zeros(1, max_blocks, 5, dtype=torch.float32, device=device)
    pc_padded[0, :num_blocks] = placement_constraints[:num_blocks].float().to(device)

    grad_mask_b = build_grad_mask(pc_padded)

    bf_padded = torch.zeros(1, max_blocks, block_features.shape[-1], dtype=torch.float32, device=device)
    bf_padded[0, :num_blocks] = block_features[:num_blocks]

    padd_mask_b = padd_mask.unsqueeze(0).to(device)
    # Additive float masks, built ONCE here rather than converted and expanded on
    # every forward. Shape (N, N) with no batch dim: nn.MultiheadAttention
    # broadcasts a 2-D attn_mask over batch * heads, and every candidate shares it.
    att_gsa_mask_b = _additive_mask(att_gsa_mask).to(device)
    att_rca_mask_b = _additive_mask(att_rca_mask).to(device)

    time_steps = torch.linspace(0, 1.0, n_steps + 1)

    rects_gt_padded = torch.zeros(1, max_blocks, 4, device=device)
    rects_gt_padded[0, :num_blocks] = rects_gt[:num_blocks].to(device)

    # One draw at a time, then stacked -- see the note on base noise above.
    x = torch.cat([
        sample_flow_base_noise(
            padd_mask=padd_mask_b,
            block_features=bf_padded,
            grad_mask=grad_mask_b,
            target_rects=rects_gt_padded,
            base_noise_mode=base_noise_mode,
            device=device,
            dtype=torch.float32,
        )
        for _ in range(B)
    ], dim=0)

    # The conditioning is one sample's, shared by every candidate. padd_mask and
    # grad_mask only ever multiply, so they broadcast from (1, ...); the block
    # features become cross-attention keys/values, which need a real batch dim.
    bf_batched = bf_padded.expand(B, -1, -1)
    padd_mask_batched = padd_mask_b.expand(B, -1)
    grad_mask_batched = grad_mask_b.expand(B, -1, -1)

    # None unless a guidance block is configured with a non-zero scale.
    guidance_fn = _build_guidance_fn(
        guidance, guidance_scale, guidance_inputs,
        padd_mask=padd_mask_batched, grad_mask=grad_mask_batched,
        num_blocks=num_blocks, max_blocks=max_blocks, device=device, batch_size=B,
    )

    def _snapshot(state: torch.Tensor) -> torch.Tensor:
        return state[:, :num_blocks].detach().clone().cpu()

    trajectory = [_snapshot(x)]

    # No in-loop substitution: model.forward multiplies output velocity by
    # grad_mask, so immutable coords cannot drift after the initial seeding.
    with torch.no_grad():
        for i in range(n_steps):
            x = model.step(
                x,
                time_steps[i].item(),
                time_steps[i + 1].item(),
                padd_mask_batched,
                att_gsa_mask_b,
                att_rca_mask_b,
                bf_batched,
                grad_mask_batched,
                solver=solver,
                cfg_scale=cfg_scale,
                guidance_fn=guidance_fn,
                guidance_scale=guidance_scale,
            )
            if keep_trajectory:
                trajectory.append(_snapshot(x))
    if not keep_trajectory:
        trajectory.append(_snapshot(x))

    return trajectory, time_steps


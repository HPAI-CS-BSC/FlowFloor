"""Geometry for the rectangle flow: the base distribution and the
differentiable loss terms.

``sample_flow_base_noise`` draws the constraint-aware prior ``x_0`` the flow
starts from (also used at inference by ``sampling.sample_floorplan_batch``); the rest
are the differentiable objectives ``training`` optimizes on the predicted
end-point ``x_1``. Everything works in normalized ``[0, 1]`` die coordinates.

``sample_flow_base_noise`` also hosts two conditioning-free ablation priors
("uniform", "gaussian"); see ``BASE_NOISE_MODES``.
"""

import math

import torch
import torch.nn.functional as F

from .dataset import (
    FEAT_AREA,
    FEAT_BOUNDARY,
    FEAT_CLUSTER_ONEHOT,
    FEAT_MIB_ONEHOT,
    FEAT_P2B_COUNT,
    FEAT_PIN_CENTROID,
    FEAT_PREPLACED,
    PLACEMENT_CONSTRAINT_GROUP_SLOTS,
)


# Base distribution x_0 of the flow. "informative" is the constraint-aware prior
# used in the paper; "uniform" and "gaussian" are ablation arms that ignore
# block_features entirely.
BASE_NOISE_MODES = ("informative", "uniform", "gaussian")

# Fixed parameters of the priors (see sample_flow_base_noise).
P2B_EPSILON = 0.1          # inward nudge of a p2b block whose pin centroid is near a die edge
P2B_BOUNDARY_TAU = 0.2     # "near" = within this distance of the edge
FREE_BLOCK_CENTER_K = 3    # free blocks: cx, cy = mean of k uniforms (biased to the die centre)
ASPECT_RATIO_MAX = 2.5     # area-based sizing: aspect r ~ logU(1/R, R)
MAX_BLOCK_SIZE = 0.95      # upper clamp of an area-sized w or h
CLUSTER_BLEND = 0.5        # free cluster members move this fraction toward the group anchor
CLUSTER_JITTER = 0.03      # plus a U(-j, j) jitter per coordinate
MIN_WH = 0.05              # lower clamp of an area-sized w or h; w/h range of the
MAX_WH = 0.3               # uniform and gaussian priors is [MIN_WH, MAX_WH]


def sample_flow_base_noise(
    padd_mask: torch.Tensor,
    block_features: torch.Tensor,
    grad_mask: torch.Tensor,
    target_rects: torch.Tensor,
    device: torch.device,
    base_noise_mode: str = "informative",
    generator: torch.Generator = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Base distribution for the rectangle flow (cx, cy, w, h).

    ``base_noise_mode`` selects between three priors:

      - "informative" (default, the paper's prior): the constraint-aware prior
        documented below.
      - "uniform": ablation arm. w, h ~ U(MIN_WH, MAX_WH) and cx, cy uniform
        over the range that keeps the rect inside [0, 1]; ``block_features`` is
        ignored entirely (no area sizing, no MIB/p2b/boundary/cluster/preplaced
        cues, no centre bias). Drawing cx on the feasible range rather than
        clipping U(0,1) keeps the distribution absolutely continuous -- a clip
        would put point masses at w/2 and 1 - w/2.
      - "gaussian": the uniform arm with a gaussian shape. Independent normals
        per coordinate, moment-matched to "uniform" (same mean and std):
            w, h   ~ N(mu_wh, sd_wh^2)   mu_wh = (MIN_WH + MAX_WH) / 2
                                         sd_wh = (MAX_WH - MIN_WH) / sqrt(12)
            cx, cy ~ N(0.5, sd_c^2)      sd_c^2 = ((1 - mu_wh)^2 + sd_wh^2) / 12
        (defaults: mu_wh = 0.175, sd_wh ~ 0.072, sd_c ~ 0.239). Unbounded on
        purpose -- no clip -- so w, h can start negative (~0.8% per coord at the
        defaults) and rects can start partly off-die. Harmless for training: the
        geometric losses score the predicted end-point, never x_0.

    All modes share the tail: immutable coordinates are pinned to
    ``target_rects`` and padding is zeroed. The pin is the *constraint
    mechanism*, not part of the prior's informativeness:
    ``FloorplanFlowModel.forward`` multiplies the velocity by ``grad_mask``, so a
    fixed/preplaced coord can never move and x_0 must already equal x_1 there.

    ---- "informative" mode ----

    Sizing (block feature FEAT_AREA = normalized target area):
      - w = sqrt(area * r), h = sqrt(area / r) with aspect r ~ logU(1/R, R)
        (R = ASPECT_RATIO_MAX), clamped to [MIN_WH, MAX_BLOCK_SIZE]. Starts
        pred_area ~ target, so the area loss begins near zero.
      - MIB groups (one-hot FEAT_MIB_ONEHOT + g, g = 1..4) share one (w, h) per
        group, sized from the MAX member area budget.

    Position:
      - p2b blocks (FEAT_P2B_COUNT > 0): (cx, cy) = weighted pin centroid
        (FEAT_PIN_CENTROID) + an axis-aligned nudge inward by P2B_EPSILON for each
        die edge the centroid lies within P2B_BOUNDARY_TAU of (corners get a
        diagonal push).
      - boundary blocks without p2b (multi-hot FEAT_BOUNDARY + 0..3 for LEFT,
        RIGHT, TOP, BOTTOM): cx/cy snapped exactly to the edge.
      - "free" blocks (neither boundary nor p2b): cx, cy ~ mean of
        FREE_BLOCK_CENTER_K iid U(0,1) draws — full [0,1] support biased toward
        the die centre.
      - preplaced blocks (FEAT_PREPLACED): (cx, cy) is seeded from target_rects
        *before* clustering so the block sits at its frozen position and can
        anchor its cluster. (fixed blocks freeze only w/h, so their position
        stays free and is not an anchor.)
      - cluster groups (one-hot FEAT_CLUSTER_ONEHOT + g): *free* members are
        blended toward the group anchor (CLUSTER_BLEND) plus CLUSTER_JITTER so a
        cluster starts connected. p2b/boundary/preplaced members are never moved;
        they define the anchor.
      - cx, cy are clipped so the rect stays inside [0, 1].

    See ``dataset.compute_block_features`` for the feature layout.
    """
    if base_noise_mode not in BASE_NOISE_MODES:
        raise ValueError(f"base_noise_mode must be one of {BASE_NOISE_MODES}, got {base_noise_mode!r}")
    B, N = padd_mask.shape

    if base_noise_mode == "gaussian":
        # Same first two moments as "uniform", gaussian shape. In the uniform arm
        # cx = w/2 + u(1 - w), so Var(cx) = E[(1 - w)^2] / 12.
        mu_wh = (MIN_WH + MAX_WH) / 2
        sd_wh = (MAX_WH - MIN_WH) / math.sqrt(12)
        sd_c = math.sqrt(((1 - mu_wh) ** 2 + sd_wh ** 2) / 12)
        mean = torch.tensor([0.5, 0.5, mu_wh, mu_wh], dtype=dtype, device=device)
        std = torch.tensor([sd_c, sd_c, sd_wh, sd_wh], dtype=dtype, device=device)
        z = torch.randn(B, N, 4, generator=generator, dtype=dtype, device=device)
        return _finalize_base_noise(mean + std * z, padd_mask, grad_mask, target_rects, dtype)

    rand = torch.rand(B, N, 4, generator=generator, dtype=dtype, device=device)
    cx = rand[..., 0]
    cy = rand[..., 1]

    if base_noise_mode == "uniform":
        # No conditioning at all. Centroids are drawn directly on the feasible
        # range (no clip -> no point masses at the die edges).
        w = MIN_WH + (MAX_WH - MIN_WH) * rand[..., 2]
        h = MIN_WH + (MAX_WH - MIN_WH) * rand[..., 3]
        cx = w / 2 + cx * (1 - w)
        cy = h / 2 + cy * (1 - h)
        return _finalize_base_noise(
            torch.stack([cx, cy, w, h], dim=-1), padd_mask, grad_mask, target_rects, dtype
        )

    bf = block_features.to(device=device, dtype=dtype)
    area = bf[..., FEAT_AREA].clamp(min=0.0)
    centroid = bf[..., FEAT_PIN_CENTROID]
    has_p2b = bf[..., FEAT_P2B_COUNT] > 0.5

    bnd = bf[..., FEAT_BOUNDARY:FEAT_BOUNDARY + 4] > 0.5
    needs_left = bnd[..., 0]
    needs_right = bnd[..., 1]
    needs_top = bnd[..., 2]
    needs_bottom = bnd[..., 3]
    has_boundary = bnd.any(dim=-1)
    # Prioritize p2b over boundary if both apply
    has_boundary_only = has_boundary & (~has_p2b)

    # ---- Sizing: area-based, MIB groups share one shape ----
    log_r = (torch.rand(B, N, generator=generator, dtype=dtype, device=device) * 2 - 1) * math.log(ASPECT_RATIO_MAX)
    r = torch.exp(log_r)
    w = torch.sqrt(area * r)
    h = torch.sqrt(area / r)
    # MIB: one shared (w, h) per group so members are identical, sized from
    # the MAX member budget.
    n_groups = PLACEMENT_CONSTRAINT_GROUP_SLOTS
    r_mib = torch.exp(
        (torch.rand(B, n_groups, generator=generator, dtype=dtype, device=device) * 2 - 1)
        * math.log(ASPECT_RATIO_MAX)
    )
    for gi in range(n_groups):
        members = bf[..., FEAT_MIB_ONEHOT + 1 + gi] > 0.5  # (B, N), group id gi + 1
        group_area = torch.where(members, area, torch.zeros_like(area)).max(dim=1).values  # (B,)
        w_g = torch.sqrt(group_area * r_mib[:, gi])  # (B,)
        h_g = torch.sqrt(group_area / r_mib[:, gi])
        w = torch.where(members, w_g.unsqueeze(1), w)
        h = torch.where(members, h_g.unsqueeze(1), h)
    w = w.clamp(min=MIN_WH, max=MAX_BLOCK_SIZE)
    h = h.clamp(min=MIN_WH, max=MAX_BLOCK_SIZE)

    # ---- Position ----
    # "Free" blocks: bias toward the die centre by averaging k uniforms.
    is_free = (~has_p2b) & (~has_boundary)
    extra = torch.rand(
        FREE_BLOCK_CENTER_K - 1, B, N, 2, generator=generator, dtype=dtype, device=device
    )
    centered = torch.cat([rand[..., 0:2].unsqueeze(0), extra], dim=0).mean(dim=0)
    cx = torch.where(is_free, centered[..., 0], cx)
    cy = torch.where(is_free, centered[..., 1], cy)

    cx = torch.where(needs_left & has_boundary_only, w / 2, cx)
    cx = torch.where(needs_right & has_boundary_only, 1 - w / 2, cx)
    cy = torch.where(needs_bottom & has_boundary_only, h / 2, cy)
    cy = torch.where(needs_top & has_boundary_only, 1 - h / 2, cy)

    # Axis-aligned inward push per die edge the centroid is within P2B_BOUNDARY_TAU of.
    # Corners (close to two edges) get a diagonal push; interior centroids get no push.
    cen_x = centroid[..., 0]
    cen_y = centroid[..., 1]
    push_x = (cen_x < P2B_BOUNDARY_TAU).to(dtype) * P2B_EPSILON \
             - (cen_x > 1 - P2B_BOUNDARY_TAU).to(dtype) * P2B_EPSILON
    push_y = (cen_y < P2B_BOUNDARY_TAU).to(dtype) * P2B_EPSILON \
             - (cen_y > 1 - P2B_BOUNDARY_TAU).to(dtype) * P2B_EPSILON
    cx = torch.where(has_p2b, cen_x + push_x, cx)
    cy = torch.where(has_p2b, cen_y + push_y, cy)

    # ---- Preplaced: seed the frozen (cx, cy) before clustering ----
    # Preplaced blocks freeze cx, cy, w, h to target_rects (build_grad_mask). Seed
    # their position now so a preplaced member lands at its true spot AND can anchor
    # its cluster below. (fixed blocks freeze only w/h, so their position stays free
    # and must not anchor.)
    is_preplaced = bf[..., FEAT_PREPLACED] > 0.5
    tr = target_rects.to(dtype=dtype)
    cx = torch.where(is_preplaced, tr[..., 0], cx)
    cy = torch.where(is_preplaced, tr[..., 1], cy)

    # ---- Cluster: pull free members toward the group anchor (p2b/boundary/preplaced fixed) ----
    anchored = has_p2b | has_boundary | is_preplaced
    jitter = (torch.rand(B, N, 2, generator=generator, dtype=dtype, device=device) * 2 - 1) * CLUSTER_JITTER
    for gi in range(PLACEMENT_CONSTRAINT_GROUP_SLOTS):
        members = bf[..., FEAT_CLUSTER_ONEHOT + 1 + gi] > 0.5  # (B, N), group id gi + 1
        anch_m = members & anchored
        free_m = members & (~anchored)
        n_anch = anch_m.sum(dim=1)  # (B,)
        n_mem = members.sum(dim=1)
        # anchor = mean position of anchored members if any, else mean of all members
        anchor_cx = torch.where(
            n_anch > 0,
            (cx * anch_m).sum(dim=1) / n_anch.clamp(min=1),
            (cx * members).sum(dim=1) / n_mem.clamp(min=1),
        )  # (B,)
        anchor_cy = torch.where(
            n_anch > 0,
            (cy * anch_m).sum(dim=1) / n_anch.clamp(min=1),
            (cy * members).sum(dim=1) / n_mem.clamp(min=1),
        )
        blend_cx = (1 - CLUSTER_BLEND) * cx + CLUSTER_BLEND * anchor_cx.unsqueeze(1) + jitter[..., 0]
        blend_cy = (1 - CLUSTER_BLEND) * cy + CLUSTER_BLEND * anchor_cy.unsqueeze(1) + jitter[..., 1]
        cx = torch.where(free_m, blend_cx, cx)
        cy = torch.where(free_m, blend_cy, cy)

    # Clip centroids to ensure the whole rect is in [0, 1]
    cx = torch.minimum(torch.maximum(cx, w / 2), 1 - w / 2)
    cy = torch.minimum(torch.maximum(cy, h / 2), 1 - h / 2)

    return _finalize_base_noise(
        torch.stack([cx, cy, w, h], dim=-1), padd_mask, grad_mask, target_rects, dtype
    )


def base_noise_random_coords(block_features: torch.Tensor,
                             base_noise_mode: str = "informative") -> torch.Tensor:
    """(..., N, 2) bool: which centre coordinates (cx, cy) of each block
    ``sample_flow_base_noise`` draws at random, mirroring its rules. Preplaced
    blocks are pinned in every mode; under "informative", p2b blocks sit at their
    pin centroid (none random), boundary-only blocks are snapped on the axis of
    each edge they need (a corner block on both) and free blocks are random in
    every mode. Ignores the small spread a snapped coord inherits from the random
    block size (cx = w / 2) and the cluster blend of free members."""
    bf = block_features
    rand = torch.ones(*bf.shape[:-1], 2, dtype=torch.bool, device=bf.device)
    if base_noise_mode == "informative":
        bnd = bf[..., FEAT_BOUNDARY:FEAT_BOUNDARY + 4] > 0.5   # LEFT, RIGHT, TOP, BOTTOM
        has_p2b = bf[..., FEAT_P2B_COUNT] > 0.5
        boundary_only = bnd.any(dim=-1) & ~has_p2b
        rand[..., 0] &= ~(boundary_only & (bnd[..., 0] | bnd[..., 1]))
        rand[..., 1] &= ~(boundary_only & (bnd[..., 2] | bnd[..., 3]))
        rand &= ~has_p2b.unsqueeze(-1)
    return rand & ~(bf[..., FEAT_PREPLACED] > 0.5).unsqueeze(-1)


def _finalize_base_noise(x_0, padd_mask, grad_mask, target_rects, dtype):
    """Tail shared by every base-noise mode: pin the immutable coords to their
    target (grad_mask == 0), so they stay frozen for the whole flow, and zero the
    padded entries."""
    x_0 = torch.where(grad_mask > 0.5, x_0, target_rects.to(dtype=dtype))
    return x_0 * padd_mask.unsqueeze(-1).to(dtype=dtype)


def rects_to_boxes(rects: torch.Tensor):
    """
    Convert (cx, cy, w, h) to (xl, yb, xr, yt).

    rects: (..., 4)
    """
    cx, cy, w, h = rects[..., 0], rects[..., 1], rects[..., 2], rects[..., 3]
    half_w = 0.5 * w
    half_h = 0.5 * h
    xl = cx - half_w
    xr = cx + half_w
    yb = cy - half_h
    yt = cy + half_h
    return xl, yb, xr, yt


def rect_area(rects: torch.Tensor) -> torch.Tensor:
    """Area of (cx, cy, w, h) rects; negative extents count as zero."""
    w = rects[..., 2]
    h = rects[..., 3]
    return torch.clamp(w, min=0.0) * torch.clamp(h, min=0.0)


def global_area_loss(pred_rects: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Area of the layout's bounding box, the quantity FloorSet scores:
    ``max_i (cx_i + w_i/2) * max_i (cy_i + h_i/2)``, averaged over the batch.
    Pushing this down is what stops the area budget from being met by simply
    spreading blocks out. ``valid``: (B, N) bool, False for padding.

    A sparse signal: amax routes the gradient only to the rightmost and the
    topmost block of each layout."""
    cx = pred_rects[..., 0]
    cy = pred_rects[..., 1]
    w = pred_rects[..., 2]
    h = pred_rects[..., 3]

    right = cx + 0.5 * w
    top = cy + 0.5 * h

    # Padding is set to 0 so it never wins the max (the die origin is (0, 0)).
    zeros = torch.zeros((), device=pred_rects.device, dtype=pred_rects.dtype)
    max_x = torch.where(valid, right, zeros).amax(dim=1)
    max_y = torch.where(valid, top, zeros).amax(dim=1)

    return (max_x * max_y).mean()


def compute_rect_overlap_loss_batched(
    rects: torch.Tensor,
    padd_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Differentiable overlap penalty for axis-aligned rectangles.

    rects: (B, N, 4) normalized (cx, cy, w, h)
    padd_mask: (B, N) 1 valid, 0 padding
    """
    N = rects.shape[1]
    device = rects.device

    xl, yb, xr, yt = rects_to_boxes(rects)

    # pairwise intersections
    xl_i = xl.unsqueeze(2)  # (B, N, 1) column vector
    xr_i = xr.unsqueeze(2)
    yb_i = yb.unsqueeze(2)
    yt_i = yt.unsqueeze(2)

    xl_j = xl.unsqueeze(1)  # (B, 1, N) row vector
    xr_j = xr.unsqueeze(1)
    yb_j = yb.unsqueeze(1)
    yt_j = yt.unsqueeze(1)

    inter_w = F.relu(torch.minimum(xr_i, xr_j) - torch.maximum(xl_i, xl_j))  # (B, N, N)
    inter_h = F.relu(torch.minimum(yt_i, yt_j) - torch.maximum(yb_i, yb_j))
    inter_area = inter_w * inter_h  # (B, N, N)

    # remove self-overlap with Id matrix
    eye = torch.eye(N, device=device, dtype=torch.bool).unsqueeze(0)
    valid = padd_mask.bool()
    pair_mask = valid.unsqueeze(2) & valid.unsqueeze(1) & (~eye)
    inter_area = torch.where(pair_mask, inter_area, torch.zeros_like(inter_area))

    # normalize by number of valid pairs
    denom = pair_mask.sum().clamp(min=1).float()
    return inter_area.sum() / denom


def compute_hpwl_batched(
    centroids: torch.Tensor,
    b2b_connectivity: list,
) -> torch.Tensor:
    """
    Differentiable HPWL-like L1 penalty over weighted edges using centroids.

    Uses FloorSet's 0-index convention for node ids.

    centroids: (B, N, 2), indexed by 0..N-1
    b2b_connectivity: list of B tensors (n_edges, 3) [src, dst, weight], src/dst
      0-indexed. Edges must be real: there is no -1 padding filter here (a -1 id
      would wrap to the last block). FloorSet-Lite training shards store every
      layout unpadded, so this holds for ``FloorplanDatasetLite``.

    Per-sample averaging: each sample's gradient scale is independent of how many
    edges other samples in the batch happen to have. A sample with no edges
    contributes 0.
    """
    device = centroids.device
    dtype = centroids.dtype
    B = centroids.size(0)

    all_edges = torch.cat(b2b_connectivity, dim=0).to(device=device, dtype=dtype)  # (E, 3)
    batch_idx = torch.cat(
        [
            torch.full((edges.size(0),), b, dtype=torch.long, device=device)
            for b, edges in enumerate(b2b_connectivity)
        ],
        dim=0,
    )

    src_ids = all_edges[:, 0].long()
    dst_ids = all_edges[:, 1].long()
    weights = all_edges[:, 2]

    src = centroids[batch_idx, src_ids]
    dst = centroids[batch_idx, dst_ids]
    edge_costs = weights * torch.abs(src - dst).sum(dim=-1)  # (E,)

    per_sample_sum = torch.zeros(B, device=device, dtype=dtype).scatter_add_(0, batch_idx, edge_costs)
    per_sample_count = torch.zeros(B, device=device, dtype=dtype).scatter_add_(
        0, batch_idx, torch.ones_like(edge_costs)
    )
    return (per_sample_sum / per_sample_count.clamp(min=1)).mean()


def compute_hpwl_p2b_batched(
    block_centroids: torch.Tensor,
    p2b_connectivity: list,
    pins_pos_batched: torch.Tensor,
) -> torch.Tensor:
    """
    Differentiable weighted Manhattan distance for pin-to-block edges (FloorSet p2b).

    Conventions (0-indexed, matching FloorSet):
      - p2b edges are (pin_idx, block_idx, weight)
      - pin_idx indexes into pins_pos_batched[b] (shape (P, 2), already padded in collate)
      - block_idx indexes into block_centroids[b] (shape (N, 2))

    block_centroids: (B, N, 2)
    p2b_connectivity: list length B, each (E_b, 3)
    pins_pos_batched: (B, P, 2)

    As in ``compute_hpwl_batched``, edges must be unpadded (no -1 ids).
    """
    device = block_centroids.device
    dtype = block_centroids.dtype
    B = block_centroids.size(0)

    all_edges = torch.cat(p2b_connectivity, dim=0).to(device=device, dtype=dtype)  # (E, 3)
    batch_idx = torch.cat(
        [
            torch.full((edges.size(0),), b, dtype=torch.long, device=device)
            for b, edges in enumerate(p2b_connectivity)
        ],
        dim=0,
    )

    pin_ids = all_edges[:, 0].long()
    blk_ids = all_edges[:, 1].long()
    weights = all_edges[:, 2]

    pins_batched = pins_pos_batched.to(device=device, dtype=dtype)

    pins = pins_batched[batch_idx, pin_ids]  # (E, 2)
    blocks = block_centroids[batch_idx, blk_ids]  # (E, 2)
    edge_costs = weights * torch.abs(blocks - pins).sum(dim=-1)  # (E,)

    per_sample_sum = torch.zeros(B, device=device, dtype=dtype).scatter_add_(0, batch_idx, edge_costs)
    per_sample_count = torch.zeros(B, device=device, dtype=dtype).scatter_add_(
        0, batch_idx, torch.ones_like(edge_costs)
    )
    return (per_sample_sum / per_sample_count.clamp(min=1)).mean()

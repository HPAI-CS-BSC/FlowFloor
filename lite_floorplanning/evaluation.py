"""
Evaluation and report generation for lite floorplanning.

Generated ``(cx, cy, w, h)`` tokens are reconstructed into closed polygon
vertices so they can be scored by FloorSet's own, unmodified ``estimate_cost``
(through ``estimate_cost`` below, which only adds normalized fields) — FloorSet
is the source of truth for every headline number.

On top of that this module adds a set of *continuous* constraint metrics (see
the block comment below), the reference-free per-candidate evaluation that
best-of-K selection runs on (``candidate_eval``), and the per-run aggregation.
"""

import contextlib
import io
import json
import math
import os
from typing import Dict, List

import numpy as np
import torch

from shapely.geometry import Polygon
from shapely.ops import unary_union

from FloorSet.cost import (
    calculate_weighted_b2b_wirelength,
    calculate_weighted_p2b_wirelength,
    estimate_cost as _floorset_estimate_cost,
)
from FloorSet.utils import unpad_tensor

from .dataset import compute_block_features, build_block_adj_matrix, die_size_from_pins
from .inference_utils import summary_stats


def rects_to_polygons(rects_norm: torch.Tensor, die_w: float, die_h: float) -> List[torch.Tensor]:
    """Normalized ``(n_blocks, 4)`` ``(cx, cy, w, h)`` tokens -> FloorSet polygons:
    a list of closed ``(5, 2)`` vertex tensors in absolute die units, vertices in
    clockwise order starting at the lower-left corner (FloorSet's convention)."""
    cx = rects_norm[:, 0] * die_w
    cy = rects_norm[:, 1] * die_h
    w = rects_norm[:, 2] * die_w
    h = rects_norm[:, 3] * die_h

    x0, x1 = cx - 0.5 * w, cx + 0.5 * w
    y0, y1 = cy - 0.5 * h, cy + 0.5 * h

    xs = torch.stack([x0, x0, x1, x1, x0], dim=1)  # (n, 5)
    ys = torch.stack([y0, y1, y1, y0, y0], dim=1)
    return list(torch.stack([xs, ys], dim=-1))  # n x (5, 2)


def estimate_cost(bdata, target_area_budgets, target_b2b_edges, target_p2b_edges,
                  target_pins_pos, target_constraints_pad, target_poly, target_metrics) -> dict:
    """FloorSet's ``cost.estimate_cost``, called unmodified, plus three
    normalized fields. Same arguments, same returned fields, and in addition:

      - ``wl_difference_normalized`` ``{b2b, p2b}``: ``wl_difference`` divided by
        the reference solution's wirelength (0.0 when that is zero);
      - ``layout_area_difference_normalized``: ``layout_area_difference`` divided
        by the reference layout area (0.0 when that is zero);
      - ``avg_norm_delta_budgets``: mean over blocks of
        ``(solution area - target area) / target area``.

    FloorSet prints every boundary-constraint violation it finds; that output
    is discarded here (the count is in ``placement_constraints.boundary``).
    FloorSet exits the interpreter on a polygon-count mismatch, so that case is
    checked first and raised as a ValueError instead.
    """
    if len(bdata) != len(target_poly):
        raise ValueError(f"estimate_cost: {len(bdata)} solution polygons for "
                         f"{len(target_poly)} reference blocks")
    with contextlib.redirect_stdout(io.StringIO()):
        result = _floorset_estimate_cost(bdata, target_area_budgets, target_b2b_edges,
                                         target_p2b_edges, target_pins_pos,
                                         target_constraints_pad, target_poly, target_metrics)

    # Reference values, read from target_metrics as estimate_cost reads them.
    target_layout_area = target_metrics[0].item()
    target_b2b_wl = target_metrics[-2].item()
    target_p2b_wl = target_metrics[-1].item()

    # Per-block solution areas, computed as estimate_cost computes them.
    sol_area_budgets = torch.zeros_like(target_area_budgets)
    for ind, elem in enumerate(bdata):
        sol_area_budgets[ind] = Polygon([p for p in elem.tolist() if p != [-1.0, -1.0]]).area
    delta_budgets = sol_area_budgets - target_area_budgets

    wl_diff = result["wl_difference"]
    area_diff = result["layout_area_difference"]
    # Each normalized field follows its absolute counterpart in the record.
    out = {}
    for key, value in result.items():
        out[key] = value
        if key == "wl_difference":
            out["wl_difference_normalized"] = {
                "b2b": wl_diff["b2b"] / target_b2b_wl if target_b2b_wl > 0 else 0.0,
                "p2b": wl_diff["p2b"] / target_p2b_wl if target_p2b_wl > 0 else 0.0,
            }
        elif key == "layout_area_difference":
            out["layout_area_difference_normalized"] = (
                area_diff / target_layout_area if target_layout_area > 0 else 0.0)
            out["avg_norm_delta_budgets"] = torch.mean(delta_budgets / target_area_budgets).item()
    return out


# --------------------------------------------------------------------------- #
# Continuous constraint metrics
#
# FloorSet's own checks are binary: a block either satisfies a constraint or it
# does not. That is the right thing to report, but it makes near-misses and
# gross failures look identical, and it gives no signal to compare two illegal
# layouts. Each metric below measures HOW FAR a layout is from legal, on a
# scale-free 0-100% scale whose zero set coincides with the binary check's.
# They are reported alongside the FloorSet numbers, never instead of them.
# --------------------------------------------------------------------------- #
def boundary_distance_metric(placement_constraints_pad, pred_polys, die_w, die_h):
    """Distance from each boundary-constrained block to its required edge(s) of
    the PREDICTED bounding box, as a % of die size.

    Returns ``{"mean_pct", "max_pct", "n_boundary_blocks"}``. ``mean_pct == 0.0``
    means every constrained block sits exactly on its edge, matching zero
    violations under FloorSet's ``check_boundary_const``.

    The boundary bitmask mirrors ``FloorSet/utils.check_boundary_const``:
    1=left, 2=right, 4=top, 8=bottom; corners 5/6/9/10 are bit combinations.
    Right/top edges use the predicted bbox extent ``W,H`` (left/bottom are at 0);
    each gap is normalized by the die dimension along that axis so the percentage
    is scale-free and comparable across samples.
    """
    constraints = unpad_tensor(placement_constraints_pad)
    bound = constraints[:, 4].long().tolist()

    # Predicted bounding-box extent, matching FloorSet/cost.py estimate_cost.
    bounds = _poly_boxes(pred_polys)
    W = max([0.0] + [x1 for (_, _, x1, _) in bounds])
    H = max([0.0] + [y1 for (_, _, _, y1) in bounds])

    norm_gaps = []
    n_boundary_blocks = 0
    for i, b in enumerate(bound):
        if b == 0:
            continue
        n_boundary_blocks += 1
        x0, y0, x1, y1 = bounds[i]
        if b & 1:  # left edge (x = 0)
            norm_gaps.append(max(x0, 0.0) / die_w)
        if b & 2:  # right edge (x = W)
            norm_gaps.append(max(W - x1, 0.0) / die_w)
        if b & 4:  # top edge (y = H)
            norm_gaps.append(max(H - y1, 0.0) / die_h)
        if b & 8:  # bottom edge (y = 0)
            norm_gaps.append(max(y0, 0.0) / die_h)

    if not norm_gaps:
        return {"mean_pct": 0.0, "max_pct": 0.0, "n_boundary_blocks": 0}

    return {
        "mean_pct": 100.0 * float(np.mean(norm_gaps)),
        "max_pct": 100.0 * float(np.max(norm_gaps)),
        "n_boundary_blocks": n_boundary_blocks,
    }


def _poly_boxes(pred_polys):
    """(xl, yb, xr, yt) per predicted polygon (axis-aligned rect bounds)."""
    boxes = []
    for poly in pred_polys:
        v = poly.to(dtype=torch.float32)
        boxes.append((
            v[:, 0].min().item(), v[:, 1].min().item(),
            v[:, 0].max().item(), v[:, 1].max().item(),
        ))
    return boxes


def _group_members(ids):
    """Map group id (>0) -> list of block indices, from a per-block id list."""
    groups = {}
    for i, g in enumerate(ids):
        if g > 0:
            groups.setdefault(g, []).append(i)
    return groups


def mib_shape_metric(placement_constraints_pad, pred_polys):
    """Shape spread within each multi-instantiated-block (MIB) group.

    Returns ``{"mean_pct", "max_pct", "n_mib_groups"}`` — the coefficient of
    variation (``population_std / mean``, so a % of the blocks' *own* size) of
    the sorted side lengths ``(min(w,h), max(w,h))`` within each group, averaged
    over the two dimensions then over groups. ``mean_pct == 0.0`` means every
    group's members are identical in shape, matching zero violations under
    FloorSet's ``check_mib_const``.

    Sorting ``(min, max)`` collapses rotation/mirror so congruent-but-reoriented
    blocks count as identical, matching ``polygons_have_same_shape``.
    """
    constraints = unpad_tensor(placement_constraints_pad)
    mib_ids = constraints[:, 2].long().tolist()
    boxes = _poly_boxes(pred_polys)
    wh = [(xr - xl, yt - yb) for (xl, yb, xr, yt) in boxes]

    groups = _group_members(mib_ids)
    group_cvs = []
    for members in groups.values():
        if len(members) < 2:
            continue
        dims = np.array([sorted(wh[i]) for i in members], dtype=np.float64)  # (n, 2)
        mean = dims.mean(axis=0)
        std = dims.std(axis=0)  # population std
        group_cvs.append(float(np.mean(std / np.clip(mean, 1e-9, None))))

    n_groups = len(group_cvs)
    if not group_cvs:
        return {"mean_pct": 0.0, "max_pct": 0.0, "n_mib_groups": n_groups}
    return {
        "mean_pct": 100.0 * float(np.mean(group_cvs)),
        "max_pct": 100.0 * float(np.max(group_cvs)),
        "n_mib_groups": n_groups,
    }


def _mst_total(geoms) -> float:
    """Minimum total edge length to connect a list of geometries into one piece
    (MST of the complete graph weighted by pairwise shapely distance). Returns
    0.0 for fewer than two geometries."""
    k = len(geoms)
    if k < 2:
        return 0.0
    edges = sorted(
        (geoms[i].distance(geoms[j]), i, j)
        for i in range(k)
        for j in range(i + 1, k)
    )
    parent = list(range(k))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    total = 0.0
    for dist, i, j in edges:
        if find(i) != find(j):
            parent[find(i)] = find(j)
            total += dist
    return total


def cluster_distance_metric(placement_constraints_pad, pred_polys, die_w, die_h):
    """How far each cluster group is from being one connected region.

    Returns ``{"mean_pct", "max_pct", "n_cluster_groups"}`` — the minimum total
    bridging distance (MST over the inter-piece gaps) that would merge a group
    into a single region, normalized by the die diagonal, averaged over groups.

    Pieces come from shapely's ``unary_union`` exactly as in FloorSet's
    ``check_clust_const`` (a connected group unions to a single ``Polygon``;
    otherwise ``.geoms`` are the disconnected pieces). ``mean_pct == 0`` matches
    the binary check's zero set, except for the measure-zero case of pieces
    meeting at a single point: distance 0 here, still a violation there.
    """
    constraints = unpad_tensor(placement_constraints_pad)
    clust_ids = constraints[:, 3].long().tolist()
    die_diag = math.hypot(die_w, die_h)

    groups = _group_members(clust_ids)
    group_dists = []
    for members in groups.values():
        if len(members) < 2:
            group_dists.append(0.0)
            continue
        polys = [Polygon(pred_polys[i].to(dtype=torch.float32).tolist()) for i in members]
        union = unary_union(polys)
        if union.geom_type != "MultiPolygon":
            group_dists.append(0.0)  # single connected region
            continue
        group_dists.append(_mst_total(list(union.geoms)) / die_diag)

    n_groups = len(groups)
    if not group_dists:
        return {"mean_pct": 0.0, "max_pct": 0.0, "n_cluster_groups": n_groups}
    return {
        "mean_pct": 100.0 * float(np.mean(group_dists)),
        "max_pct": 100.0 * float(np.max(group_dists)),
        "n_cluster_groups": n_groups,
    }


def overlap_metric(pred_polys, die_w, die_h):
    """Redundant (multiply covered) block area, as a % of the die area.

    Returns ``{"percent", "n_overlapping_blocks"}``. ``percent`` integrates
    ``coverage - 1`` over the die, so a 3-deep stack counts twice a 2-deep one;
    ``n_overlapping_blocks`` counts how many blocks are involved at all.

    Not tied to a placement-constraint column like the metrics above — this is
    the standard non-overlap legality measure. Its training-time counterpart is
    ``geometry_utils.compute_rect_overlap_loss_batched``, which penalizes the
    related pairwise intersection area.
    """
    polys = [Polygon(p.to(dtype=torch.float32).tolist()) for p in pred_polys]
    n = len(polys)
    overlapping = set()

    # count how many blocks are involved in an overlap violation (n_overlapping_blocks)
    for i in range(n):
        for j in range(i + 1, n):
            if polys[i].intersects(polys[j]):
                g = polys[i].intersection(polys[j])
                if (not g.is_empty) and g.area > 0.0:
                    overlapping.add(i)
                    overlapping.add(j)

    die_area = die_w * die_h

    # Excess / redundant area calculation
    sum_of_areas = sum(p.area for p in polys)
    union_area = unary_union(polys).area if polys else 0.0

    # max(0.0, ...) guards against extremely minor floating-point inaccuracies
    overlap_area = max(0.0, sum_of_areas - union_area)

    return {
        "percent": 100.0 * overlap_area / die_area,
        "n_overlapping_blocks": len(overlapping),
    }


def area_budget_metric(area_target, pred_polys):
    """Fraction of each block's area budget left unmet.

    The budget is a *lower bound*: block ``i`` must have at least area ``a*_i``,
    so the penalty is one-sided — ``max(a*_i - area_i, 0) / a*_i``, and blocks at
    or above budget contribute 0. Returns ``{"mean_pct", "max_pct",
    "n_below_budget"}`` over blocks; ``mean_pct == 0.0`` means every block meets
    its budget.

    ``area_target`` is FloorSet's per-block budget, aligned with ``pred_polys``
    exactly as in ``FloorSet/cost.py estimate_cost``.
    """
    targets = area_target.to(dtype=torch.float32).tolist() if torch.is_tensor(area_target) else list(area_target)
    boxes = _poly_boxes(pred_polys)

    shortfalls = []
    n_below = 0
    for i, (xl, yb, xr, yt) in enumerate(boxes):
        t = float(targets[i])
        if t <= 0:
            shortfalls.append(0.0)
            continue
        area_i = (xr - xl) * (yt - yb)
        s = max(t - area_i, 0.0) / t
        if s > 1e-9:
            n_below += 1
        shortfalls.append(s)

    if not shortfalls:
        return {"mean_pct": 0.0, "max_pct": 0.0, "n_below_budget": 0}
    return {
        "mean_pct": 100.0 * float(np.mean(shortfalls)),
        "max_pct": 100.0 * float(np.max(shortfalls)),
        "n_below_budget": n_below,
    }


def fixed_preplaced_distance_metric(placement_constraints_pad, rects_gt, pred_polys,
                                    die_w, die_h):
    """Displacement of fixed/preplaced blocks from the positions they were told
    to occupy.

    Returns ``{"mean_pct", "max_pct", "n_constrained"}`` over the constrained
    blocks: per block the L1 mismatch, in normalized die units, between the
    PREDICTED bbox and the constraint spec (``rects_gt`` — for constrained
    blocks these values are the problem input, not reference leakage):

      - preplaced (col 1): center displacement + width/height mismatch
      - fixed (col 0):     width/height mismatch only (position is free)

    ``mean_pct == 0`` coincides with zero violations under FloorSet's binary
    ``check_fixed_const``/``check_preplaced_const``. Model output satisfies this
    by construction, since ``grad_mask`` freezes the constrained coordinates for
    the whole flow — so a non-zero value here is a bug signal, not a quality
    signal, and it is reported to make that guarantee auditable.
    """
    constraints = unpad_tensor(placement_constraints_pad)
    vals = []
    for (x0, y0, x1, y1), con, gt in zip(_poly_boxes(pred_polys), constraints, rects_gt):
        is_fixed, is_preplaced = bool(con[0] > 0.5), bool(con[1] > 0.5)
        if not (is_fixed or is_preplaced):
            continue
        # gt = normalized (cx, cy, w, h) constraint spec
        d = (abs((x1 - x0) / die_w - float(gt[2]))
             + abs((y1 - y0) / die_h - float(gt[3])))
        if is_preplaced:
            d += (abs(0.5 * (x0 + x1) / die_w - float(gt[0]))
                  + abs(0.5 * (y0 + y1) / die_h - float(gt[1])))
        vals.append(d)
    if not vals:
        return {"mean_pct": 0.0, "max_pct": 0.0, "n_constrained": 0}
    return {"mean_pct": 100.0 * float(np.mean(vals)),
            "max_pct": 100.0 * float(np.max(vals)),
            "n_constrained": len(vals)}


def candidate_eval(polys, prep: dict) -> dict:
    """Reference-FREE per-candidate evaluation for selection (see
    ``proxy_score.select_scores``): ``absolute_layout_values`` plus a
    ``violations`` dict of constraint fractions (0 = satisfied):
    overlap, containment (pin frame), boundary, mib, cluster, fixed_preplaced,
    area_budget. The FloorSet reference solution is never consulted — the
    fixed/preplaced targets come from the constraint spec."""
    out = absolute_layout_values(polys, prep)
    die_w, die_h = prep["die_w"], prep["die_h"]
    pc = prep["placement_constraints"]
    out["violations"] = {
        "overlap": float(overlap_metric(polys, die_w, die_h)["percent"]) / 100.0,
        "containment": float(out["pin_frame_overhang_pct"]) / 100.0,
        "boundary": float(boundary_distance_metric(pc, polys, die_w, die_h)["mean_pct"]) / 100.0,
        "mib": float(mib_shape_metric(pc, polys)["mean_pct"]) / 100.0,
        "cluster": float(cluster_distance_metric(pc, polys, die_w, die_h)["mean_pct"]) / 100.0,
        "fixed_preplaced": float(fixed_preplaced_distance_metric(
            pc, prep["rects_gt"], polys, die_w, die_h)["mean_pct"]) / 100.0,
        "area_budget": float(area_budget_metric(prep["area_target"], polys)["mean_pct"]) / 100.0,
    }
    return out


def add_layout_metrics(result: dict, polys, prep: dict) -> dict:
    """Attach the additional metrics (continuous constraint distances,
    overlap, area-budget shortfall) to an ``estimate_cost`` result in place."""
    die_w, die_h = prep["die_w"], prep["die_h"]
    result["boundary_distance"] = boundary_distance_metric(
        prep["placement_constraints"], polys, die_w, die_h
    )
    result["mib_distance"] = mib_shape_metric(prep["placement_constraints"], polys)
    result["cluster_distance"] = cluster_distance_metric(
        prep["placement_constraints"], polys, die_w, die_h
    )
    result["overlap"] = overlap_metric(polys, die_w, die_h)
    result["area_budget"] = area_budget_metric(prep["area_target"], polys)
    return result


def absolute_layout_values(polys, prep: dict) -> dict:
    """Absolute (not reference-relative) values of one layout: weighted b2b/p2b
    HPWL and bounding-box area, same math as ``estimate_cost`` (the polygons are
    rectangles, so bbox centers equal the shapely centroids it uses).

    Also reports pin-frame containment against ``[0, die_w] x [0, die_h]`` (the
    max-pin extents): ``n_blocks_outside_pin_frame`` and
    ``pin_frame_overhang_pct`` — the largest distance any block sticks out past
    the frame, as a % of the die dimension on that axis (0.0 = fully inside).
    Overhangs below 1e-6 of the die dimension are float/solver-tolerance dust
    and count as inside."""
    die_w, die_h = prep["die_w"], prep["die_h"]
    boxes = _poly_boxes(polys)
    centroids = torch.zeros((len(boxes), 2), dtype=torch.float32)
    n_outside = 0
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        centroids[i, 0] = 0.5 * (x0 + x1)
        centroids[i, 1] = 0.5 * (y0 + y1)
        overhang = max(-x0 / die_w, (x1 - die_w) / die_w,
                       -y0 / die_h, (y1 - die_h) / die_h)
        if overhang > 1e-6:
            n_outside += 1
    area, overhang_pct = polys_area_containment(polys, die_w, die_h)
    b2b = calculate_weighted_b2b_wirelength(centroids, unpad_tensor(prep["b2b_connectivity"]))
    p2b = calculate_weighted_p2b_wirelength(
        centroids, unpad_tensor(prep["p2b_connectivity"]), unpad_tensor(prep["pins_pos"])
    )
    return {"hpwl_b2b": float(b2b), "hpwl_p2b": float(p2b),
            "hpwl": float(b2b + p2b), "area": area,
            "n_blocks_outside_pin_frame": n_outside,
            "pin_frame_overhang_pct": overhang_pct}


def polys_area_containment(polys, die_w: float, die_h: float):
    """``(area, containment_pct)`` of a layout in absolute units: bounding-box
    area, and the worst block overhang past ``[0, die_w] x [0, die_h]`` as a % of
    the die dimension on that axis (0.0 = fully inside; overhangs below 1e-6 are
    float dust). Same semantics as ``absolute_layout_values``' pin-frame fields,
    for a die other than the sample's pin frame (e.g. a legalizer's die)."""
    W = H = 0.0
    worst = 0.0
    for x0, y0, x1, y1 in _poly_boxes(polys):
        W = max(W, x1)
        H = max(H, y1)
        worst = max(worst, -x0 / die_w, (x1 - die_w) / die_w,
                    -y0 / die_h, (y1 - die_h) / die_h)
    return float(W * H), (100.0 * worst if worst > 1e-6 else 0.0)


def baseline_values(prep: dict) -> dict:
    """Reference-solution absolutes from the label metrics (same fields the
    ``estimate_cost`` targets come from)."""
    metrics = prep["metrics"]
    b2b, p2b = float(metrics[-2]), float(metrics[-1])
    return {"hpwl_b2b": b2b, "hpwl_p2b": p2b, "hpwl": b2b + p2b, "area": float(metrics[0])}


def prepare_test_sample(sample: Dict) -> Dict:
    """
    Extract everything needed to run inference + scoring on one FloorSet-Lite
    test sample (the dict returned by ``FloorplanDatasetLiteTest.__getitem__``).

    Returns a dict with: ``area_target, b2b_connectivity, p2b_connectivity,
    pins_pos, placement_constraints, pins_pos_norm, fp_sol, metrics, die_w,
    die_h, die_area, rects_gt`` (n_valid x 4 normalized cx,cy,w,h),
    ``n_valid, block_features`` (n_valid x BLOCK_FEAT_DIM) and ``adj``
    (n_valid x n_valid bool adjacency for RCA).
    """
    input_t = sample["input"]
    label_t = sample["label"]

    area_target = input_t[0]
    b2b_connectivity = input_t[1]
    p2b_connectivity = input_t[2]
    pins_pos = input_t[3]
    placement_constraints = input_t[4]

    die_w, die_h, pins_pos_norm = die_size_from_pins(pins_pos)
    die_area = die_w * die_h

    fp_sol = label_t[0]
    metrics = label_t[1]

    # Reference polygons -> (cx, cy, w, h) tokens via their bounding boxes. Only
    # the fixed/preplaced rows are ever read before the reporting boundary: they
    # are the constraint spec the prior pins those coordinates to.
    rects_gt_norm = []
    for poly in fp_sol:
        verts = poly[:-1] if poly.ndim == 2 and poly.size(0) > 1 else poly
        x0 = verts[:, 0].min().item()
        x1 = verts[:, 0].max().item()
        y0 = verts[:, 1].min().item()
        y1 = verts[:, 1].max().item()
        w_b = max(x1 - x0, 0.0)
        h_b = max(y1 - y0, 0.0)
        cx = (x0 + 0.5 * w_b) / die_w
        cy = (y0 + 0.5 * h_b) / die_h
        rects_gt_norm.append([cx, cy, w_b / die_w, h_b / die_h])

    rects_gt = torch.tensor(rects_gt_norm, dtype=torch.float32)
    n_valid = rects_gt.size(0)

    # Per-block features for the model
    area_target_norm = (area_target / die_area).float()
    block_features = compute_block_features(
        b2b_connectivity,
        p2b_connectivity,
        pins_pos_norm,
        n_valid,
        area_target_norm,
        placement_constraints,
    )

    # Block-level adjacency for RCA
    adj = build_block_adj_matrix(b2b_connectivity, n_valid)

    return {
        "area_target": area_target,
        "b2b_connectivity": b2b_connectivity,
        "p2b_connectivity": p2b_connectivity,
        "pins_pos": pins_pos,
        "placement_constraints": placement_constraints,
        "pins_pos_norm": pins_pos_norm,
        "fp_sol": fp_sol,
        "metrics": metrics,
        "die_w": die_w,
        "die_h": die_h,
        "die_area": die_area,
        "rects_gt": rects_gt,
        "n_valid": n_valid,
        "block_features": block_features,
        "adj": adj,
    }


def n_area_violations(v) -> int:
    """Number of partitions in an ``estimate_cost`` record's
    ``partition_indices_with_area_violations``: a list, or a bare int (the
    ``.tolist()`` of a 0-d tensor) when exactly one partition violates."""
    return len(v) if isinstance(v, (list, tuple)) else 1


def aggregate_and_save_test_metrics(results_list, output_dir, extra=None):
    """Roll a non-empty list of per-sample ``estimate_cost`` records (with the
    ``add_layout_metrics`` fields) up into ``aggregated_metrics.json``:
    mean/std/min/max/median per metric. ``extra`` (optional) is merged into the
    saved dict, for run-level values not derivable from a single record.
    ``inference_time_s`` is summarized when the records carry it (inference
    runs do; legalization records do not)."""
    placement_stats = {k: [] for k in results_list[0]["placement_constraints"]}
    wl_stats = {"b2b": [], "p2b": []}
    wl_normalized_stats = {"b2b": [], "p2b": []}
    area_diffs = []
    area_normalized_diffs = []
    violation_counts_per_instance = []
    normalized_delta_diffs = []
    inference_times = []
    boundary_distance_mean = []
    boundary_distance_max = []
    mib_distance_mean = []
    mib_distance_max = []
    cluster_distance_mean = []
    cluster_distance_max = []
    overlap_vals = []
    area_budget_mean = []
    area_budget_max = []

    for res in results_list:
        for key in placement_stats:
            placement_stats[key].append(res["placement_constraints"][key])

        wl_stats["b2b"].append(res["wl_difference"]["b2b"])
        wl_stats["p2b"].append(res["wl_difference"]["p2b"])

        wl_normalized_stats["b2b"].append(res["wl_difference_normalized"]["b2b"])
        wl_normalized_stats["p2b"].append(res["wl_difference_normalized"]["p2b"])

        area_diffs.append(res["layout_area_difference"])
        area_normalized_diffs.append(res["layout_area_difference_normalized"])

        violation_counts_per_instance.append(n_area_violations(res["partition_indices_with_area_violations"]))

        normalized_delta_diffs.append(res["avg_norm_delta_budgets"])
        if res.get("inference_time_s") is not None:
            inference_times.append(res["inference_time_s"])

        boundary_distance_mean.append(res["boundary_distance"]["mean_pct"])
        boundary_distance_max.append(res["boundary_distance"]["max_pct"])
        mib_distance_mean.append(res["mib_distance"]["mean_pct"])
        mib_distance_max.append(res["mib_distance"]["max_pct"])
        cluster_distance_mean.append(res["cluster_distance"]["mean_pct"])
        cluster_distance_max.append(res["cluster_distance"]["max_pct"])
        overlap_vals.append(res["overlap"]["percent"])
        area_budget_mean.append(res["area_budget"]["mean_pct"])
        area_budget_max.append(res["area_budget"]["max_pct"])

    def get_stats_pct(data_array):
        # Same stats but expressed as a percentage (input values are fractions).
        return summary_stats([100.0 * x for x in data_array])

    placement_constraints_stats = {k: summary_stats(v) for k, v in placement_stats.items()}
    placement_constraints_stats.update({
        "boundary_distance_percent": {
            "mean": summary_stats(boundary_distance_mean),
            "max": summary_stats(boundary_distance_max),
        },
        "mib_shape_cv_percent": {
            "mean": summary_stats(mib_distance_mean),
            "max": summary_stats(mib_distance_max),
        },
        "cluster_bridging_dist_percent": {
            "mean": summary_stats(cluster_distance_mean),
            "max": summary_stats(cluster_distance_max),
        },
        "overlap_percent": summary_stats(overlap_vals),
        "area_budget_shortfall_percent": {
            "mean": summary_stats(area_budget_mean),
            "max": summary_stats(area_budget_max),
        },
    })

    aggregated_metrics = {
        "metadata": {"total_test_samples": len(results_list)},
        "placement_constraints_stats": placement_constraints_stats,
        "wirelength_differences (solution - target)": {
            "absolute": {"b2b": summary_stats(wl_stats["b2b"]), "p2b": summary_stats(wl_stats["p2b"])},
            "normalized_percent": {
                "b2b": get_stats_pct(wl_normalized_stats["b2b"]),
                "p2b": get_stats_pct(wl_normalized_stats["p2b"]),
            },
        },
        "layout_area_difference (solution - target WxH)": {
            "absolute": summary_stats(area_diffs),
            "normalized_percent": get_stats_pct(area_normalized_diffs),
        },
        "block_area_difference": {
            "normalized_percent": get_stats_pct(normalized_delta_diffs)
        },
        "partition_violations": {
            "total_instances_with_violations": sum(1 for v in violation_counts_per_instance if v > 0),
            "percent_instances_with_violations": float(
                np.mean([1 if v > 0 else 0 for v in violation_counts_per_instance]) * 100
            ),
            "avg_violations_per_test_instance": float(np.mean(violation_counts_per_instance)),
        },
    }
    if inference_times:
        aggregated_metrics["inference_time_s"] = {
            "mean": float(np.mean(inference_times)),
            "std": float(np.std(inference_times)),
        }
    if extra:
        aggregated_metrics.update(extra)

    filepath = os.path.join(output_dir, "aggregated_metrics.json")
    with open(filepath, "w") as f:
        json.dump(aggregated_metrics, f, indent=4)

    print(f"Successfully saved aggregated metrics to {filepath}")


def generate_report(output_dir: str, training_info: Dict, config: Dict):
    """Write the training run's plain-text report (summary values + the full
    config) to ``<output_dir>/floorplan_experiment_report.txt``."""
    report_path = os.path.join(output_dir, "floorplan_experiment_report.txt")
    with open(report_path, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("Lite Floorplanning Flow Matching - Experiment Report\n")
        f.write("=" * 60 + "\n\n")

        f.write("MODEL TRAINED\n")
        f.write("-" * 40 + "\n")
        for key, value in training_info.items():
            f.write(f"  - {key}: {value}\n")

        f.write("\n\n" + "=" * 60 + "\n\n")

        f.write("EXPERIMENT CONFIGURATION\n")
        f.write("-" * 40 + "\n")
        for key, value in config.items():
            if isinstance(value, dict):
                f.write(f"  - {key}:\n")
                for sub_key, sub_value in value.items():
                    f.write(f"      - {sub_key}: {sub_value}\n")
            else:
                f.write(f"  - {key}: {value}\n")

    print(f"Saved: {report_path}")

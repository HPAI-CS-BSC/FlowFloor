"""
Reference-free layout scoring for the inference entrypoint.

THE selection rule (``select_scores``), applied to any pool of candidates for
one sample:

    score(c) = w_hpwl * minmax(hpwl) + w_area * minmax(area)
             + sum_v  w_v * violation_v(c)

hpwl/area are min-max normalized across the pool (scores are POOL-RELATIVE);
violations are ABSOLUTE fractions (0 = satisfied) and never min-max'd — zero
stays special and all-violating pools stay penalized. Also hosts the per-step
greedy schedule of ``EnsembleFlowModel`` (``combine_member_scores``: proxy
HPWL + overlap of each member's extrapolated layout, HPWL-weighted early,
overlap-weighted late). Nothing here consults a reference solution.
"""

from typing import Dict, List, Tuple

import torch

from FloorSet.utils import unpad_tensor


# --------------------------------------------------------------------------- #
# Per-sample context (connectivity in tensor form, on the sampling device)
# --------------------------------------------------------------------------- #
def build_score_context(prep: dict, device: str) -> dict:
    """Pre-extract everything ``proxy_hpwl`` / ``proxy_overlap`` need from a
    prepared sample (a ``prepare_test_sample`` dict) as device tensors, so the
    per-step scoring does no unpadding/conversion.

    Edge tensors are ``-1``-padded ``(i, j[, w])`` rows; a missing weight column
    defaults to 1.0, matching ``FloorSet.cost``.
    """
    def _edges(padded):
        edges = unpad_tensor(padded)
        if edges.numel() == 0:
            empty = torch.zeros(0, device=device)
            return empty.long(), empty.long(), empty
        w = edges[:, 2].float() if edges.shape[1] > 2 else torch.ones(edges.shape[0])
        return edges[:, 0].long().to(device), edges[:, 1].long().to(device), w.to(device)

    b2b_i, b2b_j, b2b_w = _edges(prep["b2b_connectivity"])
    p2b_pin, p2b_blk, p2b_w = _edges(prep["p2b_connectivity"])
    return {
        "b2b_i": b2b_i, "b2b_j": b2b_j, "b2b_w": b2b_w,
        "p2b_pin": p2b_pin, "p2b_blk": p2b_blk, "p2b_w": p2b_w,
        "pins_xy": unpad_tensor(prep["pins_pos"]).float().to(device),
        "die_w": float(prep["die_w"]),
        "die_h": float(prep["die_h"]),
        "n_valid": int(prep["n_valid"]),
    }


# --------------------------------------------------------------------------- #
# Layout proxies (absolute units, pure torch, vectorized)
# --------------------------------------------------------------------------- #
def proxy_hpwl(x_hat: torch.Tensor, ctx: dict) -> float:
    """Weighted center-to-center HPWL (b2b + p2b) of one layout in absolute
    units — the same math as ``absolute_layout_values`` without the polygon
    detour. ``x_hat``: (>= n_valid, 4) normalized (cx, cy, w, h)."""
    n = ctx["n_valid"]
    cx = x_hat[:n, 0] * ctx["die_w"]
    cy = x_hat[:n, 1] * ctx["die_h"]
    b2b = torch.sum(
        (torch.abs(cx[ctx["b2b_j"]] - cx[ctx["b2b_i"]])
         + torch.abs(cy[ctx["b2b_j"]] - cy[ctx["b2b_i"]])) * ctx["b2b_w"])
    pins = ctx["pins_xy"][ctx["p2b_pin"]]
    p2b = torch.sum(
        (torch.abs(cx[ctx["p2b_blk"]] - pins[:, 0])
         + torch.abs(cy[ctx["p2b_blk"]] - pins[:, 1])) * ctx["p2b_w"])
    return float(b2b + p2b)


def proxy_overlap(x_hat: torch.Tensor, ctx: dict) -> float:
    """Total pairwise rectangle-intersection area of one layout in absolute
    units (upper-triangle sum). Widths/heights are clamped at 0 — extrapolated
    layouts early in sampling can carry negative extents."""
    n = ctx["n_valid"]
    cx = x_hat[:n, 0] * ctx["die_w"]
    cy = x_hat[:n, 1] * ctx["die_h"]
    w = torch.clamp(x_hat[:n, 2], min=0.0) * ctx["die_w"]
    h = torch.clamp(x_hat[:n, 3], min=0.0) * ctx["die_h"]
    xl, xr = cx - 0.5 * w, cx + 0.5 * w
    yb, yt = cy - 0.5 * h, cy + 0.5 * h
    inter_w = torch.clamp(torch.minimum(xr.unsqueeze(1), xr.unsqueeze(0))
                          - torch.maximum(xl.unsqueeze(1), xl.unsqueeze(0)), min=0.0)
    inter_h = torch.clamp(torch.minimum(yt.unsqueeze(1), yt.unsqueeze(0))
                          - torch.maximum(yb.unsqueeze(1), yb.unsqueeze(0)), min=0.0)
    return float(torch.triu(inter_w * inter_h, diagonal=1).sum())


# --------------------------------------------------------------------------- #
# Group scoring (the one selection rule)
# --------------------------------------------------------------------------- #
def schedule_weights(t: float, exponent: float = 1.0) -> Tuple[float, float]:
    """Time-dependent metric weights for the per-step greedy pick, evaluated at
    the step's t_start: ``w_ovl = t**exponent``, ``w_hpwl = 1 - w_ovl``. t=0 is
    pure HPWL, t=1 pure overlap; exponent > 1 keeps HPWL dominant longer,
    exponent < 1 shifts toward overlap sooner."""
    w_ovl = float(t) ** float(exponent)
    return 1.0 - w_ovl, w_ovl


def minmax_normalize(values: List[float]) -> List[float]:
    """``(v - min) / (max - min)`` per value; all zeros when the group is
    degenerate (single value, or all equal)."""
    lo, hi = min(values), max(values)
    if hi <= lo:
        return [0.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def combine_group_scores(metrics: Dict[str, List[float]],
                         weights: Dict[str, float]) -> List[float]:
    """Pool-relative score per group member: each metric min-max normalized
    across the group, then summed with its weight. Lower is better; ties
    resolve to the lowest index under ``min()``/argmin (deterministic)."""
    scores = [0.0] * len(next(iter(metrics.values())))
    for name, vals in metrics.items():
        w = float(weights[name])
        for i, v in enumerate(minmax_normalize(vals)):
            scores[i] += w * v
    return scores


def combine_member_scores(hpwls: List[float], ovls: List[float],
                          t: float, exponent: float = 1.0) -> List[float]:
    """Per-step greedy-pick scores of the ensemble members' extrapolated
    layouts at time ``t`` (see ``schedule_weights``)."""
    w_hpwl, w_ovl = schedule_weights(t, exponent)
    return combine_group_scores({"hpwl": hpwls, "overlap": ovls},
                                {"hpwl": w_hpwl, "overlap": w_ovl})


# --------------------------------------------------------------------------- #
# Unified candidate selection (hpwl + area + constraint-violation penalties)
# --------------------------------------------------------------------------- #
# Against min-max terms bounded by 1.0: at weight 2.0 a 10% violation adds 0.2.
# Terms a suite doesn't have are simply absent from the violations dict.
DEFAULT_VIOLATION_WEIGHTS = {
    "overlap": 2.0,          # overlap area / die area
    "containment": 2.0,      # worst block overhang past the die/pin frame / die dim
    "boundary": 1.0,         # FloorSet: mean distance to the required edge / die dim
    "mib": 1.0,              # FloorSet: shape mismatch within MIB groups
    "cluster": 1.0,          # FloorSet: cluster scatter / die dim
    "fixed_preplaced": 2.0,  # FloorSet: displacement of constrained blocks from spec
    "area_budget": 1.0,      # FloorSet: mean per-block area shortfall
}


def selection_weights_from_config(selection_config: dict) -> dict:
    """Normalize the shared ``selection:`` config block into
    ``{"hpwl", "area", "violations": {name: weight}}`` (defaults above;
    ``violation_weights:`` entries override per name)."""
    selection_config = selection_config or {}
    violations = dict(DEFAULT_VIOLATION_WEIGHTS)
    for name, w in (selection_config.get("violation_weights") or {}).items():
        violations[str(name)] = float(w)
    return {"hpwl": float(selection_config.get("hpwl_weight", 0.5)),
            "area": float(selection_config.get("area_weight", 0.5)),
            "violations": violations}


def select_scores(pool: List[dict], weights: dict) -> List[float]:
    """THE unified selection score, one value per pool member (lower is
    better; ties resolve to the lowest index under min()/argmin).

    ``pool``: ``[{hpwl, area, violations: {name: fraction}}, ...]`` — the
    reference-free evaluation of each candidate (violations in [0, ~1] units,
    0 = satisfied). ``weights``: from ``selection_weights_from_config``.
    Violation names missing from the weights dict default to 1.0.
    """
    if not pool:
        return []
    scores = combine_group_scores({"hpwl": [float(m["hpwl"]) for m in pool],
                                   "area": [float(m["area"]) for m in pool]}, weights)
    v_weights = weights["violations"]
    for i, m in enumerate(pool):
        for name, value in m["violations"].items():
            scores[i] += v_weights.get(name, 1.0) * float(value)
    return scores

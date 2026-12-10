"""
Topological diversity of a candidate pool (transitive-reduced constraint graphs)
================================================================================

How many different floorplan TOPOLOGIES does a model produce for one sample, and
how does that compare with the base noise it started from? Each layout is reduced
to its relative-position structure and the spread of that structure over the pool
is measured as an entropy:

  1. Constraint graphs. For blocks i, j whose y-extents overlap by more than tau,
     the horizontal constraint graph (HCG) gets i -> j when cx_i < cx_j ("i left of
     j"); for x-extents overlapping by more than tau, the vertical one (VCG) gets
     i -> j when cy_i < cy_j ("i below j"). Equal centres add no edge.
     tau = relative_margin * max(layout width, layout height), per layout.
  2. Transitive reduction of both DAGs: keep only the edges no longer path
     implies, i.e. the direct neighbour relations.
  3. Canonical (B, B) embedding, one int8 cell per (ordered) pair:
       upper triangle (i < j)  M[i, j] = +1  i left of j  | -1  j left of i | 0 none
       lower triangle (i > j)  M[i, j] = +1  i below j    | -1  j below i   | 0 none
     (HCG edge u -> v writes M[min, max] = +1 if u < v else -1; VCG edge u -> v
     writes M[max, min] = +1 if u > v else -1).
     Horizontal and vertical relations live in disjoint triangles, so a pair that
     overlaps in both axes keeps both relations — nothing is overwritten.
  4. H_topo = mean over the B(B-1) off-diagonal cells of the plug-in Shannon
     entropy (bits) of that cell's value across the K candidates; max log2(3).

Most cells are 0 in every candidate (blocks that are never direct neighbours), so
H_topo shrinks roughly like 1/B with problem size. Compare it only WITHIN a sample
(e.g. the ratio H_gen / H_init, which shares B and the block set), never averaged
across samples of different sizes.

Everything here is post-hoc numpy on layouts that were already sampled — no model
calls. Conventions:

  layouts   (K, B, 4) float64 array: (cx, cy, w, h) of K candidates of ONE sample,
            B valid blocks, in die units (x by die_w, y by die_h), so tau is
            measured against the real aspect ratio of the die.
"""

from typing import Dict, List

import numpy as np


def _extent_overlaps(layouts: np.ndarray, relative_margin: float):
    """(K, B, B) bool x- and y-extent overlaps exceeding each layout's tau."""
    cx, cy, w, h = (layouts[..., k] for k in range(4))
    x1, x2 = cx - w / 2.0, cx + w / 2.0
    y1, y2 = cy - h / 2.0, cy + h / 2.0
    span = np.maximum(x2.max(-1) - x1.min(-1), y2.max(-1) - y1.min(-1))   # (K,)
    tau = (relative_margin * span)[:, None, None]
    x_ov = (np.minimum(x2[:, :, None], x2[:, None, :])
            - np.maximum(x1[:, :, None], x1[:, None, :])) > tau
    y_ov = (np.minimum(y2[:, :, None], y2[:, None, :])
            - np.maximum(y1[:, :, None], y1[:, None, :])) > tau
    return x_ov, y_ov


def transitive_reduction(adj: np.ndarray) -> np.ndarray:
    """Batched transitive reduction of DAGs. ``adj`` (K, B, B) bool, adj[k, u, v] =
    edge u -> v. An edge is redundant iff a path of length >= 2 joins its ends:
    TR = A and not (A . closure(A)). The closure comes from repeated squaring
    (log2 B boolean matmuls); float32 matmul is exact for counts up to 2^24."""
    a = adj.astype(np.float32)
    closure = adj.copy()
    while True:
        c = closure.astype(np.float32)
        nxt = closure | (np.matmul(c, c) > 0)
        if np.array_equal(nxt, closure):
            break
        closure = nxt
    implied = np.matmul(a, closure.astype(np.float32)) > 0
    return adj & ~implied


def cge_embeddings(layouts: np.ndarray, relative_margin: float = 0.01) -> np.ndarray:
    """(K, B, B) int8 transitive-reduced constraint-graph embedding (module doc)."""
    K, B, _ = layouts.shape
    if K == 0 or B < 2:
        return np.zeros((K, B, B), dtype=np.int8)
    x_ov, y_ov = _extent_overlaps(layouts, relative_margin)
    cx, cy = layouts[..., 0], layouts[..., 1]
    hcg = y_ov & (cx[:, :, None] < cx[:, None, :])          # i -> j: i left of j
    vcg = x_ov & (cy[:, :, None] < cy[:, None, :])          # i -> j: i below j
    tr_h = transitive_reduction(hcg).astype(np.int8)
    tr_v = transitive_reduction(vcg).astype(np.int8)
    d_h = tr_h - tr_h.transpose(0, 2, 1)                    # +1 i left of j, -1 reverse
    d_v = tr_v - tr_v.transpose(0, 2, 1)                    # +1 i below j, -1 reverse
    return (np.triu(d_h, 1) + np.tril(d_v, -1)).astype(np.int8)


def cell_entropy(emb: np.ndarray) -> float:
    """H_topo: mean plug-in Shannon entropy (bits) over the off-diagonal cells of a
    (K, B, B) embedding; 0 for fewer than 2 candidates or blocks."""
    K, B, _ = emb.shape
    if K < 2 or B < 2:
        return 0.0
    h = np.zeros((B, B), dtype=np.float64)
    for value in (-1, 0, 1):
        p = (emb == value).sum(0) / K
        nz = p > 0
        h[nz] -= p[nz] * np.log2(p[nz])
    off = ~np.eye(B, dtype=bool)
    return float(h[off].mean())


def overlap_pair_frac(layouts: np.ndarray, relative_margin: float = 0.01) -> float:
    """Mean over candidates of the fraction of block pairs overlapping in BOTH axes
    by more than tau — how far from legal the (raw) layouts are."""
    K, B, _ = layouts.shape
    if K == 0 or B < 2:
        return 0.0
    x_ov, y_ov = _extent_overlaps(layouts, relative_margin)
    iu = np.triu_indices(B, 1)
    return float((x_ov & y_ov)[:, iu[0], iu[1]].mean())


def k_curve(emb: np.ndarray, ks: List[int], n_trials: int,
            rng: np.random.Generator) -> Dict[int, Dict[str, float]]:
    """H_topo over random size-k sub-pools (without replacement), for every k in
    ``ks`` (each in [2, pool size]): {k: {"mean", "std"}}. The plug-in entropy is
    biased low at small k; where the curve flattens, the pool is large enough.
    k equal to the pool size is one exact evaluation (std 0)."""
    K = emb.shape[0]
    out = {}
    for k in sorted(set(int(k) for k in ks)):
        trials = 1 if k == K else n_trials
        hs = [cell_entropy(emb[rng.choice(K, size=k, replace=False)]) for _ in range(trials)]
        out[k] = {"mean": float(np.mean(hs)), "std": float(np.std(hs))}
    return out

"""
FlowFloor Diversity (FloorSet-Lite) — topological diversity of each model's pool
================================================================================

Does a model keep the topological variety of its base noise, or does the flow
collapse different starts onto the same floorplan structure? Measured with the
transitive-reduced constraint-graph entropy H_topo (``lite_floorplanning/
diversity.py``) on the RAW sampled layouts. A legalizer would fix overlaps but
keep the relative positions, which is exactly what H_topo measures.

Per FloorSet-Lite test sample (``dataset.sample_indices``) and per model of
``models:`` (same schema as ``FlowFloor_inference.py``):

  1. N candidates (``sampling.n_candidates``) integrated together; the base noise
     x_0 and the final layout x_1 of each are kept.
  2. H_init = H_topo over the N base-noise layouts, H_gen = H_topo over the N
     generated ones, ratio = H_gen / H_init. H_topo scales like ~1/blocks, so only
     the per-sample ratio is compared across samples; raw H is never averaged.
  3. Free fraction of the base noise (``free_block_frac``, ``free_coord_frac``):
     how many blocks / centre coordinates the prior draws at random rather than
     pinning (p2b, boundary, preplaced) — the room the sample leaves for variety.
  4. Diagnostics: the fraction of block pairs overlapping in both axes (how raw
     the layouts are) and H_topo over random sub-pools of each
     ``diversity.k_curve`` size (is N large enough for the plug-in entropy?).

Every model of a sample runs with the same per-sample seed, so models trained on
the same prior start from identical noise (H_init agrees across models, checked
in the report) and the models are compared paired, sample by sample. Single
process, one device.

Outputs (timestamped run dir under ``output_dir``; every row carries ``model``):
  per_sample.csv            H_init, H_gen, ratio, free fractions, overlap fractions, timing
  k_curve.csv               H_topo over sub-pools of size K, per (sample, init|gen)
  aggregated.json           per-model ratio statistics + paired model comparison
  plots/h_vs_nblocks.pdf    raw H_init / H_gen vs problem size, one panel per model
  plots/k_convergence.pdf   pool-size convergence of the ratio, models overlaid
  diversity_report.txt

All parameters are read from ``configs/FlowFloor_diversity.yml`` (or a config
path passed as the first CLI argument)::

    python FlowFloor_diversity.py [config.yml]
    python FlowFloor_diversity.py --replot RUN_DIR   # re-render the PDFs, no sampling
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

import csv
import json
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

from lite_floorplanning import (
    load_config,
    SOLVERS,
    prepare_test_sample,
    make_run_dir,
    sample_seed,
    seed_everything,
    to_json_safe,
    write_run_report,
)
from lite_floorplanning import diversity as dv
from lite_floorplanning import visualization as ps
from lite_floorplanning.geometry_utils import base_noise_random_coords
from lite_floorplanning.guidance import describe_guidance
from lite_floorplanning.inference_utils import REPO_ROOT, distribution_stats, resolve_path, write_csv
from lite_floorplanning.model_entries import (
    build_entry_models,
    load_models_and_test_set,
    sample_candidates,
)


DISTS = ("init", "gen")


# --------------------------------------------------------------------------- #
# Per-sample analysis
# --------------------------------------------------------------------------- #
def analyze_sample(entry: dict, prep: dict, idx: int, config: dict, device: str) -> dict:
    """``{"sample": per-sample record, "k_curve": rows}`` of one (model, sample)."""
    sampling_config = dict(config.get("sampling", {}) or {})
    div_config = config.get("diversity", {}) or {}
    margin = float(div_config.get("relative_margin", 0.01))
    ks = [int(k) for k in div_config.get("k_curve", [])]
    k_trials = int(div_config.get("k_trials", 20))
    seed = sample_seed(int(config.get("seed", 42)), idx)

    t0 = time.perf_counter()
    trajectories, _, _, _ = sample_candidates(entry, prep, sampling_config, device, seed,
                                              keep_trajectory=False)
    sampling_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    raw = {"init": torch.stack([t[0] for t in trajectories]),
           "gen": torch.stack([t[-1] for t in trajectories])}
    rng = np.random.default_rng(seed)
    die_scale = np.array([prep["die_w"], prep["die_h"], prep["die_w"], prep["die_h"]])
    sample, k_rows = {}, []
    for dist in DISTS:
        layouts = raw[dist].double().numpy() * die_scale   # (K, B, 4) in die units
        emb = dv.cge_embeddings(layouts, margin)
        sample[f"H_{dist}"] = dv.cell_entropy(emb)
        sample[f"overlap_frac_{dist}"] = dv.overlap_pair_frac(layouts, margin)
        for k, h in dv.k_curve(emb, ks, k_trials, rng).items():
            k_rows.append({"sample_index": idx, "dist": dist, "K": k,
                           "H_mean": h["mean"], "H_std": h["std"]})
    sample["ratio"] = (sample["H_gen"] / sample["H_init"] if sample["H_init"] > 0
                       else float("nan"))

    # How much of the base noise is random: free_block_frac = blocks random in
    # both cx and cy; free_coord_frac = random centre coordinates / 2B, so a
    # boundary block snapped on one axis counts 1/2.
    rand = base_noise_random_coords(prep["block_features"], entry["base_noise_mode"])
    return {"sample": {"sample_index": idx, "n_blocks": int(prep["n_valid"]),
                       "n_candidates": len(trajectories),
                       "free_block_frac": float(rand.all(dim=-1).float().mean()),
                       "free_coord_frac": float(rand.float().mean()),
                       **sample, "sampling_s": sampling_s,
                       "metric_s": time.perf_counter() - t0},
            "k_curve": k_rows}


# --------------------------------------------------------------------------- #
# Aggregation + report
# --------------------------------------------------------------------------- #
def _stats(values) -> dict:
    """``distribution_stats`` plus the standard error of the mean."""
    s = distribution_stats(values)
    if s:
        vals = [float(v) for v in values if v is not None and np.isfinite(v)]
        s["sem"] = float(np.std(vals, ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
    return s


def _fmt_stats(s: dict) -> str:
    if not s:
        return "n/a"
    return (f"median {s['median']:.4g} | mean {s['mean']:.4g} ± {s['sem']:.2g} (SEM) | "
            f"p10 {s['p10']:.4g} | p90 {s['p90']:.4g} (n={s['count']})")


def aggregate(d: dict) -> dict:
    S = d["samples"]
    return {
        "n_samples": len(S), "n_failed": len(d["failed"]),
        "ratio": _stats([s["ratio"] for s in S]),
        "free_coord_frac": _stats([s["free_coord_frac"] for s in S]),
        "overlap_frac_init": _stats([s["overlap_frac_init"] for s in S]),
        "overlap_frac_gen": _stats([s["overlap_frac_gen"] for s in S]),
        "sampling_s": _stats([s["sampling_s"] for s in S]),
    }


def paired_comparison(by_model: dict) -> dict:
    """For every ordered model pair (a, b), on the samples where both ratios are
    finite: median of ratio_a - ratio_b, the fraction of samples with a > b, and
    the two-sided Wilcoxon signed-rank p-value (None when undefined or scipy is
    missing)."""
    try:
        from scipy.stats import wilcoxon
    except ImportError:
        wilcoxon = None

    r = {m: {s["sample_index"]: s["ratio"] for s in d["samples"] if np.isfinite(s["ratio"])}
         for m, d in by_model.items()}
    out = {}
    for a in by_model:
        for b in by_model:
            if a == b:
                continue
            common = sorted(set(r[a]) & set(r[b]))
            diff = np.array([r[a][i] - r[b][i] for i in common])
            p = None
            if wilcoxon is not None and len(diff) and np.any(diff != 0):
                try:
                    p = float(wilcoxon(diff).pvalue)
                except ValueError:
                    p = None
            out[f"{a}|{b}"] = {
                "n": len(common),
                "median_diff": float(np.median(diff)) if len(diff) else None,
                "frac_a_gt_b": float(np.mean(diff > 0)) if len(diff) else None,
                "wilcoxon_p": p,
            }
    return out


def init_agreement(by_model: dict) -> dict:
    """Max |H_init(a) - H_init(b)| over samples and model pairs. Models sharing the
    same base-noise prior start from identical noise (same per-sample seed), so
    this should be ~0; a large value means the pools are not paired."""
    h = {m: {s["sample_index"]: s["H_init"] for s in d["samples"]} for m, d in by_model.items()}
    models = list(h)
    worst = 0.0
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for idx in set(h[a]) & set(h[b]):
                worst = max(worst, abs(h[a][idx] - h[b][idx]))
    return {"max_abs_diff_H_init": worst}


def report_sections(agg: dict, comp: dict, agreement: dict) -> list:
    models = [m for m in agg if agg[m].get("n_samples")]
    width = max(10, max((len(m) for m in models), default=0) + 1)
    lines_r = ["  per-sample ratio H_gen / H_init (< 1: the flow loses topological variety)", ""]
    lines_r += [f"  {m.ljust(width)}{_fmt_stats(agg[m]['ratio'])}" for m in models]
    lines_r += ["", "  free centre-coordinate fraction of the base noise (room for variety):", ""]
    lines_r += [f"  {m.ljust(width)}{_fmt_stats(agg[m]['free_coord_frac'])}" for m in models]
    lines_o = ["  fraction of block pairs overlapping in both axes > tau (median sample)", ""]
    lines_o += [f"  {m.ljust(width)}init {agg[m]['overlap_frac_init'].get('median', float('nan')):.4f}"
                f"  gen {agg[m]['overlap_frac_gen'].get('median', float('nan')):.4f}"
                for m in models]
    sections = [("TOPOLOGICAL DIVERSITY RATIO", lines_r), ("RAW-LAYOUT OVERLAP", lines_o)]
    if comp:
        lines_c = ["  a vs b on paired samples: median(ratio_a - ratio_b), share of samples "
                   "a > b, Wilcoxon p", ""]
        for key, c in comp.items():
            a, b = key.split("|")
            if models.index(a) > models.index(b):
                continue
            p = "n/a" if c["wilcoxon_p"] is None else f"{c['wilcoxon_p']:.3g}"
            md = float("nan") if c["median_diff"] is None else c["median_diff"]
            fr = float("nan") if c["frac_a_gt_b"] is None else c["frac_a_gt_b"]
            lines_c.append(f"  {a} vs {b}: median diff {md:+.4f} | a > b on "
                           f"{100 * fr:.0f} % | p = {p} (n={c['n']})")
        lines_c += ["", f"  pairing check — max |H_init(a) - H_init(b)|: "
                        f"{agreement['max_abs_diff_H_init']:.3g}"]
        sections.append(("MODEL COMPARISON (paired per sample)", lines_c))
    return sections


# --------------------------------------------------------------------------- #
# Plots (paper format: vector PDF, print-size fonts)
# --------------------------------------------------------------------------- #
PAPER_RC = {"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
            "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7.5,
            "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "dejavusans"}


def _paper_ax(ax) -> None:
    """Print chrome: white, hairline spines, light grid."""
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(ps.AXIS)
        ax.spines[side].set_linewidth(0.6)
    ax.tick_params(colors=ps.INK2, length=2, width=0.6, pad=1.5)
    ax.grid(True, color=ps.GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _spearman_np(x, y) -> float:
    """Spearman rho without scipy: Pearson on average ranks (ties averaged)."""
    def ranks(v):
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v), float)
        r[order] = np.arange(len(v), dtype=float)
        _, inv = np.unique(v, return_inverse=True)
        return np.bincount(inv, r)[inv] / np.bincount(inv)[inv]
    return float(np.corrcoef(ranks(np.asarray(x)), ranks(np.asarray(y)))[0, 1])


def _power_fit(b, h, spearmanr):
    """Power-law fit H ~ c * B^slope in log space over the samples with H > 0 and
    B > 1. Returns (mask, fit) with fit = {slope, rho (Spearman H vs B; numpy
    fallback when ``spearmanr`` is None, i.e. without scipy), xs, ys (the fitted
    curve)}, or None with < 3 usable points."""
    ok = (h > 0) & (b > 1)
    if ok.sum() < 3:
        return ok, None
    slope, icpt = np.polyfit(np.log(b[ok]), np.log(h[ok]), 1)
    xs = np.linspace(b[ok].min(), b[ok].max(), 100)
    rho = float(spearmanr(b[ok], h[ok])[0] if spearmanr else _spearman_np(b[ok], h[ok]))
    return ok, {"slope": float(slope), "rho": rho, "xs": xs, "ys": np.exp(icpt) * xs ** slope}


def plot_h_vs_nblocks(by_model, path):
    """Raw H_init and H_gen vs problem size (vector PDF, sized for a 7-inch LaTeX
    text width): one panel per model with shared axes, points =
    samples, curve = power-law fit H ~ c * B^alpha; each panel states the fitted
    exponent and the Spearman rho with B for both series. Shows why raw H is never
    averaged across samples of different sizes."""
    max_cols, width_in = 5, 7.0
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    try:
        from scipy.stats import spearmanr
    except ImportError:
        spearmanr = None
    models = list(by_model)
    colors = ps.model_colors(models)
    cols = min(len(models), max_cols)
    rows = -(-len(models) // cols)
    with plt.rc_context(PAPER_RC):
        panel_w = width_in / cols
        fig, axes = plt.subplots(rows, cols, figsize=(width_in, 1.55 * panel_w * rows + 0.35),
                                 sharex=True, sharey=True, squeeze=False,
                                 layout="constrained", facecolor="white")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.03, hspace=0.04)
        axes = axes.ravel()
        allh = [s[k] for d in by_model.values() for s in d["samples"]
                for k in ("H_init", "H_gen") if s[k] > 0]
        for ax, m in zip(axes, models):
            _paper_ax(ax)
            S = by_model[m]["samples"]
            b = np.array([s["n_blocks"] for s in S], float)
            stats = []
            for key, color, z in (("H_init", ps.MUTED, 2), ("H_gen", colors[m], 3)):
                h = np.array([s[key] for s in S], float)
                ok, fit = _power_fit(b, h, spearmanr)
                ax.scatter(b[ok], h[ok], s=4, color=color, alpha=0.5, edgecolors="none", zorder=z)
                if fit:
                    ax.plot(fit["xs"], fit["ys"], color=color, linewidth=1.3, zorder=z + 2)
                    rho = f", $\\rho$ = {fit['rho']:.2f}".replace("-", "−")
                    stats.append((f"$\\alpha$ = {fit['slope']:.2f}".replace("-", "−")
                                  + rho, ps.INK2 if key == "H_init" else color))
            for k, (txt, color) in enumerate(stats):
                ax.text(0.97, 0.97 - 0.11 * k, txt, transform=ax.transAxes, ha="right",
                        va="top", fontsize=6.5, color=color,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.8))
            ax.set_title(m, color=ps.INK, loc="center", pad=2)
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5))
        if allh:
            axes[0].set_ylim(0.0, max(allh) * 1.03)
        for ax in axes[len(models):]:
            ax.set_visible(False)
        for k, ax in enumerate(axes[:len(models)]):
            if k % cols == 0:
                ax.set_ylabel(r"$H_\mathrm{topo}$ (bits / cell)", color=ps.INK)
        fig.supxlabel("number of blocks $B$", color=ps.INK, fontsize=8)
        handles = [Line2D([], [], color=ps.MUTED, marker="o", markersize=3, linewidth=1.3,
                          label=r"base noise $H_\mathrm{init}$"),
                   Line2D([], [], color=ps.INK2, marker="o", markersize=3, linewidth=1.3,
                          label=r"generated $H_\mathrm{gen}$ (model colour)"),
                   Line2D([], [], color="none",
                          label=r"curves: fit $H = c\,B^{\alpha}$; $\rho$: Spearman vs $B$")]
        leg = fig.legend(handles=handles, loc="outside upper center", ncols=3,
                         frameon=False, handlelength=1.6, columnspacing=1.6,
                         handletextpad=0.5, borderaxespad=0.1)
        for t in leg.get_texts():
            t.set_color(ps.INK)
        fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def _entropy_k_mat(rows):
    """(ks, (samples, ks) matrix) of the per-sample ratio(K) / ratio(full pool)."""
    h = {}
    for r in rows:
        h.setdefault(r["sample_index"], {}).setdefault(r["K"], {})[r["dist"]] = r["H_mean"]
    ks = sorted({r["K"] for r in rows})
    mat = []
    for by_k in h.values():
        def ratio(k):
            v = by_k.get(k, {})
            return v["gen"] / v["init"] if v.get("init") else np.nan
        full = ratio(max(by_k))
        mat.append([ratio(k) / full if np.isfinite(full) and full > 0 and k in by_k
                    else np.nan for k in ks])
    return ks, np.array(mat, float)


def plot_k_convergence(by_model, path):
    """Per sample, the ratio over random sub-pools of size K divided by the
    full-pool ratio (vector PDF, one LaTeX column wide): median over samples as a
    line, IQR as a translucent band, one colour per model. Flat near 1 well before
    the pool size means the plug-in entropy bias no longer moves the ratio."""
    width_in, height_in = 3.35, 2.3
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator
    models = [m for m in by_model if by_model[m]["k_curve"]]
    if not models:
        return
    colors = ps.model_colors(models)
    with plt.rc_context(PAPER_RC):
        fig, ax = plt.subplots(figsize=(width_in, height_in), layout="constrained",
                               facecolor="white")
        fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02)
        _paper_ax(ax)
        all_k = set()
        for m in models:
            ks, mat = _entropy_k_mat(by_model[m]["k_curve"])
            if not ks or not np.isfinite(mat).any():
                continue
            all_k |= set(ks)
            ax.fill_between(ks, np.nanpercentile(mat, 25, axis=0),
                            np.nanpercentile(mat, 75, axis=0), color=colors[m],
                            alpha=0.12, linewidth=0, zorder=2)
            ax.plot(ks, np.nanmedian(mat, axis=0), "o-", color=colors[m], linewidth=1.1,
                    markersize=2.8, label=m, zorder=3)
        if not all_k:
            plt.close(fig)
            return
        ax.axhline(1.0, color=ps.MUTED, linestyle="--", linewidth=0.7, zorder=1)
        ks = sorted(all_k)
        ax.xaxis.set_major_locator(FixedLocator(ks))
        ax.set_xticklabels([str(k) for k in ks])
        ax.set_xlim(0, ks[-1] + 10)
        ax.set_xlabel("sub-pool size $K$", color=ps.INK)
        ax.set_ylabel(r"$\mathcal{R}(K)\,/\,\mathcal{R}(N)$", color=ps.INK)
        leg = ax.legend(loc="upper right", frameon=False, handlelength=1.4,
                        handletextpad=0.4, labelspacing=0.25, borderaxespad=0.2)
        for t in leg.get_texts():
            t.set_color(ps.INK)
        fig.savefig(path, facecolor="white", bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)


def make_plots(by_model: dict, plots_dir: str) -> list:
    """Both PDFs for the models with results; returns the paths written."""
    by_model = {m: d for m, d in by_model.items() if d["samples"]}
    if not by_model:
        return []
    os.makedirs(plots_dir, exist_ok=True)
    written = []
    for name, fn in (("h_vs_nblocks.pdf", plot_h_vs_nblocks),
                     ("k_convergence.pdf", plot_k_convergence)):
        path = os.path.join(plots_dir, name)
        try:
            fn(by_model, path)
        except Exception as exc:  # one failed figure shouldn't abort the run
            print(f"  [warn] {name} failed: {exc}")
            continue
        if os.path.isfile(path):
            written.append(path)
    return written


def load_samples_csv(run_dir: str) -> dict:
    """{model: {"samples": [...], "k_curve": [...]}} from a finished run's
    per_sample.csv and k_curve.csv (model order as in per_sample.csv), numeric
    fields parsed — enough for the plots."""
    by_model = {}
    with open(os.path.join(run_dir, "per_sample.csv"), newline="") as f:
        for r in csv.DictReader(f):
            row = {"model": r["model"], "sample_index": int(r["sample_index"]),
                   "n_blocks": int(r["n_blocks"])}
            for k in ("H_init", "H_gen", "ratio"):
                row[k] = float(r[k])
            by_model.setdefault(r["model"], {"samples": [], "k_curve": []})["samples"].append(row)
    k_path = os.path.join(run_dir, "k_curve.csv")
    if os.path.exists(k_path):  # not written when diversity.k_curve is empty
        with open(k_path, newline="") as f:
            for r in csv.DictReader(f):
                by_model[r["model"]]["k_curve"].append({
                    "sample_index": int(r["sample_index"]), "dist": r["dist"],
                    "K": int(r["K"]), "H_mean": float(r["H_mean"])})
    return by_model


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def validate(config: dict) -> str:
    """Fail fast on a bad config; returns the guidance summary line."""
    sampling = config.get("sampling", {}) or {}
    solver = str(sampling.get("solver", "midpoint"))
    if solver not in SOLVERS:
        raise SystemExit(f"sampling.solver must be one of {SOLVERS}, got {solver!r}.")
    n_cand = int(sampling.get("n_candidates", 1))
    if n_cand < 2:
        raise SystemExit("sampling.n_candidates must be >= 2 (entropy over a pool).")
    div = config.get("diversity", {}) or {}
    bad = [k for k in div.get("k_curve", []) if int(k) < 2 or int(k) > n_cand]
    if bad:
        raise SystemExit(f"diversity.k_curve values must be in [2, n_candidates={n_cand}]; "
                         f"got {bad}.")
    if float(div.get("relative_margin", 0.01)) < 0:
        raise SystemExit("diversity.relative_margin must be >= 0.")
    try:
        return describe_guidance(sampling)
    except ValueError as exc:
        raise SystemExit(f"Invalid sampling.guidance config: {exc}")


def replot(run_dir: str) -> None:
    """Re-render both PDFs from a finished run's CSVs, no sampling."""
    if not os.path.isfile(os.path.join(run_dir, "per_sample.csv")):
        raise SystemExit(f"no per_sample.csv in {run_dir}")
    for path in make_plots(load_samples_csv(run_dir), os.path.join(run_dir, "plots")):
        print(f"Saved: {path}")


def main():
    print("=" * 64)
    print("FlowFloor Diversity (FloorSet-Lite) — Topological Entropy")
    print("=" * 64)

    if len(sys.argv) > 1 and sys.argv[1] == "--replot":
        if len(sys.argv) != 3:
            raise SystemExit("usage: python FlowFloor_diversity.py --replot RUN_DIR")
        replot(sys.argv[2])
        return

    default_config = str(REPO_ROOT / "configs" / "FlowFloor_diversity.yml")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else default_config)
    guidance_desc = validate(config)

    entries, dataset, sample_indices = load_models_and_test_set(
        config, "dataset.sample_indices", "all", "data/LiteTensorDataTest")

    # make_run_dir draws its suffix from the torch RNG: before seeding.
    output_dir = make_run_dir(resolve_path(config.get("output_dir", "outputs/FlowFloor_diversity")))
    print(f"\nOutput directory: {output_dir}\n")
    seed_everything(int(config.get("seed", 42)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sampling = config.get("sampling", {}) or {}
    div = config.get("diversity", {}) or {}
    print(f"Device: {device}")
    print(f"Models: {', '.join(e['name'] for e in entries)}")
    print(f"Samples: {len(sample_indices)} of {len(dataset)}  |  candidates/sample: "
          f"{sampling.get('n_candidates', 1)}  |  n_steps: "
          f"{sampling.get('n_steps', 50)} ({sampling.get('solver', 'midpoint')})")
    print(f"Guidance: {guidance_desc}\n")

    entries, _ = build_entry_models(entries, config.get("model", {}) or {}, device)

    by_model = {e["name"]: {"samples": [], "k_curve": [], "failed": []} for e in entries}
    t0 = time.time()
    for idx in tqdm(sample_indices, desc="Diversity"):
        prep = prepare_test_sample(dataset[idx])
        for entry in entries:
            d = by_model[entry["name"]]
            try:
                res = analyze_sample(entry, prep, idx, config, device)
            except Exception as exc:  # one bad sample shouldn't abort the run
                print(f"  [warn] {entry['name']} / sample {idx} failed: {exc}", flush=True)
                d["failed"].append({"sample_index": idx, "error": f"{type(exc).__name__}: {exc}"})
                continue
            d["samples"].append({"model": entry["name"], **res["sample"]})
            d["k_curve"] += [{"model": entry["name"], **r} for r in res["k_curve"]]
    wall = time.time() - t0

    for key in ("samples", "k_curve"):
        write_csv([r for d in by_model.values() for r in d[key]],
                  os.path.join(output_dir, "per_sample.csv" if key == "samples" else "k_curve.csv"))

    agg = {m: (aggregate(d) if d["samples"] else {"n_samples": 0}) for m, d in by_model.items()}
    with_samples = {m: d for m, d in by_model.items() if d["samples"]}
    comp = paired_comparison(with_samples) if len(with_samples) >= 2 else {}
    agreement = init_agreement(with_samples)
    failed = [{"model": m, **f} for m, d in by_model.items() for f in d["failed"]]
    with open(os.path.join(output_dir, "aggregated.json"), "w") as f:
        json.dump(to_json_safe({"models": agg, "comparison": comp, **agreement,
                                "failed": failed, "wall_time_min": wall / 60.0}), f, indent=2)

    make_plots(by_model, os.path.join(output_dir, "plots"))

    sections = report_sections(agg, comp, agreement)
    if failed:
        sections.append(("FAILED (model, sample)", [
            f"  {f['model']} / {f['sample_index']}: {f['error']}" for f in failed]))
    report = write_run_report(
        os.path.join(output_dir, "diversity_report.txt"),
        "FlowFloor Diversity (FloorSet-Lite) — Topological Entropy Report", {
            "Models": ", ".join(by_model),
            "Samples analyzed": "; ".join(
                f"{m}: {len(d['samples'])} of {len(sample_indices)} ({len(d['failed'])} failed)"
                for m, d in by_model.items()),
            "Candidates per sample": sampling.get("n_candidates", 1),
            "Sampling": f"{sampling.get('n_steps', 50)} steps, "
                        f"solver {sampling.get('solver', 'midpoint')}",
            "Relative margin tau": div.get("relative_margin", 0.01),
            "Guidance": guidance_desc,
            "Device": device,
            "Wall time (min)": round(wall / 60.0, 2),
            "Units": "H_topo in bits per off-diagonal cell; layouts raw (no legalizer)",
        }, config, model_infos={e["name"]: e["info"] for e in entries}, sections=sections)
    print(f"\nSaved: {report}")
    print("\n" + "=" * 64)
    print(f"Done in {wall / 60.0:.1f} min. All outputs saved to:\n  {output_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()

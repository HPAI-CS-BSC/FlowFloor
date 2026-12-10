"""
FlowFloor Curvature (FloorSet-Lite) — how straight is the learned flow?
=======================================================================

How curved are the trajectories each model integrates, and how many ODE steps
does it actually need? Implements the trajectory-only estimators of Bansal et
al., "On the Convergence and Straightness of Rectified Flow" (arXiv:2410.14949),
whose Theorem 2 bounds the discretization error by gamma_2,T / T^2, and checks
that prediction against a paired step-count sweep.

Per FloorSet-Lite test sample (``dataset.sample_indices``) and per model of
``models:`` (same schema as ``FlowFloor_inference.py``):

  1. REFERENCE — N candidates (``sampling.n_candidates``) integrated together over
     ``sampling.n_steps`` steps, full trajectories kept. From them (no extra model
     calls, see ``lite_floorplanning/curvature.py``): gamma_1, gamma_2, S per
     candidate and in the paper's pooled form, gamma_2,T for every T of the sweep,
     velocity/chord cosine, and the acceleration profile over t.
  2. SWEEP — the same N candidates re-integrated from the SAME base noise
     (per-sample reseeding; asserted) at every n in ``curvature.step_sweep``:
     paired endpoint error vs the reference, and how the reference-free HPWL and
     overlap change, giving the per-sample ideal step count n*.

Every model of a sample uses the same per-sample seed, so models trained on the
same prior start from identical noise. Single process, one device.

Outputs (timestamped run dir under ``output_dir``; every row carries ``model``):
  per_candidate.csv     straightness estimators + reference-layout quality per candidate
  sweep.csv             per (candidate, n): endpoint error + layout quality vs reference
  per_sample.json       pooled gammas, gamma_2,T, acceleration profile, n*, timing
  aggregated.json       run-level distributions per model + the model comparison
  plots/accel_profile.png       acceleration over t, one curve per model
  plots/sweep_error_vs_n.png    paired endpoint error vs n, with the gamma_2,T / T^2 prediction
  plots/sweep_quality_vs_n.png  |delta HPWL| and |delta overlap| vs n
  curvature_report.txt

All parameters are read from ``configs/FlowFloor_curvature.yml`` (or a config
path passed as the first CLI argument)::

    python FlowFloor_curvature.py [config.yml]
"""

import os

os.environ.setdefault("MPLBACKEND", "Agg")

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
    baseline_values,
    candidate_eval,
    make_run_dir,
    rects_to_polygons,
    sample_seed,
    seed_everything,
    to_json_safe,
    write_run_report,
)
from lite_floorplanning import curvature as cv
from lite_floorplanning import visualization as ps
from lite_floorplanning.dataset import build_grad_mask
from lite_floorplanning.guidance import describe_guidance
from lite_floorplanning.inference_utils import (
    REPO_ROOT,
    distribution_stats,
    format_stats,
    resolve_path,
    write_csv,
)
from lite_floorplanning.model_entries import (
    build_entry_models,
    load_models_and_test_set,
    sample_candidates,
)


# --------------------------------------------------------------------------- #
# Per-sample analysis
# --------------------------------------------------------------------------- #
def _layout_quality(rects: torch.Tensor, prep: dict) -> dict:
    """Reference-free ``candidate_eval`` of one final layout, flattened."""
    polys = rects_to_polygons(rects.float(), prep["die_w"], prep["die_h"])
    ev = candidate_eval(polys, prep)
    return {"hpwl": ev["hpwl"], "area": ev["area"],
            **{f"viol_{k}": v for k, v in ev["violations"].items()}}


def _first_n(ns, values, tol):
    """Smallest n whose value is <= tol (``ns`` ascending); None if none is."""
    for n, v in zip(ns, values):
        if np.isfinite(v) and v <= tol:
            return int(n)
    return None


def analyze_sample(entry: dict, prep: dict, idx: int, config: dict, device: str) -> dict:
    """Reference run + step sweep of one model on one sample (see module docstring)."""
    sampling_config = dict(config.get("sampling", {}) or {})
    curv_config = config.get("curvature", {}) or {}
    n_ref = int(sampling_config.get("n_steps", 200))
    sweep = sorted(set(int(n) for n in curv_config.get("step_sweep", [])))
    taus = [float(t) for t in curv_config.get("err_tolerances", [1e-2])]
    hpwl_tol = float(curv_config.get("hpwl_tolerance_pct", 0.5))
    overlap_tol = float(curv_config.get("overlap_tolerance_pct", 0.5))
    seed = sample_seed(int(config.get("seed", 42)), idx)
    B = int(prep["n_valid"])
    timing = {}

    # ---- Reference run: full trajectories --------------------------------
    t0 = time.perf_counter()
    trajectories, time_steps, _, _ = sample_candidates(
        entry, prep, sampling_config, device, seed, keep_trajectory=True)
    timing["reference_sampling_s"] = time.perf_counter() - t0
    traj = torch.stack([torch.stack(t) for t in trajectories], dim=1).double()  # (n+1, N, B, 4)
    N = traj.shape[1]
    mask = build_grad_mask(prep["placement_constraints"][:B].float())  # (B, 4), 1 = movable

    m = cv.straightness_metrics(traj, time_steps, mask)
    pooled = cv.pooled_gammas(m, sweep)
    d_eff = m["d_eff"]

    t0 = time.perf_counter()
    ref_quality = [_layout_quality(traj[-1, j], prep) for j in range(N)]
    timing["reference_eval_s"] = time.perf_counter() - t0
    base_hpwl = baseline_values(prep)["hpwl"]

    per_candidate = []
    for j in range(N):
        q = ref_quality[j]
        per_candidate.append({
            "sample_index": idx, "candidate": j, "n_blocks": B, "d_eff": d_eff,
            **{k: float(m[k][j]) for k in (
                "gamma1", "gamma2", "S", "gamma1_pc", "gamma2_pc", "S_pc",
                "gamma1_pos_pc", "gamma1_size_pc", "S_rel", "mean_cos",
                "chord_rms")},
            "ref_hpwl": q["hpwl"], "ref_area": q["area"],
            "ref_hpwl_ratio": q["hpwl"] / base_hpwl if base_hpwl > 0 else float("nan"),
            "ref_viol_overlap": q["viol_overlap"],
        })

    # ---- Step-count sweep from the same base noise -------------------------
    sweep_rows = []
    x0_ref, x1_ref = traj[0], traj[-1]
    med_rms, med_dhpwl, med_dovl = {}, {}, {}
    t0 = time.perf_counter()
    for n in sweep:
        sub, _, _, _ = sample_candidates(entry, prep, sampling_config, device, seed,
                                         keep_trajectory=False, n_steps=n)
        x0 = torch.stack([t[0] for t in sub]).double()
        if not torch.equal(x0, x0_ref):
            raise RuntimeError(
                f"sample {idx}, n={n}: base noise differs from the reference run — "
                "the sweep would not be paired (RNG consumption changed?)")
        x1 = torch.stack([t[-1] for t in sub]).double()
        # Paired endpoint error per candidate (mean squared per-coordinate
        # distance). Both runs start from the same base noise, so the pairing is a
        # coupling and its mean upper-bounds W2^2 between the two distributions.
        sq = (x1 - x1_ref).pow(2).flatten(1).sum(1)
        err = (sq / d_eff).numpy() if d_eff else np.full(N, np.nan)
        rms, dh, dov = [], [], []
        for j in range(N):
            q = _layout_quality(x1[j], prep)
            dhpwl = (100.0 * (q["hpwl"] - ref_quality[j]["hpwl"]) / ref_quality[j]["hpwl"]
                     if ref_quality[j]["hpwl"] > 0 else float("nan"))
            sweep_rows.append({
                "sample_index": idx, "candidate": j, "n": n,
                "err_sq_per_coord": float(err[j]), "rms_err": float(np.sqrt(err[j])),
                **q,
                "hpwl_rel_change_pct": dhpwl,
                "overlap_change": q["viol_overlap"] - ref_quality[j]["viol_overlap"],
            })
            rms.append(float(np.sqrt(err[j])))
            dh.append(abs(dhpwl))
            dov.append(100.0 * abs(sweep_rows[-1]["overlap_change"]))   # percentage points
        med_rms[n], med_dhpwl[n] = float(np.median(rms)), float(np.nanmedian(dh))
        med_dovl[n] = float(np.nanmedian(dov))
    timing["sweep_s"] = time.perf_counter() - t0

    # Ideal step count: smallest n meeting the tolerance (median over candidates);
    # the reference itself (error 0 by definition) is the fallback.
    ns = sweep + [n_ref]
    n_star = {str(tau): _first_n(ns, [med_rms.get(n, 0.0) for n in ns], tau) for tau in taus}
    n_star_hpwl = _first_n(ns, [med_dhpwl.get(n, 0.0) for n in ns], hpwl_tol)
    n_star_overlap = _first_n(ns, [med_dovl.get(n, 0.0) for n in ns], overlap_tol)

    prof_pc = pooled["profile_pc"]
    w = m["dt"][1:]
    d_pos, d_size = m["d_pos"], m["d_size"]
    return {
        "per_candidate": per_candidate,
        "sweep": sweep_rows,
        "sample": {
            "sample_index": idx, "n_blocks": B, "d_eff": d_eff, "n_candidates": N,
            "n_ref": n_ref,
            "gamma1_pc": pooled["gamma1_pc"], "gamma2_pc": pooled["gamma2_pc"],
            "S_pc": pooled["S_pc"],
            "gamma2_T_pc": {str(k): v for k, v in pooled["gamma2_T_pc"].items()},
            "profile_t": m["profile_t"].tolist(),
            "profile_pc": prof_pc.tolist(),
            "profile_pos_pc": (m["accel_pos"].mean(1) / d_pos).tolist() if d_pos else None,
            "profile_size_pc": (m["accel_size"].mean(1) / d_size).tolist() if d_size else None,
            "curvature_mass": cv.curvature_mass_quantiles(prof_pc, m["profile_t"], w),
            "sweep_median_rms_err": {str(k): v for k, v in med_rms.items()},
            "sweep_median_abs_hpwl_change_pct": {str(k): v for k, v in med_dhpwl.items()},
            "sweep_median_abs_overlap_change_pp": {str(k): v for k, v in med_dovl.items()},
            "n_star": n_star, "n_star_hpwl": n_star_hpwl, "n_star_overlap": n_star_overlap,
            "timing": timing,
        },
    }


# --------------------------------------------------------------------------- #
# Aggregation + report
# --------------------------------------------------------------------------- #
def _n_star_hist(values):
    hist = {}
    for v in values:
        key = "none" if v is None else str(int(v))
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: (kv[0] == "none",
                                                     int(kv[0]) if kv[0] != "none" else 0)))


def aggregate(d: dict, taus: list) -> dict:
    """Run-level distributions of one model's results."""
    samples, cands, sweep = d["samples"], d["per_candidate"], d["sweep"]
    sweep_ns = sorted({r["n"] for r in sweep})
    return {
        "n_samples": len(samples),
        "candidate": {k: distribution_stats([c[k] for c in cands]) for k in (
            "gamma1_pc", "gamma2_pc", "S_pc", "gamma1_pos_pc", "gamma1_size_pc",
            "S_rel", "mean_cos")},
        "pooled": {k: distribution_stats([s[k] for s in samples])
                   for k in ("gamma1_pc", "gamma2_pc", "S_pc")},
        "curvature_mass": {q: distribution_stats([s["curvature_mass"][q] for s in samples])
                           for q in ("t50", "t90", "t99")},
        "n_star": {tau: _n_star_hist([s["n_star"][tau] for s in samples]) for tau in taus},
        "n_star_hpwl": _n_star_hist([s["n_star_hpwl"] for s in samples]),
        "n_star_overlap": _n_star_hist([s["n_star_overlap"] for s in samples]),
        "sweep": {str(n): {
            "rms_err": distribution_stats([r["rms_err"] for r in sweep if r["n"] == n]),
            "abs_hpwl_change_pct": distribution_stats([abs(r["hpwl_rel_change_pct"])
                                                       for r in sweep if r["n"] == n]),
            "overlap_change": distribution_stats([r["overlap_change"]
                                                  for r in sweep if r["n"] == n]),
        } for n in sweep_ns},
    }


def report_sections(agg: dict) -> list:
    lines_s = [f"  {k}: {format_stats(v)}" for k, v in agg["candidate"].items()]
    lines_s += ["", "  pooled (paper eq. 7, E over candidates before max), per sample:"]
    lines_s += [f"    {k}: {format_stats(v)}" for k, v in agg["pooled"].items()]
    lines_m = [f"  {q}: {format_stats(v)}" for q, v in agg["curvature_mass"].items()]
    lines_n = [f"  RMS endpoint error <= {tau}: {hist}" for tau, hist in agg["n_star"].items()]
    lines_n.append(f"  median |dHPWL| within tolerance: {agg['n_star_hpwl']}")
    lines_n.append(f"  median |d overlap| within tolerance: {agg['n_star_overlap']}")
    lines_n += ["", "  sweep (per candidate, vs reference):"]
    for n, s in agg["sweep"].items():
        lines_n.append(f"    n={n}: rms_err {format_stats(s['rms_err'])}")
        lines_n.append(f"          |dHPWL| % {format_stats(s['abs_hpwl_change_pct'])}")
        lines_n.append(f"          d overlap {format_stats(s['overlap_change'])}")
    return [
        ("STRAIGHTNESS (per-coordinate units)", lines_s),
        ("WHERE THE CURVATURE IS (t by which q of int a dt accumulated)", lines_m),
        ("IDEAL STEP COUNT n* (per sample histogram: n -> #samples)", lines_n),
    ]


def _median(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else float("nan")


def compare_models(by_model: dict, taus: list) -> dict:
    """Per model, medians over samples of the headline numbers (the
    ``MODEL COMPARISON`` table). n* medians treat "never" (None) as missing."""
    out = {}
    for m, d in by_model.items():
        S, C = d["samples"], d["per_candidate"]
        if not S:
            continue
        row = {"n_samples": len(S)}
        for k in ("gamma1_pc", "gamma2_pc", "S_pc"):
            row[k] = _median([s[k] for s in S])
        for q in ("t50", "t90"):
            row[q] = _median([s["curvature_mass"][q] for s in S])
        for tau in taus:
            row[f"n_star_{float(tau):g}"] = _median([s["n_star"][tau] for s in S])
        row["n_star_hpwl"] = _median([s["n_star_hpwl"] for s in S])
        row["n_star_overlap"] = _median([s["n_star_overlap"] for s in S])
        row["ref_hpwl_ratio"] = _median([c["ref_hpwl_ratio"] for c in C])
        row["ref_overlap"] = _median([c["ref_viol_overlap"] for c in C])
        out[m] = row
    return out


def comparison_section(comp: dict) -> tuple:
    if not comp:
        return ("MODEL COMPARISON", ["  n/a"])
    cols = [k for k in next(iter(comp.values())) if k != "n_samples"]
    width = max(10, max(len(m) for m in comp) + 1)
    lines = ["  medians over samples (n* over samples, 'never' excluded)", "",
             "  " + "model".ljust(width) + "".join(c[:14].rjust(15) for c in cols)]
    for m, row in comp.items():
        lines.append("  " + m.ljust(width) + "".join(f"{row[c]:15.4g}" for c in cols))
    return ("MODEL COMPARISON", lines)


# --------------------------------------------------------------------------- #
# Plots (one figure per question, models overlaid)
# --------------------------------------------------------------------------- #
def _iqr_band(ax, x, mat, color, label, marker="o-"):
    """Median line + 25–75 % band of ``mat`` (rows = samples, cols = x)."""
    mat = np.asarray(mat, float)
    if mat.size == 0:
        return
    ax.fill_between(x, np.nanpercentile(mat, 25, axis=0), np.nanpercentile(mat, 75, axis=0),
                    color=color, alpha=0.14, linewidth=0)
    ax.plot(x, np.nanmedian(mat, axis=0), marker, color=color, linewidth=1.6,
            markersize=3.5, label=label)


def _per_sample_median(rows, ns, value_fn):
    """(samples, len(ns)) matrix of the per-sample median over candidates."""
    per = {}
    for r in rows:
        v = value_fn(r)
        if np.isfinite(v):
            per.setdefault(r["sample_index"], {}).setdefault(r["n"], []).append(v)
    return [[np.median(d[n]) if d.get(n) else np.nan for n in ns] for d in per.values()]


def plot_accel_profile(by_model, path, dpi):
    """Per-coordinate squared acceleration over t: where along the trajectory
    each model's flow bends."""
    fig, ax = ps.new_fig(7.5, 4.2)
    colors = ps.model_colors(by_model)
    for m, d in by_model.items():
        t = d["samples"][0]["profile_t"]
        rows = [s["profile_pc"] for s in d["samples"] if len(s["profile_pc"]) == len(t)]
        _iqr_band(ax, t, rows, colors[m], m, marker="-")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("t", color=ps.INK2)
    ax.set_ylabel("E||dv/dt||² per coordinate", color=ps.INK2)
    ps.title(ax, "Acceleration profile — median sample, IQR band")
    ps.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ps.save_fig(fig, path, dpi)


def plot_sweep_error(by_model, path, dpi):
    """Paired endpoint error of the n-step run vs the reference, per model, with
    the gamma_2,T / T^2 prediction from the reference trajectory (dashed,
    rescaled to the measurement at the middle n: the bound's constant is unknown)."""
    fig, ax = ps.new_fig(7.5, 4.4)
    colors = ps.model_colors(by_model)
    all_ns = set()
    for m, d in by_model.items():
        ns = sorted({r["n"] for r in d["sweep"]})
        all_ns |= set(ns)
        mat = _per_sample_median(d["sweep"], ns, lambda r: r["err_sq_per_coord"])
        _iqr_band(ax, ns, mat, colors[m], m)
        med = np.nanmedian(np.asarray(mat, float), axis=0)
        pred = np.array([np.nanmedian([s["gamma2_T_pc"].get(str(n), np.nan) / n ** 2
                                       for s in d["samples"]]) for n in ns])
        k = len(ns) // 2
        if np.isfinite(pred[k]) and pred[k] > 0 and np.isfinite(med[k]):
            ax.plot(ns, pred * med[k] / pred[k], "--", color=colors[m], linewidth=1.0,
                    alpha=0.8)
    ax.plot([], [], "--", color=ps.MUTED, linewidth=1.0, label="γ₂,T / T² (rescaled)")
    ax.set_xticks(sorted(all_ns))
    ax.set_yscale("log")
    ax.set_xlabel("integration steps n", color=ps.INK2)
    ax.set_ylabel("mean sq. endpoint error / coord", color=ps.INK2)
    ps.title(ax, "Paired endpoint error vs own reference — median sample, IQR")
    ps.legend(ax, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)
    ps.save_fig(fig, path, dpi)


def plot_sweep_quality(by_model, path, dpi):
    """How much the reference-free HPWL and overlap move when the step count is
    cut. Log y: medians that are exactly 0 are not drawn."""
    fig, axes = ps.new_fig(12.0, 4.4, ncols=2)
    colors = ps.model_colors(by_model)
    all_ns = set()
    for ax, fn, label in (
            (axes[0], lambda r: abs(r["hpwl_rel_change_pct"]), "|ΔHPWL| % vs reference"),
            (axes[1], lambda r: 100.0 * abs(r["overlap_change"]), "|Δ overlap| pp vs reference")):
        for m, d in by_model.items():
            ns = sorted({r["n"] for r in d["sweep"]})
            all_ns |= set(ns)
            _iqr_band(ax, ns, _per_sample_median(d["sweep"], ns, fn), colors[m], m)
        ax.set_yscale("log")
        ax.set_xlabel("integration steps n", color=ps.INK2)
        ps.title(ax, label + " (median sample, IQR)")
    for ax in axes:
        ax.set_xticks(sorted(all_ns))
    ps.legend(axes[0], loc="upper center", bbox_to_anchor=(1.05, -0.16), ncol=6)
    ps.save_fig(fig, path, dpi)


def make_plots(by_model: dict, plots_dir: str, dpi: int) -> None:
    by_model = {m: d for m, d in by_model.items() if d["samples"]}
    if not by_model:
        return
    os.makedirs(plots_dir, exist_ok=True)
    jobs = [("accel_profile.png", plot_accel_profile)]
    if any(d["sweep"] for d in by_model.values()):
        jobs += [("sweep_error_vs_n.png", plot_sweep_error),
                 ("sweep_quality_vs_n.png", plot_sweep_quality)]
    for name, fn in jobs:
        try:
            fn(by_model, os.path.join(plots_dir, name), dpi)
        except Exception as exc:  # one failed figure shouldn't abort the run
            print(f"  [warn] {name} failed: {exc}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def validate(config: dict) -> str:
    """Fail fast on a bad config; returns the guidance summary line."""
    sampling = config.get("sampling", {}) or {}
    solver = str(sampling.get("solver", "euler"))
    if solver not in SOLVERS:
        raise SystemExit(f"sampling.solver must be one of {SOLVERS}, got {solver!r}.")
    n_ref = int(sampling.get("n_steps", 200))
    if n_ref < 2:
        raise SystemExit("sampling.n_steps must be >= 2 (acceleration needs two step velocities).")
    sweep = [int(n) for n in (config.get("curvature", {}) or {}).get("step_sweep", [])]
    bad = [n for n in sweep if n < 1 or n >= n_ref]
    if bad:
        raise SystemExit(f"curvature.step_sweep values must be in [1, n_steps={n_ref}); got {bad}.")
    try:
        return describe_guidance(sampling)
    except ValueError as exc:
        raise SystemExit(f"Invalid sampling.guidance config: {exc}")


def main():
    print("=" * 64)
    print("FlowFloor Curvature (FloorSet-Lite) — Flow Straightness + Step Count")
    print("=" * 64)

    default_config = str(REPO_ROOT / "configs" / "FlowFloor_curvature.yml")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else default_config)
    guidance_desc = validate(config)

    entries, dataset, sample_indices = load_models_and_test_set(
        config, "dataset.sample_indices", "all", "data/LiteTensorDataTest")

    # make_run_dir draws its suffix from the torch RNG: before seeding.
    output_dir = make_run_dir(resolve_path(config.get("output_dir", "outputs/FlowFloor_curvature")))
    print(f"\nOutput directory: {output_dir}\n")
    seed_everything(int(config.get("seed", 42)))
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sampling = config.get("sampling", {}) or {}
    curv = config.get("curvature", {}) or {}
    sweep_ns = sorted(set(int(n) for n in curv.get("step_sweep", [])))
    print(f"Device: {device}")
    print(f"Models: {', '.join(e['name'] for e in entries)}")
    print(f"Samples: {len(sample_indices)} of {len(dataset)}  |  candidates/sample: "
          f"{sampling.get('n_candidates', 1)}  |  reference n_steps: "
          f"{sampling.get('n_steps', 200)} ({sampling.get('solver', 'euler')})")
    print(f"Step sweep: {sweep_ns}")
    print(f"Guidance: {guidance_desc}\n")

    entries, _ = build_entry_models(entries, config.get("model", {}) or {}, device)

    by_model = {e["name"]: {"samples": [], "per_candidate": [], "sweep": [], "failed": []}
                for e in entries}
    t0 = time.time()
    for idx in tqdm(sample_indices, desc="Curvature"):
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
            d["per_candidate"] += [{"model": entry["name"], **r} for r in res["per_candidate"]]
            d["sweep"] += [{"model": entry["name"], **r} for r in res["sweep"]]
    wall = time.time() - t0

    for key in ("per_candidate", "sweep"):
        write_csv([r for d in by_model.values() for r in d[key]],
                  os.path.join(output_dir, f"{key}.csv"))
    with open(os.path.join(output_dir, "per_sample.json"), "w") as f:
        json.dump(to_json_safe({m: {"samples": d["samples"], "failed": d["failed"]}
                                for m, d in by_model.items()}), f, indent=2)

    taus = [str(float(t)) for t in curv.get("err_tolerances", [1e-2])]
    agg = {m: (aggregate(d, taus) if d["samples"] else {"n_samples": 0})
           for m, d in by_model.items()}
    comp = compare_models(by_model, taus)
    agg["comparison"] = comp
    agg["wall_time_min"] = wall / 60.0
    with open(os.path.join(output_dir, "aggregated.json"), "w") as f:
        json.dump(to_json_safe(agg), f, indent=2)

    make_plots(by_model, os.path.join(output_dir, "plots"),
               int((config.get("plots", {}) or {}).get("dpi", 150)))

    sections = [comparison_section(comp)] if len(entries) > 1 else []
    for m, d in by_model.items():
        if d["samples"]:
            sections += [(f"[{m}] {heading}", lines)
                         for heading, lines in report_sections(agg[m])]
    failed = [(m, f) for m, d in by_model.items() for f in d["failed"]]
    if failed:
        sections.append(("FAILED (model, sample)", [
            f"  {m} / {f['sample_index']}: {f['error']}" for m, f in failed]))
    report = write_run_report(
        os.path.join(output_dir, "curvature_report.txt"),
        "FlowFloor Curvature (FloorSet-Lite) — Straightness Report", {
            "Models": ", ".join(by_model),
            "Samples analyzed": "; ".join(
                f"{m}: {len(d['samples'])} of {len(sample_indices)} ({len(d['failed'])} failed)"
                for m, d in by_model.items()),
            "Candidates per sample": sampling.get("n_candidates", 1),
            "Reference": f"{sampling.get('n_steps', 200)} steps, "
                         f"solver {sampling.get('solver', 'euler')}",
            "Step sweep": sweep_ns,
            "Guidance": guidance_desc,
            "Device": device,
            "Wall time (min)": round(wall / 60.0, 2),
            "Units": "normalized die coordinates; *_pc = divided by the movable "
                     "coordinate count d_eff",
        }, config, model_infos={e["name"]: e["info"] for e in entries}, sections=sections)
    print(f"\nSaved: {report}")
    print("\n" + "=" * 64)
    print(f"Done in {wall / 60.0:.1f} min. All outputs saved to:\n  {output_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()

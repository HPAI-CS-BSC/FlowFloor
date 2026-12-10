"""
FlowFloor Inference (FloorSet-Lite) — Multi-Model Best-of-K Inference + Visualization
=====================================================================================

Loads one or more trained flow-matching checkpoints and runs best-of-K inference
on chosen FloorSet-Lite test samples (or all of them). No legalizer is involved:
every reported metric is computed on the raw model output. A saved run can be
legalized afterwards with ``FlowFloor_legalize.py``.

Config inputs:

  models:                     one or more entries, each either a plain
                              ``{name, checkpoint_path}`` or an ``ensemble`` of
                              >= 2 checkpoints combined per-step (greedy) or by
                              weighted velocity average (avg).
  generation.sample_indices:  the FloorSet-Lite test indices to run on, or
                              ``all`` for the whole 100-circuit test set.

For every sample, every model entry generates ``sampling.n_candidates``
candidates — integrated together as one batch, see
``sampling.sample_floorplan_batch`` — and the candidates of ALL entries are
POOLED: one candidate is selected over the whole pool by ``select_best_by``:

  - "score"    the unified pool-relative selection rule (min-max hpwl/area +
               constraint-violation penalties; ``selection:`` config)
  - "hpwl"     lowest absolute weighted HPWL (b2b + p2b)
  - "overlap"  lowest block-overlap percent, ties broken by HPWL

With a single model entry the pool is that entry's candidates. Candidates are
evaluated reference-free (``candidate_eval``); the reference solution is
consulted only at the reporting boundary (``estimate_cost`` on the selected
candidate).

Each model samples from the base distribution it was trained with (recorded in
the checkpoint; the paper model uses the "informative" prior). Single process,
one device. Every entry's candidates are re-seeded from ``seed:`` and the
sample index, so a rerun reproduces the same candidates, and candidate k starts
from the same base noise for every model. Optional classifier-style guidance
(``sampling.guidance`` + ``sampling.guidance_scale``) steers the sampler with
analytic geometry penalties; it draws no random numbers, so guided and unguided
runs stay paired.

Output: per sample, ``sample_XXXX/metrics.json`` (the selected candidate's
FloorSet cost metrics plus every pooled candidate's values) and, for the samples
in ``visualization.sample_indices``, the diagnostic figures of the selected
candidate; per run, ``all_metrics.json``, ``aggregated_metrics.json``,
``summary.json`` and ``inference_report.txt``. With ``save_results: true``,
every candidate is also saved in the FloorSet-Lite ``.pth`` format under
``saved_layouts/<model>/sample_XXXX/`` (one tree per model entry, so
``FlowFloor_legalize.py`` can pool them again), and with ``save_trajectories:
true`` every solver step of it. The full tree is in ``tutorial_inference.md``,
"What you get".

All parameters are read from ``configs/FlowFloor_inference.yml`` (or a config
path passed as the first CLI argument). Paths in the config may be relative;
they resolve against the repository root, so::

    python FlowFloor_inference.py [config.yml]

works from any working directory. See ``tutorial_inference.md`` for a walkthrough.
"""

import os

# Figures are rendered headless (runs typically have no display): select the
# non-interactive backend before anything imports pyplot.
# ``lite_floorplanning.visualization`` forces Agg as well when it is imported.
os.environ.setdefault("MPLBACKEND", "Agg")

import json
import sys

import torch
from tqdm import tqdm

# Python puts this script's directory (the repository root) on sys.path, and
# importing lite_floorplanning adds the FloorSet/ submodule too, so the script
# runs from any working directory without PYTHONPATH.
from lite_floorplanning import (
    load_config,
    SOLVERS,
    prepare_test_sample,
    aggregate_and_save_test_metrics,
    add_layout_metrics,
    baseline_values,
    candidate_eval,
    select_scores,
    selection_weights_from_config,
    make_run_dir,
    rects_to_polygons,
    sample_seed,
    seed_everything,
    summary_stats,
    to_json_safe,
    write_run_report,
    animate_denoising,
    plot_filmstrip,
    plot_velocity_quiver,
    plot_center_traces,
    plot_pred_vs_gt,
)
from lite_floorplanning.guidance import describe_guidance
from lite_floorplanning.inference_utils import REPO_ROOT, resolve_path
from lite_floorplanning.model_entries import (
    build_entry_models,
    load_models_and_test_set,
    parse_sample_indices,
    sample_candidates,
)
from lite_floorplanning.evaluation import estimate_cost
from lite_floorplanning.visualization import visualize_lite


SELECT_BEST_BY_CHOICES = ("score", "hpwl", "overlap")


# --------------------------------------------------------------------------- #
# Saving
# --------------------------------------------------------------------------- #
def sample_dir(root: str, sample_idx: int, model_name: str = None) -> str:
    """Directory of one sample's outputs: ``<root>/sample_XXXX`` for the
    figures/metrics tree, ``<root>/<model>/sample_XXXX`` for one model's saved
    tensors under ``saved_layouts/``."""
    name = f"sample_{sample_idx:04d}"
    return os.path.join(root, model_name, name) if model_name else os.path.join(root, name)


def save_sample_input(combo_dir: str, prep: dict) -> None:
    """Write the FloorSet-Lite INPUT (``[[target+constraints, b2b, p2b, pins]]``,
    same doubly-nested format as the dataset's ``*_data.pth``) ONCE per
    combination. It is identical for every candidate of the sample, so storing it
    per candidate only wasted space; pair it with any ``cand_<k>_label.pth`` to
    reconstruct that candidate's FloorSet (data, label) sample."""
    os.makedirs(combo_dir, exist_ok=True)
    target_and_constraints = torch.cat(
        [prep["area_target"].unsqueeze(1), prep["placement_constraints"]], dim=1
    )
    input_contents = [[
        target_and_constraints,
        prep["b2b_connectivity"],
        prep["p2b_connectivity"],
        prep["pins_pos"],
    ]]
    torch.save(input_contents, os.path.join(combo_dir, "input.pth"))


def save_candidate_trajectory(combo_dir: str, cand_idx: int, prep: dict, trajectory) -> None:
    """Persist EVERY intermediate layout of one candidate's denoising trajectory,
    one ``*_label.pth`` per solver step, under ``cand_<k>_label/time<NN>.pth``.

    ``trajectory`` is the list of ``n_steps + 1`` normalized ``(n_blocks, 4)``
    layouts: ``time00`` is the prior draw ``x_0`` (t = 0) and the last file is
    the final layout (t = 1), identical to ``cand_<k>_label.pth``. Step ``i``
    sits at t = i / n_steps. Each file uses the ``_label_contents`` format, so it
    pairs with the combination's ``input.pth`` exactly like the final label."""
    traj_dir = os.path.join(combo_dir, f"cand_{cand_idx:05d}_label")
    os.makedirs(traj_dir, exist_ok=True)
    width = max(2, len(str(len(trajectory) - 1)))
    for step, rects in enumerate(trajectory):
        polys = rects_to_polygons(rects.to(dtype=torch.float32), prep["die_w"], prep["die_h"])
        torch.save(_label_contents(prep, polys), os.path.join(traj_dir, f"time{step:0{width}d}.pth"))


def _label_contents(prep: dict, polys) -> list:
    """``[[metrics, polygons]]``: the dataset's ``*_label.pth`` layout. Polygons
    are stacked to ``(n_blocks, 5, 2)`` — every lite block is a rectangle, so all
    have the same 5 (closed) vertices — in fp32. (FloorSet's own solutions are
    fp16, but candidates sit at continuous positions, where fp16's 0.25-unit
    resolution on a ~300-unit die would shift the re-scored metrics and hand
    FlowFloor_legalize.py rounded fixed-block shapes.)

    ``metrics`` stays the REFERENCE solution's metrics, not the candidate's:
    that field is what ``estimate_cost`` reads as its target The candidate's own
    metrics live in ``metrics.json``."""
    return [[prep["metrics"], torch.stack([poly.to(torch.float32) for poly in polys])]]


# --------------------------------------------------------------------------- #
# Per-sample driver: best-of-K sampling, no legalizer
# --------------------------------------------------------------------------- #
def candidate_sort_key(cand: dict, select_best_by: str):
    """Ordering used to pick the reported candidate (lower is better).
    "score": the unified pool-relative selection score (min-max hpwl/area +
    violation penalties). "hpwl": absolute weighted HPWL (b2b + p2b).
    "overlap": overlap percent with HPWL as tie-break (several candidates often
    reach 0% overlap)."""
    if select_best_by == "score":
        return (cand["pre_score"],)
    if select_best_by == "hpwl":
        return (cand["pre"]["hpwl"],)
    return (cand["overlap_pct"], cand["pre"]["hpwl"])


def run_one_sample(entries: list, prep: dict, sampling_config: dict, select_best_by: str,
                   selection_weights: dict, device: str, seed: int) -> dict:
    """Pooled best-of-K flow-matching sampling for one prepared sample.

    Every model entry draws its ``n_candidates`` candidates, in config order and
    each from the same per-sample ``seed`` (so candidate k of every entry starts
    from identical base noise), and ALL of them go into ONE pool. Every pooled
    candidate gets a reference-free evaluation (absolute HPWL/area plus
    constraint violations); the selection scores are computed over the whole
    pool and one candidate — whose trajectory/figures are returned — is picked by
    ``select_best_by``. Only it is scored against the reference with FloorSet's
    ``estimate_cost``. Every entry's polygons and trajectories are returned too,
    so ``save_results`` can persist them per model.
    """
    die_w, die_h = prep["die_w"], prep["die_h"]

    candidates = []           # the pool: every entry's candidates, in config order
    per_entry = {}            # entry name -> that entry's polys / trajectories
    ensemble_picks = {}
    for entry in entries:
        trajectories, time_steps, times, picks = sample_candidates(
            entry, prep, sampling_config, device, seed)
        if picks is not None:
            ensemble_picks[entry["name"]] = picks
        polys_list = []
        for k, trajectory in enumerate(trajectories):
            polys = rects_to_polygons(trajectory[-1].to(dtype=torch.float32), die_w, die_h)
            pre = candidate_eval(polys, prep)  # reference-free (hpwl/area + violations)
            polys_list.append(polys)
            candidates.append({
                # uid = pooled index (unique across entries; the per-entry
                # `candidate` index repeats from one entry to the next).
                "uid": len(candidates),
                "model": entry["name"],
                "candidate": k,
                "trajectory": trajectory,
                "time_steps": time_steps,
                "sampling_time_s": times[k],
                "polys": polys,
                "pre": pre,
                "overlap_pct": 100.0 * pre["violations"]["overlap"],
            })
        per_entry[entry["name"]] = {"polys": polys_list, "trajectories": trajectories}
    # Sampling time of the whole pool (every entry's candidates).
    inference_time = sum(c["sampling_time_s"] for c in candidates)

    # Pool-relative candidate scores over the WHOLE pool (the unified rule;
    # selection follows select_best_by — "score" uses these).
    pre_scores = select_scores([c["pre"] for c in candidates], selection_weights)
    for cand, score in zip(candidates, pre_scores):
        cand["pre_score"] = score

    best = min(candidates, key=lambda c: candidate_sort_key(c, select_best_by))

    # Reporting boundary — the ONLY place the reference solution is used.
    result = estimate_cost(
        best["polys"],
        prep["area_target"],
        prep["b2b_connectivity"],
        prep["p2b_connectivity"],
        prep["pins_pos"],
        prep["placement_constraints"],
        prep["fp_sol"],
        prep["metrics"],
    )
    result["inference_time_s"] = inference_time
    add_layout_metrics(result, best["polys"], prep)

    cand_records = [{
        "uid": c["uid"],
        "model": c["model"],
        "candidate": c["candidate"],
        "sampling_time_s": c["sampling_time_s"],
        "pre": c["pre"],
        "pre_score": c["pre_score"],   # pool-relative (this sample's whole pool)
        "overlap_pct": c["overlap_pct"],
        "selected": c is best,
    } for c in candidates]

    return {
        "result": result,
        "trajectory": best["trajectory"],
        "time_steps": best["time_steps"],
        "pred_polys": best["polys"],
        "best_model": best["model"],
        "best_candidate": best["candidate"],
        "per_entry": per_entry,
        "candidates": cand_records,
        "ensemble_picks": ensemble_picks or None,
        "pre_abs": best["pre"],
        "baseline_abs": baseline_values(prep),
    }


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def render_figures(model, device: str, sampling_config: dict, viz_config: dict,
                   out: dict, prep: dict, out_dir: str, sample_idx: int) -> None:
    """Render the enabled diagnostics for one sample's selected candidate;
    ``model`` is the model that produced it (the velocity quiver re-queries it).
    Each figure is wrapped so a single failure cannot abort the run."""
    dpi = int(viz_config.get("dpi", 150))

    def _safe(label, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except Exception as exc:  # one failed figure shouldn't abort the run
            print(f"  [warn] {label} failed for sample {sample_idx}: {exc}")

    if viz_config.get("enable_denoising_gif", True):
        _safe("denoising.gif", animate_denoising, out["trajectory"], out["time_steps"], prep,
              os.path.join(out_dir, "denoising.gif"),
              fps=int(viz_config.get("gif_fps", 10)), dpi=dpi)
    if viz_config.get("enable_filmstrip", True):
        _safe("filmstrip.png", plot_filmstrip, out["trajectory"], out["time_steps"], prep,
              os.path.join(out_dir, "filmstrip.png"),
              n_frames=int(viz_config.get("n_filmstrip_frames", 6)), dpi=dpi)
    if viz_config.get("enable_quiver", True):
        _safe("velocity_quiver.png", plot_velocity_quiver, model, device, sampling_config,
              out["trajectory"], out["time_steps"], prep,
              os.path.join(out_dir, "velocity_quiver.png"),
              quiver_times=viz_config.get("quiver_times", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
              arrow_scale=float(viz_config.get("arrow_scale", 1.0)), dpi=dpi)
    if viz_config.get("enable_center_traces", True):
        _safe("center_traces.png", plot_center_traces, out["trajectory"], out["time_steps"], prep,
              os.path.join(out_dir, "center_traces.png"), dpi=dpi)
    if viz_config.get("enable_pred_vs_gt", True):
        _safe("pred_vs_gt.png", plot_pred_vs_gt, out, prep,
              os.path.join(out_dir, "pred_vs_gt.png"), dpi=dpi)

    # FloorSet polygon + connectivity views (predicted and ground truth).
    _safe("Layout_predicted.png", visualize_lite, out["pred_polys"], prep["b2b_connectivity"],
          prep["p2b_connectivity"], prep["pins_pos"], prep["placement_constraints"],
          out_dir, "predicted", sample_idx)
    _safe("Layout_ground_truth.png", visualize_lite, prep["fp_sol"], prep["b2b_connectivity"],
          prep["p2b_connectivity"], prep["pins_pos"], prep["placement_constraints"],
          out_dir, "ground_truth", sample_idx)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    print("=" * 64)
    print("FlowFloor Inference (FloorSet-Lite) — Multi-Model Best-of-K + Visualization")
    print("=" * 64)

    default_config = str(REPO_ROOT / "configs" / "FlowFloor_inference.yml")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else default_config)

    model_config = config.get("model", {})
    sampling_config = config.get("sampling", {})
    viz_config = config.get("visualization", {})
    save_results = bool(config.get("save_results", False))
    save_trajectories = save_results and bool(config.get("save_trajectories", False))
    viz_enabled = bool(viz_config.get("enabled", True))

    select_best_by = str(sampling_config.get("select_best_by", "score")).lower()
    if select_best_by not in SELECT_BEST_BY_CHOICES:
        raise ValueError(
            f"config['sampling']['select_best_by'] must be one of "
            f"{SELECT_BEST_BY_CHOICES}, got {select_best_by!r}"
        )
    solver = str(sampling_config.get("solver", "midpoint"))
    if solver not in SOLVERS:
        raise ValueError(f"config['sampling']['solver'] must be one of {SOLVERS}, got {solver!r}")
    selection_weights = selection_weights_from_config(config.get("selection"))
    n_candidates = max(1, int(sampling_config.get("n_candidates", 1)))

    # ---- Validate scope up front -------------------------------------------
    # Everything a bad config can get wrong is caught here, before a run
    # directory exists and before any model is built, so a typo costs a clear
    # message rather than a traceback and an empty output tree. Nothing in this
    # block touches the torch RNG, so it is safe ahead of make_run_dir.
    try:
        guidance_desc = describe_guidance(sampling_config)
    except ValueError as exc:
        raise SystemExit(f"Invalid sampling.guidance config: {exc}")

    entries, dataset, sample_indices = load_models_and_test_set(
        config, "generation.sample_indices", None, None)
    n_test = len(dataset)
    # Figures are drawn for every run sample unless visualization.sample_indices
    # narrows them (useful for a full test-set run: metrics for all 100 circuits,
    # figures for a handful).
    viz_spec = viz_config.get("sample_indices")
    viz_indices = (set(sample_indices) if viz_spec is None else
                   set(parse_sample_indices(viz_spec, n_test, "visualization.sample_indices")))
    viz_indices &= set(sample_indices)

    # ---- Run directory, seeding, device -------------------------------------
    # make_run_dir draws its random suffix from the torch RNG, so it must run
    # BEFORE seeding — otherwise every run of a given seed reuses one directory.
    # (Each candidate pool is re-seeded from (seed, sample) in sample_candidates.)
    output_dir = make_run_dir(resolve_path(config.get("output_dir", "outputs/FlowFloor_inference")))
    print(f"\nOutput directory: {output_dir}\n")

    seed = int(config.get("seed", 42))
    seed_everything(seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if device == "cuda":
        print(f"  CUDA Version: {torch.version.cuda}")
    print()

    print(f"Models: {len(entries)} entr{'y' if len(entries) == 1 else 'ies'}: {[e['name'] for e in entries]}")
    print(f"Sample indices: {len(sample_indices)} of {n_test} test samples: {sample_indices}")

    # ---- Build every unique checkpoint once ---------------------------------
    entries, cache = build_entry_models(entries, model_config, device)
    n_params = sum(p.numel() for p in next(iter(cache.values())).parameters()) if cache else 0
    print(f"Checkpoints loaded: {len(cache)} unique ({n_params:,} parameters each)")
    for e in entries:
        print(f"  - {e['name']}: base noise {e['base_noise_mode']!r}")

    # Cache prep for every in-scope sample once — FloorplanDatasetLiteTest has a
    # single-slot file cache, so re-fetching in the loop would thrash reloads.
    preps = {i: prepare_test_sample(dataset[i]) for i in sample_indices}

    pool_size = len(entries) * n_candidates
    print(f"Pooled best-of-{pool_size} per sample ({len(entries)} model entr"
          f"{'y' if len(entries) == 1 else 'ies'} x {n_candidates} candidates), "
          f"select_best_by={select_best_by}.")
    print(f"Guidance: {guidance_desc}")
    print("Legalizer: none (raw model output; see FlowFloor_legalize.py).")
    if save_results:
        print("save_results: ON — every candidate saved as a FloorSet-Lite label .pth "
              "(one shared input.pth per model and sample)"
              + (", plus one per denoising step under cand_<k>_label/." if save_trajectories else "."))
    viz_line = "off"
    if viz_enabled:
        viz_line = ("on" if viz_indices == set(sample_indices)
                    else f"on for {len(viz_indices)} sample(s): {sorted(viz_indices)}")
    print(f"Visualization: {viz_line}\n")

    # ---- Run ----------------------------------------------------------------
    layouts_root = os.path.join(output_dir, "saved_layouts")
    records = []

    for idx in tqdm(sample_indices, desc="Inference + evaluation"):
        prep = preps[idx]
        out = run_one_sample(entries, prep, sampling_config, select_best_by,
                             selection_weights, device, seed=sample_seed(seed, idx))
        winner = next(e for e in entries if e["name"] == out["best_model"])

        record = {
            **out["result"],
            # The model entry that produced the selected candidate, and that
            # candidate's index within the entry.
            "model": winner["name"],
            "checkpoint_path": winner["record_checkpoint_path"],
            "base_noise_mode": winner["base_noise_mode"],
            "best_candidate": out["best_candidate"],
            "models": [e["name"] for e in entries],   # the pooled entries, in config order
            "sample_index": int(idx),
            "pre_abs": out["pre_abs"],
            "baseline_abs": out["baseline_abs"],
            "select_best_by": select_best_by,
            "candidates": out["candidates"],
        }
        if out["ensemble_picks"] is not None:
            record["ensemble_picks"] = out["ensemble_picks"]
        records.append(record)

        if save_results:
            # One saved_layouts/<model>/sample_XXXX/ tree per entry (the format
            # FlowFloor_legalize.py reads and pools again).
            for name, saved in out["per_entry"].items():
                entry_layouts = sample_dir(layouts_root, idx, name)
                save_sample_input(entry_layouts, prep)
                for k, polys in enumerate(saved["polys"]):
                    torch.save(_label_contents(prep, polys),
                               os.path.join(entry_layouts, f"cand_{k:05d}_label.pth"))
                    if save_trajectories:
                        save_candidate_trajectory(entry_layouts, k, prep, saved["trajectories"][k])

        out_dir = sample_dir(output_dir, idx)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(to_json_safe(record), f, indent=4)

        if viz_enabled and idx in viz_indices:
            # The velocity quiver re-queries the model that produced the
            # selected candidate.
            render_figures(winner["model"], device, sampling_config, viz_config,
                           out, prep, out_dir, idx)

    # ---- Run metrics ---------------------------------------------------------
    with open(os.path.join(output_dir, "all_metrics.json"), "w") as f:
        json.dump([to_json_safe(r) for r in records], f, indent=4)
    if records:
        aggregate_and_save_test_metrics(records, output_dir)

    # Which model entry supplied the selected candidate, as win counts over the
    # samples.
    wins = {e["name"]: sum(1 for r in records if r["model"] == e["name"]) for e in entries}
    all_cands = [c for r in records for c in r["candidates"]]
    summary = {
        "models": {e["name"]: {
            "kind": e["kind"],
            "checkpoint_path": e["record_checkpoint_path"],
            "base_noise_mode": e["base_noise_mode"],
            "candidates_per_sample": n_candidates,
            "selected_wins": wins[e["name"]],
            "sampling_time_s_per_candidate": summary_stats(
                [c["sampling_time_s"] for c in all_cands if c["model"] == e["name"]]),
        } for e in entries},
        "samples": len(records),
        "candidates_per_sample": pool_size,
        "total_candidates": len(records) * pool_size,
        "selected_hpwl": summary_stats([r["pre_abs"]["hpwl"] for r in records]),
        "selected_overlap_pct": summary_stats(
            [100.0 * r["pre_abs"]["violations"]["overlap"] for r in records]),
        "sample_indices": sample_indices,
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(to_json_safe(summary), f, indent=2)

    n_s = len(records)
    win_line = ", ".join(f"{name} {n}/{n_s}" for name, n in wins.items())
    print(f"\nSelected candidate per model (samples won): {win_line}")

    # ---- Report --------------------------------------------------------------
    report_path = write_run_report(
        os.path.join(output_dir, "inference_report.txt"),
        "FlowFloor Inference (FloorSet-Lite) — Inference Report", {
            "Models (pooled per sample)": ", ".join(e["name"] for e in entries),
            "Unique checkpoints loaded": len(cache),
            "Model parameters": n_params,
            "Device": device,
            "Seed": seed,
            "Test partition size": n_test,
            "Sample indices": sample_indices,
            "Samples": len(sample_indices),
            "n_steps": sampling_config.get("n_steps"),
            "solver": sampling_config.get("solver"),
            "cfg_scale": sampling_config.get("cfg_scale"),
            "n_candidates (per model entry)": n_candidates,
            "Pooled candidates per sample": pool_size,
            "candidate_batch_size": sampling_config.get("candidate_batch_size") or n_candidates,
            "select_best_by": select_best_by,
            "Selected candidate per model (samples won)": win_line,
            "save_results": save_results,
            "save_trajectories": save_trajectories,
            "Guidance": guidance_desc,
            "Visualization": viz_line,
            "Legalizer": "none (raw model output)",
        }, config,
        model_infos={e["name"]: e["info"] for e in entries})
    print(f"\nSaved: {report_path}")

    print("\n" + "=" * 64)
    print("Done. All outputs saved to:")
    print(f"  {output_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()

"""
FlowFloor Legalize (FloorSet-Lite) — optional legalization of saved candidates
=============================================================================

The FlowFloor numbers reported by ``FlowFloor_inference.py`` (and in the paper)
are raw model output. This script is a separate, optional post-processing step:
it takes a finished inference run that was saved with ``save_results: true`` and
runs the floorset convex legalizer (CasADi / IPOPT, ``cpupc_legalizer/``; written
by the authors of CPUPC, https://github.com/jordicf/CPUPC) on the saved
candidates of every sample, then scores the result the way inference scores raw
layouts. CPU only, no model.

  1. Input: ``input_run_dir`` — an inference run directory or its
     ``saved_layouts/``. Every ``<model>/sample_<idx>/`` holding an ``input.pth``
     holds one model's candidates for that sample, one ``cand_<k>_label.pth``
     each (the per-step ``cand_<k>_label/`` trajectory folders are ignored). The
     legalization SET of a sample is the union of every model's candidates for
     it: the models are pooled, as inference pools them. ``filter: {models,
     samples}`` narrows the set.
  2. Die-size search, per sample set: ``legalizer.n_die_scales`` die scales,
     ascending from each candidate's block bounding box (0) to the pin frame
     (1), solved in parallel on ``legalizer.n_workers`` CPU processes. The set
     stops at the first scale where ANY of its candidates legalizes; only the
     candidates that succeed at that scale count as legalized. A failed solve is
     recorded and never aborts the run.
  3. Score, per sample: ``candidate_eval`` on every legalized candidate of the
     set, pick one with ``select_best_by`` (and the ``selection:`` weights) over
     them, exactly as inference picks among raw candidates; then FloorSet's
     ``estimate_cost`` plus the extra layout metrics on the picked one. The
     FloorSet-Lite test set (``dataset.test_path``) supplies the reference
     solution for that last step. Samples where nothing legalized are left out of
     the aggregate.

Outputs (fresh timestamped run dir under ``output_dir``; the input is untouched):
  legalized_layouts/<model>/sample_XXXX/cand_XXXXX_legalized_label.pth
                          a legalized candidate in FloorSet label format
                          ([[metrics, polygons]], polygons in fp32: legalized
                          blocks abut exactly, and fp16 would round them into
                          overlaps); pairs with the run's input.pth
  sample_XXXX/metrics.json   selected legalized candidate (its model and index,
                          estimate_cost + layout metrics), the die scale the set
                          stopped at, every candidate's outcome and attempts, and
                          the inference run's own record for the sample ("raw")
                          when the input is a run directory
  sample_XXXX/Layout_<idx>_legalized.png   if visualization.enabled
  all_metrics.json, aggregated_metrics.json
  records.jsonl           one line per candidate: ok, the die scale it legalized
                          at, accumulated solve time, every attempt, legalizer
                          HPWL, area, overlap, containment, error
  summary.json, legalization_report.txt

Needs the extra dependencies in requirements-legalizer.txt. All parameters are
read from ``configs/FlowFloor_legalize.yml`` (or a config path passed as the
first CLI argument)::

    python FlowFloor_legalize.py [config.yml]
"""

import os

# The legalizer imports matplotlib.pyplot; never require a display.
os.environ.setdefault("MPLBACKEND", "Agg")

import functools
import importlib.util
import json
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from glob import glob
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from lite_floorplanning import (
    load_config,
    FloorplanDatasetLiteTest,
    prepare_test_sample,
    aggregate_and_save_test_metrics,
    add_layout_metrics,
    baseline_values,
    candidate_eval,
    select_scores,
    selection_weights_from_config,
    make_run_dir,
    summary_stats,
    to_json_safe,
    write_run_report,
)
from lite_floorplanning.evaluation import estimate_cost, overlap_metric, polys_area_containment
from lite_floorplanning.inference_utils import REPO_ROOT, resolve_path
from cpupc_legalizer.floorset_io import (
    fpef_context,
    fpef_die_size,
    legalize_candidate_worker,
    placements_to_polygons,
    write_fpef_inputs_from_ctx,
)
from lite_floorplanning.visualization import visualize_lite


SELECT_BEST_BY_CHOICES = ("score", "hpwl", "overlap")
LEGALIZER_DEPS = ("casadi", "scipy", "networkx")


# --------------------------------------------------------------------------- #
# Saved candidates
# --------------------------------------------------------------------------- #
def _prep_from_input(input_path: str) -> dict:
    """The fields the FPEF writer needs, from a combination's ``input.pth``
    (``[[area_target + constraints, b2b, p2b, pins]]``, written by inference)."""
    inp = torch.load(input_path, weights_only=False)[0]
    tac = inp[0]
    return {
        "area_target": tac[:, 0],
        "placement_constraints": tac[:, 1:],
        "b2b_connectivity": inp[1],
        "p2b_connectivity": inp[2],
        "pins_pos": inp[3],
    }


def _load_label(label_path: str):
    """``(metrics, polygons)`` of a ``*_label.pth`` (``[[metrics, polygons]]``),
    polygons upcast to fp32."""
    lab = torch.load(label_path, weights_only=False)[0]
    return lab[0], [poly.to(torch.float32) for poly in lab[1]]


def _legalized_metrics(polys, die_w: float, die_h: float) -> dict:
    """Residual checks on a legalized layout, against the die it was solved in."""
    ov = overlap_metric(polys, die_w, die_h)
    area, containment = polys_area_containment(polys, die_w, die_h)
    return {"post_area": area, "post_containment_pct": containment,
            "post_overlap_percent": float(ov["percent"]),
            "post_n_overlapping_blocks": int(ov["n_overlapping_blocks"])}


# --------------------------------------------------------------------------- #
# One legalizer solve (runs in a pool worker; arguments are plain paths)
# --------------------------------------------------------------------------- #
def _pool_init() -> None:
    """One torch thread per worker: the pool already fills the cores with one
    candidate each, and IPOPT is single-threaded."""
    torch.set_num_threads(1)


@functools.lru_cache(maxsize=4)
def _sample_context(input_path: str) -> dict:
    """``fpef_context`` of a sample's ``input.pth``, cached per process: the
    parent reads it for the die sizes, and the solves of one sample mostly land
    on the same workers."""
    return fpef_context(_prep_from_input(input_path))


def legalize_attempt(job: dict) -> dict:
    """Legalize one candidate at one die scale: write its FPEF inputs (from the
    sample's ``input.pth`` and the candidate's saved label) into a temporary
    directory and solve them. Never raises: any failure is recorded on the
    returned ``legalize_candidate_worker`` dict (``ok``, ``error``, ``time_s``,
    ``placements``, ``hpwl_tool``).

    The job carries file paths only. A large argument (the serialized netlist)
    can fill the pool's call pipe, and if a worker is then killed the pool can
    hang while shutting down."""
    with tempfile.TemporaryDirectory(prefix="flowfloor_legalize_") as work:
        try:
            _, polys = _load_label(job["label_path"])
            netlist, die = write_fpef_inputs_from_ctx(_sample_context(job["input_path"]), polys,
                                                      work, die_scale=job["die_scale"])
        except Exception as exc:
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "time_s": 0.0,
                    "placements": None, "hpwl_tool": None}
        return legalize_candidate_worker(netlist, die, work, job["legalizer_config"])


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def normalize_filter(values, sample: bool = False) -> set:
    """A ``filter:`` entry (scalar or list) -> the directory names it selects;
    for samples, ``70`` and ``"sample_0070"`` are the same. Empty = no filter."""
    if values is None:
        return set()
    if not isinstance(values, (list, tuple)):
        values = [values]
    return {f"sample_{int(v):04d}" if sample and isinstance(v, int) else str(v) for v in values}


def find_combinations(layouts_root: str) -> list:
    """``(rel_dir, input_path)`` of every directory under ``layouts_root`` with an
    ``input.pth``, sorted. The one walk of the (possibly large) layouts tree."""
    return sorted((os.path.relpath(os.path.dirname(inp), layouts_root), inp)
                  for inp in glob(os.path.join(layouts_root, "**", "input.pth"), recursive=True))


def find_sample_sets(layouts_root: str, combos: list, model_order: list) -> list:
    """The legalization set of every selected sample, sorted by sample:
    ``[(sample_dir, [(model, input_path, [(cand, label_path), ...]), ...]), ...]``.

    ``combos``: the (filtered) ``find_combinations``, each a
    ``<model>/sample_<idx>`` directory. A set is the union of every model's saved
    candidates for that sample. Models are pooled in ``model_order`` (the
    inference run's config order, when known; any other model after them, by
    name) and each model's candidates by index, so the pool has the order
    inference built it in."""
    by_sample = {}
    for rel_dir, input_path in combos:
        model, sample = Path(rel_dir).parts
        labels = [(os.path.basename(path)[len("cand_"):-len("_label.pth")], path)
                  for path in sorted(glob(os.path.join(layouts_root, rel_dir, "cand_*_label.pth")))]
        if labels:
            by_sample.setdefault(sample, []).append((model, input_path, labels))
    rank = {m: i for i, m in enumerate(model_order)}
    return [(sample, sorted(members, key=lambda m: (rank.get(m[0], len(rank)), m[0])))
            for sample, members in sorted(by_sample.items())]


# --------------------------------------------------------------------------- #
# Die-size search per sample set, parallel across candidates
# --------------------------------------------------------------------------- #
WORKER_DIED = ("legalizer worker process was killed (most likely out of memory: "
               "lower legalizer.n_workers)")
SKIPPED = "skipped: die identical to previous failed attempt (pin-frame cap)"


def default_workers(mem_per_worker_gb: float) -> int:
    """Every CPU core, capped so that ``mem_per_worker_gb`` per worker fits in the
    available memory (Linux ``MemAvailable``; uncapped where it is unknown)."""
    cpus = os.cpu_count() or 1
    try:
        with open("/proc/meminfo") as f:
            kb = next(int(line.split()[1]) for line in f if line.startswith("MemAvailable:"))
    except (OSError, StopIteration, ValueError):
        return cpus
    return max(1, min(cpus, int(kb / 2**20 // max(mem_per_worker_gb, 0.1))))


def open_sample_set(sample: str, members: list, out_root: str) -> dict:
    """The search state of one sample set: the sample's ``fpef_context`` (for
    the die sizes; every model's input.pth of the sample is identical, checked
    up front) and one entry per pooled candidate."""
    input_path = members[0][1]
    ctx = _sample_context(input_path)
    cands = []
    for model, _input_path, labels in members:
        for cand, label_path in labels:
            label_metrics, polys = _load_label(label_path)
            cands.append({
                # uid = pooled index (unique across models; `cand` repeats).
                "uid": len(cands), "model": model, "cand": cand, "label_path": label_path,
                "polys": polys, "label_metrics": label_metrics,
                "out_path": os.path.join(out_root, model, sample,
                                         f"cand_{cand}_legalized_label.pth"),
                "ok": False, "post_hpwl": None, "post_area": None,
                "post_overlap_percent": None, "post_containment_pct": None,
                "post_n_overlapping_blocks": None,
                "die_scale": None,     # the scale it legalized at (None if it did not)
                "time_s": 0.0,         # solve time, summed over its attempts
                "attempts": [],        # per die scale, ascending, until the set stopped
                "error": None,
                "last_die_wh": None,   # last die actually solved (skip identical dies)
            })
    return {"sample": sample, "input_path": input_path, "ctx": ctx, "candidates": cands,
            "scale_idx": -1, "outstanding": 0, "any_ok": False, "die_scale_used": None}


def _candidate_record(sample: str, cand: dict) -> dict:
    """The ``records.jsonl`` line of one candidate (no tensors)."""
    keep = ("uid", "model", "cand", "ok", "die_scale", "time_s", "attempts", "post_hpwl",
            "post_area", "post_overlap_percent", "post_containment_pct",
            "post_n_overlapping_blocks", "error")
    return {"sample": sample, **{k: cand[k] for k in keep}}


def run_legalization(sample_sets: list, die_scales: list, legalizer_config: dict,
                     out_root: str, n_workers: int, records_path: str) -> dict:
    """Run the die-size search of every sample set (module docstring, step 2),
    ``n_workers`` solves at a time (inline for one worker). Returns
    ``{sample_dir: {"die_scale_used", "candidates": [record, ...]}}``, the records
    in pool order, and appends every candidate's record to ``records.jsonl`` when
    its set finishes. A successful candidate's layout is saved as
    ``cand_XXXXX_legalized_label.pth``.

    Sets are independent, so the solves of several sets share the pool: a set
    waiting on its last solves of one scale never leaves workers idle.

    A worker killed from outside (typically by the out-of-memory killer) breaks
    the whole process pool. The solves in flight at that moment are retried in a
    fresh pool with half the workers; one that has broken the pool three times
    is recorded as a failed attempt (``WORKER_DIED``)."""
    results = {}
    set_iter = iter(sample_sets)
    ready = deque()            # solves whose set has reached their die scale
    n_ok = n_solves = 0
    # Redirected to a file, a 1 s progress bar writes thousands of lines.
    interval = 1.0 if sys.stderr.isatty() else 30.0
    with open(records_path, "w") as rf, \
            tqdm(total=len(sample_sets), desc="Legalizing", unit="sample",
                 mininterval=interval) as bar:

        def close(sset: dict) -> None:
            """The set's search is over: write its candidates' records."""
            recs = []
            for cand in sset["candidates"]:
                if not cand["ok"]:
                    cand["error"] = cand["error"] or "no feasible die size"
                rec = _candidate_record(sset["sample"], cand)
                rf.write(json.dumps(to_json_safe(rec)) + "\n")
                recs.append(rec)
            rf.flush()
            results[sset["sample"]] = {"die_scale_used": sset["die_scale_used"],
                                       "candidates": recs}
            bar.update(1)

        def advance(sset: dict) -> None:
            """Move the set to its next die scale and queue that scale's solves;
            close the set when no scale is left."""
            while True:
                sset["scale_idx"] += 1
                if sset["scale_idx"] >= len(die_scales):
                    close(sset)
                    return
                die_scale = die_scales[sset["scale_idx"]]
                jobs = []
                for cand in sset["candidates"]:
                    # Die size only (no file written): the skip check needs it
                    # before the solve is queued, and computing it is a bbox pass.
                    die_wh = fpef_die_size(sset["ctx"], cand["polys"], die_scale)
                    # Reaching this scale means every earlier attempt failed, so
                    # an identical (pin-frame-capped) die is a guaranteed repeat
                    # failure.
                    if cand["last_die_wh"] == die_wh:
                        cand["attempts"].append({"die_scale": die_scale, "ok": False,
                                                 "skipped": True, "error": SKIPPED,
                                                 "time_s": 0.0})
                        continue
                    cand["last_die_wh"] = die_wh
                    jobs.append({
                        "set": sset, "cand": cand, "die_wh": die_wh,
                        "key": (sset["sample"], cand["uid"], sset["scale_idx"]),
                        "payload": {"input_path": sset["input_path"],
                                    "label_path": cand["label_path"],
                                    "die_scale": die_scale,
                                    "legalizer_config": legalizer_config},
                    })
                if jobs:
                    sset["outstanding"] = len(jobs)
                    ready.extend(jobs)
                    return
                # Every candidate skipped this scale: nothing legalized here.

        def finish(job: dict, leg: dict) -> None:
            """Record one solve; once the set's last solve of the scale is back,
            stop the set if any candidate legalized, else go to the next scale."""
            nonlocal n_ok, n_solves
            sset, cand = job["set"], job["cand"]
            die_scale = job["payload"]["die_scale"]
            attempt = {"die_scale": die_scale, "ok": False, "error": leg["error"],
                       "time_s": leg["time_s"]}
            cand["time_s"] += leg["time_s"]
            if leg["ok"]:
                lpolys = placements_to_polygons(leg["placements"], len(cand["polys"]))
                os.makedirs(os.path.dirname(cand["out_path"]), exist_ok=True)
                torch.save([[cand["label_metrics"], torch.stack(lpolys)]], cand["out_path"])
                attempt["ok"] = True
                cand.update(ok=True, post_hpwl=float(leg["hpwl_tool"]), die_scale=die_scale,
                            **_legalized_metrics(lpolys, *job["die_wh"]))
                sset["any_ok"] = True
                n_ok += 1
            cand["error"] = cand["error"] or attempt["error"]
            cand["attempts"].append(attempt)
            n_solves += 1
            bar.set_postfix(solves=n_solves, legalized=n_ok, refresh=False)

            sset["outstanding"] -= 1
            if sset["outstanding"] == 0:
                if sset["any_ok"]:
                    # Smallest feasible die found: no larger die for ANY candidate.
                    sset["die_scale_used"] = die_scale
                    close(sset)
                else:
                    advance(sset)

        def next_job():
            """The next queued solve, opening the next sample set when none is."""
            while not ready:
                spec = next(set_iter, None)
                if spec is None:
                    return None
                advance(open_sample_set(*spec, out_root))
            return ready.popleft()

        if n_workers <= 1:
            while (job := next_job()) is not None:
                finish(job, legalize_attempt(job["payload"]))
            return results

        retry, tries = [], {}

        def requeue(job: dict) -> None:
            tries[job["key"]] = tries.get(job["key"], 0) + 1
            if tries[job["key"]] >= 3:
                finish(job, {"ok": False, "error": WORKER_DIED, "time_s": 0.0,
                             "placements": None, "hpwl_tool": None})
            else:
                retry.append(job)

        while True:
            broken = False
            with ProcessPoolExecutor(max_workers=n_workers, initializer=_pool_init) as ex:
                pending = {}                            # future -> job

                def fill() -> bool:
                    """Keep a 2x window of solves in flight. False when the pool
                    is broken (submit raises once a worker has died)."""
                    while len(pending) < 2 * n_workers:
                        job = retry.pop() if retry else next_job()
                        if job is None:
                            return True
                        try:
                            pending[ex.submit(legalize_attempt, job["payload"])] = job
                        except BrokenProcessPool:
                            retry.append(job)           # never ran: not counted as a try
                            return False
                    return True

                broken = not fill()
                while pending and not broken:
                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        job = pending.pop(fut)
                        try:
                            leg = fut.result()
                        except BrokenProcessPool:
                            broken = True
                            requeue(job)
                            continue
                        finish(job, leg)
                    if not broken:
                        broken = not fill()
                if broken:                              # the pool is gone: retry what it held
                    for job in pending.values():
                        requeue(job)
                    pending.clear()
            if not broken:
                break
            n_workers = max(1, n_workers // 2)
            print(f"\n  [warn] a legalizer worker was killed (most likely out of memory); "
                  f"retrying its solves with {n_workers} worker(s)", flush=True)
    return results


# --------------------------------------------------------------------------- #
# Scoring (parent process, after every candidate is legalized)
# --------------------------------------------------------------------------- #
def candidate_sort_key(cand: dict, select_best_by: str):
    """Same ordering as ``FlowFloor_inference.candidate_sort_key``, lower is better."""
    if select_best_by == "score":
        return (cand["score"],)
    if select_best_by == "hpwl":
        return (cand["post"]["hpwl"],)
    return (100.0 * cand["post"]["violations"]["overlap"], cand["post"]["hpwl"])


def _check_same_sample(input_path: str, prep: dict, where: str) -> None:
    """The saved input must be the dataset sample it claims to be (a wrong
    ``dataset.test_path`` would otherwise score against another circuit)."""
    saved = _prep_from_input(input_path)
    for key in ("area_target", "pins_pos"):
        a, b = saved[key], prep[key]
        if a.shape != b.shape or not torch.allclose(a.float(), b.float()):
            raise ValueError(f"{where}: saved input.pth does not match the dataset sample "
                             f"({key} differs) — is dataset.test_path the partition the "
                             "inference run used?")


def score_sample(sample: str, result: dict, prep: dict, out_root: str, raw_record,
                 select_best_by: str, selection_weights: dict) -> dict:
    """The ``metrics.json`` record of one sample set: every pooled candidate's
    outcome, and for the legalized candidate selected over the set FloorSet's
    ``estimate_cost`` plus the extra layout metrics.

    Only the candidates that legalized (all at the set's ``die_scale_used``)
    enter selection; the pool-relative scores are computed over them."""
    idx = int(sample[len("sample_"):])
    cands = []
    for r in result["candidates"]:                      # pool order
        c = {"uid": r["uid"], "model": r["model"], "candidate": int(r["cand"]), "ok": r["ok"],
             "die_scale": r["die_scale"], "time_s": r["time_s"], "attempts": r["attempts"],
             "error": r["error"]}
        if r["ok"]:
            _, polys = _load_label(os.path.join(out_root, r["model"], sample,
                                                f"cand_{r['cand']}_legalized_label.pth"))
            c["polys"] = polys
            c["post"] = candidate_eval(polys, prep)
        cands.append(c)

    legal = [c for c in cands if c["ok"]]
    for c, s in zip(legal, select_scores([c["post"] for c in legal], selection_weights)):
        c["score"] = s
    models = list(dict.fromkeys(c["model"] for c in cands))
    record = {"sample_index": idx, "models": models, "select_best_by": select_best_by,
              "die_scale_used": result["die_scale_used"],
              "n_candidates": len(cands), "n_legalized": len(legal),
              "by_model": {m: {"n_candidates": sum(1 for c in cands if c["model"] == m),
                               "n_legalized": sum(1 for c in legal if c["model"] == m)}
                           for m in models},
              "legalization_time_s": float(sum(c["time_s"] for c in cands))}
    best = min(legal, key=lambda c: candidate_sort_key(c, select_best_by)) if legal else None
    if best is not None:
        cost = estimate_cost(best["polys"], prep["area_target"], prep["b2b_connectivity"],
                             prep["p2b_connectivity"], prep["pins_pos"],
                             prep["placement_constraints"], prep["fp_sol"], prep["metrics"])
        add_layout_metrics(cost, best["polys"], prep)
        # model / best_candidate: the model that produced the selected candidate
        # and its index within that model.
        record = {**cost, **record, "model": best["model"],
                  "best_candidate": best["candidate"], "die_scale": best["die_scale"],
                  "post_abs": best["post"], "baseline_abs": baseline_values(prep)}
    record["candidates"] = [
        {k: v for k, v in c.items() if k != "polys"} | {"selected": c is best} for c in cands]
    if raw_record is not None:
        record["raw"] = {k: v for k, v in raw_record.items() if k != "candidates"}
    return {"record": record, "best_polys": best["polys"] if best else None}


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def _median(values):
    vals = [float(v) for v in values if v is not None]
    return summary_stats(vals).get("median", float("nan"))


def selection_section(records: list, models: list) -> tuple:
    """Report block: counts, the die scale each set stopped at, which model
    supplied the selected legalized candidate, and raw vs legalized medians of
    the selected candidate (raw = the inference run's own selection)."""
    scored = [r for r in records if "post_abs" in r]
    n_cands = sum(r["n_candidates"] for r in records)
    n_leg = sum(r["n_legalized"] for r in records)
    stops = {}
    for r in records:
        stops[r["die_scale_used"]] = stops.get(r["die_scale_used"], 0) + 1
    stop_line = ", ".join(f"{'none' if k is None else f'{k:g}'}: {v}"
                          for k, v in sorted(stops.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)))
    wins = ", ".join(f"{m} {sum(1 for r in scored if r['model'] == m)}/{len(scored)}"
                     for m in models)
    lines = [f"  samples with a legalized candidate: {len(scored)} of {len(records)}",
             f"  candidates legalized: {n_leg} of {n_cands}",
             f"  die scale the set stopped at (samples): {stop_line}",
             f"  selected legalized candidate per model (samples won): {wins}", "",
             "  selected candidate, median over samples:     raw        legalized"]
    rows = (("overlap %", lambda a: 100.0 * a["violations"]["overlap"]),
            ("HPWL (b2b + p2b)", lambda a: a["hpwl"]),
            ("bbox area", lambda a: a["area"]))
    for label, fn in rows:
        raw = _median([fn(r["raw"]["pre_abs"]) for r in scored
                       if "pre_abs" in (r.get("raw") or {})])
        leg = _median([fn(r["post_abs"]) for r in scored])
        lines.append(f"    {label:<40}{raw:>10.4g} {leg:>14.4g}")
    if not any("raw" in r for r in scored):
        lines.append("    (raw: n/a — input_run_dir is not an inference run directory)")
    return ("SELECTION (models pooled per sample)", lines)


def main():
    print("=" * 64)
    print("FlowFloor Legalize (FloorSet-Lite) — Parallel CPU Legalization")
    print("=" * 64)

    default_config = str(REPO_ROOT / "configs" / "FlowFloor_legalize.yml")
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else default_config)
    legalizer_config = dict(config.get("legalizer", {}) or {})
    viz_config = config.get("visualization", {}) or {}

    # ---- Validate up front ----------------------------------------------------
    missing = [m for m in LEGALIZER_DEPS if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit(f"Legalization needs {', '.join(missing)}: "
                         "pip install -r requirements-legalizer.txt")
    select_best_by = str(config.get("select_best_by", "score")).lower()
    if select_best_by not in SELECT_BEST_BY_CHOICES:
        raise SystemExit(f"select_best_by must be one of {SELECT_BEST_BY_CHOICES}, "
                         f"got {select_best_by!r}")
    selection_weights = selection_weights_from_config(config.get("selection"))

    input_dir = config.get("input_run_dir")
    if not input_dir:
        raise SystemExit("config['input_run_dir'] is not set — nothing to legalize.")
    input_dir = resolve_path(input_dir)
    # A run directory holds its candidates under saved_layouts/; a bare layouts
    # tree may be given instead.
    layouts_root = os.path.join(input_dir, "saved_layouts")
    combos = find_combinations(layouts_root)
    if not combos:
        layouts_root = input_dir
        combos = find_combinations(input_dir)
    if not combos:
        raise SystemExit(f"No saved candidates (no input.pth) under {input_dir}. "
                         "Run FlowFloor_inference.py with save_results: true first.")
    # The inference run directory, whose sample_XXXX/metrics.json hold the raw
    # selection; absent when only a bare saved_layouts tree was given.
    run_dir = (os.path.dirname(layouts_root)
               if os.path.basename(layouts_root) == "saved_layouts" else None)
    # The inference run's model order (its config order, kept by summary.json),
    # so each sample's pool is built in the order inference built it.
    model_order = []
    if run_dir and os.path.isfile(os.path.join(run_dir, "summary.json")):
        with open(os.path.join(run_dir, "summary.json")) as f:
            model_order = list(json.load(f)["models"])

    test_path = resolve_path((config.get("dataset", {}) or {}).get("test_path",
                                                                   "data/LiteTensorDataTest"))
    if not os.path.isdir(test_path):
        raise SystemExit(f"config['dataset']['test_path'] is not a directory: {test_path}")

    filter_config = config.get("filter", {}) or {}
    models = normalize_filter(filter_config.get("models"))
    samples = normalize_filter(filter_config.get("samples"), sample=True)

    n_die_scales = max(1, int(legalizer_config.get("n_die_scales", 5)))
    die_scales = [1.0] if n_die_scales == 1 else \
        [float(s) for s in np.linspace(0.0, 1.0, n_die_scales)]
    cpus = os.cpu_count() or 1
    n_workers = int(legalizer_config.get("n_workers") or
                    default_workers(float(legalizer_config.get("mem_per_worker_gb", 3.0))))
    n_workers = max(1, min(n_workers, cpus))

    # models / samples (when non-empty) filter on the first / last path component.
    combos = [(rel, inp) for rel, inp in combos
              if (not models or Path(rel).parts[0] in models)
              and (not samples or Path(rel).parts[-1] in samples)]
    bad = [rel for rel, _ in combos
           if len(Path(rel).parts) != 2 or not Path(rel).parts[1].startswith("sample_")]
    if bad:
        raise SystemExit(f"Expected <model>/sample_XXXX directories under {layouts_root}; "
                         f"got {bad[:3]}")
    sample_sets = find_sample_sets(layouts_root, combos, model_order)
    if not sample_sets:
        raise SystemExit(f"No candidates to legalize under {layouts_root} "
                         "(the filter matched no model or sample).")
    # Every model's input.pth of a sample must be the same circuit: the set is
    # legalized against one shared context.
    for sample, members in sample_sets:
        first = _prep_from_input(members[0][1])
        for model, input_path, _ in members[1:]:
            other = _prep_from_input(input_path)
            if not all(torch.equal(first[k], other[k]) for k in first):
                raise SystemExit(f"{model}/{sample}: input.pth differs from "
                                 f"{members[0][0]}/{sample}; they cannot be pooled.")
    set_models = list(dict.fromkeys(m for _, members in sample_sets for m, _, _ in members))
    n_cands = sum(len(labels) for _, members in sample_sets for _, _, labels in members)

    output_dir = make_run_dir(resolve_path(config.get("output_dir", "outputs/FlowFloor_legalize")))
    out_root = os.path.join(output_dir, "legalized_layouts")

    print(f"\nInput layouts: {layouts_root}")
    print(f"Output directory: {output_dir}\n")
    print(f"Samples: {len(sample_sets)}  |  models pooled per sample: {', '.join(set_models)}"
          f"  |  candidates: {n_cands}")
    if models or samples:
        print(f"Filter: models={sorted(models) or 'all'}, samples={sorted(samples) or 'all'}")
    print(f"Die-size search per sample: {n_die_scales} scale(s) "
          f"({'pin frame only' if n_die_scales == 1 else 'ascending block bbox -> pin frame'}), "
          "stopping at the first scale where any candidate of the sample legalizes")
    print(f"Workers: {n_workers} of {cpus} CPU(s)\n")

    # ---- Legalize -------------------------------------------------------------
    t0 = time.time()
    results = run_legalization(sample_sets, die_scales, legalizer_config, out_root,
                               n_workers, os.path.join(output_dir, "records.jsonl"))
    wall = time.time() - t0
    cand_recs = [r for res in results.values() for r in res["candidates"]]
    n_ok = sum(r["ok"] for r in cand_recs)
    n_solved = sum(1 for r in cand_recs for a in r["attempts"] if not a.get("skipped"))
    print(f"\nLegalized {n_ok}/{len(cand_recs)} candidates ({n_solved} solves) "
          f"in {wall / 60.0:.1f} min. Scoring ...")

    # ---- Score ----------------------------------------------------------------
    dataset = FloorplanDatasetLiteTest(test_path)
    records = []
    for sample, members in tqdm(sample_sets, desc="Scoring"):
        idx = int(sample[len("sample_"):])
        prep = prepare_test_sample(dataset[idx])
        # The set's input.pth files were checked identical up front.
        model, input_path, _ = members[0]
        _check_same_sample(input_path, prep, f"{model}/{sample}")
        raw_path = os.path.join(run_dir, sample, "metrics.json") if run_dir else None
        raw_record = None
        if raw_path and os.path.isfile(raw_path):
            with open(raw_path) as f:
                raw_record = json.load(f)
        out = score_sample(sample, results[sample], prep, out_root, raw_record,
                           select_best_by, selection_weights)
        out_dir = os.path.join(output_dir, sample)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "metrics.json"), "w") as f:
            json.dump(to_json_safe(out["record"]), f, indent=4)
        if viz_config.get("enabled", False) and out["best_polys"] is not None:
            try:
                visualize_lite(out["best_polys"], prep["b2b_connectivity"],
                               prep["p2b_connectivity"], prep["pins_pos"],
                               prep["placement_constraints"], out_dir, "legalized", idx)
            except Exception as exc:  # a failed figure shouldn't abort the run
                print(f"  [warn] Layout_{idx}_legalized.png failed: {exc}")
        records.append(out["record"])

    # Samples where nothing legalized have no selected candidate and stay out of
    # the aggregate.
    scored = [r for r in records if "post_abs" in r]
    with open(os.path.join(output_dir, "all_metrics.json"), "w") as f:
        json.dump([to_json_safe(r) for r in records], f, indent=4)
    if scored:
        aggregate_and_save_test_metrics(scored, output_dir, extra={
            "legalization_time_s_per_sample": summary_stats(
                [r["legalization_time_s"] for r in scored])})

    die_scale_used = {}
    for r in records:
        key = "none" if r["die_scale_used"] is None else f"{r['die_scale_used']:g}"
        die_scale_used[key] = die_scale_used.get(key, 0) + 1
    summary = {
        "input_layouts": layouts_root,
        "models": set_models,
        "samples": len(records), "samples_legalized": len(scored),
        "candidates": len(cand_recs), "candidates_legalized": n_ok,
        "solves": n_solved,
        "die_scale_used": die_scale_used,
        "selected_wins": {m: sum(1 for r in scored if r["model"] == m) for m in set_models},
        "wall_time_min": wall / 60.0,
        # Per candidate, summed over its attempts.
        "solve_time_s": {
            "legalized": summary_stats([r["time_s"] for r in cand_recs if r["ok"]]),
            "not_legalized": summary_stats([r["time_s"] for r in cand_recs if not r["ok"]]),
        },
    }
    with open(os.path.join(output_dir, "summary.json"), "w") as f:
        json.dump(to_json_safe(summary), f, indent=2)

    def _fmt_time(s):
        return f"median {s['median']:.2f} | mean {s['mean']:.2f} | max {s['max']:.2f}" if s else "n/a"

    report = write_run_report(
        os.path.join(output_dir, "legalization_report.txt"),
        "FlowFloor Legalize (FloorSet-Lite) — Legalization Report", {
            "Input layouts": layouts_root,
            "Filter: models": ", ".join(sorted(models)) if models else "all",
            "Filter: samples": ", ".join(sorted(samples)) if samples else "all",
            "Models pooled per sample": ", ".join(set_models),
            "Samples": len(records),
            "Candidates legalized": f"{n_ok} of {len(cand_recs)} ({n_solved} solves)",
            "Selection": select_best_by,
            "Die-size search": (f"{n_die_scales} scales per sample, ascending block bbox -> "
                                "pin frame; the sample stops at the first scale where any "
                                "of its candidates legalizes, and only those count"
                                if n_die_scales > 1 else "pin frame only"),
            "Workers": n_workers,
            "Solve time per candidate, legalized (s)": _fmt_time(summary["solve_time_s"]["legalized"]),
            "Solve time per candidate, not legalized (s)":
                _fmt_time(summary["solve_time_s"]["not_legalized"]),
            "Wall time (min)": round(wall / 60.0, 2),
        }, config,
        sections=[selection_section(records, set_models)])
    print(f"\nSaved: {report}")
    print("\n" + "=" * 64)
    print("Done. All outputs saved to:")
    print(f"  {output_dir}")
    print("=" * 64)


if __name__ == "__main__":
    main()

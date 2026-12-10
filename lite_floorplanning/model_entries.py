"""
Model entries shared by the sampling entrypoints (``FlowFloor_inference.py``,
``FlowFloor_curvature.py``, ``FlowFloor_diversity.py``).

A config's ``models:`` list names what to sample from. Each item is either a
plain checkpoint ``{name, checkpoint_path}`` or an ``ensemble`` of >= 2
checkpoints combined per step (greedy) or by weighted velocity average (avg).
This module turns that list into live models (every unique checkpoint loaded
once and shared) and draws one entry's seeded candidate pool for one sample.
"""

import os
import time
from pathlib import Path
from typing import Optional

from .dataset import FloorplanDatasetLiteTest
from .geometry_utils import BASE_NOISE_MODES
from .guidance import guidance_inputs_from_prep
from .inference_utils import (
    build_model,
    checkpoint_base_noise_mode,
    load_checkpoint,
    model_dir_name,
    resolve_path,
    seed_everything,
)
from .models import EnsembleFlowModel
from .sampling import sample_floorplan_batch


# --------------------------------------------------------------------------- #
# Config schema: models list with plain and ensemble entries
# --------------------------------------------------------------------------- #
def resolve_model_entries(config: dict) -> list:
    """Normalize the config's ``models:`` list into entry dicts
    ``{name, kind: "single"|"ensemble", checkpoint_path, ensemble,
    base_noise_mode_override}``. Relative checkpoint paths resolve against the
    repository root.

    Each list item is ``{name?, checkpoint_path}`` or
    ``{name?, ensemble: {checkpoint_paths (>=2), mode: greedy|avg, weights?,
    schedule: {exponent}?}}``.

    Any item may also carry ``base_noise: {mode: informative|uniform|gaussian}``
    to force the base distribution x_0 is drawn from, overriding what the
    checkpoint records. Leave it unset for normal runs; set it only for a
    deliberate cross-prior probe.
    """
    raw_entries = config.get("models")
    if not raw_entries:
        raise ValueError("config needs a non-empty 'models:' list")

    taken = set()
    entries = []
    for i, entry in enumerate(raw_entries):
        ens_config = entry.get("ensemble")
        ckpt = entry.get("checkpoint_path")
        if ens_config and ckpt:
            raise ValueError(f"config['models'][{i}]: give checkpoint_path OR ensemble, not both")
        if not ens_config and not ckpt:
            raise ValueError(f"config['models'][{i}] has no checkpoint_path (nor an ensemble)")

        ensemble = None
        if ens_config:
            paths = [resolve_path(p) for p in (ens_config.get("checkpoint_paths") or [])]
            if len(paths) < 2:
                raise ValueError(f"config['models'][{i}]: ensemble.checkpoint_paths "
                                 f"needs >= 2 paths, got {len(paths)}")
            mode = str(ens_config.get("mode", "greedy"))
            if mode not in ("greedy", "avg"):
                raise ValueError(f"config['models'][{i}]: ensemble.mode must be "
                                 f"'greedy' or 'avg', got {mode!r}")
            weights = ens_config.get("weights")
            if weights is not None and len(weights) != len(paths):
                raise ValueError(f"config['models'][{i}]: ensemble.weights must match "
                                 "checkpoint_paths 1:1")
            ensemble = {
                "checkpoint_paths": paths,
                "mode": mode,
                "weights": [float(w) for w in weights] if weights else None,
                "schedule_exponent": float((ens_config.get("schedule") or {}).get("exponent", 1.0)),
            }

        bn_override = (entry.get("base_noise") or {}).get("mode")
        if bn_override is not None:
            bn_override = str(bn_override)
            if bn_override not in BASE_NOISE_MODES:
                raise ValueError(f"config['models'][{i}]: base_noise.mode must be one "
                                 f"of {BASE_NOISE_MODES}, got {bn_override!r}")

        entries.append({
            "name": model_dir_name(entry, i, taken),
            "kind": "ensemble" if ensemble else "single",
            "checkpoint_path": resolve_path(ckpt) if ckpt else None,
            "ensemble": ensemble,
            "base_noise_mode_override": bn_override,
        })
    return entries


def load_models_and_test_set(config: dict, indices_key: str, indices_default,
                             test_path_default: Optional[str]) -> tuple:
    """The config's model entries, the FloorSet-Lite test partition and the
    selected sample indices, ``(entries, dataset, sample_indices)``, checked
    before anything is built: exits with a readable message when a checkpoint
    or the test data is missing, or the sample selection is bad.

    ``indices_key`` is the dotted config key of the sample selection
    (``generation.sample_indices`` for inference, ``dataset.sample_indices`` for
    the flow analyses), read with ``indices_default`` when absent.
    """
    entries = resolve_model_entries(config)
    paths = []
    for entry in entries:
        paths += entry["ensemble"]["checkpoint_paths"] if entry["ensemble"] else [entry["checkpoint_path"]]
    missing = sorted({path for path in paths if not os.path.isfile(path)})
    if missing:
        raise SystemExit("checkpoint(s) not found:\n  " + "\n  ".join(missing)
                         + "\nDownload the released model as described in README.md, 'Pretrained models'.")

    test_path = (config.get("dataset") or {}).get("test_path", test_path_default)
    if not test_path:
        raise SystemExit("config['dataset']['test_path'] is not set.")
    test_path = resolve_path(test_path)
    if not os.path.isdir(test_path):
        raise SystemExit(f"config['dataset']['test_path'] is not a directory: {test_path}\n"
                         "Download the FloorSet-Lite test partition as described in README.md, 'Data'.")
    dataset = FloorplanDatasetLiteTest(test_path)
    if len(dataset) == 0:
        raise SystemExit(
            f"No FloorSet-Lite test samples found under {test_path} — expected "
            "config_<i>/litedata_<j>.pth and config_<i>/litelabel_<j>.pth files."
        )
    section, key = indices_key.split(".")
    spec = (config.get(section) or {}).get(key, indices_default)
    return entries, dataset, parse_sample_indices(spec, len(dataset), indices_key)


# --------------------------------------------------------------------------- #
# Model provisioning: every unique checkpoint built/loaded once, shared
# --------------------------------------------------------------------------- #
def build_entry_models(entries: list, shared_model_config: dict, device: str):
    """Attach a live model to every entry: each unique checkpoint is built and
    loaded exactly once (``cache: {path: model}``) and shared by reference —
    ensemble members alias the plain entries' instances, so memory cost is one
    model per unique checkpoint. Also attaches ``record_checkpoint_path`` (the
    records field), ``base_noise_mode`` (the prior x_0 is drawn from) and
    ``info`` (for the report's MODELS block).

    ``base_noise_mode`` comes from the checkpoint unless the entry overrides it;
    an override that disagrees with the checkpoint is announced, since sampling
    a model from a prior it was not trained on is not a like-for-like run.

    Returns ``(entries, cache)``; entries are mutated in place.
    """
    cache, ckpt_infos = {}, {}

    def _get(path: str):
        if path not in cache:
            model = build_model(shared_model_config, device)
            ckpt = load_checkpoint(model, path, device)
            cache[path] = model
            ckpt_infos[path] = {"checkpoint_path": path,
                                "checkpoint_epoch": ckpt.get("epoch"),
                                "best_val_loss": ckpt.get("best_val_loss"),
                                "base_noise_mode": checkpoint_base_noise_mode(ckpt)}
        return cache[path]

    def _resolve_base_noise(entry, ckpt_modes):
        """Entry override wins; otherwise the checkpoint's own mode. Ensemble
        members must agree unless an override settles it."""
        override = entry["base_noise_mode_override"]
        distinct = sorted(set(ckpt_modes))
        if override is None:
            if len(distinct) > 1:
                raise ValueError(
                    f"model entry {entry['name']!r}: ensemble members were trained "
                    f"from different base distributions ({', '.join(distinct)}); set "
                    f"base_noise.mode on the entry to pick one explicitly")
            return distinct[0]
        if distinct != [override]:
            print(f"  [warn] model entry {entry['name']!r}: sampling from the "
                  f"{override!r} base distribution, but the checkpoint(s) were "
                  f"trained from {', '.join(distinct)}.", flush=True)
        return override

    for entry in entries:
        if entry["kind"] == "single":
            path = entry["checkpoint_path"]
            entry["model"] = _get(path)
            entry["record_checkpoint_path"] = path
            entry["base_noise_mode"] = _resolve_base_noise(entry, [ckpt_infos[path]["base_noise_mode"]])
            entry["info"] = {**ckpt_infos[path], "base_noise_mode": entry["base_noise_mode"]}
            continue

        ens = entry["ensemble"]
        paths = ens["checkpoint_paths"]
        members = [_get(p) for p in paths]
        # Labels for the pick stats: the file stem (checkpoints/flow2_hpwl.pt ->
        # flow2_hpwl), or the run directory when the stems repeat (every training
        # run writes best_checkpoint.pt). Kept unique.
        stems = [Path(p).stem for p in paths]
        use_stem = len(set(stems)) == len(stems)
        member_names, seen = [], set()
        for k, p in enumerate(paths):
            name = (Path(p).stem if use_stem else Path(p).parent.name) or f"member_{k}"
            if name in seen:
                name = f"{name}#{k}"
            seen.add(name)
            member_names.append(name)
        entry["model"] = EnsembleFlowModel(
            members, member_names, mode=ens["mode"], weights=ens["weights"],
            schedule_exponent=ens["schedule_exponent"])
        entry["record_checkpoint_path"] = " + ".join(paths)
        entry["base_noise_mode"] = _resolve_base_noise(
            entry, [ckpt_infos[p]["base_noise_mode"] for p in paths])
        entry["info"] = {
            "kind": f"ensemble ({ens['mode']})",
            "base_noise_mode": entry["base_noise_mode"],
            "members": " + ".join(member_names),
            "member_epochs": ", ".join(str(ckpt_infos[p]["checkpoint_epoch"]) for p in paths),
            **({"schedule_exponent": ens["schedule_exponent"]} if ens["mode"] == "greedy"
               else {"weights": ens["weights"] or "uniform"}),
        }
    return entries, cache


# --------------------------------------------------------------------------- #
# The per-entry candidate pool
# --------------------------------------------------------------------------- #
def sample_candidates(entry: dict, prep: dict, sampling_config: dict, device: str,
                      seed: int, keep_trajectory: bool = True,
                      n_steps: Optional[int] = None) -> tuple:
    """Draw one model entry's ``sampling.n_candidates`` for one prepared sample.

    The pool is re-seeded with ``seed`` first, so candidate k is reproducible and
    starts from the same base noise for every model entry (and for every
    ``n_steps``). Candidates share every conditioning input and differ only in
    their base noise, so they are integrated as one batch;
    ``sampling.candidate_batch_size`` splits the pool into chunks when memory is
    tight (RNG-neutral: the noise is drawn one candidate at a time either way).
    Greedy ensembles, whose per-step pick scores a single layout, fall back to
    one candidate at a time automatically.

    ``sampling.guidance`` with a non-zero ``sampling.guidance_scale`` steers every
    solver evaluation (see ``guidance.py``); it draws no random numbers, so the
    pool stays paired with an unguided run.

    ``keep_trajectory=False`` keeps only x_0 and x_1 of each candidate.
    ``n_steps`` overrides ``sampling.n_steps`` (the curvature step sweep).

    Returns ``(trajectories, time_steps, candidate_times, ensemble_picks)``:
    one list of ``(n_blocks, 4)`` layouts per candidate (``n_steps + 1`` long,
    or 2 without ``keep_trajectory``), and each candidate's share of the
    wall-clock sampling time.
    """
    model = entry["model"]
    n_candidates = max(1, int(sampling_config.get("n_candidates", 1)))
    guidance = sampling_config.get("guidance")
    guidance_scale = float(sampling_config.get("guidance_scale", 0.0))
    guided = bool(guidance) and guidance_scale != 0.0

    seed_everything(seed)
    # Ensemble models score their per-step greedy picks against the bound
    # sample's connectivity. Bound once per pool, so the pick record spans all
    # K candidates and pop_pick_stats()'s "n_steps" reads K * n_steps.
    if hasattr(model, "set_sample_context"):
        model.set_sample_context(prep, device)

    if model.supports_batched_sampling:
        chunk = int(sampling_config.get("candidate_batch_size") or n_candidates)
        chunk = max(1, min(chunk, n_candidates))
    else:
        chunk = 1

    trajectories, candidate_times, time_steps = [], [], None
    while len(trajectories) < n_candidates:
        n_draws = min(chunk, n_candidates - len(trajectories))
        t0 = time.perf_counter()
        trajectory, time_steps = sample_floorplan_batch(
            model,
            prep["adj"],
            num_blocks=prep["n_valid"],
            n_draws=n_draws,
            n_steps=int(n_steps if n_steps is not None else sampling_config.get("n_steps", 50)),
            device=device,
            block_features=prep["block_features"],
            rects_gt=prep["rects_gt"],
            placement_constraints=prep["placement_constraints"],
            solver=str(sampling_config.get("solver", "midpoint")),
            cfg_scale=float(sampling_config.get("cfg_scale", 0.0)),
            base_noise_mode=entry["base_noise_mode"],
            keep_trajectory=keep_trajectory,
            guidance=guidance,
            guidance_scale=guidance_scale,
            guidance_inputs=guidance_inputs_from_prep(prep) if guided else None,
        )
        # One wall-clock figure covers the whole chunk; charge each candidate its
        # share (a throughput figure, comparable across chunk sizes).
        candidate_times.extend([(time.perf_counter() - t0) / n_draws] * n_draws)
        trajectories.extend([step[j] for step in trajectory] for j in range(n_draws))

    ensemble_picks = model.pop_pick_stats() if hasattr(model, "pop_pick_stats") else None
    return trajectories, time_steps, candidate_times, ensemble_picks


def parse_sample_indices(spec, n_test: int, key: str) -> list:
    """A config's sample selection -> a sorted-as-given, de-duplicated index list.

    ``spec`` is ``"all"`` (every test sample) or a list of indices into the test
    partition. Raises SystemExit with a readable message on an empty or
    out-of-range selection; ``key`` names the config key in that message.
    """
    if isinstance(spec, str):
        if spec.strip().lower() != "all":
            raise SystemExit(f"config['{key}'] must be 'all' or a list of indices, got {spec!r}")
        return list(range(n_test))
    indices = list(dict.fromkeys(int(i) for i in (spec or [])))
    if not indices:
        raise SystemExit(f"config['{key}'] is empty — nothing to do.")
    bad = [i for i in indices if i < 0 or i >= n_test]
    if bad:
        raise SystemExit(f"config['{key}'] out of range for a {n_test}-sample test set: {bad}")
    return indices

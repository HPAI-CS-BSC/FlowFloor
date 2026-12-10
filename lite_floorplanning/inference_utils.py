"""
Shared plumbing for the entrypoints: config loading and path resolution, model
construction / checkpoint loading, the base-noise mode a checkpoint was trained
with, JSON-safe serialization, run-directory naming, model-entry naming,
seeding, aggregation stats, CSV writing, and the run report.
"""

import csv
import os
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .models import FloorplanFlowModel

REPO_ROOT = Path(__file__).parent.parent.resolve()


def resolve_path(path) -> str:
    """Relative config paths resolve against the repository root."""
    p = Path(str(path)).expanduser()
    return str(p if p.is_absolute() else REPO_ROOT / p)


def load_config(config_path: str) -> dict:
    """The YAML config at ``config_path`` as a dict."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_model(model_config: dict, device: str) -> FloorplanFlowModel:
    """``FloorplanFlowModel`` from the ``model:`` config block, on ``device``, in
    eval mode. The architecture must match the checkpoint it will load."""
    model = FloorplanFlowModel(
        coord_dim=int(model_config.get("coord_dim", 4)),
        max_blocks=int(model_config.get("max_blocks", 120)),
        hidden_dim=int(model_config.get("hidden_dim", 256)),
        num_attention_layers=int(model_config.get("num_attention_layers", 3)),
        num_heads=int(model_config.get("num_heads", 8)),
        num_mlp_layers=int(model_config.get("num_mlp_layers", 2)),
        ffn_dim=int(model_config.get("ffn_dim", 0)),
        dropout=float(model_config.get("dropout", 0.0)),
    )
    return model.to(device).eval()


def _load_state_dict_compat(model: FloorplanFlowModel, state_dict: dict) -> None:
    """Strict load, except that a stray ``null_features`` key is tolerated: the
    CFG null token is a non-persistent buffer rebuilt in ``__init__``, but some
    early checkpoints stored it."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [k for k in unexpected if k != "null_features"]
    if missing:
        raise RuntimeError(f"Missing keys when loading checkpoint: {missing}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading checkpoint: {unexpected}")


def load_checkpoint(model: FloorplanFlowModel, checkpoint_path: str, device: str) -> dict:
    """Load weights into ``model`` from either a training checkpoint (a dict with
    ``model_state_dict``, returned for its metadata) or a bare state_dict
    (returns ``{}``)."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        _load_state_dict_compat(model, ckpt["model_state_dict"])
        return ckpt
    _load_state_dict_compat(model, ckpt)
    return {}


def checkpoint_base_noise_mode(ckpt: dict) -> str:
    """Which base distribution a checkpoint was trained from.

    Sampling a model from a prior other than its training one invalidates the
    result, so inference resolves the mode from the checkpoint rather than
    assuming. Checkpoints that do not record it (including the paper's released
    model, and bare state_dicts) were trained with "informative".
    """
    return str((ckpt.get("base_noise") or {}).get("mode", "informative"))


def to_json_safe(obj):
    """Recursively convert numpy / torch values into JSON-serializable Python."""
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if torch.is_tensor(obj):
        return obj.detach().cpu().tolist()
    return obj


def make_run_dir(base_output_dir: str) -> str:
    """``<base>_<YYYY-mm-dd_HH-MM>_<4-digit rand>`` — created and returned. The
    random suffix comes from torch's RNG, so call this BEFORE seed_everything()
    to keep run directories unique across identically seeded runs."""
    timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
    rand_str = f"{torch.randint(1000, 9999, (1,)).item()}"
    run_dir = str(base_output_dir).rstrip("/\\") + f"_{timestamp_str}_{rand_str}"
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def seed_everything(seed: int) -> None:
    """Seed torch (every device) and numpy."""
    torch.manual_seed(seed)
    np.random.seed(seed)


def sample_seed(base_seed: int, sample_idx: int) -> int:
    """Deterministic per-sample seed. Re-applied before each (model, sample)
    candidate pool, so candidate k of every model starts from the same base
    noise, and a sample's candidates do not depend on which other samples or
    models are in the run."""
    return (base_seed * 1000003 + zlib.crc32(f"sample/{sample_idx}".encode())) % (2**31)


def model_dir_name(entry: dict, index: int, taken: set) -> str:
    """Filesystem-safe unique directory name for a ``models:`` entry (falls back to
    the checkpoint's parent-directory name; ensemble entries to ``ensemble_<i>``)."""
    fallback = f"ensemble_{index}" if entry.get("ensemble") else f"model_{index}"
    raw = str(entry.get("name") or Path(str(entry.get("checkpoint_path", ""))).parent.name
              or fallback)
    safe = "".join(c if (c.isalnum() or c in "-._") else "_" for c in raw)
    name, k = safe, 2
    while name in taken:
        name = f"{safe}_{k}"
        k += 1
    taken.add(name)
    return name


def distribution_stats(values) -> dict:
    """``summary_stats`` of the finite values plus ``p10``, ``p90`` and ``count``;
    ``{}`` if there are none. Used by the analysis entrypoints' aggregates."""
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    s = summary_stats(vals)
    if vals:
        s["p10"], s["p90"] = float(np.percentile(vals, 10)), float(np.percentile(vals, 90))
        s["count"] = len(vals)
    return s


def format_stats(s: dict) -> str:
    """One report line for a ``distribution_stats`` dict."""
    if not s:
        return "n/a"
    return (f"median {s['median']:.4g} | mean {s['mean']:.4g} | "
            f"p10 {s['p10']:.4g} | p90 {s['p90']:.4g} (n={s['count']})")


def write_csv(rows: list, path: str) -> None:
    """Write a list of flat dicts (all with the same keys) as a CSV file."""
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summary_stats(arr):
    """``{mean, std, min, max, median}`` of the non-None values; ``{}`` if none."""
    arr = [a for a in arr if a is not None]
    if not arr:
        return {}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
    }


def write_run_report(report_path: str, title: str, run_info: dict, config: dict,
                     model_infos: dict = None, sections=()) -> str:
    """Single consolidated human-readable run report: banner / RUN INFO /
    MODELS (if given) / one block per (heading, lines) in ``sections`` /
    CONFIGURATION. The config dump handles nested dicts and lists of dicts
    (e.g. ``models:``)."""
    with open(report_path, "w") as f:
        f.write("=" * 64 + "\n")
        f.write(title + "\n")
        f.write("=" * 64 + "\n\n")

        f.write("RUN INFO\n" + "-" * 40 + "\n")
        for key, value in run_info.items():
            f.write(f"  - {key}: {value}\n")

        if model_infos:
            f.write("\n\nMODELS\n" + "-" * 40 + "\n")
            for name, info in model_infos.items():
                f.write(f"  {name}\n")
                for key, value in info.items():
                    f.write(f"      - {key}: {value}\n")

        for heading, lines in sections:
            f.write(f"\n\n{heading}\n" + "-" * 40 + "\n")
            f.write("\n".join(lines) + "\n")

        f.write("\n\nCONFIGURATION\n" + "-" * 40 + "\n")
        for key, value in config.items():
            if isinstance(value, dict):
                f.write(f"  - {key}:\n")
                for sub_key, sub_value in value.items():
                    f.write(f"      - {sub_key}: {sub_value}\n")
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                f.write(f"  - {key}:\n")
                for item in value:
                    f.write(f"      - {item}\n")
            else:
                f.write(f"  - {key}: {value}\n")
    return report_path

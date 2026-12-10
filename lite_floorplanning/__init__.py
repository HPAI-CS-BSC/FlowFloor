"""
lite_floorplanning — the FlowFloor package
==========================================

Flow-matching floorplanning on FloorSet-Lite. Every block is one token, a
rectangle ``(cx, cy, w, h)`` in normalized die coordinates; the model learns a
velocity field that transports a base-distribution sample ``x_0`` to a layout.

Terminology: polygon points are referred to as **vertices** (not corners).
"""

import sys as _sys
from pathlib import Path as _Path

# This package scores layouts with Intel Labs' FloorSet code, checked out as the
# FloorSet/ Git submodule, whose modules import each other flatly
# (``from utils import ...``), so FloorSet's own directory has to be importable.
# Doing it here keeps the package self-contained: `import lite_floorplanning`
# works without the caller preparing PYTHONPATH.
_REPO_ROOT = _Path(__file__).parent.parent.resolve()
if not (_REPO_ROOT / "FloorSet" / "cost.py").is_file():
    raise ImportError(
        f"FloorSet is missing: {_REPO_ROOT / 'FloorSet'} is not checked out. It is a "
        "Git submodule; clone with `git clone --recursive`, or run "
        "`git submodule update --init` in the repository."
    )
for _dir in (_REPO_ROOT, _REPO_ROOT / "FloorSet"):
    if str(_dir) not in _sys.path:
        _sys.path.insert(0, str(_dir))

from .dataset import FloorplanDatasetLite, FloorplanDatasetLiteTest, FloorplanCollate
from .models import SOLVERS
from .geometry_utils import BASE_NOISE_MODES
from .training import train_floorplan_flow
from .visualization import (
    plot_training_loss,
    animate_denoising,
    plot_filmstrip,
    plot_velocity_quiver,
    plot_center_traces,
    plot_pred_vs_gt,
    visualize_lite,
)
from .evaluation import (
    estimate_cost,
    generate_report,
    rects_to_polygons,
    aggregate_and_save_test_metrics,
    prepare_test_sample,
    add_layout_metrics,
    baseline_values,
    candidate_eval,
)
from .inference_utils import (
    load_config,
    build_model,
    to_json_safe,
    make_run_dir,
    seed_everything,
    sample_seed,
    summary_stats,
    write_run_report,
)
from .proxy_score import select_scores, selection_weights_from_config

__all__ = [
    # Dataset
    "FloorplanDatasetLite",
    "FloorplanDatasetLiteTest",
    "FloorplanCollate",
    # Models / base distribution
    "SOLVERS",
    "BASE_NOISE_MODES",
    # Training
    "train_floorplan_flow",
    "plot_training_loss",
    # Evaluation / report
    "estimate_cost",
    "generate_report",
    "rects_to_polygons",
    "aggregate_and_save_test_metrics",
    "prepare_test_sample",
    "add_layout_metrics",
    "baseline_values",
    "candidate_eval",
    # Visualization
    "animate_denoising",
    "plot_filmstrip",
    "plot_velocity_quiver",
    "plot_center_traces",
    "plot_pred_vs_gt",
    "visualize_lite",
    # Entrypoint plumbing
    "load_config",
    "build_model",
    "to_json_safe",
    "make_run_dir",
    "seed_everything",
    "sample_seed",
    "summary_stats",
    "write_run_report",
    # Proxy scoring
    "select_scores",
    "selection_weights_from_config",
]

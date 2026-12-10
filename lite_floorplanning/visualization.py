"""
All plotting for the FlowFloor package, in three parts.

1. Shared plot chrome for the analysis plots (``FlowFloor_curvature.py``,
   ``FlowFloor_diversity.py``): light mode, recessive hairlines, text in ink
   tones and never in a series colour. ``SERIES`` is a categorical palette with
   a fixed slot order; ``MODEL_SLOTS`` reorders it so the first four models stay
   distinguishable for colour-vision deficient readers even when their points
   land next to each other.

2. Training-time loss curves, written at the end of a run: two stacked panels
   (the weighted total, and each normalized component on its own) over a
   fractional-epoch x axis, so a run's per-batch logs and its one validation
   point per epoch land on the same scale.

3. Sampling diagnostics. Given a sampling trajectory (the per-integration-step
   list of (n_blocks, 4) rectangle tensors of one candidate), these render how
   the flow-matching model denoises a noisy state into a floorplan:

     - ``animate_denoising``      : per-step GIF (Pillow writer, no ffmpeg needed)
     - ``plot_filmstrip``         : static grid of snapshots at evenly spaced times
     - ``plot_velocity_quiver``   : the model's predicted velocity field at a few times
     - ``plot_center_traces``     : the path each block centre travels, coloured by time
     - ``plot_pred_vs_gt``        : final prediction next to ground truth, metrics annotated

4. FloorSet's layout view (``visualize_lite``, ``get_hard_color``), adapted
   from FloorSet's ``visualize.py``; see the notice at that section.

All rendering is headless (Agg backend).
"""

import os
from typing import Dict, List, Sequence, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (must follow matplotlib.use)
import matplotlib.animation as animation  # noqa: E402
import matplotlib.patches as mpatches  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.patches import Circle, Rectangle  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402
import torch  # noqa: E402

from .evaluation import n_area_violations  # noqa: E402


# --------------------------------------------------------------------------- #
# 1. Shared plot chrome (curvature / diversity analysis plots)
# --------------------------------------------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES = ["#2a78d6", "#1baf7a", "#eda100", "#008300", "#4a3aa7", "#e34948", "#e87ba4", "#eb6834"]

# Model colours: blue / red / indigo / amber first (the quadruple of SERIES with
# the widest worst-case separation under protan, deutan and tritan simulation),
# then the remaining slots.
MODEL_SLOTS = [SERIES[i] for i in (0, 5, 4, 2)] + [SERIES[i] for i in (1, 3, 6, 7)]


def model_colors(models) -> dict:
    """Model name -> colour: the sorted names take ``MODEL_SLOTS`` in order, so a
    model keeps its colour whatever order the config lists the models in."""
    return {m: MODEL_SLOTS[i % len(MODEL_SLOTS)] for i, m in enumerate(sorted(set(models)))}


def style_ax(ax, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8.5, length=3, width=0.8)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.7)
        ax.set_axisbelow(True)


def new_fig(width, height, ncols: int = 1):
    """A figure with ``ncols`` styled axes side by side (a single axes if 1)."""
    fig, axes = plt.subplots(1, ncols, figsize=(width, height), facecolor=SURFACE)
    for ax in (axes if ncols > 1 else [axes]):
        style_ax(ax)
    return fig, axes


def save_fig(fig, path, dpi):
    fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)


def title(ax, text):
    ax.set_title(text, color=INK, fontsize=10.5, loc="left", pad=10)


def legend(ax, **kwargs):
    leg = ax.legend(frameon=False, fontsize=8, **kwargs)
    for t in leg.get_texts():
        t.set_color(INK2)
    return leg


# --------------------------------------------------------------------------- #
# 2. Training loss curves
# --------------------------------------------------------------------------- #
# One colour per loss component; anything missing falls back to grey.
_COMPONENT_COLORS = {
    "velocity": "#2196F3",
    "area": "#4CAF50",
    "global_area": "#9C27B0",
    "overlap": "#FF9800",
    "hpwl": "#E91E63",
    "constraints": "#00897B",
}

_TRAINING_LOSS_LABEL_FS = 20
_TRAINING_LOSS_TICK_FS = 17
_TRAINING_LOSS_LEGEND_FS = 17


def _x_max_for_plot(x_train: np.ndarray, x_val: np.ndarray) -> float:
    vals = [x_train.max()] if len(x_train) else [0.0]
    if len(x_val):
        vals.append(x_val.max())
    return max(vals) + 1e-6


def _training_loss_figsize(x_max: float, n_rows: int, rich: bool) -> Tuple[float, float]:
    xm = max(float(x_max), 1.0)
    if not rich:
        w = max(14.0, min(34.0, 7.5 + 0.28 * xm))
        h = max(12.0, min(26.0, 9.0 + 0.14 * xm))
        return w, h
    w = max(22.0, min(44.0, 9.0 + 0.32 * xm))
    row_h = max(4.75, min(8.5, 4.0 + 0.035 * xm))
    return w, row_h * float(n_rows)


def _x_from_process_shard(
    train_epoch_idx: List[int],
    train_batch_idx: List[int],
    val_epoch_idx: List[int],
    val_batch_idx: List[int],
    shard_train_batches: int,
    shard_val_batches: int,
) -> Tuple[np.ndarray, np.ndarray]:
    denom = max(shard_train_batches + shard_val_batches, 1)
    xt = np.array(
        [float(e) + (float(bi) + 0.5) / denom for e, bi in zip(train_epoch_idx, train_batch_idx)],
        dtype=float,
    )
    xv = np.array(
        [
            float(e) + (float(shard_train_batches) + float(bj) + 0.5) / denom
            for e, bj in zip(val_epoch_idx, val_batch_idx)
        ],
        dtype=float,
    )
    return xt, xv


def plot_training_loss(
    train_losses: List[float],
    val_losses: List[float],
    output_path: str,
    train_components: Dict[str, List[float]],
    val_components: Dict[str, List[float]],
    shard_train_batches_per_epoch: int,
    shard_val_batches_per_epoch: int,
    train_epoch_idx: List[int],
    train_batch_idx: List[int],
    val_epoch_idx: List[int],
    val_batch_idx: List[int],
) -> None:
    n_t = len(train_losses)
    n_v = len(val_losses)

    xt, xv = _x_from_process_shard(
        train_epoch_idx,
        train_batch_idx,
        val_epoch_idx,
        val_batch_idx,
        shard_train_batches_per_epoch,
        shard_val_batches_per_epoch,
    )
    x_max = _x_max_for_plot(xt, xv)

    has_norm = any(len(v) > 0 for v in train_components.values())
    has_val_norm = any(len(v) > 0 for v in val_components.values())

    if not has_norm:
        fig, ax = plt.subplots(1, 1, figsize=_training_loss_figsize(x_max, 1, False))
        ax.plot(xt, train_losses, alpha=0.95, label="Training loss", linewidth=2.6, color="#1565C0", zorder=5)
        if n_v:
            ax.plot(xv, val_losses, alpha=0.95, label="Validation loss", linewidth=2.6, color="#C62828", linestyle="--", zorder=5)
        ax.set_ylabel("Loss", fontsize=_TRAINING_LOSS_LABEL_FS)
        ax.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
        ax.set_xlabel("Epoch", fontsize=_TRAINING_LOSS_LABEL_FS)
        ax.tick_params(axis="both", which="major", labelsize=_TRAINING_LOSS_TICK_FS)
        ax.legend(loc="upper right", framealpha=0.95, fontsize=_TRAINING_LOSS_LEGEND_FS)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"Saved: {output_path}")
        return

    height_ratios: List[float] = [1.25, 1.15]
    n_rows = len(height_ratios)
    fig = plt.figure(figsize=_training_loss_figsize(x_max, n_rows, True))
    gs = GridSpec(n_rows, 1, figure=fig, height_ratios=height_ratios, hspace=0.36)
    axes: List[plt.Axes] = [fig.add_subplot(gs[i, 0]) for i in range(n_rows)]

    ax_tot = axes[0]
    ax_tot.plot(xt, train_losses, alpha=0.95, label="Train (total)", linewidth=2.4, color="#1565C0", linestyle="-", zorder=5)
    if n_v:
        ax_tot.plot(xv, val_losses, alpha=0.95, label="Val (total)", linewidth=2.4, color="#C62828", linestyle="--", zorder=5)
    ax_tot.set_ylabel("Weighted total", fontsize=_TRAINING_LOSS_LABEL_FS)
    ax_tot.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
    ax_tot.tick_params(axis="both", which="major", labelsize=_TRAINING_LOSS_TICK_FS)
    ax_tot.legend(loc="upper right", fontsize=_TRAINING_LOSS_LEGEND_FS, framealpha=0.95)

    ax_n = axes[1]
    for comp, values in train_components.items():
        if len(values) != n_t:
            continue
        col = _COMPONENT_COLORS.get(comp, "#666666")
        if any(v != 0 for v in values):
            ax_n.plot(xt, values, color=col, linestyle="-", linewidth=1.9, alpha=0.92, zorder=3)
    if has_val_norm and n_v:
        for comp, values in val_components.items():
            if len(values) != n_v:
                continue
            col = _COMPONENT_COLORS.get(comp, "#666666")
            if any(v != 0 for v in values):
                ax_n.plot(xv, values, color=col, linestyle="--", linewidth=1.6, alpha=0.85, zorder=3)
    ax_n.set_ylabel("Normalized L_k", fontsize=_TRAINING_LOSS_LABEL_FS)
    ax_n.grid(True, alpha=0.35, linestyle="-", linewidth=0.6)
    ax_n.tick_params(axis="both", which="major", labelsize=_TRAINING_LOSS_TICK_FS)

    for ax in axes:
        ax.set_xlim(0.0, x_max)
        ax.set_xlabel("Epoch", fontsize=_TRAINING_LOSS_LABEL_FS)

    fig.subplots_adjust(left=0.08, right=0.98, top=0.98, bottom=0.07, hspace=0.42)
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output_path}")


# --------------------------------------------------------------------------- #
# 3. Sampling diagnostics: internal helpers
# --------------------------------------------------------------------------- #
# Block indices are written on the blocks only up to this many blocks; beyond
# that the labels overlap and are unreadable.
ANNOTATE_MAX_BLOCKS = 70


def _as_numpy(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _rects_norm_to_xywh_abs(rects_norm, die_w: float, die_h: float) -> np.ndarray:
    """(*, 4) normalized (cx, cy, w, h) -> numpy (*, 4) absolute (x0, y0, w, h)."""
    r = _as_numpy(rects_norm).astype(np.float64)
    cx = r[..., 0] * die_w
    cy = r[..., 1] * die_h
    w = r[..., 2] * die_w
    h = r[..., 3] * die_h
    x0 = cx - 0.5 * w
    y0 = cy - 0.5 * h
    return np.stack([x0, y0, w, h], axis=-1)


def _draw_layout_axes(
    ax,
    rects_norm,
    placement_constraints,
    n_valid: int,
    die_w: float,
    die_h: float,
    gt_rects_norm=None,
    title=None,
    annotate_idx: bool = True,
    alpha: float = 0.55,
):
    """Draw one floorplan frame: filled block rectangles (coloured by placement
    constraint), an optional dashed ground-truth overlay, fixed die-sized axes."""
    xywh = _rects_norm_to_xywh_abs(rects_norm, die_w, die_h)
    for i in range(n_valid):
        x0, y0, w, h = xywh[i]
        ax.add_patch(
            Rectangle(
                (x0, y0), w, h,
                facecolor=get_hard_color(placement_constraints[i])[0],
                edgecolor="black", linewidth=0.5, alpha=alpha,
            )
        )
        if annotate_idx:
            ax.annotate(str(i + 1), (x0, y0), fontsize=5, color="black")

    if gt_rects_norm is not None:
        gt_xywh = _rects_norm_to_xywh_abs(gt_rects_norm, die_w, die_h)
        for i in range(n_valid):
            x0, y0, w, h = gt_xywh[i]
            ax.add_patch(
                Rectangle(
                    (x0, y0), w, h, fill=False,
                    edgecolor="black", linestyle="--", linewidth=0.7, alpha=0.6,
                )
            )

    ax.set_xlim(0, die_w)
    ax.set_ylim(0, die_h)
    ax.set_aspect("equal", adjustable="box")
    if title is not None:
        ax.set_title(title, fontsize=9)


def _velocity_at_step(model, rects_norm, t_value: float, prep: Dict, device: str, cfg_scale: float = 0.0) -> np.ndarray:
    """Evaluate the velocity field the integrator uses, at state ``rects_norm`` and
    time ``t_value``. Replicates the masking from ``sample_floorplan_batch`` and
    the classifier-free-guidance combination from ``FloorplanFlowModel.step``.
    Returns numpy (n_valid, 4)."""
    from .sampling import _get_padd_and_att_masks
    from .dataset import build_grad_mask

    max_blocks = model.max_blocks
    n = prep["n_valid"]

    padd_mask, att_gsa_mask, att_rca_mask = _get_padd_and_att_masks(prep["adj"], max_blocks)

    pc_padded = torch.zeros(1, max_blocks, 5, dtype=torch.float32, device=device)
    pc_padded[0, :n] = prep["placement_constraints"][:n].float().to(device)
    grad_mask_b = build_grad_mask(pc_padded)

    bf = prep["block_features"]
    bf_padded = torch.zeros(1, max_blocks, bf.shape[-1], dtype=torch.float32, device=device)
    bf_padded[0, :n] = bf.to(device)

    x = torch.zeros(1, max_blocks, 4, dtype=torch.float32, device=device)
    x[0, :n] = rects_norm[:n].to(device=device, dtype=torch.float32)

    padd_b = padd_mask.unsqueeze(0).to(device)
    gsa_b = att_gsa_mask.unsqueeze(0).to(device)
    rca_b = att_rca_mask.unsqueeze(0).to(device)
    t_t = torch.full((1,), float(t_value), device=device)

    with torch.no_grad():
        v_cond = model.forward(x, t_t, padd_b, gsa_b, rca_b, bf_padded, grad_mask_b)
        if cfg_scale > 0.0:
            null_bf = model.null_features.expand_as(bf_padded)
            v_uncond = model.forward(x, t_t, padd_b, gsa_b, rca_b, null_bf, grad_mask_b)
            v = (1.0 + cfg_scale) * v_cond - cfg_scale * v_uncond
        else:
            v = v_cond
    return _as_numpy(v[0, :n])


def _times_array(time_steps) -> np.ndarray:
    return _as_numpy(time_steps).astype(np.float64).reshape(-1)


# --------------------------------------------------------------------------- #
# 3. Sampling diagnostics: public figures
# --------------------------------------------------------------------------- #
def animate_denoising(trajectory, time_steps, prep: Dict, out_path: str, fps: int = 10, dpi: int = 150):
    """Animate the denoising trajectory frame-by-frame and save as a GIF.

    Each frame draws the current block rectangles (filled, coloured by placement
    constraint), with the ground-truth layout overlaid as dashed outlines. The
    title shows the integration step and time ``t``."""
    ts = _times_array(time_steps)
    n_frames = len(trajectory)
    die_w, die_h = prep["die_w"], prep["die_h"]
    pc = prep["placement_constraints"]
    n_valid = prep["n_valid"]
    annotate = n_valid <= ANNOTATE_MAX_BLOCKS

    fig, ax = plt.subplots(figsize=(5.5, 5.5))

    def draw(i):
        ax.clear()
        _draw_layout_axes(
            ax, trajectory[i], pc, n_valid, die_w, die_h,
            gt_rects_norm=prep["rects_gt"], title=f"step {i}/{n_frames - 1}    t = {float(ts[i]):.3f}",
            annotate_idx=annotate, alpha=0.6,
        )
        return []

    anim = animation.FuncAnimation(fig, draw, frames=n_frames, interval=max(1, int(1000 / max(fps, 1))), blit=False)
    anim.save(out_path, writer=animation.PillowWriter(fps=max(fps, 1)), dpi=dpi)
    plt.close(fig)


def plot_filmstrip(trajectory, time_steps, prep: Dict, out_path: str, n_frames: int = 6, dpi: int = 150):
    """Static row of denoising snapshots at evenly spaced integration times."""
    ts = _times_array(time_steps)
    n_total = len(trajectory)
    n_frames = max(2, min(n_frames, n_total))
    frame_idxs = np.linspace(0, n_total - 1, n_frames).round().astype(int)

    die_w, die_h = prep["die_w"], prep["die_h"]
    n_valid = prep["n_valid"]
    annotate = n_valid <= ANNOTATE_MAX_BLOCKS
    fig, axes = plt.subplots(1, n_frames, figsize=(3.2 * n_frames, 3.4))
    axes = np.atleast_1d(axes).ravel()
    for ax, fi in zip(axes, frame_idxs):
        _draw_layout_axes(
            ax, trajectory[fi], prep["placement_constraints"], n_valid,
            die_w, die_h, gt_rects_norm=prep["rects_gt"], title=f"t = {float(ts[fi]):.2f}",
            annotate_idx=annotate,
        )
    fig.suptitle("Flow-matching denoising filmstrip  (dashed = ground truth)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_velocity_quiver(
    model,
    device: str,
    sampling_config: Dict,
    trajectory,
    time_steps,
    prep: Dict,
    out_path: str,
    quiver_times: Sequence[float] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
    arrow_scale: float = 1.0,
    dpi: int = 150,
):
    """At a few integration times, draw the current layout plus an arrow from each
    block centre along the model's predicted velocity (dx, dy components).

    Panels are laid out in a grid (up to 3 columns) with large per-panel cells so
    individual arrows stay legible when the figure is zoomed in."""
    ts = _times_array(time_steps)
    cfg_scale = float(sampling_config.get("cfg_scale", 0.0))
    die_w, die_h = prep["die_w"], prep["die_h"]
    n_valid = prep["n_valid"]
    annotate = n_valid <= ANNOTATE_MAX_BLOCKS
    qtimes = list(quiver_times) if quiver_times else [0.0]
    n = len(qtimes)

    ncols = min(n, 3)
    nrows = int(np.ceil(n / ncols))
    cell = 7.0  # inches per panel
    fig, axes = plt.subplots(nrows, ncols, figsize=(cell * ncols, cell * nrows), squeeze=False)
    axes = axes.ravel()
    for ax, tq in zip(axes, qtimes):
        i = int(np.argmin(np.abs(ts - float(tq))))
        x_i = trajectory[i]
        v = _velocity_at_step(model, x_i, ts[i], prep, device, cfg_scale=cfg_scale)  # (n_valid, 4)
        _draw_layout_axes(
            ax, x_i, prep["placement_constraints"], n_valid, die_w, die_h,
            gt_rects_norm=None, title=f"t = {ts[i]:.2f}    predicted velocity",
            annotate_idx=annotate, alpha=0.35,
        )
        x_np = _as_numpy(x_i)
        cx = x_np[:n_valid, 0] * die_w
        cy = x_np[:n_valid, 1] * die_h
        dx = v[:, 0] * die_w * arrow_scale
        dy = v[:, 1] * die_h * arrow_scale
        ax.quiver(cx, cy, dx, dy, angles="xy", scale_units="xy", scale=1.0, color="crimson", width=0.005, alpha=0.9)
    for ax in axes[n:]:  # hide unused grid cells
        ax.set_visible(False)
    fig.suptitle("Predicted velocity field on block centres", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_center_traces(trajectory, time_steps, prep: Dict, out_path: str, dpi: int = 150):
    """Plot the path each block centre travels over the whole integration: line
    colour fades from light (t=0) to saturated (t=1); the start is a small open
    marker and the final position a filled marker in the block's constraint colour.
    The true (ground-truth) centre is added as a black cross joined to the
    obtained centre by a dashed residual, over faint ground-truth rectangles."""
    die_w, die_h = prep["die_w"], prep["die_h"]
    n_valid = prep["n_valid"]
    annotate = n_valid <= ANNOTATE_MAX_BLOCKS
    traj = np.stack([_as_numpy(t) for t in trajectory], axis=0)  # (T, n_blocks, 4)
    T = traj.shape[0]
    centers = np.stack([traj[:, :n_valid, 0] * die_w, traj[:, :n_valid, 1] * die_h], axis=-1)  # (T, n_valid, 2)
    gt = _as_numpy(prep["rects_gt"]).astype(np.float64)
    gt_centers = np.stack([gt[:, 0] * die_w, gt[:, 1] * die_h], axis=-1)  # (n_valid, 2)

    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    # Faint GT layout for spatial context.
    _draw_layout_axes(
        ax, prep["rects_gt"], prep["placement_constraints"], n_valid, die_w, die_h,
        gt_rects_norm=None, title=None, annotate_idx=annotate, alpha=0.10,
    )

    norm = plt.Normalize(0.0, 1.0)
    seg_t = np.linspace(0.0, 1.0, max(T - 1, 1))
    lc_last = None
    for b in range(n_valid):
        pts = centers[:, b, :]  # (T, 2)
        if T >= 2:
            segs = np.stack([pts[:-1], pts[1:]], axis=1)  # (T-1, 2, 2)
            lc = LineCollection(segs, cmap="viridis", norm=norm, linewidth=1.6, alpha=0.85)
            lc.set_array(seg_t)
            ax.add_collection(lc)
            lc_last = lc
        face = get_hard_color(prep["placement_constraints"][b])[0]
        gt_pt = gt_centers[b]
        # dashed residual: obtained final centre -> true centre
        ax.plot([pts[-1, 0], gt_pt[0]], [pts[-1, 1], gt_pt[1]],
                linestyle="--", color="dimgray", linewidth=0.9, alpha=0.7, zorder=3)
        ax.scatter(pts[0, 0], pts[0, 1], facecolor="white", edgecolor="gray", s=12, zorder=4, linewidths=0.5)
        ax.scatter(pts[-1, 0], pts[-1, 1], facecolor=face, edgecolor="black", s=28, zorder=5, linewidths=0.5)
        ax.scatter(gt_pt[0], gt_pt[1], marker="x", color="black", s=34, zorder=6, linewidths=1.1)

    ax.set_xlim(0, die_w)
    ax.set_ylim(0, die_h)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title("Block-centre trajectories  (light = t0 → dark = t1;  ○ start,  ■ final,  "
                 "✕ true;  -- final→true;  faint = GT)", fontsize=8.5)
    if lc_last is not None:
        cb = fig.colorbar(lc_last, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("integration time t")
    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def plot_pred_vs_gt(out: Dict, prep: Dict, out_path: str, dpi: int = 150):
    """Side-by-side: the model's final layout vs the ground truth, with key
    ``estimate_cost`` metrics annotated underneath. ``out`` is the dict returned
    by the inference helper (needs ``out['trajectory'][-1]`` and ``out['result']``)."""
    die_w, die_h = prep["die_w"], prep["die_h"]
    n_valid = prep["n_valid"]
    pc = prep["placement_constraints"]
    annotate = n_valid <= ANNOTATE_MAX_BLOCKS
    pred_rects = out["trajectory"][-1]

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 5.8))
    _draw_layout_axes(ax_l, pred_rects, pc, n_valid, die_w, die_h, gt_rects_norm=None,
                      title="Predicted (model output)", annotate_idx=annotate, alpha=0.5)
    _draw_layout_axes(ax_r, prep["rects_gt"], pc, n_valid, die_w, die_h, gt_rects_norm=None,
                      title="Ground truth", annotate_idx=annotate, alpha=0.5)

    r = out["result"]
    wln = r["wl_difference_normalized"]
    lines = [
        f"HPWL Δ (norm)  b2b: {float(wln['b2b']):+.4f}   p2b: {float(wln['p2b']):+.4f}",
        f"layout area Δ (norm): {float(r['layout_area_difference_normalized']):+.4f}",
        f"avg norm Δ block budgets: {float(r['avg_norm_delta_budgets']):+.4f}",
        f"# partitions w/ area violations: {n_area_violations(r['partition_indices_with_area_violations'])} / {n_valid}",
        f"inference time: {float(r['inference_time_s']):.3f} s",
    ]
    # Wrapped over two rows: on one row the strip is wider than the figure and
    # matplotlib clips the leading and trailing entries.
    caption = "        ".join(lines[:2]) + "\n" + "        ".join(lines[2:])
    fig.text(
        0.5, 0.02, caption, ha="center", va="bottom", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="#f0f0f0", edgecolor="gray"),
    )
    fig.suptitle("Prediction vs ground truth", fontsize=12)
    fig.tight_layout(rect=[0, 0.13, 1, 0.95])
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# 4. FloorSet's layout view
#
# get_hard_color and visualize_lite are adapted from visualize.py of FloorSet
# by Intel Labs (https://github.com/IntelLabs/FloorSet, commit 62734a5),
# licensed under the Apache License, Version 2.0 (FloorSet/LICENSE). Changed by
# the FlowFloor authors:
#   - get_hard_color: preplaced blocks are drawn in steelblue (was gray) and
#     take precedence over fixed; every non-zero boundary code counts as a
#     boundary block (was: codes > 1 only, which left out the left edge, 1).
#   - visualize_lite: takes closed (5, 2) polygon vertices (was [w, h, x, y]
#     rows); connectivity lines join block centroids (were lower-left corners);
#     the figure is saved as <output_dir>/Layout_<lind>_<label>.png instead of
#     shown.
# --------------------------------------------------------------------------- #
def get_hard_color(constraint):
    """``(face colour, legend label)`` of a block from its FloorSet-Lite
    placement-constraint row ``[fixed, preplaced, mib, cluster, boundary]``."""
    colors = {
        'default': ("silver", "no constraint"),
        'boundary': ("olive", "boundary"),
        'fixed': ("violet", "fixed"),
        'preplaced': ("steelblue", "preplaced"),
        'group': ("red", "cluster"),
        'mib': ("darkgreen", "MIB")
    }

    if constraint[3]:
        return colors['group']
    elif constraint[1]:
        return colors['preplaced']
    elif constraint[0]:  # after preplaced: a preplaced block may also be marked fixed
        return colors['fixed']
    elif constraint[2]:
        return colors['mib']
    # boundary: FloorSet bitmask (see FloorSet utils.check_boundary_const):
    # 1/2/4/8 edges, 5/6/9/10 corners
    elif constraint[4] != 0:
        return colors['boundary']
    else:
        return colors['default']


def visualize_lite(fp_sol, b2b_connectivity, p2b_connectivity, pins_pos, placement_constraints,
                   output_dir, label, lind=0):
    """FloorSet's layout view of one solution: blocks coloured by placement
    constraint and numbered, pins, and block-to-block (red) / pin-to-block
    (blue) connections. ``fp_sol`` is a list of closed ``(5, 2)`` polygon
    vertex tensors in absolute die units. Saved as
    ``<output_dir>/Layout_<lind>_<label>.png``."""
    fig, ax = plt.subplots()
    edge_color = 'black'

    W, H = 0, 0

    # Blocks
    all_poly_dict = {}
    for ind, elem in enumerate(fp_sol):
        poly_elem = Polygon(elem.tolist())
        all_poly_dict[ind] = poly_elem
        face_color, label_text = get_hard_color(placement_constraints[ind])
        patch = mpatches.Polygon(
            list(poly_elem.exterior.coords),
            closed=True,
            fill=True,
            edgecolor=edge_color,
            facecolor=face_color,
            label=label_text,
            alpha=0.3
        )
        ax.add_patch(patch)

        llx, lly = poly_elem.bounds[0], poly_elem.bounds[1]
        urx, ury = poly_elem.bounds[2], poly_elem.bounds[3]
        W = max(W, urx)
        H = max(H, ury)

        ax.annotate(str(ind + 1), (llx, lly), fontsize=6)

    # Pins
    for pname in range(pins_pos.shape[0]):
        x, y = pins_pos[pname]
        ax.add_patch(Circle((x, y), radius=1, color='g'))

    # Block-to-block connectivity (0-indexed), centroid to centroid
    for src_block, dst_block in b2b_connectivity[:, :2]:
        src_block, dst_block = int(src_block.item()), int(dst_block.item())
        if src_block != -1 and dst_block != -1:
            c1 = all_poly_dict[src_block].centroid
            c2 = all_poly_dict[dst_block].centroid
            plt.plot((c1.x, c2.x), (c1.y, c2.y), color='r', linewidth=0.1)

    # Pin-to-block connectivity, pin to block centroid
    for src_block, dst_block in p2b_connectivity[:, :2]:
        src_block, dst_block = int(src_block.item()), int(dst_block.item())
        if src_block != -1 and dst_block != -1:
            c2 = all_poly_dict[dst_block].centroid
            pin_x = float(pins_pos[src_block][0])
            pin_y = float(pins_pos[src_block][1])
            plt.plot((pin_x, c2.x), (pin_y, c2.y), color='b', linewidth=0.1)

    plt.xlim(0, W * 1.25)
    plt.ylim(0, H * 1.25)
    ax.set_aspect('equal', adjustable='box')
    plt.title('Baseline Layout ' + str(lind))

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc='upper right',
               title='Placement Constraints', fontsize=6)
    plt.savefig(os.path.join(output_dir, f'Layout_{lind}_{label}.png'))
    plt.close(fig)

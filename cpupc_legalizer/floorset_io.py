"""
FloorSet-Lite candidates <-> the floorset convex legalizer
==========================================================

Bridges a FloorSet-Lite candidate layout (torch polygons) and the floorset
convex legalizer (``floorset_legalizer.py``, CasADi/IPOPT), which reads an FPEF
``netlist.yaml`` + ``die.yaml`` pair:

  1. ``fpef_context``                — everything about one sample that does not
     depend on the candidate (block constraints, pin modules and nets, already
     serialized), computed once and reused by every candidate of that sample.
  2. ``fpef_die_size`` / ``write_fpef_inputs_from_ctx`` — the die a candidate
     would be legalized into, and the two YAML files for it. The die interpolates
     between the candidate's block bounding box (``die_scale`` 0) and the
     block + pin frame (``die_scale`` 1), capped at the pin extent.
  3. ``legalize_candidate_worker``   — one solve; never raises, so a pool of them
     can run over thousands of candidates and record failures instead of dying.
  4. ``placements_to_polygons``      — legalizer output back to block-ordered,
     closed (5, 2) polygons for FloorSet's ``estimate_cost``.

Modules are named ``M_<i>`` (block order) and pins ``P_<j>``. The legalizer is
imported lazily inside ``legalize_candidate_worker``, so this module imports
without CasADi.
"""

import os
import sys
import time
from pathlib import Path

import torch
import yaml


# FloorSet boundary bitmask (1 = left, 2 = right, 4 = top, 8 = bottom, plus the
# corner combinations) -> the FPEF boundary names the legalizer parses.
_BOUNDARY_NAMES = {
    1: "left", 2: "right", 4: "top", 8: "bottom",
    5: "top_left", 6: "top_right", 9: "bottom_left", 10: "bottom_right",
}


def _dump_modules(modules):
    """``Modules:`` section text for a group of modules, without the leading
    ``Modules:`` line, so groups can be concatenated. ``sort_keys=True``
    everywhere, which is what fixes the legalizer's internal module order."""
    text = yaml.safe_dump({"Modules": modules}, sort_keys=True)
    return text.split("\n", 1)[1]


def fpef_context(prep):
    """The candidate-independent part of one sample's FPEF netlist.

    ``prep`` needs ``area_target``, ``placement_constraints`` (columns: fixed
    shape, preplaced, MIB group, cluster group, boundary code), ``pins_pos``,
    ``b2b_connectivity`` and ``p2b_connectivity``. Per block: fixed shape ->
    ``hard``, preplaced -> ``fixed``, ``area`` only when neither is set; non-zero
    group ids -> ``mib: MIB_<id>`` / ``adj_cluster: CL_<id>``. Pins are fixed
    ``io_pin`` modules with a flat ``rectangles: [x, y, 0, 0]``.

    The nets and pin modules dominate the serialization and are identical for
    every candidate of a sample, so they are dumped here once; the result is plain
    Python + YAML text and pickles cheaply to a pool worker.
    """
    area_target = prep["area_target"]
    pc = prep["placement_constraints"]
    pins = prep["pins_pos"].to(torch.float32).tolist()

    block_info = []
    for i in range(len(area_target)):
        info = {}
        is_hard = int(pc[i, 0]) == 1     # FloorSet "fixed" = fixed shape
        is_preplaced = int(pc[i, 1]) == 1
        if is_hard:
            info["hard"] = True
        if is_preplaced:
            info["fixed"] = True
        if not is_hard and not is_preplaced:
            info["area"] = float(area_target[i])
        if int(pc[i, 2]):
            info["mib"] = f"MIB_{int(pc[i, 2])}"
        if int(pc[i, 3]):
            info["adj_cluster"] = f"CL_{int(pc[i, 3])}"
        bcode = int(pc[i, 4])
        if bcode:
            info["boundary"] = _BOUNDARY_NAMES[bcode]
        block_info.append(info)

    pin_modules = {f"P_{j}": {"io_pin": True, "fixed": True,
                              "rectangles": [float(px), float(py), 0, 0]}
                   for j, (px, py) in enumerate(pins)}

    nets = [[f"M_{int(s)}", f"M_{int(d)}", float(w)]
            for s, d, w in prep["b2b_connectivity"].tolist()]
    nets += [[f"P_{int(s)}", f"M_{int(d)}", float(w)]
             for s, d, w in prep["p2b_connectivity"].tolist()]

    px_min = min(px for px, _ in pins)
    px_max = max(px for px, _ in pins)
    py_min = min(py for _, py in pins)
    py_max = max(py for _, py in pins)

    return {
        "block_info": block_info,
        "pin_frame": (px_min, px_max, py_min, py_max),
        "pins_yaml": _dump_modules(pin_modules),
        "nets_yaml": yaml.safe_dump({"Nets": nets}, sort_keys=True),
    }


def _block_bbox(pred_polys):
    """(x0, x1, y0, y1) per block plus the layout's overall bounding box."""
    boxes = []
    bx_min = by_min = float("inf")
    bx_max = by_max = float("-inf")
    for poly in pred_polys:
        v = poly.to(torch.float32)
        x0, x1 = v[:, 0].min().item(), v[:, 0].max().item()
        y0, y1 = v[:, 1].min().item(), v[:, 1].max().item()
        boxes.append((x0, x1, y0, y1))
        bx_min, bx_max = min(bx_min, x0), max(bx_max, x1)
        by_min, by_max = min(by_min, y0), max(by_max, y1)
    return boxes, (bx_min, bx_max, by_min, by_max)


def _die_from_bbox(ctx, bbox, die_scale):
    """Interpolate each die corner between the block bbox (``die_scale`` 0) and
    the block + pin frame (``die_scale`` 1); each axis is then capped at the pin
    extent."""
    bx_min, bx_max, by_min, by_max = bbox
    px_min, px_max, py_min, py_max = ctx["pin_frame"]
    s = float(die_scale)
    fx_min, fx_max = min(bx_min, px_min), max(bx_max, px_max)
    fy_min, fy_max = min(by_min, py_min), max(by_max, py_max)
    die_w = (bx_max + s * (fx_max - bx_max)) - (bx_min + s * (fx_min - bx_min))
    die_h = (by_max + s * (fy_max - by_max)) - (by_min + s * (fy_min - by_min))
    return float(min(die_w, px_max)), float(min(die_h, py_max))


def fpef_die_size(ctx, pred_polys, die_scale=1.0):
    """The die ``(w, h)`` that ``write_fpef_inputs_from_ctx`` would write, without
    writing anything, so a driver can skip a die it has already tried (consecutive
    scales collapse once the pin-extent cap applies)."""
    _boxes, bbox = _block_bbox(pred_polys)
    return _die_from_bbox(ctx, bbox, die_scale)


def write_fpef_inputs_from_ctx(ctx, pred_polys, out_dir, die_scale=1.0):
    """Write ``input_netlist.yaml`` + ``input_die.yaml`` for one candidate
    (absolute-die-unit polygons, block order) into ``out_dir``. Every block's
    ``rectangles[0]`` is its bounding-box rect ``[cx, cy, w, h]``, the starting
    point the legalizer works from. Returns ``(netlist_path, die_path)``."""
    boxes, bbox = _block_bbox(pred_polys)
    modules = {}
    for i, ((x0, x1, y0, y1), info) in enumerate(zip(boxes, ctx["block_info"])):
        info = dict(info)
        info["rectangles"] = [[(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]]
        modules[f"M_{i}"] = info
    die_w, die_h = _die_from_bbox(ctx, bbox, die_scale)

    netlist_path = Path(out_dir) / "input_netlist.yaml"
    die_path = Path(out_dir) / "input_die.yaml"
    with open(netlist_path, "w") as f:
        # "Modules" sorts before "Nets" and every M_* key before every P_*, so
        # this concatenation equals one sorted dump of the whole mapping.
        f.write("Modules:\n")
        f.write(_dump_modules(modules))
        f.write(ctx["pins_yaml"])
        f.write(ctx["nets_yaml"])
    with open(die_path, "w") as f:
        yaml.safe_dump({"width": die_w, "height": die_h}, f, sort_keys=True)
    return netlist_path, die_path


def _parse_placements(result_netlist_data):
    """Per-module rectangles ``{name: {x, y, w, h}}`` (centres) from the
    legalizer's output netlist, a copy of the input netlist with the solved
    rectangles. IO pins carry a flat ``rectangles: [x, y, 0, 0]`` and are skipped."""
    placements = {}
    for name, info in result_netlist_data["Modules"].items():
        if info.get("io_pin"):
            continue
        x, y, w, h = (float(v) for v in info["rectangles"][0][:4])
        placements[name] = {"x": x, "y": y, "w": w, "h": h}
    return placements


def legalize_candidate_worker(netlist_yaml, die_yaml, leg_dir, legalizer_config):
    """Legalize one candidate's FPEF inputs, writing the legalizer's output
    netlist into ``leg_dir``. This process's stdout and stderr are discarded at
    the file-descriptor level meanwhile (IPOPT prints from C, past
    ``contextlib.redirect_stdout``).

    ``min_aspect_ratio`` / ``max_ratio`` are the per-module aspect-ratio fallback:
    the netlists written by ``write_fpef_inputs_from_ctx`` carry no per-block
    ``aspect_ratio``.

    Never raises: a solver failure, or CasADi missing, is recorded on the returned
    ``{"ok", "error", "time_s", "placements", "hpwl_tool"}`` dict (``hpwl_tool``:
    the legalizer's HPWL of its output netlist). Arguments and result are plain
    picklable types, so it runs in a ``ProcessPoolExecutor``.
    """
    out = {"ok": False, "error": None, "time_s": None, "placements": None, "hpwl_tool": None}
    output_yaml = os.path.join(leg_dir, "output_legalizer.yaml")

    t0 = time.perf_counter()
    devnull = os.open(os.devnull, os.O_WRONLY)
    saved_out, saved_err = os.dup(1), os.dup(2)
    try:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(devnull, 1)
        os.dup2(devnull, 2)
        try:
            from .floorset_legalizer import optimize_floorplan, calculate_true_hpwl_from_netlist_data
            ok = optimize_floorplan(
                netlist_file=str(netlist_yaml),
                die_file=str(die_yaml),
                output_file=output_yaml,
                output_image=None,
                max_iter=int(legalizer_config.get("max_iter", 500)),
                min_aspect_ratio=float(legalizer_config.get("min_aspect_ratio", 0.3)),
                max_ratio=float(legalizer_config.get("max_ratio", 3.0)),
                alpha=legalizer_config.get("alpha", 2.0),
                gamma=float(legalizer_config.get("gamma", 1e6)),
                slack_lambda=float(legalizer_config.get("slack_lambda", 1e6)),
                align_soft_mib_to_hard=bool(legalizer_config.get("align_soft_mib_to_hard", True)),
            )
            if not ok:
                raise RuntimeError("floorset legalizer produced no usable solution")
            with open(output_yaml) as f:
                result = yaml.safe_load(f)
            out["hpwl_tool"] = float(calculate_true_hpwl_from_netlist_data(result))
            out["placements"] = _parse_placements(result)
            out["ok"] = True
        except Exception as exc:
            out["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(saved_out)
        os.close(saved_err)
        os.close(devnull)
    out["time_s"] = time.perf_counter() - t0
    return out


def placements_to_polygons(placements, n_valid):
    """Legalizer placements (``M_<i>`` -> centre rect, absolute units) back to
    block-ordered closed (5, 2) float32 polygons, clockwise from the lower-left
    vertex like FloorSet solutions."""
    polys = []
    for i in range(n_valid):
        p = placements[f"M_{i}"]
        x0, x1 = p["x"] - 0.5 * p["w"], p["x"] + 0.5 * p["w"]
        y0, y1 = p["y"] - 0.5 * p["h"], p["y"] + 0.5 * p["h"]
        polys.append(torch.tensor([[x0, y0], [x0, y1], [x1, y1], [x1, y0], [x0, y0]],
                                  dtype=torch.float32))
    return polys

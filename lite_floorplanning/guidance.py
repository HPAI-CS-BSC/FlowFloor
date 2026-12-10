"""
Classifier-style guidance for the floorplan flow sampler.

The trained model is frozen. At every solver evaluation the layout is scored
with differentiable geometry penalties (the training losses, see TERM_NAMES),
and the NEGATED gradient of that score is added to the velocity, so the ODE
drifts downhill on the penalty. Usage, the weight schedules and how to
calibrate ``guidance_scale``: tutorial_inference.md, "Geometry guidance".

EVALUATION POINT (``eval_point``, selectable per term). With the CondOT path
x_t = (1-t) x_0 + t x_1 and velocity v = x_1 - x_0:

    x_t = x_1 - (1 - t) v      =>      x1_hat = x_t + (1 - t) v

Because v is detached, d(x1_hat)/d(x_t) = I, so the gradient w.r.t. x_t is the
SAME gradient function evaluated at a different point, at no extra cost:
"x1" scores where the flow is heading (the default), "xt" where it currently
is. The two coincide as t -> 1.

COST. v is treated as a constant, so the backward pass runs only through the
analytic penalties, never through the transformer: one small backward per term
per solver evaluation, no extra network forwards. Guidance consumes no RNG, so
a guided and an unguided run with the same seed start every candidate from the
same x_0.
"""

from typing import Callable, Dict, Optional, Union

import torch
from torch import Tensor

from .geometry_utils import (
    rect_area,
    compute_rect_overlap_loss_batched,
    compute_hpwl_batched,
    compute_hpwl_p2b_batched,
    global_area_loss,
)

# The complete set of guidance terms. Anything not listed here is rejected early,
# so a typo in the YAML fails loudly instead of silently guiding on nothing.
#   overlap      pairwise rectangle overlap
#   hpwl_b2b     weighted L1 over the block-to-block edges the model is conditioned on
#   hpwl_p2b     weighted L1 from blocks to their (fixed) pins
#   area         blocks smaller than their area target (needs guide_sizes)
#   global_area  bounding-box area of the layout
TERM_NAMES = ("overlap", "hpwl_b2b", "hpwl_p2b", "area", "global_area")

# A weight may be given as a number, a schedule dict, a callable, or None.
WeightSpec = Union[float, int, dict, Callable[[float], float], None]


# --------------------------------------------------------------------------- #
# Weight schedules.
# Each returns a function w(t) with t in [0, 1]; t = 0 is the base layout x_0 and
# t = 1 the finished layout x_1.
# --------------------------------------------------------------------------- #
def const(w: float = 1.0):
    """Fixed weight for the whole trajectory."""
    return lambda t: w


def ramp_up(w1: float = 1.0, w0: float = 0.0, p: float = 1.0):
    """w0 at t=0 -> w1 at t=1. p > 1 delays the rise (stays low, then climbs late)."""
    return lambda t: w0 + (w1 - w0) * (t ** p)


def ramp_down(w0: float = 1.0, w1: float = 0.0, p: float = 1.0):
    """w0 at t=0 -> w1 at t=1. Set w1 > 0 to leave a floor rather than switching fully off."""
    return lambda t: w1 + (w0 - w1) * ((1.0 - t) ** p)


def gate(w: float = 1.0, t_on: float = 0.3):
    """Hard on/off at t_on. Do NOT stack on a ramp -- it would kill the ramp's early half,
    which is usually the part the ramp exists to provide."""
    return lambda t: (w if t >= t_on else 0.0)


_SCHEDULES = {"const": const, "ramp_up": ramp_up, "ramp_down": ramp_down, "gate": gate}


def guidance_inputs_from_prep(prep: dict) -> dict:
    """Collect the per-sample tensors the terms need from an
    ``evaluation.prepare_test_sample`` prep dict, ready for
    ``sample_floorplan_batch``'s ``guidance_inputs`` argument.

    Everything is in NORMALISED die units, because that is what the sampler
    integrates in: a centroid is cx / die_w, so pins and area targets must be
    divided by the same die or the penalties would mix unit systems. Connectivity
    keeps its raw FloorSet (src, dst, weight) rows -- the sampler strips the -1
    padding and batches it.
    """
    return {
        "b2b_connectivity": prep["b2b_connectivity"],
        "p2b_connectivity": prep["p2b_connectivity"],
        "pins_pos_norm": prep["pins_pos_norm"],
        "area_target_norm": prep["area_target"].float() / prep["die_area"],
    }


def make_weight(spec: WeightSpec) -> Callable[[float], float]:
    """Normalise any accepted weight spec into a plain function w(t).

    Accepts:  None -> always 0 | a callable, used as-is | a number -> constant
              | {"schedule": name, **kwargs} -> one of _SCHEDULES
    """
    if spec is None:
        return const(0.0)
    if callable(spec):
        return spec
    # bool must be rejected before the number branch: bool subclasses int, so True
    # would silently become const(1.0) and hide a config mistake.
    if isinstance(spec, bool):
        raise TypeError("weight spec must be a number, dict or callable -- not a bool")
    if isinstance(spec, (int, float)):
        return const(float(spec))
    if isinstance(spec, dict):
        kwargs = dict(spec)                       # copy: do not mutate the caller's config
        kind = kwargs.pop("schedule", "const")    # remaining keys are the schedule's params
        if kind not in _SCHEDULES:
            raise ValueError(f"unknown schedule {kind!r}; pick from {sorted(_SCHEDULES)}")
        return _SCHEDULES[kind](**kwargs)
    raise TypeError(f"bad weight spec: {spec!r}")


def term_enabled(spec: WeightSpec) -> bool:
    """True if w(t) is non-zero ANYWHERE in [0, 1].

    Sampling several t values is essential, not paranoia: a ramp_up weight is exactly
    0.0 at t=0. Testing a single instant would report the term as disabled, its inputs
    would never be built, and the term would then activate mid-trajectory with None
    for its data.
    """
    if spec is None:
        return False
    wf = make_weight(spec)
    return any(abs(float(wf(t))) > 0.0 for t in (0.0, 0.25, 0.5, 0.75, 1.0))


def _active_terms(terms, eval_point, guide_sizes: bool, normalize_terms: str) -> Dict[str, str]:
    """Validate a guidance configuration and return ``{term: eval point}`` for
    every term whose weight is non-zero somewhere in [0, 1], in config order.
    Raises ValueError on a bad configuration."""
    terms = terms or {}
    if not terms:
        # A silent no-op would look exactly like "guidance didn't help".
        raise ValueError("sampling.guidance is set but sampling.guidance.terms is empty — "
                         "nothing would be guided.")
    unknown = sorted(set(terms) - set(TERM_NAMES))
    if unknown:
        raise ValueError(f"Unknown guidance term(s) {unknown}; pick from {list(TERM_NAMES)}.")
    active = [name for name, spec in terms.items() if term_enabled(spec)]
    if not active:
        raise ValueError(f"Every weight in sampling.guidance.terms is identically zero: {terms}")
    if "area" in active and not guide_sizes:
        # The area gradient is w/h only, which guide_sizes=False discards: the term
        # would contribute exactly nothing.
        raise ValueError("The area term only touches w/h, which guide_sizes: false zeroes out. "
                         "Set sampling.guidance.guide_sizes: true, or drop the area term.")
    eval_points = {}
    for name in active:
        # eval_point is one mode for every term, or a per-term dict defaulting to "x1".
        mode = eval_point if isinstance(eval_point, str) else eval_point.get(name, "x1")
        if mode not in ("x1", "xt"):
            raise ValueError(f"sampling.guidance.eval_point for {name!r} must be 'x1' or "
                             f"'xt', got {mode!r}")
        eval_points[name] = mode
    if normalize_terms not in ("first_step", "per_step", "off"):
        raise ValueError("sampling.guidance.normalize_terms must be first_step, per_step or "
                         f"off, got {normalize_terms!r}")
    return eval_points


# --------------------------------------------------------------------------- #
# The per-block area penalty of training, re-expressed on padded (B, N) tensors.
# --------------------------------------------------------------------------- #
def _area_undersize_loss(rects: Tensor, padd_mask: Tensor, area_targets: Tensor) -> Tensor:
    """Penalise blocks smaller than their target area, normalised by that target.
    Oversize is not penalised here -- the global-area and overlap terms handle that.

    NOTE: the gradient lives ENTIRELY in w/h, so this term is a no-op unless
    guide_sizes=True. The constructor enforces that pairing.
    """
    pred = rect_area(rects)                                   # (B, N)
    denom = area_targets.detach().clamp(min=1e-6)             # detach: a target is a constant
    viol = torch.clamp(area_targets - pred, min=0.0) / denom  # relative undersize, >= 0
    m = padd_mask.to(viol.dtype)
    return (viol * m).sum() / m.sum().clamp(min=1.0)          # mean over VALID blocks only


# --------------------------------------------------------------------------- #
def make_floorplan_guidance_fn(
    padd_mask: Tensor,                                  # (B, N) 1 = real block, 0 = padding
    grad_mask: Tensor,                                 # (B, N, 4), the one forward() applies
    terms: Optional[Dict[str, WeightSpec]] = None,     # term name -> weight spec
    eval_point: Union[str, Dict[str, str]] = "x1",     # "x1" | "xt" | {term: mode}
    guide_sizes: bool = False,                         # may guidance move w/h, or only cx/cy?
    b2b_connectivity=None,                             # list[(E,3)] [src,dst,weight], no -1 rows
    p2b_connectivity=None,                             # list[(E,3)] [pin,block,weight]
    pins_pos_batched: Optional[Tensor] = None,         # (B, P, 2) NORMALISED die coords
    area_targets: Optional[Tensor] = None,             # (B, N) normalised, padded
    normalize_terms: str = "first_step",               # "first_step" | "per_step" | "off"
    normalize_total: bool = False,                     # also rescale the COMBINED correction
    max_term_norm: float = 10.0,                       # clamp for the first_step mode
    debug: bool = False,                               # print |v|, |corr| and raw penalties
) -> Callable[[Tensor, float, Tensor], Tensor]:
    """
    Build the closure g(x, t, v) -> velocity correction, consumed by model.step as

        v = v + guidance_scale * g(x, t, v)

    One closure is built per sampling call, i.e. per trajectory. Every penalty is
    minimised, so g returns the NEGATED gradient.

    The correction is masked with the SAME grad_mask that forward() applies to v:
    the overlap penalty sees pinned (fixed/preplaced) blocks too, and would
    otherwise drag them out of place. guide_sizes=False zeroes the w/h channels,
    so guidance moves positions only (overlap could otherwise be "solved" by
    shrinking blocks).
    """
    eval_points = _active_terms(terms, eval_point, guide_sizes, normalize_terms)
    active = {name: make_weight(terms[name]) for name in eval_points}   # term -> w(t)
    # A sample with no b2b (or p2b) edges leaves that term nothing to act on.
    if "hpwl_b2b" in active and b2b_connectivity is None:
        raise ValueError("hpwl_b2b term needs b2b_connectivity (list of (E,3), -1 rows removed)")
    if "hpwl_p2b" in active and p2b_connectivity is None:
        raise ValueError("hpwl_p2b term needs p2b_connectivity and NORMALIZED pins_pos_batched")

    # Why normalise at all: at equal weight, the HPWL gradient is 8x-560x larger than
    # the overlap gradient (it grows with block count, since overlap divides by ~N^2
    # pairs while HPWL is an L1 distance whose gradient is +-weight). Un-normalised,
    # {"overlap": 1, "hpwl_b2b": 1} is really "HPWL, plus a decorative overlap term".
    #
    #   "per_step"   rescale each term to unit norm at EVERY step. Discards magnitude:
    #                a nearly-legal layout is pushed as hard as a badly broken one, so
    #                near-converged samples overshoot.
    #   "first_step" divide by that term's gradient norm at the FIRST evaluation of this
    #                trajectory -- the same discipline training applies with its
    #                initial losses. A term's push then shrinks as its penalty is
    #                satisfied. This is the sensible default.
    #   "off"        raw gradients; weights then act on wildly different scales.
    #
    # BATCHING. x may carry B candidates of the SAME sample (see
    # sampling.sample_floorplan_batch). Every penalty reduces to a batch MEAN, and
    # none of them couples two batch elements, so d/dx[b] comes out at exactly 1/B
    # of what a solo run would produce -- restored by the `* batch` in guidance_fn.
    # Norms are taken PER BATCH ELEMENT, so each candidate gets its own reference,
    # its own cap and its own dose, exactly as when sampled alone.
    _ref: Dict[str, Tensor] = {}        # term name -> its first-step gradient norm, (B,1,1)
    _ref_total: Dict[str, Tensor] = {}  # single "ref" key -> first-step norm of the combined corr

    def _elem_norm(g: Tensor) -> Tensor:
        """Per-batch-element L2 norm, shaped (B, 1, 1) to broadcast back over g."""
        return g.flatten(1).norm(dim=1).view(-1, 1, 1)

    # Term name -> the penalty to evaluate. Built once; each lambda closes over the
    # captured inputs, so guidance_fn only has to supply the layout to score.
    penalties: Dict[str, Callable[[Tensor], Tensor]] = {
        "overlap": lambda r: compute_rect_overlap_loss_batched(r, padd_mask),
        "hpwl_b2b": lambda r: compute_hpwl_batched(r[..., 0:2], b2b_connectivity),
        "hpwl_p2b": lambda r: compute_hpwl_p2b_batched(r[..., 0:2], p2b_connectivity, pins_pos_batched),
        "area": lambda r: _area_undersize_loss(r, padd_mask, area_targets),
        "global_area": lambda r: global_area_loss(r, padd_mask.bool()),
    }

    def _mask(g: Tensor) -> Tensor:
        """Zero the parts of a gradient that guidance is not allowed to touch:
        pinned coordinates (grad_mask) and, unless guide_sizes, the w/h channels.

        Applied BEFORE normalisation, so a term's norm reflects only the components
        that will actually be used.
        """
        g = g * grad_mask
        if not guide_sizes:
            g = g.clone()          # clone first: never modify autograd's output in place
            g[..., 2:] = 0.0       # channels 2,3 are w,h; 0,1 are cx,cy
        return g

    # ---------------- the per-evaluation function ----------------
    def guidance_fn(x: Tensor, t_scalar: float, v: Tensor) -> Tensor:
        """x: current state (B, N, 4), B candidates of ONE sample. t_scalar: this
        sub-step's time. v: the model's (already CFG-combined) velocity. Returns a
        correction with the same shape as x, each batch element normalised on its own."""
        batch = x.shape[0]
        # Evaluate each active term's weight at this t, and drop the ones that are
        # currently zero -- a ramp_up term contributes nothing at t=0, so there is no
        # point paying for its backward pass.
        w_now = {n: float(wf(t_scalar)) for n, wf in active.items()}
        w_now = {n: w for n, w in w_now.items() if w != 0.0}
        if not w_now:
            return torch.zeros_like(x)

        with torch.enable_grad():                 # the sampler runs under no_grad; override it
            x_ = x.detach().requires_grad_(True)  # differentiate w.r.t. the state
            points = {"xt": x_}
            if any(eval_points[n] == "x1" for n in w_now):
                # v is detached, so the Jacobian d(x1_hat)/d(x_) is the identity and the
                # gradient is simply (grad L) evaluated at this point.
                points["x1"] = x_ + (1.0 - t_scalar) * v.detach()

            corr = torch.zeros_like(x_)
            raw, nrm = {}, {}                     # bookkeeping for the debug line
            for name, w in w_now.items():
                term = penalties[name](points[eval_points[name]])
                # One backward per term, so each can be normalised on its own scale.
                # retain_graph=True because x_ is shared across the terms in this loop.
                (g_k,) = torch.autograd.grad(term, x_, retain_graph=True)
                # Undo the penalties' batch-mean reduction, so a candidate in a
                # batch of B is pushed exactly as hard as it would be alone.
                g_k = g_k * batch
                g_k = _mask(g_k)                  # mask BEFORE normalising (see _mask)
                raw[name] = float(term.detach())  # batch mean when B > 1
                n_k = _elem_norm(g_k)
                nrm[name] = float(n_k.mean())

                if normalize_terms == "per_step":
                    g_k = g_k / n_k.clamp(min=1e-12)   # clamp guards a fully-satisfied term
                elif normalize_terms == "first_step":
                    if name not in _ref:
                        # First evaluation sets the reference -- one per candidate.
                        _ref[name] = n_k.clamp(min=1e-8)
                    g_k = g_k / _ref[name]
                    # A term can transiently exceed its own reference (e.g. the layout
                    # gets worse before it gets better); cap it so one term cannot
                    # briefly dominate the whole correction. Only the batch elements
                    # actually over the cap are scaled back.
                    scale_k = _elem_norm(g_k).clamp(min=1e-12)
                    g_k = g_k * (max_term_norm / scale_k).clamp(max=1.0)

                corr = corr - w * g_k             # MINUS: descend the penalty

        corr = corr.detach()                      # a plain vector from here on, no graph

        # Optional second normalisation, of the COMBINED correction, for dose-matched
        # weight-ratio sweeps: competing terms partially cancel, so without it a ratio
        # sweep would confound direction with dose. Dividing by the first-step norm
        # preserves the first_step decay, since it is one constant per trajectory.
        if normalize_total:
            n_tot = _elem_norm(corr)
            if "ref" not in _ref_total:
                _ref_total["ref"] = n_tot.clamp(min=1e-8)
            corr = corr / _ref_total["ref"]

        if debug:
            # |corr| against |v| is the number to calibrate guidance_scale with:
            # aim for guidance_scale * |corr| at roughly 10-30% of |v|.
            # Prints once per solver evaluation, so enable it for a single sample only.
            parts = " ".join(
                f"{n}={raw[n]:.4g}(w={w_now[n]:.3g},|g|={nrm[n]:.3g})" for n in w_now
            )
            print(
                f"[guide] t={t_scalar:.3f} |v|={v.norm().item():.4f} "
                f"|corr|={corr.norm().item():.4f}  {parts}",
                flush=True,
            )
        return corr

    return guidance_fn


# --------------------------------------------------------------------------- #
# Config validation
# --------------------------------------------------------------------------- #
def describe_guidance(sampling_config: dict) -> str:
    """Validate a ``sampling.guidance`` block up front and summarise it in one line
    (printed by the entrypoints and recorded in their run reports).

    Guidance is off unless a ``guidance`` block AND a non-zero ``guidance_scale``
    are both given. Validating before the run starts matters because the guidance
    closure is otherwise built deep inside the sampling loop, so a typo'd term
    would only surface after the models are loaded.

    Raises ValueError on a malformed block.
    """
    guidance = sampling_config.get("guidance")
    scale = float(sampling_config.get("guidance_scale", 0.0))
    if not guidance:
        return "off (no sampling.guidance block)"
    if scale == 0.0:
        return "off (sampling.guidance_scale is 0)"

    eval_point = guidance.get("eval_point", "x1")
    normalize_terms = guidance.get("normalize_terms", "first_step")
    active = _active_terms(guidance.get("terms"), eval_point,
                           bool(guidance.get("guide_sizes", False)), normalize_terms)

    return (f"scale {scale:g}, eval_point {eval_point}, "
            f"guide_sizes {bool(guidance.get('guide_sizes', False))}, "
            f"normalize_terms {normalize_terms}, terms [{', '.join(active)}]")

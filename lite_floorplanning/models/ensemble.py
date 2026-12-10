"""
Per-step greedy / averaging ensemble over multiple flow-matching checkpoints.

``EnsembleFlowModel`` duck-types the slice of ``FloorplanFlowModel`` that
``sample_floorplan_batch`` and the viz suite consume (``step``, ``forward``,
``max_blocks``, ``null_features``, ``eval``); members are shared references to
already loaded instances. ``greedy`` (default): at every ODE step each member's
velocity is extrapolated to its predicted final layout ``x1 = x_t + (1-t)*v``
and scored with the time-scheduled proxy (HPWL-heavy early, overlap-heavy
late); the winner takes the full solver step. ``avg``: fixed weighted average
of the member velocity fields.

Greedy scoring needs per-sample connectivity: call ``set_sample_context(prep,
device)`` before sampling and ``pop_pick_stats()`` afterwards.
"""

from typing import List, Optional

import torch
from torch import nn, Tensor

from ..proxy_score import (
    build_score_context,
    combine_member_scores,
    proxy_hpwl,
    proxy_overlap,
)
from .flow_model import ode_step


class EnsembleFlowModel(nn.Module):
    """Two or more trained ``FloorplanFlowModel`` checkpoints behind the
    single-model sampling interface (see the module docstring for the
    ``greedy`` and ``avg`` modes). ``weights`` (avg mode) are normalized to sum
    to 1; ``schedule_exponent`` (greedy mode) shapes the HPWL-to-overlap hand-off
    of the per-step proxy, see ``proxy_score.schedule_weights``."""

    def __init__(
        self,
        members: List[nn.Module],
        member_names: List[str],
        mode: str = "greedy",
        weights: Optional[List[float]] = None,
        schedule_exponent: float = 1.0,
    ):
        super().__init__()
        self.members = nn.ModuleList(members)
        self.member_names = list(member_names)
        self.mode = mode
        weights = list(weights) if weights else [1.0] * len(members)
        total = float(sum(weights))
        self.weights = [float(w) / total for w in weights]
        self.schedule_exponent = float(schedule_exponent)
        self._ctx = None
        self._picks = []

    # ------------------------------------------------------------------ #
    # FloorplanFlowModel surface consumed by sampling / viz
    # ------------------------------------------------------------------ #
    @property
    def max_blocks(self) -> int:
        return self.members[0].max_blocks

    @property
    def supports_batched_sampling(self) -> bool:
        """``avg`` averages velocity fields elementwise, so a pool of candidates
        integrates as one batch. ``greedy`` cannot: ``_pick`` scores ONE layout
        and hands the whole step to a single member, which would force every
        candidate in a batch to share one winner per step. Greedy entries are
        therefore sampled one candidate at a time."""
        return self.mode == "avg"

    @property
    def null_features(self) -> Tensor:
        # Only read by the viz cfg path; the hand-crafted null token is the
        # same constant in every member.
        return self.members[0].null_features

    # ------------------------------------------------------------------ #
    # Per-sample context and pick statistics
    # ------------------------------------------------------------------ #
    def set_sample_context(self, prep: dict, device: str) -> None:
        """Bind the sample's connectivity for the greedy proxy scoring and reset
        the pick record. Call before sampling a new sample."""
        self._ctx = build_score_context(prep, device)
        self._picks = []

    def pop_pick_stats(self) -> Optional[dict]:
        """Summary of the per-step winners since the last reset (None when no
        greedy picks happened, e.g. avg mode); clears the record."""
        picks, self._picks = self._picks, []
        if not picks:
            return None
        counts = {name: 0 for name in self.member_names}
        first = {name: 0 for name in self.member_names}
        second = {name: 0 for name in self.member_names}
        for p in picks:
            name = self.member_names[p["winner"]]
            counts[name] += 1
            (first if p["t"] < 0.5 else second)[name] += 1
        return {
            "mode": self.mode,
            "members": list(self.member_names),
            "n_steps": len(picks),
            "picks_per_member": counts,
            "picks_first_half": first,
            "picks_second_half": second,
            "winner_by_step": [p["winner"] for p in picks],
        }

    # ------------------------------------------------------------------ #
    # Velocity evaluation / pick
    # ------------------------------------------------------------------ #
    def _member_velocity(self, member, rects, t_scalar, padd_mask, att_gsa_mask,
                         att_rca_mask, block_features, grad_mask, cfg_scale) -> Tensor:
        """One member's velocity at (rects, t) with its own CFG combination —
        mirrors the ``evaluate`` closure of ``FloorplanFlowModel.step``."""
        t_tensor = torch.full((rects.shape[0],), float(t_scalar), device=rects.device)
        v_cond = member.forward(rects, t_tensor, padd_mask, att_gsa_mask,
                                att_rca_mask, block_features, grad_mask)
        if cfg_scale <= 0.0:
            return v_cond
        null_features = member.null_features.expand_as(block_features)
        v_uncond = member.forward(rects, t_tensor, padd_mask, att_gsa_mask,
                                  att_rca_mask, null_features, grad_mask)
        return (1.0 + cfg_scale) * v_cond - cfg_scale * v_uncond

    def _avg_velocity(self, rects, t_scalar, padd_mask, att_gsa_mask, att_rca_mask,
                      block_features, grad_mask, cfg_scale) -> Tensor:
        """Weighted average of the member velocity fields."""
        vs = [self._member_velocity(m, rects, t_scalar, padd_mask, att_gsa_mask,
                                    att_rca_mask, block_features, grad_mask,
                                    cfg_scale) for m in self.members]
        v = self.weights[0] * vs[0]
        for w, vm in zip(self.weights[1:], vs[1:]):
            v = v + w * vm
        return v

    def _pick(self, rects, t_scalar, padd_mask, att_gsa_mask, att_rca_mask,
              block_features, grad_mask, cfg_scale, record: bool = True) -> int:
        """Greedy winner at time t: score each member's Euler-extrapolated final
        layout, argmin of the time-scheduled proxy aggregate. Scores ONE layout
        (batch of 1) against the context bound by ``set_sample_context``."""
        hpwls, ovls = [], []
        with torch.no_grad():
            for member in self.members:
                v = self._member_velocity(member, rects, t_scalar, padd_mask,
                                          att_gsa_mask, att_rca_mask,
                                          block_features, grad_mask, cfg_scale)
                x1_hat = rects + (1.0 - float(t_scalar)) * v
                hpwls.append(proxy_hpwl(x1_hat[0], self._ctx))
                ovls.append(proxy_overlap(x1_hat[0], self._ctx))
        scores = combine_member_scores(hpwls, ovls, float(t_scalar), self.schedule_exponent)
        winner = min(range(len(scores)), key=scores.__getitem__)
        if record:
            self._picks.append({"t": float(t_scalar), "winner": winner})
        return winner

    # ------------------------------------------------------------------ #
    # Integration step (sample_floorplan_batch interface)
    # ------------------------------------------------------------------ #
    def step(
        self,
        rects: Tensor,
        t_start: float,
        t_end: float,
        padd_mask: Tensor,
        att_gsa_mask: Tensor,
        att_rca_mask: Tensor,
        block_features: Tensor,
        grad_mask: Tensor,
        solver: str = "midpoint",
        cfg_scale: float = 0.0,
        guidance_fn=None,
        guidance_scale: float = 0.0,
    ) -> Tensor:
        # The greedy pick stays UNGUIDED: it compares the members' learned velocities,
        # and the guidance correction is identical for every member, so adding it would
        # only offset all scores equally while costing one backward per member.
        if self.mode == "greedy":
            winner = self._pick(rects, t_start, padd_mask, att_gsa_mask, att_rca_mask,
                                block_features, grad_mask, cfg_scale)
            return self.members[winner].step(
                rects, t_start, t_end, padd_mask, att_gsa_mask, att_rca_mask,
                block_features, grad_mask, solver=solver, cfg_scale=cfg_scale,
                guidance_fn=guidance_fn, guidance_scale=guidance_scale)

        guided = guidance_fn is not None and guidance_scale != 0.0

        def evaluate(x: Tensor, t_scalar: float) -> Tensor:
            v = self._avg_velocity(x, t_scalar, padd_mask, att_gsa_mask,
                                   att_rca_mask, block_features, grad_mask,
                                   cfg_scale)
            # Guidance corrects the AVERAGED velocity, so it is applied once per
            # solver evaluation, not once per member.
            if guided:
                v = v + guidance_scale * guidance_fn(x, t_scalar, v)
            return v

        return ode_step(evaluate, rects, t_start, t_end, solver)

    # ------------------------------------------------------------------ #
    # Plain velocity (viz interface: _velocity_at_step calls forward directly)
    # ------------------------------------------------------------------ #
    def forward(
        self,
        rects: Tensor,
        t: Tensor,
        padd_mask: Tensor,
        att_gsa_mask: Tensor,
        att_rca_mask: Tensor,
        block_features: Tensor,
        grad_mask: Tensor,
    ) -> Tensor:
        """The velocity the integrator would use at (rects, t): the greedy
        winner's velocity when a sample context is set (picks here are not
        recorded — viz must not pollute the sampling stats), the weighted
        average otherwise (avg mode, or greedy without context — viz never
        aborts a run)."""
        t_scalar = float(t[0])
        if self.mode == "greedy" and self._ctx is not None:
            winner = self._pick(rects, t_scalar, padd_mask, att_gsa_mask, att_rca_mask,
                                block_features, grad_mask, cfg_scale=0.0, record=False)
            return self._member_velocity(self.members[winner], rects, t_scalar,
                                         padd_mask, att_gsa_mask, att_rca_mask,
                                         block_features, grad_mask, cfg_scale=0.0)
        return self._avg_velocity(rects, t_scalar, padd_mask, att_gsa_mask,
                                  att_rca_mask, block_features, grad_mask,
                                  cfg_scale=0.0)

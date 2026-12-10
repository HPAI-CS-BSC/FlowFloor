"""
Straightness / curvature estimators for sampled flow trajectories
=================================================================

Implements the trajectory-only estimators of Bansal, Roy, Rinaldo & Sarkar,
"On the Convergence and Straightness of Rectified Flow" (arXiv:2410.14949):

  gamma_1      average straightness   int_0^1 E||dv/dt||^2 dt            (eq. 7)
  gamma_2,T    piecewise straightness max over T equal intervals of the
               interval-mean of E||dv/dt||^2                            (eq. 7)
  S            Liu et al.'s criterion int_0^1 E||Z_1 - Z_0 - v_t(Z_t)||^2 dt

Their Theorem 2 bounds W2^2(sampled, target) by gamma_2,T / T^2 + eps^2, so these
numbers predict how many integration steps a model needs. On top of them this
module adds a scale-free straightness measure (velocity/chord cosine) and the
paired endpoint error of a step-count sweep.

Everything here is post-hoc arithmetic on a trajectory that was already sampled
— no model calls. Conventions:

  traj        (n+1, N, B, 4) float tensor: x_0 .. x_n for N candidates of ONE
              sample, B valid blocks, coords (cx, cy, w, h) in normalized die units
  time_steps  (n+1,) the integration grid t_0 = 0 .. t_n = 1
  step velocity v_i = (x_{i+1} - x_i) / (t_{i+1} - t_i),  i = 0 .. n-1.
              Under the euler solver this IS the paper's v_hat_{t_i}(Y_hat_{t_i});
              under midpoint it is the velocity at the step's midpoint.
  acceleration a_i = ||(v_i - v_{i-1}) / (t_i - t_{i-1})||^2 at grid point t_i,
              i = 1 .. n-1 (the summand of eq. 7, divided by dt^2).

Coordinates the model holds still (fixed blocks' w/h, preplaced blocks' whole
rect — ``build_grad_mask``) have identically zero velocity, so they add nothing
to the norms; ``d_eff`` (the count of movable coordinates) is what the
per-coordinate variants divide by, making samples with different block counts
comparable.
"""

from typing import Dict, List

import numpy as np
import torch

POS = slice(0, 2)   # cx, cy
SIZE = slice(2, 4)  # w, h


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
def step_velocities(traj: torch.Tensor, time_steps: torch.Tensor):
    """``(v, dt)``: v (n, N, B, 4) step velocities, dt (n,) step lengths."""
    t = time_steps.to(traj.dtype)
    dt = t[1:] - t[:-1]
    v = (traj[1:] - traj[:-1]) / dt.view(-1, 1, 1, 1)
    return v, dt


def _count(mask: torch.Tensor, sl=slice(None)) -> float:
    return float(mask[:, sl].sum())


# --------------------------------------------------------------------------- #
# Per-candidate and pooled straightness
# --------------------------------------------------------------------------- #
def straightness_metrics(traj: torch.Tensor, time_steps: torch.Tensor,
                         mask: torch.Tensor) -> Dict:
    """Per-candidate estimators plus the acceleration profiles they come from.

    Returns a dict of float64 numpy arrays:
      per candidate (N,): gamma1, gamma2, S (raw, summed over coordinates),
        their ``*_pc`` per-coordinate variants (/ d_eff), gamma1_pos_pc and
        gamma1_size_pc, S_rel = S / ||x_n - x_0||^2 and mean_cos (dt-weighted
        mean cosine of v_i with the chord);
      profiles (n-1, N): accel, accel_pos, accel_size (raw squared norms);
      profile_t (n-1,), dt (n,);
      d_eff, d_pos, d_size (counts of movable coordinates).
    """
    v, dt = step_velocities(traj, time_steps)
    # squared acceleration per coordinate at grid points t_1..t_{n-1}
    acc = ((v[1:] - v[:-1]) / dt[1:].view(-1, 1, 1, 1)) ** 2   # (n-1, N, B, 4)
    a = acc.sum(dim=(2, 3))                                 # (n-1, N)
    a_pos = acc[..., POS].sum(dim=(2, 3))
    a_size = acc[..., SIZE].sum(dim=(2, 3))
    w = dt[1:].view(-1, 1)                                  # quadrature weights for a_i

    gamma1 = (w * a).sum(0)
    gamma2 = a.max(0).values

    chord = traj[-1] - traj[0]                              # (N, B, 4)
    chord_sq = chord.pow(2).sum(dim=(1, 2))                 # (N,)
    S = (dt.view(-1, 1) * (chord.unsqueeze(0) - v).pow(2).sum(dim=(2, 3))).sum(0)

    chord_norm = chord_sq.sqrt()
    vn = v.flatten(2)                                                   # (n, N, D)
    cos = (vn * chord.flatten(1).unsqueeze(0)).sum(-1) / (
        vn.norm(dim=-1) * chord_norm.unsqueeze(0)).clamp_min(1e-12)
    mean_cos = (dt.view(-1, 1) * cos).sum(0)

    d_eff, d_pos, d_size = _count(mask), _count(mask, POS), _count(mask, SIZE)
    valid_chord = chord_norm > 1e-12
    nan = torch.full_like(gamma1, float("nan"))

    def np_(x):
        return x.detach().cpu().numpy().astype(np.float64)

    return {
        "gamma1": np_(gamma1), "gamma2": np_(gamma2), "S": np_(S),
        "gamma1_pc": np_(gamma1) / d_eff if d_eff else np_(nan),
        "gamma2_pc": np_(gamma2) / d_eff if d_eff else np_(nan),
        "S_pc": np_(S) / d_eff if d_eff else np_(nan),
        "gamma1_pos_pc": np_((w * a_pos).sum(0)) / d_pos if d_pos else np_(nan),
        "gamma1_size_pc": np_((w * a_size).sum(0)) / d_size if d_size else np_(nan),
        "S_rel": np_(torch.where(valid_chord, S / chord_sq.clamp_min(1e-24), nan)),
        "mean_cos": np_(torch.where(valid_chord, mean_cos, nan)),
        "chord_rms": np_(chord_norm) / np.sqrt(d_eff) if d_eff else np_(nan),
        "accel": np_(a), "accel_pos": np_(a_pos), "accel_size": np_(a_size),
        "profile_t": np_(time_steps.double()[1:-1]), "dt": np_(dt),
        "d_eff": d_eff, "d_pos": d_pos, "d_size": d_size,
    }


def gamma2_T(profile: np.ndarray, profile_t: np.ndarray, T: int) -> float:
    """Re-bin a (fine-grid) acceleration profile into T equal intervals of [0, 1]
    and return the max interval-mean — the PWS parameter gamma_2,T for a T-step
    integration, estimated from the reference trajectory. Grid points falling in
    no interval's interior are assigned by ``floor(t * T)``; t = 1 belongs to the
    last interval. Intervals that receive no grid point (T > n-1) are skipped."""
    bins = np.minimum((np.asarray(profile_t) * T + 1e-9).astype(int), T - 1)
    means = [profile[bins == k].mean() for k in range(T) if np.any(bins == k)]
    return float(max(means))


def pooled_gammas(metrics: Dict, sweep_T: List[int]) -> Dict:
    """The paper's exact pooled form (eq. 7): the expectation over the N
    candidates is taken BEFORE the max. Per-coordinate (/ d_eff) throughout so
    samples of different sizes are comparable. ``gamma2_T`` holds gamma_2,T for
    every T in ``sweep_T`` (and for the reference n itself)."""
    d = metrics["d_eff"]
    prof = metrics["accel"].mean(axis=1) / d if d else metrics["accel"].mean(axis=1) * np.nan
    w = metrics["dt"][1:]
    n_ref = len(metrics["dt"])
    Ts = sorted(set(int(T) for T in sweep_T) | {n_ref})
    return {
        "gamma1_pc": float((w * prof).sum()),
        "gamma2_pc": float(prof.max()),
        "S_pc": float(np.mean(metrics["S_pc"])),
        "gamma2_T_pc": {int(T): gamma2_T(prof, metrics["profile_t"], T) for T in Ts},
        "profile_pc": prof,
    }


def curvature_mass_quantiles(profile: np.ndarray, profile_t: np.ndarray,
                             w: np.ndarray) -> Dict[str, float]:
    """t by which a fraction q (50, 90, 99 %) of int a(t) dt has accumulated."""
    qs = (0.5, 0.9, 0.99)
    mass = np.cumsum(w * profile)
    if mass[-1] <= 0:
        return {f"t{int(round(q * 100))}": float("nan") for q in qs}
    mass = mass / mass[-1]
    return {f"t{int(round(q * 100))}": float(profile_t[min(np.searchsorted(mass, q), len(mass) - 1)])
            for q in qs}


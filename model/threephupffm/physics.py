"""Unbalanced three-phase power-flow physics for 3PHUPFFM.

`kcl_residual` is the differentiable training/eval residual (torch, float32-safe);
`cci_solve` is a NumPy current-injection solver (volt-var aware through `Feeder.demand`) used to warm-start from a model
prediction (the analogue of GridSFM's IPOPT warm start, paper section 6.3).
"""
from __future__ import annotations

import time
from types import SimpleNamespace

import numpy as np
import torch


def _scatter(values, index, n):
    return torch.zeros(n, dtype=values.dtype, device=values.device).index_add_(0, index, values)


def applied_pq(v_re, v_im, b):
    """Load-convention circuit (P, Q) after volt-var action at V; torch twin of `Feeder.applied`
    (gang-worst measured voltage -> Q(V) curve -> apparent-power saturation), differentiable."""
    a, c, hb = b["ctl_a"], b["ctl_b"], b["ctl_hasb"].to(v_re.dtype)
    dr, di = v_re[a] - v_re[c] * hb, v_im[a] - v_im[c] * hb
    meas = (dr.square() + di.square() + 1e-20).sqrt() * b["ctl_scale"]   # eps: finite grad at 0 V (pads)
    kind = b["ctl_kind"]
    vm = torch.where(kind == 0, meas, torch.where(kind == 1, torch.ones_like(meas), torch.full_like(meas, -1e9))).amax(1)
    xs, ys = b["ctl_xs"], b["ctl_ys"]
    ramp = ((vm[:, None] - xs[:, :-1]) / (xs[:, 1:] - xs[:, :-1])).clamp(0, 1)
    q = (ys[:, :1] + ((ys[:, 1:] - ys[:, :-1]) * ramp).sum(1, keepdim=True)).squeeze(1)[b["cel_owner"]]
    sn, lim, idx = b["cel_sn"], b["cel_sat"], b["cel_inj"]
    p = -b["p"][idx] / sn
    sat = p.square() + q.square() > lim.square()
    q = torch.where(sat, torch.maximum(torch.minimum(q, lim), -lim), q)
    p = torch.where(sat, (lim.square() - q.square()).clamp_min(1e-12).sqrt(), p)
    return b["p"].scatter(0, idx, -p * sn), b["q"].scatter(0, idx, -q * sn)


def kcl_residual(e_re, e_im, b):
    """Normalised KCL mismatch r_i / |Y_ii| (voltage pu) at V = V_base + e, volt-var included.

    Expanded around the base so float32 never subtracts two large currents:
        Y V = Y V_base + ysum * e + sum_{j != i} Y_ij (e_j - e_i)
    with Y V_base precomputed in float64. Non-free terminals are zeroed.
    """
    n, src, dst = e_re.numel(), b["src"], b["dst"]
    de_re, de_im = e_re[src] - e_re[dst], e_im[src] - e_im[dst]
    g, bb = b["edge_g"], b["edge_b"]
    i_re = b["ibase_re"] + _scatter(g * de_re - bb * de_im, dst, n) + b["ysum_re"] * e_re - b["ysum_im"] * e_im
    i_im = b["ibase_im"] + _scatter(g * de_im + bb * de_re, dst, n) + b["ysum_re"] * e_im + b["ysum_im"] * e_re
    v_re, v_im = b["vbase_re"] + e_re, b["vbase_im"] + e_im
    p, q = applied_pq(v_re, v_im, b)
    fr, to = b["inj_fr"], b["inj_to"]
    dv_re, dv_im = v_re[fr] - v_re[to], v_im[fr] - v_im[to]
    den = (dv_re.square() + dv_im.square()).clamp_min(1e-8)
    # conj(S / dV) = (P dVr + Q dVi + j (P dVi - Q dVr)) / |dV|^2
    c_re = (p * dv_re + q * dv_im) / den
    c_im = (p * dv_im - q * dv_re) / den
    i_re = i_re + _scatter(c_re, fr, n) - _scatter(c_re, to, n)
    i_im = i_im + _scatter(c_im, fr, n) - _scatter(c_im, to, n)
    mask = b["free"].to(e_re.dtype)
    return i_re / b["adiag"] * mask, i_im / b["adiag"] * mask


def cci_solve(feeder, v0, powers, tol=1e-8, max_iter=150, state=None):
    """Current-injection fixed point from start `v0` with the feeder's cached LU, using
    the acceptance rule (max |residual| and max |step| <= tol), at a control state (taps
    and capacitor banks held there; default: the saved state). A residual is also accepted
    at its float64 resolution (`Feeder.residual_floor`), which exceeds `tol` at the ends of
    near-zero impedances; the step rule still bounds the voltage error.
    Returns (voltage, iterations, converged, seconds)."""
    v, start = np.asarray(v0, complex).copy(), time.perf_counter()
    for it in range(max_iter + 1):
        r = feeder.residual(v, powers, state)
        delta = feeder.solve(r, state)
        if np.max(np.abs(delta)) <= tol and np.all(np.abs(r) <= tol + feeder.residual_floor(v, state)):
            return v, it, True, time.perf_counter() - start
        if it == max_iter or not np.isfinite(delta).all():
            break
        v[feeder.free] -= delta
    return v, it, False, time.perf_counter() - start


def settle(feeder, powers, source, state=None, max_passes=60, tol=1e-8):
    """Exact control loop from a start state (default: the saved one): solve the power flow,
    let every regulator and capacitor controller apply its rule once (`Feeder.control_step`),
    and repeat until none moves. Returns a namespace with the final `state` and `voltage`,
    `passes` (control steps taken), `settled` (a fixed point was reached; False on a cycle
    or after `max_passes`), `converged` (every power flow solved), `iters`, and the power
    flow at the start state (`start_voltage`, `start_iters`, `start_seconds`)."""
    state = feeder.saved_state if state is None else state
    v, seen, iters, first = feeder.base_voltage(source, state), {state.key()}, 0, None
    for passes in range(max_passes + 1):
        v, n, converged, seconds = cci_solve(feeder, v, powers, tol, state=state)
        if not converged:           # a warm start from the previous state can fail: retry cold
            v, n, converged, seconds = cci_solve(feeder, feeder.base_voltage(source, state), powers, tol, state=state)
        iters += n
        first = (v.copy(), n, seconds) if first is None else first
        result = SimpleNamespace(state=state, voltage=v, passes=passes, settled=False, converged=converged, iters=iters,
                                 start_voltage=first[0], start_iters=first[1], start_seconds=first[2])
        if not converged:
            return result
        following = feeder.control_step(v, state)
        if following.same(state):
            result.settled = True
            return result
        if following.key() in seen or passes == max_passes:
            return result
        seen.add(following.key())
        state = following

"""Corpus loading, feature construction and batching for 3PHUPFFM.

A sample is one feeder scenario as a terminal-level graph. Everything electrical is
complex and kept as (re, im) float pairs so it runs on CPU / CUDA / MPS alike.

Voltage parameterisation (GridSFM's "prior + learned correction"). The base is two
current-injection (CCI) iterations from no-load, V_1 and V_2, Aitken-extrapolated along the
second step with the contraction rate estimated from the two KCL residuals (no extra solve):

    V_a = V_2 + c (V_2 - V_1),    c = rho / (1 - rho),    rho = max|r(V_2)| / max|r(V_1)|
    V   = V_a + s * u * delta,    u = V_noload / |V_noload|  (local phasor frame)

The base costs two sparse solves with the feeder's cached LU, so the model is compared
with two CCI iterations at equal solve count. EDA on 150 training feeders with volt-var
control: Vm MAE 5.5e-5 pu for two CCI steps, 9.4e-6 after the extrapolation (rho median
0.015, p99 0.15). Inputs include both steps, rho and the KCL residual at V_a. The
per-scenario scale s is V_a's max normalised KCL residual; max|V - V_a| / s has median 1.0
and p99 4.8, so delta is O(1).

Volt-var: every controlled inverter's Q follows its Q(V) curve at the gang-worst measured
voltage, with apparent-power saturation (`Feeder.applied`, a port of mlpf's
`VoltVarSparsePhysics.applied_powers`). Each CCI step, the KCL residual and the physics
loss evaluate the control at the current voltage.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu

SET_KEYS = ("powers", "source", "voltage", "valid", "iters", "seconds")
STATE_KEYS = ("state_tap", "state_cap", "settled_tap", "settled_cap", "settled", "passes", "settle_seconds")   # corpus v4
SETS = ("train", "id_test", "eval", "stress")
BUS_KEYS = ("bus_index", "bus_phase", "bus_name", "bus_terminal")   # one row per bus phase
RW_STEPS = 8          # random-walk return probabilities at 2, 4, ..., 16 hops
N_STATIC = 5 + 2 + 2 + 2 + 2 + RW_STEPS   # phase, fixed/source, kV/|Yii|, angle(Yii), depth, RW
N_DYNAMIC = 16
N_CONTROL = 26                    # 12 per switched bank + 14 per regulator unit
N_BANK = 12
RHO_CAP = 0.5         # no extrapolation when the iteration is not clearly contracting
CURVE_K = 8           # Q(V) breakpoints per controller (flat-padded)
NODE_DIM = N_STATIC + N_DYNAMIC + N_CONTROL   # control features last: older weights read a prefix
EDGE_DIM = 5
SIGNAL_DIM = 3        # per case: how fast the fixed-point iteration contracts (`Feeder.contraction`)
S_SCALE = 1e3         # asinh(S * S_SCALE): pu injections span ~1e-4 .. 1
D_SCALE = 1e2         # asinh(dV * D_SCALE): prior voltage drops span ~1e-4 .. 0.4 pu
SCALE_FLOOR = 1e-7    # float32 storage floor of the KCL residual
FLOW_FLOOR = 1e-9     # pu: below this a regulator carries no power and has no flow direction
ROUNDING = 16 * np.finfo(float).eps   # float64 floor of a terminal current, relative to |Y| |V|


def _asinh(x, scale):
    return np.arcsinh(np.asarray(x) * scale)


class ControlState(NamedTuple):
    """Discrete control state of a feeder: the tap position of every controlled regulator
    unit and the closed flag of every switched capacitor bank."""
    tap: np.ndarray
    cap: np.ndarray

    def same(self, other):
        return np.array_equal(self.tap, other.tap) and np.array_equal(self.cap, other.cap)

    def key(self):
        return np.asarray(self.tap, np.int64).tobytes() + np.asarray(self.cap, bool).tobytes()


class Feeder:
    """One feeder: static graph/physics arrays plus its scenario sets (all NumPy)."""

    def __init__(self, path: Path, split: str, sets=None):
        """`sets`: scenario sets to read (default: all); the others stay on disk."""
        with np.load(path) as arrays:
            self._init_arrays(Path(path).stem, split, arrays, sets)

    @classmethod
    def from_arrays(cls, name, arrays, lu):
        feeder = cls.__new__(cls)
        feeder._init_arrays(name, "inference", arrays)
        feeder._lu = lu
        return feeder

    def _init_arrays(self, name, split, z, sets=None):
        self.name, self.split = name, split
        n = len(z["phase"])
        self.n = n
        self.y = sparse.csr_matrix((z["y_data"], z["y_indices"], z["y_indptr"]), shape=(n, n))
        self.y.sort_indices()
        self._row = np.repeat(np.arange(n), np.diff(self.y.indptr))
        self._empty = np.diff(self.y.indptr) == 0
        self.free, self.fixed, self.src_pos = z["free"], z["fixed"], z["src_pos"]
        self.R = z["no_load_response"]
        self.inj_fr, self.inj_to, self.inj_is_load = z["inj_fr"], z["inj_to"], z["inj_is_load"]
        self.phase = z["phase"].astype(np.int64)
        self.sets = {s: {k: z[f"{s}/{k}"] for k in SET_KEYS + STATE_KEYS if f"{s}/{k}" in z}
                     for s in SETS if f"{s}/valid" in z and (sets is None or s in sets)}
        self._static(z["vn_kv"])
        self._controls(z)
        self._discrete(z)
        # Bus-phase -> terminal map (V of bus phase k is V[bus_terminal[k]]; -1 = de-energised)
        self.buses = {k: z[k] for k in BUS_KEYS} if "bus_terminal" in z else None
        # Saved operating point (load-convention circuit powers, nominal source voltages)
        self.baseline_powers = z["baseline_powers"] if "baseline_powers" in z else None
        self.baseline_source = z["baseline_source"] if "baseline_source" in z else None
        self._lu = None

    def _discrete(self, z):
        """Regulator units and switched capacitor banks (absent in pre-control archives).
        A control state changes Y only on their terminals: `_nodes` lists those terminals
        and `_pos` the stored entries of Y that a state can change."""
        take = lambda key, default: np.asarray(z[key]) if key in z else default
        zero = np.zeros(0)
        self.cap_term = take("cap_term", np.zeros((0, 3), int)).astype(np.int64)
        self.cap_y, self.cap_meas = take("cap_y", np.zeros((0, 3), complex)), take("cap_meas", np.zeros((0, 3), int))
        self.cap_von, self.cap_voff = take("cap_von", zero), take("cap_voff", zero)
        self.cap_state0 = take("cap_state0", zero).astype(bool)
        self.reg_term = take("reg_term", np.zeros((0, 4), int)).astype(np.int64)
        self.reg_prim, self.reg_ratio = take("reg_prim", np.zeros((0, 2, 2), complex)), take("reg_ratio", np.zeros((0, 2)))
        for key in ("wind", "min", "max", "tap0", "meas", "owner"):
            setattr(self, f"reg_{key}", take(f"reg_{key}", zero).astype(np.int64))
        self.reg_step, self.reg_lower, self.reg_upper = (take(f"reg_{k}", zero) for k in ("step", "lower", "upper"))
        self.reg_gang, self.reg_lock = take("reg_gang", zero).astype(bool), take("reg_lock", zero).astype(np.int64)
        # Table rows behind the state: trafo1ph (index, bus, circuit) per unit, shunt index per bank.
        self.reg_row = take("reg_row", np.zeros((0, 3), int)).astype(np.int64)
        self.cap_row = take("cap_row", zero).astype(np.int64)
        self.saved_state = ControlState(self.reg_tap0.copy(), self.cap_state0.copy())

        nodes = np.unique(np.r_[self.reg_term.ravel(), self.cap_term[self.cap_term >= 0]])
        local = np.full(self.n + 1, -1)
        local[nodes] = np.arange(len(nodes))
        self._nodes, self._reg_loc, self._cap_loc = nodes, local[self.reg_term], local[self.cap_term]
        i = np.r_[np.repeat(self._reg_loc, 4, 1).ravel(), self._cap_loc[self._cap_loc >= 0]]
        j = np.r_[np.tile(self._reg_loc, 4).ravel(), self._cap_loc[self._cap_loc >= 0]]
        pairs = np.unique(np.stack([i, j], 1), axis=0).astype(np.int64)
        self._pos_i, self._pos_j = pairs[:, 0], pairs[:, 1]
        pos = []
        for row, col in zip(nodes[self._pos_i], nodes[self._pos_j]):
            lo, hi = self.y.indptr[row], self.y.indptr[row + 1]
            k = lo + np.searchsorted(self.y.indices[lo:hi], col)
            assert k < hi and self.y.indices[k] == col, f"{self.name}: Y lacks a controlled entry"
            pos.append(k)
        self._pos = np.asarray(pos, np.int64)
        self._stamps0 = self._stamps(self.reg_tap0)
        free_pos = np.full(self.n, -1)
        free_pos[self.free] = np.arange(len(self.free))
        self._nodes_free = free_pos[nodes] >= 0          # controlled terminals that are unknowns
        self._nodes_row = free_pos[nodes][self._nodes_free]
        self._woodbury, self._states = None, {}
        # Terminals the control rules read: measured ones and the controlled windings / banks.
        self.control_nodes = np.unique(np.r_[nodes, self.reg_meas, self.cap_meas[self.cap_meas >= 0]]).astype(np.int64)
        self._watch_free = free_pos[self.control_nodes] >= 0
        self._watch_row = free_pos[self.control_nodes][self._watch_free]

    def _stamps(self, tap):
        """Admittance block (4 x 4 over its winding terminals) of every regulator unit at `tap`."""
        ratio = self.reg_ratio.copy()
        ratio[np.arange(len(ratio)), self.reg_wind] /= 1 + self.reg_step * np.asarray(tap) / 100
        ports = np.zeros((len(ratio), 2, 4))
        ports[:, 0, 0], ports[:, 0, 1], ports[:, 1, 2], ports[:, 1, 3] = ratio[:, 0], -ratio[:, 0], ratio[:, 1], -ratio[:, 1]
        return np.einsum("uia,uij,ujb->uab", ports, self.reg_prim, ports)

    @property
    def woodbury(self):
        """Y_ff^-1 E for the controlled free terminals: lets the saved-state LU solve any state."""
        if self._woodbury is None:
            unit = np.zeros((len(self.free), len(self._nodes_row)), complex)
            unit[self._nodes_row, np.arange(len(self._nodes_row))] = 1
            self._woodbury = self.lu.solve(unit) if unit.size else unit
        return self._woodbury

    def _delta(self, state):
        """Change of Y on the controlled terminals (m x m) from the saved state to `state`."""
        m = len(self._nodes)
        delta = np.zeros((m, m), complex)
        if len(self.reg_tap0):
            np.add.at(delta, (self._reg_loc[:, :, None], self._reg_loc[:, None, :]),
                      self._stamps(state.tap) - self._stamps0)
        if len(self.cap_state0):
            change = (np.asarray(state.cap, float) - self.cap_state0)[:, None] * self.cap_y
            ok = self._cap_loc >= 0
            np.add.at(delta, (self._cap_loc[ok], self._cap_loc[ok]), change[ok])
        return delta

    def shifted(self, v, state, new):
        """Voltage `v` of control state `state` taken to state `new` with every injected
        current held: exact for the linear network and without a sparse solve. Only the
        entries on `control_nodes` (all that the control rules read) are updated."""
        out = np.array(v, complex)
        if new.same(state) or not self._nodes_free.any():
            return out
        f, after = self._nodes_free, self._delta(new)
        drawn = ((after - self._delta(state)) @ out[self._nodes])[f]      # current the change of Y draws at v
        core = np.linalg.solve(np.eye(f.sum()) + after[np.ix_(f, f)] @ self.woodbury[self._nodes_row], drawn)
        out[self.control_nodes[self._watch_free]] -= self.woodbury[self._watch_row] @ core
        return out

    def rule_settle(self, v, state=None, max_passes=60):
        """The control loop on the linear network: every controller applies its rule once per
        pass (`control_step`) and the voltages follow with the injected currents held
        (`shifted`), so no power flow is solved. Returns (the state at rest, True, the
        voltage there), with the last state and False on a cycle or after `max_passes`."""
        start = self.saved_state if state is None else state
        now, u, seen = start, v, {start.key()}
        for _ in range(max_passes):
            new = self.control_step(u, now)
            if new.same(now):
                return now, True, u
            now, u = new, self.shifted(v, start, new)
            if now.key() in seen:
                return now, False, u
            seen.add(now.key())
        return now, False, u

    def _at(self, state):
        """None at the saved state, else (Y, delta of Y on the controlled terminals,
        (I + D W)^-1 for the Woodbury correction), cached per state."""
        if state is None or state.same(self.saved_state):
            return None
        key = state.key()
        hit = self._states.get(key)
        if hit is None:
            delta = self._delta(state)
            data = self.y.data.copy()
            data[self._pos] += delta[self._pos_i, self._pos_j]
            y = sparse.csr_matrix((data, self.y.indices, self.y.indptr), shape=self.y.shape)
            f = self._nodes_free
            inverse = np.linalg.inv(np.eye(f.sum()) + delta[np.ix_(f, f)] @ self.woodbury[self._nodes_row])
            if len(self._states) >= 32:
                self._states.pop(next(iter(self._states)))
            hit = self._states[key] = (y, delta, inverse)
        return hit

    def y_at(self, state=None):
        """Admittance matrix at a control state (same sparsity as the saved-state Y)."""
        hit = self._at(state)
        return self.y if hit is None else hit[0]

    def solve(self, rhs, state=None):
        """Y_ff(state)^-1 rhs: one sparse solve with the saved-state LU, corrected exactly for
        the state's change of Y on the controlled terminals (Woodbury)."""
        x, hit = self.lu.solve(rhs), self._at(state)
        if hit is None:
            return x
        _, delta, inverse = hit
        f = self._nodes_free
        return x - self.woodbury @ (inverse @ (delta[np.ix_(f, f)] @ x[self._nodes_row]))

    def control_step(self, v, state=None):
        """State after every controller applies its rule once at voltage v. A switched bank
        opens at mean |V| >= v_off and closes at <= v_on; a regulator unit moves one tap
        towards its band (gang: on the lowest / highest phase), within its tap limits, and
        holds when locked against the direction of power flow or carrying no power.
        Unchanged state = settled."""
        state = self.saved_state if state is None else state
        tap, cap = np.array(state.tap, np.int64), np.array(state.cap, bool)
        if len(cap):
            ok = self.cap_meas >= 0
            mean = (np.abs(v[self.cap_meas.clip(0)]) * ok).sum(1) / ok.sum(1)
            cap = np.where(cap & (mean >= self.cap_voff), False, np.where(~cap & (mean <= self.cap_von), True, cap))
        if len(tap):
            vm, own, count = np.abs(v[self.reg_meas]), self.reg_owner, len(self.reg_gang)
            lowest, highest = np.full(count, np.inf), np.full(count, -np.inf)
            np.minimum.at(lowest, own, vm); np.maximum.at(highest, own, vm)
            low, high = (np.where(self.reg_gang[own], group[own], vm) for group in (lowest, highest))
            move = np.where((low < self.reg_lower) & (tap < self.reg_max), 1,
                            np.where((high > self.reg_upper) & (tap > self.reg_min), -1, 0))
            move = np.where(self.regulator_held(v, state)[own], 0, move)   # an idle regulator holds either way
            tap = tap + move
        return ControlState(tap, cap)

    def regulator_power(self, v, state=None):
        """Active power entering each regulator at its tap-side windings (pu, negative when
        power flows from the supply side to the tap side)."""
        tap = self.saved_state.tap if state is None else state.tap
        vt = v[self.reg_term]
        current = np.einsum("uab,ub->ua", self._stamps(tap), vt)
        first = (2 * self.reg_wind)[:, None]
        va, vb, ia = (np.take_along_axis(x, first + k, 1)[:, 0] for x, k in ((vt, 0), (vt, 1), (current, 0)))
        total = np.zeros(len(self.reg_gang))
        np.add.at(total, self.reg_owner, ((va - vb) * np.conj(ia)).real)
        return total

    def _static(self, vn_kv):
        n, y = self.n, self.y
        coo = y.tocoo()
        off = coo.row != coo.col
        # Physics edges: every off-diagonal Y entry; I[dst] += Y[dst, src] * V[src].
        self.dst, self.src = coo.row[off].astype(np.int64), coo.col[off].astype(np.int64)
        y_off, self._off = coo.data[off], off          # coo keeps the stored (CSR) order
        diag = y.diagonal()
        self.adiag = np.abs(diag).clip(1e-12)
        self.ysum = np.asarray(y.sum(axis=1)).ravel()     # shunt part: sum_j Y_ij
        self.edge_g, self.edge_b = y_off.real, y_off.imag
        k = y_off / np.sqrt(self.adiag[self.dst] * self.adiag[self.src])
        self.edge_static = np.stack(
            [k.real, k.imag, np.log10(np.abs(y_off).clip(1e-12))], 1).astype(np.float32)

        # Topology PE: hop depth from the source terminals + random-walk return probs.
        strong = np.abs(k) > 1e-6            # drop numerical-noise couplings
        adj = sparse.csr_matrix((np.ones(strong.sum()), (self.dst[strong], self.src[strong])), shape=(n, n))
        adj = ((adj + adj.T) > 0).astype(np.float64)
        sources = self.fixed[self.src_pos]
        depth = csgraph.shortest_path(adj, unweighted=True, indices=sources).min(0)
        finite = np.isfinite(depth)
        depth[~finite] = depth[finite].max() + 1 if finite.any() else 0
        deg = np.asarray(adj.sum(1)).ravel().clip(1)
        walk = sparse.diags(1 / deg) @ adj
        step2, power, rw = (walk @ walk).tocsr(), sparse.identity(n, format="csr"), []
        for _ in range(RW_STEPS):
            power = (power @ step2).tocsr()
            rw.append(power.diagonal())

        phase_onehot = np.zeros((n, 5))
        phase_onehot[np.arange(n), np.clip(self.phase + 1, 0, 4)] = 1   # other, N, A, B, C
        is_fixed = np.zeros(n); is_fixed[self.fixed] = 1
        is_source = np.zeros(n); is_source[sources] = 1
        self.static = np.column_stack([
            phase_onehot, is_fixed, is_source,
            np.log10(np.nan_to_num(vn_kv, nan=1.0).clip(1e-3)), np.log10(self.adiag),
            np.cos(np.angle(diag)), np.sin(np.angle(diag)), np.log1p(depth),
            depth / max(depth.max(), 1), *rw,
        ]).astype(np.float32)
        self.monitored = (self.phase >= 1) & (self.phase <= 3)
        self.free_mask = np.zeros(n, bool); self.free_mask[self.free] = True

    def _controls(self, z):
        a, b, mode = z["ctl_meas_a"], z["ctl_meas_b"], z["ctl_meas_mode"]
        # Measurement kind: 0 = |V_a - V_b| * scale, 1 = constant 1.0 pu, 2 = unused.
        self.ctl_kind = np.where((mode == 0) & (a < 0), 2, mode).astype(np.int64)
        self.ctl_a, self.ctl_b, self.ctl_hasb = a.clip(0).astype(np.int64), b.clip(0).astype(np.int64), b >= 0
        self.ctl_scale = z["ctl_meas_scale"]
        xs, ys = z["ctl_xs"], z["ctl_ys"]
        pad = CURVE_K - xs.shape[1]
        assert pad >= 0, f"{self.name}: Q(V) curve with more than {CURVE_K} points"
        self.ctl_xs = np.concatenate([xs, xs[:, -1:] + np.arange(1, pad + 1)], 1)
        self.ctl_ys = np.concatenate([ys, np.repeat(ys[:, -1:], pad, 1)], 1)
        self.ctl_element, self.ctl_owner = z["ctl_element"].astype(np.int64), z["ctl_owner"].astype(np.int64)
        self.ctl_sn, self.ctl_sat = z["ctl_sn"], z["ctl_sat"]
        cap = np.zeros(self.n)
        np.add.at(cap, self.inj_fr[self.ctl_element], self.ctl_sn)
        self.ctl_capacity = cap

    def count(self, set_name):
        return len(self.sets[set_name]["valid"]) if set_name in self.sets else 0

    def base_voltage(self, source, state=None):
        """No-load voltage (exact at any control state, without a sparse solve)."""
        v = np.zeros(self.n, complex)
        v[self.fixed[self.src_pos]] = source
        v[self.free] = self.R @ source
        hit = self._at(state)
        if hit is not None:
            _, delta, inverse = hit
            mismatch = (delta @ v[self._nodes])[self._nodes_free]
            v[self.free] -= self.woodbury @ (inverse @ mismatch)
        return v

    def control_voltage(self, v):
        """Gang-worst measured voltage per controller."""
        meas = np.abs(v[self.ctl_a] - np.where(self.ctl_hasb, v[self.ctl_b], 0)) * self.ctl_scale
        return np.where(self.ctl_kind == 0, meas, np.where(self.ctl_kind == 1, 1.0, -np.inf)).max(1)

    def applied(self, v, powers):
        """Circuit powers (load convention) after volt-var action at voltage v."""
        if not len(self.ctl_element):
            return powers
        vm = self.control_voltage(v)
        xs, ys = self.ctl_xs, self.ctl_ys      # piecewise-linear, clamped at the ends (== np.interp)
        q = ys[:, 0] + (np.diff(ys) * np.clip((vm[:, None] - xs[:, :-1]) / np.diff(xs), 0, 1)).sum(1)
        q = q[self.ctl_owner]
        p = -powers[self.ctl_element].real / self.ctl_sn
        lim = self.ctl_sat
        sat = p ** 2 + q ** 2 > lim ** 2
        q = np.where(sat, np.clip(q, -lim, lim), q)
        p = np.where(sat, np.sqrt(np.maximum(lim ** 2 - q ** 2, 0)), p)   # native: keep Q, cut P
        out = np.array(powers, complex)
        out[self.ctl_element] = -(p + 1j * q) * self.ctl_sn
        return out

    def circuit_currents(self, v, applied):
        """Terminal currents drawn by constant-PQ circuits at fixed powers (positive = demand)."""
        current = np.conj(applied / (v[self.inj_fr] - v[self.inj_to]))
        out = np.zeros(self.n, complex)
        np.add.at(out, self.inj_fr, current)
        np.add.at(out, self.inj_to, -current)
        return out

    def demand(self, v, powers):
        return self.circuit_currents(v, self.applied(v, powers))

    @property
    def lu(self):
        """Cached sparse LU of Y_ff (one factorisation per feeder topology)."""
        if self._lu is None:
            self._lu = splu(self.y[self.free][:, self.free].tocsc())
        return self._lu

    def currents(self, v, state=None):
        """Y V at a control state, summed over branch voltage differences:
        (Y V)_i = (sum_j Y_ij) V_i + sum_j Y_ij (V_j - V_i). Across a near-zero impedance
        (|Y| ~ 1e9 pu) the plain product leaves independent rounding at both ends, which
        the solve turns into voltage noise; here the two ends get equal and opposite terms."""
        y = self.y_at(state)
        terms = np.zeros((2, y.nnz + 1), complex)             # one spare entry: empty last rows
        terms[0, :-1], terms[1, :-1] = y.data, y.data * (v[y.indices] - v[self._row])
        both = np.add.reduceat(terms, y.indptr[:-1], axis=1)
        both[:, self._empty] = 0
        return both[0] * v + both[1]

    def residual(self, v, powers, state=None):
        """KCL mismatch Y V + demand on free terminals (current pu)."""
        return (self.currents(v, state) + self.demand(v, powers))[self.free]

    def residual_floor(self, v, state=None):
        """Float64 resolution of `residual` (current pu): a branch current is known only to
        |Y| times the spacing of the stored voltages."""
        return ROUNDING * (abs(self.y_at(state)) @ np.abs(v))[self.free]

    def step(self, v, powers, r=None, state=None):
        """One CCI iteration with the cached LU (control evaluated at v)."""
        v = v.copy()
        v[self.free] -= self.solve(self.residual(v, powers, state) if r is None else r, state)
        return v

    def base(self, powers, source, state=None):
        """(V_1, V_2, rho, V_a): two CCI steps and their Aitken extrapolation (two solves)."""
        v1 = self.step(self.base_voltage(source, state), powers, state=state)
        r1 = self.residual(v1, powers, state)
        v2 = self.step(v1, powers, r1, state)
        a = self.adiag[self.free]
        rho = np.abs(self.residual(v2, powers, state) / a).max() / max(np.abs(r1 / a).max(), 1e-300)
        c = rho / (1 - rho) if rho < RHO_CAP else 0.0
        return v1, v2, rho, v2 + c * (v2 - v1)

    def linearized(self, powers, source, state=None):
        """One CCI step from no-load (== mlpf `linearized_voltage`)."""
        return self.step(self.base_voltage(source, state), powers, state=state)

    @property
    def control_impedance(self):
        """Driving-point impedance (pu) at every controlled terminal (zero where it is fixed)."""
        z = np.zeros(len(self._nodes), complex)
        z[self._nodes_free] = self.woodbury[self._nodes_row, np.arange(len(self._nodes_row))]
        return z

    def rule_on(self, v, state):
        """What the exact rules ask for at voltage `v` and control state `state`, taken to
        its end in one go: (closed per bank after its rule, tap move per unit that brings
        it into its band, within its tap limits and zero where the regulator holds)."""
        closed, jump = np.asarray(state.cap, bool), np.zeros(len(state.tap), np.int64)
        if len(closed):
            ok = self.cap_meas >= 0
            vm = (np.abs(v[self.cap_meas.clip(0)]) * ok).sum(1) / ok.sum(1)
            closed = np.where(closed & (vm >= self.cap_voff), False, np.where(~closed & (vm <= self.cap_von), True, closed))
        if len(jump):
            tap, own = np.asarray(state.tap, float), self.reg_owner
            vm = np.abs(v[self.reg_meas])
            lowest, highest = np.full(len(self.reg_gang), np.inf), np.full(len(self.reg_gang), -np.inf)
            np.minimum.at(lowest, own, vm); np.maximum.at(highest, own, vm)
            low, high = (np.where(self.reg_gang[own], group[own], vm) for group in (lowest, highest))
            step = self.reg_step / 100                         # one tap step is worth step * V
            up, down = self.reg_max - tap, tap - self.reg_min
            room_up, room_down = np.full(len(self.reg_gang), np.inf), np.full(len(self.reg_gang), np.inf)
            np.minimum.at(room_up, own, up); np.minimum.at(room_down, own, down)
            up, down = (np.where(self.reg_gang[own], room[own], own_room) for room, own_room in ((room_up, up), (room_down, down)))
            jump = np.where(low < self.reg_lower, np.minimum(np.ceil((self.reg_lower - low) / (step * low.clip(0.05))), up),
                            np.where(high > self.reg_upper,
                                     -np.minimum(np.ceil((high - self.reg_upper) / (step * high.clip(0.05))), down), 0))
            jump = np.where(self.regulator_held(v, state)[own], 0, jump).astype(np.int64)
        return closed, jump

    def regulator_held(self, v, state):
        """Per regulator: locked against the direction of power flow, or carrying no power."""
        if not self.reg_lock.any():
            return np.zeros(len(self.reg_gang), bool)
        power = self.regulator_power(v, state)
        return ((self.reg_lock == 1) & ~(power < -FLOW_FLOOR)) | ((self.reg_lock == 2) & ~(power > FLOW_FLOOR))

    def control_features(self, v, state, rest=None):
        """(n, N_CONTROL) inputs that describe each switched bank (on its measured terminals)
        and each regulator unit (on its tap-side terminal) at control state `state`, with the
        exact rules evaluated on voltage `v` (the model's base): margins to the thresholds,
        the move the rule asks for (`rule_on`), the voltage a move is worth, and where the
        linearised control loop comes to rest (`rest` = `rule_settle(v, state)`): its
        move and the margins left to the thresholds / band edges at that state."""
        x = np.zeros((self.n, N_CONTROL))
        after, jump = self.rule_on(v, state)
        end, _, vend = self.rule_settle(v, state) if rest is None else rest
        if len(state.cap):
            ok = self.cap_meas >= 0
            vm = (np.abs(v[self.cap_meas.clip(0)]) * ok).sum(1) / ok.sum(1)
            closed = np.asarray(state.cap, bool)
            live = self.cap_term >= 0
            rise = (-self.control_impedance[self._cap_loc.clip(0)] * self.cap_y).real      # dV/V when it closes
            rise = (rise * live).sum(1) / live.sum(1).clip(1)
            size = (np.abs(self.cap_y) * live).sum(1) / live.sum(1).clip(1)
            rows = np.column_stack([np.ones(len(closed)), closed, _asinh(size, S_SCALE), 10 * (self.cap_von - 1),
                                    10 * (self.cap_voff - 1), np.clip(20 * (vm - self.cap_von), -4, 4),
                                    np.clip(20 * (self.cap_voff - vm), -4, 4), after.astype(float) - closed,
                                    np.clip(20 * rise, -4, 4)])
            vm = (np.abs(vend[self.cap_meas.clip(0)]) * ok).sum(1) / ok.sum(1)
            rows = np.column_stack([rows, np.asarray(end.cap, float) - closed, np.clip(20 * (vm - self.cap_von), -4, 4),
                                    np.clip(20 * (self.cap_voff - vm), -4, 4)])
            for j in range(self.cap_meas.shape[1]):
                np.add.at(x[:, :N_BANK], self.cap_meas[ok[:, j], j], rows[ok[:, j]])
        if len(state.tap):
            tap, own, step = np.asarray(state.tap, float), self.reg_owner, self.reg_step / 100
            vm = np.abs(v[self.reg_meas])
            centre, half = (self.reg_lower + self.reg_upper) / 2, (self.reg_upper - self.reg_lower) / 2
            worth = step * vm.clip(0.05)
            rows = np.column_stack([np.ones(len(tap)), self.reg_gang[own], 10 * tap * step, self.reg_step,
                                    (self.reg_max - tap) / 16, (tap - self.reg_min) / 16, 40 * half, 10 * (centre - 1),
                                    np.clip((centre - vm) / worth / 8, -4, 4), jump / 8, self.regulator_held(v, state)[own]])
            vm = np.abs(vend[self.reg_meas])
            lowest, highest = np.full(len(self.reg_gang), np.inf), np.full(len(self.reg_gang), -np.inf)
            np.minimum.at(lowest, own, vm); np.maximum.at(highest, own, vm)
            low, high = (np.where(self.reg_gang[own], group[own], vm) for group in (lowest, highest))
            worth = step * vm.clip(0.05)
            rows = np.column_stack([rows, (end.tap - tap) / 8, np.clip((low - self.reg_lower) / worth, -4, 4),
                                    np.clip((self.reg_upper - high) / worth, -4, 4)])
            np.add.at(x[:, N_BANK:], self.reg_meas, rows)
        return x

    def contraction(self, vb, v1, v2, powers, state=None):
        """(SIGNAL_DIM,) log10 step ratios |s3|/|s2| and |s2|/|s1| of the first three CCI steps
        from no-load `vb`, and log10 |s3| (largest terminal change, pu). A ratio that stays
        well below one means that the iteration converges; the case nears its loadability
        limit as it grows. Costs one solve on top of the base's two."""
        third = self.solve(self.residual(v2, powers, state), state)
        steps = np.array([np.abs(x).max(initial=0.0) for x in ((v1 - vb)[self.free], (v2 - v1)[self.free], third)])
        s1, s2, s3 = np.clip(np.nan_to_num(steps, nan=1e6, posinf=1e6), 1e-12, 1e6)
        return np.clip(np.log10([s3 / s2, s2 / s1, s3]), -6, 6).astype(np.float32)

    def sample(self, set_name: str, i: int) -> dict:
        s = self.sets[set_name]
        state = settled = None
        if "state_tap" in s:                      # corpus v4: the case's control state and its label
            state = ControlState(s["state_tap"][i].astype(np.int64), s["state_cap"][i].astype(bool))
            if s["settled"][i]:
                settled = ControlState(s["settled_tap"][i].astype(np.int64), s["settled_cap"][i].astype(bool))
        return self.make_sample(s["powers"][i], s["source"][i], s["voltage"][i], bool(s["valid"][i]),
                                stress=set_name == "stress", state=state, settled=settled)

    def make_sample(self, powers, source, voltage=None, valid=True, stress=False, state=None, settled=None) -> dict:
        """Model input for any scenario: injection powers (pu, + = demand; controlled
        inverters: available P, Q is set by their curve), source voltages and the control
        state (regulator taps and capacitor banks; default: as saved). `voltage` is the
        label at that state, `settled` the state the controls settle in from it."""
        powers, source = np.asarray(powers, complex), np.asarray(source, complex)
        state = self.saved_state if state is None else state
        vb = self.base_voltage(source, state)
        v1, v2, rho, va = self.base(powers, source, state)   # va: the base the model corrects
        mag = np.abs(vb)
        u = np.where(mag > 0.05, vb / np.where(mag > 0.05, mag, 1), 1.0)
        applied = self.applied(va, powers)
        y = self.y_at(state)
        ibase = y @ va
        moved = y is not self.y                   # the state changes Y on the controlled terminals
        edge_g, edge_b = (y.data[self._off].real, y.data[self._off].imag) if moved else (self.edge_g, self.edge_b)
        ysum = np.asarray(y.sum(axis=1)).ravel() if moved else self.ysum
        label = state if settled is None else settled
        rule_closed, rule_jump = self.rule_on(va, state)      # baseline: one application of the rules
        rest = self.rule_settle(va, state)                    # the control heads correct this
        r = (ibase + self.circuit_currents(va, applied)) / self.adiag
        r[~self.free_mask] = 0
        scale = max(np.abs(r).max(), SCALE_FLOOR)
        dlin, dstep = (v1 - vb) / u, (v2 - v1) / u / scale
        sl = np.zeros(self.n, complex); sd = np.zeros(self.n, complex)
        load = self.inj_is_load
        np.add.at(sl, self.inj_fr[load], applied[load]); np.add.at(sl, self.inj_to[load], -applied[load])
        np.add.at(sd, self.inj_fr[~load], applied[~load]); np.add.at(sd, self.inj_to[~load], -applied[~load])
        # dQ/dV of each controller's curve at V_a (rating-weighted), on its inverter terminals
        sens = np.zeros(self.n)
        if len(self.ctl_element):
            vm = self.control_voltage(va)[:, None]
            slope = (np.diff(self.ctl_ys) / np.diff(self.ctl_xs) * ((vm > self.ctl_xs[:, :-1]) & (vm < self.ctl_xs[:, 1:]))).sum(1)
            np.add.at(sens, self.inj_fr[self.ctl_element], slope[self.ctl_owner] * self.ctl_sn)
        r_loc = r / u / scale
        dynamic = np.column_stack([
            mag, _asinh(dlin.real, D_SCALE), _asinh(dlin.imag, D_SCALE), _asinh(np.abs(va) - mag, D_SCALE),
            _asinh(sl.real, S_SCALE), _asinh(sl.imag, S_SCALE), _asinh(sd.real, S_SCALE), _asinh(sd.imag, S_SCALE),
            r_loc.real, r_loc.imag, np.full(self.n, np.log10(scale)), np.arcsinh(dstep.real), np.arcsinh(dstep.imag),
            _asinh(self.ctl_capacity, S_SCALE), _asinh(sens, S_SCALE),
            # log: rho is ~0.015 in the operating domain but ~1 on every node of a stress graph
            np.full(self.n, np.log10(np.clip(rho, 1e-6, 1.0))),
        ])
        rot = u[self.src] * np.conj(u[self.dst])
        target = (np.zeros(self.n) if voltage is None or not valid else (voltage - va) / u) / scale
        target[~self.free_mask] = 0
        return {
            "x": np.concatenate([self.static, dynamic.astype(np.float32),
                                 self.control_features(va, state, rest).astype(np.float32)], 1),
            "edge_attr": np.concatenate([self.edge_static, np.column_stack([rot.real, rot.imag]).astype(np.float32)], 1),
            "signal": self.contraction(vb, v1, v2, powers, state)[None],
            "src": self.src, "dst": self.dst, "free": self.free_mask, "monitored": self.monitored,
            "u": u, "vbase": va, "cci2": v2, "ibase": ibase, "target": np.column_stack([target.real, target.imag]),
            "edge_g": edge_g, "edge_b": edge_b, "ysum": ysum, "adiag": self.adiag,
            "inj_fr": self.inj_fr, "inj_to": self.inj_to, "powers": powers, "valid": valid, "stress": stress,
            "n": self.n, "scale": np.full(self.n, scale),
            "ctl_a": self.ctl_a, "ctl_b": self.ctl_b, "ctl_hasb": self.ctl_hasb, "ctl_kind": self.ctl_kind,
            "ctl_scale": self.ctl_scale, "ctl_xs": self.ctl_xs, "ctl_ys": self.ctl_ys, "cel_inj": self.ctl_element,
            "cel_owner": self.ctl_owner, "cel_sn": self.ctl_sn, "cel_sat": self.ctl_sat,
            # Control heads: one row per switched bank / regulator unit; labels = settled state.
            "cap_node": self.cap_meas.clip(0), "cap_ok": self.cap_meas >= 0, "cap_closed": np.asarray(state.cap, bool),
            "cap_label": np.asarray(label.cap, bool), "cap_mask": np.full(len(state.cap), settled is not None),
            "reg_node": self.reg_meas, "reg_owner": self.reg_owner, "reg_gang": self.reg_gang[self.reg_owner],
            "reg_tap": np.asarray(state.tap, float), "reg_label": np.asarray(label.tap, float) - state.tap,
            "reg_mask": np.full(len(state.tap), settled is not None), "reg_groups": len(self.reg_gang),
            "cap_rule": rule_closed, "reg_jump": rule_jump.astype(float),
            "cap_prior": np.asarray(rest[0].cap, bool), "reg_prior": (rest[0].tap - state.tap).astype(float),
        }


def load_corpus(root, splits=("train", "val", "test", "ood"), names=None, sets=None) -> list[Feeder]:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    feeders = []
    for rec in manifest["feeders"]:
        if rec["status"] == "skipped" or rec["split"] not in splits:
            continue
        if names is not None and rec["network"] not in names:
            continue
        feeders.append(Feeder(Path(root) / f"{rec['network']}.npz", rec["split"], sets))
    return feeders


def _f32(parts):
    return torch.from_numpy(np.concatenate(parts).astype(np.float32))


NODE_Q, EDGE_Q, INJ_Q, GRAPH_Q, CTL_Q, STATE_Q = 4096, 16384, 2048, 8, 1024, 64


def _round_up(x, q):
    return -(-x // q) * q


def _pad_graph(n, e=0, k=0, c=0, el=0, banks=0, units=0):
    """Inert filler graph: zero features, zero-admittance self-loops, zero-power circuits,
    controllers that read a constant 1.0 pu on a zero curve and drive a zero-power circuit,
    and unlabelled banks and regulator units (one controller per unit)."""
    z = np.zeros
    loops = np.arange(e) % max(n, 1)
    return {"x": z((n, NODE_DIM), np.float32), "edge_attr": z((e, EDGE_DIM), np.float32), "signal": z((1, SIGNAL_DIM), np.float32),
            "src": loops, "dst": loops, "free": z(n, bool), "monitored": z(n, bool), "u": np.ones(n, complex),
            "vbase": z(n, complex), "ibase": z(n, complex), "target": z((n, 2)), "edge_g": z(e), "edge_b": z(e),
            "ysum": z(n, complex), "adiag": np.ones(n), "inj_fr": z(k, np.int64), "inj_to": z(k, np.int64),
            "powers": z(k, complex), "valid": False, "stress": False, "n": n, "scale": np.ones(n),
            "ctl_a": z((c, 3), np.int64), "ctl_b": z((c, 3), np.int64), "ctl_hasb": z((c, 3), bool),
            "ctl_kind": np.ones((c, 3), np.int64), "ctl_scale": np.ones((c, 3)),
            "ctl_xs": np.tile(np.arange(CURVE_K, dtype=float), (c, 1)), "ctl_ys": z((c, CURVE_K)),
            "cel_inj": z(el, np.int64), "cel_owner": z(el, np.int64), "cel_sn": np.ones(el), "cel_sat": np.ones(el),
            "cap_node": z((banks, 3), np.int64), "cap_ok": np.tile([True, False, False], (banks, 1)),
            "cap_closed": z(banks, bool), "cap_label": z(banks, bool), "cap_mask": z(banks, bool),
            "reg_node": z(units, np.int64), "reg_owner": np.arange(units), "reg_gang": z(units, bool),
            "reg_tap": z(units), "reg_label": z(units), "reg_mask": z(units, bool), "reg_groups": units,
            "cap_rule": z(banks, bool), "reg_jump": z(units), "cap_prior": z(banks, bool), "reg_prior": z(units)}


def _quantize(samples):
    """Pad node / edge / circuit / controller / graph counts to fixed multiples. MPS compiles
    and caches a kernel graph per tensor shape; with free-form feeder batches that cache grew
    ~190 MB per step until OOM. Filler graphs are no larger than the largest real graph so
    the padded attention layout does not grow."""
    total = lambda key: sum(len(s[key]) for s in samples)
    n, e, k, c, el = sum(s["n"] for s in samples), total("src"), total("inj_fr"), total("ctl_a"), total("cel_inj")
    banks, units = total("cap_closed"), total("reg_tap")
    cap = max(s["n"] for s in samples)
    left = _round_up(n + 1, NODE_Q) - n
    pads = []
    while left:
        m = min(left, cap)
        pads.append(_pad_graph(m)); left -= m
    pads[0] = _pad_graph(pads[0]["n"], _round_up(e + 1, EDGE_Q) - e, _round_up(k + 1, INJ_Q) - k,
                         _round_up(c + 1, CTL_Q) - c, _round_up(el + 1, CTL_Q) - el,
                         _round_up(banks + 1, STATE_Q) - banks, _round_up(units + 1, STATE_Q) - units)
    pads += [_pad_graph(0)] * (_round_up(len(samples) + len(pads), GRAPH_Q) - len(samples) - len(pads))
    return pads


def collate(samples: list[dict], pad: bool = True) -> dict:
    """Concatenate graphs into one disjoint batch (no torch_geometric needed). Real graphs
    come first; `n_real` / `e_real` / `graph_real` mark them when shape padding is on."""
    n_real, e_real, g_real = sum(s["n"] for s in samples), sum(len(s["src"]) for s in samples), len(samples)
    if pad:
        samples = samples + _quantize(samples)
    starts = lambda sizes: np.cumsum([0] + sizes[:-1])
    node_off = starts([s["n"] for s in samples])
    inj_off, ctl_off = starts([len(s["inj_fr"]) for s in samples]), starts([len(s["ctl_a"]) for s in samples])
    group_off = starts([s["reg_groups"] for s in samples])
    per_graph = lambda key: torch.from_numpy(np.repeat(np.arange(len(samples)), [len(s[key]) for s in samples]))
    cat = lambda key: np.concatenate([s[key] for s in samples])
    cplx = lambda key: (_f32([s[key].real for s in samples]), _f32([s[key].imag for s in samples]))
    shift = lambda key, off=node_off: torch.from_numpy(np.concatenate([s[key] + o for s, o in zip(samples, off)]))
    u, vbase, ibase, ysum = cplx("u"), cplx("vbase"), cplx("ibase"), cplx("ysum")
    powers = cplx("powers")
    valid = torch.tensor([s["valid"] for s in samples])
    batch = torch.from_numpy(np.repeat(np.arange(len(samples)), [s["n"] for s in samples]))
    return {
        "x": torch.from_numpy(cat("x")), "edge_attr": torch.from_numpy(cat("edge_attr")),
        "signal": torch.from_numpy(cat("signal")),
        "src": shift("src"), "dst": shift("dst"), "batch": batch, "n_graphs": len(samples),
        "free": torch.from_numpy(cat("free")), "monitored": torch.from_numpy(cat("monitored")),
        "u_re": u[0], "u_im": u[1], "vbase_re": vbase[0], "vbase_im": vbase[1],
        "ibase_re": ibase[0], "ibase_im": ibase[1], "ysum_re": ysum[0], "ysum_im": ysum[1],
        "edge_g": _f32([s["edge_g"] for s in samples]), "edge_b": _f32([s["edge_b"] for s in samples]),
        "adiag": _f32([s["adiag"] for s in samples]), "scale": _f32([s["scale"] for s in samples]),
        "inj_fr": shift("inj_fr"), "inj_to": shift("inj_to"), "p": powers[0], "q": powers[1],
        "ctl_a": shift("ctl_a"), "ctl_b": shift("ctl_b"), "ctl_hasb": torch.from_numpy(cat("ctl_hasb")),
        "ctl_kind": torch.from_numpy(cat("ctl_kind")), "ctl_scale": _f32([s["ctl_scale"] for s in samples]),
        "ctl_xs": _f32([s["ctl_xs"] for s in samples]), "ctl_ys": _f32([s["ctl_ys"] for s in samples]),
        "cel_inj": shift("cel_inj", inj_off), "cel_owner": shift("cel_owner", ctl_off),
        "cel_sn": _f32([s["cel_sn"] for s in samples]), "cel_sat": _f32([s["cel_sat"] for s in samples]),
        "cap_node": shift("cap_node"), "cap_ok": torch.from_numpy(cat("cap_ok")), "cap_graph": per_graph("cap_closed"),
        "cap_closed": torch.from_numpy(cat("cap_closed")), "cap_label": torch.from_numpy(cat("cap_label")),
        "cap_mask": torch.from_numpy(cat("cap_mask")),
        "reg_node": shift("reg_node"), "reg_owner": shift("reg_owner", group_off), "reg_graph": per_graph("reg_tap"),
        "reg_gang": torch.from_numpy(cat("reg_gang")), "reg_tap": _f32([s["reg_tap"] for s in samples]),
        "reg_label": _f32([s["reg_label"] for s in samples]), "reg_mask": torch.from_numpy(cat("reg_mask")),
        "reg_groups": sum(s["reg_groups"] for s in samples),
        "cap_rule": torch.from_numpy(cat("cap_rule")), "reg_jump": _f32([s["reg_jump"] for s in samples]),
        "cap_prior": torch.from_numpy(cat("cap_prior")), "reg_prior": _f32([s["reg_prior"] for s in samples]),
        "target": _f32([s["target"] for s in samples]).view(-1, 2),
        "valid": valid, "stress": torch.tensor([s["stress"] for s in samples]), "node_valid": valid[batch],
        "n_real": n_real, "e_real": e_real, "graph_real": torch.arange(len(samples)) < g_real,
    }


def to_device(batch: dict, device) -> dict:
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}  # non_blocking corrupts temp tensors on MPS


def index(feeders, set_name):
    """(feeder_idx, set_name, scenario_idx) for every scenario of `set_name`."""
    return [(f, set_name, i) for f, fd in enumerate(feeders) for i in range(fd.count(set_name))]


def node_budget_batches(feeders, pairs, max_nodes, rng=None):
    """Batches of at most `max_nodes` terminals, bucketed by feeder size so the padded
    per-graph attention wastes little; with `rng`, jittered and batch order shuffled."""
    sizes = np.array([feeders[p[0]].n for p in pairs], float)
    key = sizes * (rng.uniform(0.8, 1.25, len(pairs)) if rng is not None else 1)
    order = np.argsort(key, kind="stable")
    batches, cur, size = [], [], 0
    for j in order:
        n = feeders[pairs[j][0]].n
        if cur and size + n > max_nodes:
            batches.append(cur); cur, size = [], 0
        cur.append(pairs[j]); size += n
    if cur:
        batches.append(cur)
    if rng is not None:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches

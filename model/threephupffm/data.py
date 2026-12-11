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

import numpy as np
import torch
from scipy import sparse
from scipy.sparse import csgraph
from scipy.sparse.linalg import splu

SET_KEYS = ("powers", "source", "voltage", "valid", "iters", "seconds")
SETS = ("train", "id_test", "eval", "stress")
BUS_KEYS = ("bus_index", "bus_phase", "bus_name", "bus_terminal")   # one row per bus phase
RW_STEPS = 8          # random-walk return probabilities at 2, 4, ..., 16 hops
N_STATIC = 5 + 2 + 2 + 2 + 2 + RW_STEPS   # phase, fixed/source, kV/|Yii|, angle(Yii), depth, RW
N_DYNAMIC = 16
RHO_CAP = 0.5         # no extrapolation when the iteration is not clearly contracting
CURVE_K = 8           # Q(V) breakpoints per controller (flat-padded)
NODE_DIM = N_STATIC + N_DYNAMIC
EDGE_DIM = 5
S_SCALE = 1e3         # asinh(S * S_SCALE): pu injections span ~1e-4 .. 1
D_SCALE = 1e2         # asinh(dV * D_SCALE): prior voltage drops span ~1e-4 .. 0.4 pu
SCALE_FLOOR = 1e-7    # float32 storage floor of the KCL residual


def _asinh(x, scale):
    return np.arcsinh(np.asarray(x) * scale)


class Feeder:
    """One feeder: static graph/physics arrays plus its scenario sets (all NumPy)."""

    def __init__(self, path: Path, split: str):
        with np.load(path) as arrays:
            self._init_arrays(Path(path).stem, split, arrays)

    @classmethod
    def from_arrays(cls, name, arrays, lu):
        feeder = cls.__new__(cls)
        feeder._init_arrays(name, "inference", arrays)
        feeder._lu = lu
        return feeder

    def _init_arrays(self, name, split, z):
        self.name, self.split = name, split
        n = len(z["phase"])
        self.n = n
        self.y = sparse.csr_matrix((z["y_data"], z["y_indices"], z["y_indptr"]), shape=(n, n))
        self.free, self.fixed, self.src_pos = z["free"], z["fixed"], z["src_pos"]
        self.R = z["no_load_response"]
        self.inj_fr, self.inj_to, self.inj_is_load = z["inj_fr"], z["inj_to"], z["inj_is_load"]
        self.phase = z["phase"].astype(np.int64)
        self.sets = {s: {k: z[f"{s}/{k}"] for k in SET_KEYS} for s in SETS if f"{s}/valid" in z}
        self._static(z["vn_kv"])
        self._controls(z)
        # Bus-phase -> terminal map (V of bus phase k is V[bus_terminal[k]]; -1 = de-energised)
        self.buses = {k: z[k] for k in BUS_KEYS} if "bus_terminal" in z else None
        # Saved operating point (load-convention circuit powers, nominal source voltages)
        self.baseline_powers = z["baseline_powers"] if "baseline_powers" in z else None
        self.baseline_source = z["baseline_source"] if "baseline_source" in z else None
        self._lu = None

    def _static(self, vn_kv):
        n, y = self.n, self.y
        coo = y.tocoo()
        off = coo.row != coo.col
        # Physics edges: every off-diagonal Y entry; I[dst] += Y[dst, src] * V[src].
        self.dst, self.src = coo.row[off].astype(np.int64), coo.col[off].astype(np.int64)
        y_off = coo.data[off]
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

    def base_voltage(self, source):
        v = np.zeros(self.n, complex)
        v[self.fixed[self.src_pos]] = source
        v[self.free] = self.R @ source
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

    def residual(self, v, powers):
        """KCL mismatch Y V + demand on free terminals (current pu)."""
        return (self.y @ v + self.demand(v, powers))[self.free]

    def step(self, v, powers, r=None):
        """One CCI iteration with the cached LU (control evaluated at v)."""
        v = v.copy()
        v[self.free] -= self.lu.solve(self.residual(v, powers) if r is None else r)
        return v

    def base(self, powers, source):
        """(V_1, V_2, rho, V_a): two CCI steps and their Aitken extrapolation (two solves)."""
        v1 = self.step(self.base_voltage(source), powers)
        r1 = self.residual(v1, powers)
        v2 = self.step(v1, powers, r1)
        a = self.adiag[self.free]
        rho = np.abs(self.residual(v2, powers) / a).max() / max(np.abs(r1 / a).max(), 1e-300)
        c = rho / (1 - rho) if rho < RHO_CAP else 0.0
        return v1, v2, rho, v2 + c * (v2 - v1)

    def linearized(self, powers, source):
        """One CCI step from no-load (== mlpf `linearized_voltage`)."""
        return self.step(self.base_voltage(source), powers)

    def sample(self, set_name: str, i: int) -> dict:
        s = self.sets[set_name]
        return self.make_sample(s["powers"][i], s["source"][i], s["voltage"][i], bool(s["valid"][i]),
                                stress=set_name == "stress")

    def make_sample(self, powers, source, voltage=None, valid=True, stress=False) -> dict:
        """Model input for any scenario: injection powers (pu, + = demand; controlled
        inverters: available P, Q is set by their curve) and source voltages."""
        powers, source = np.asarray(powers, complex), np.asarray(source, complex)
        vb = self.base_voltage(source)
        v1, v2, rho, va = self.base(powers, source)   # va: the base the model corrects
        mag = np.abs(vb)
        u = np.where(mag > 0.05, vb / np.where(mag > 0.05, mag, 1), 1.0)
        applied = self.applied(va, powers)
        ibase = self.y @ va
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
            "x": np.concatenate([self.static, dynamic.astype(np.float32)], 1),
            "edge_attr": np.concatenate([self.edge_static, np.column_stack([rot.real, rot.imag]).astype(np.float32)], 1),
            "src": self.src, "dst": self.dst, "free": self.free_mask, "monitored": self.monitored,
            "u": u, "vbase": va, "cci2": v2, "ibase": ibase, "target": np.column_stack([target.real, target.imag]),
            "edge_g": self.edge_g, "edge_b": self.edge_b, "ysum": self.ysum, "adiag": self.adiag,
            "inj_fr": self.inj_fr, "inj_to": self.inj_to, "powers": powers, "valid": valid, "stress": stress,
            "n": self.n, "scale": np.full(self.n, scale),
            "ctl_a": self.ctl_a, "ctl_b": self.ctl_b, "ctl_hasb": self.ctl_hasb, "ctl_kind": self.ctl_kind,
            "ctl_scale": self.ctl_scale, "ctl_xs": self.ctl_xs, "ctl_ys": self.ctl_ys, "cel_inj": self.ctl_element,
            "cel_owner": self.ctl_owner, "cel_sn": self.ctl_sn, "cel_sat": self.ctl_sat,
        }


def load_corpus(root, splits=("train", "val", "test", "ood"), names=None) -> list[Feeder]:
    manifest = json.loads((Path(root) / "manifest.json").read_text())
    feeders = []
    for rec in manifest["feeders"]:
        if rec["status"] == "skipped" or rec["split"] not in splits:
            continue
        if names is not None and rec["network"] not in names:
            continue
        feeders.append(Feeder(Path(root) / f"{rec['network']}.npz", rec["split"]))
    return feeders


def _f32(parts):
    return torch.from_numpy(np.concatenate(parts).astype(np.float32))


NODE_Q, EDGE_Q, INJ_Q, GRAPH_Q, CTL_Q = 4096, 16384, 2048, 8, 1024


def _round_up(x, q):
    return -(-x // q) * q


def _pad_graph(n, e=0, k=0, c=0, el=0):
    """Inert filler graph: zero features, zero-admittance self-loops, zero-power circuits, and
    controllers that read a constant 1.0 pu on a zero curve and drive a zero-power circuit."""
    z = np.zeros
    loops = np.arange(e) % max(n, 1)
    return {"x": z((n, NODE_DIM), np.float32), "edge_attr": z((e, EDGE_DIM), np.float32),
            "src": loops, "dst": loops, "free": z(n, bool), "monitored": z(n, bool), "u": np.ones(n, complex),
            "vbase": z(n, complex), "ibase": z(n, complex), "target": z((n, 2)), "edge_g": z(e), "edge_b": z(e),
            "ysum": z(n, complex), "adiag": np.ones(n), "inj_fr": z(k, np.int64), "inj_to": z(k, np.int64),
            "powers": z(k, complex), "valid": False, "stress": False, "n": n, "scale": np.ones(n),
            "ctl_a": z((c, 3), np.int64), "ctl_b": z((c, 3), np.int64), "ctl_hasb": z((c, 3), bool),
            "ctl_kind": np.ones((c, 3), np.int64), "ctl_scale": np.ones((c, 3)),
            "ctl_xs": np.tile(np.arange(CURVE_K, dtype=float), (c, 1)), "ctl_ys": z((c, CURVE_K)),
            "cel_inj": z(el, np.int64), "cel_owner": z(el, np.int64), "cel_sn": np.ones(el), "cel_sat": np.ones(el)}


def _quantize(samples):
    """Pad node / edge / circuit / controller / graph counts to fixed multiples. MPS compiles
    and caches a kernel graph per tensor shape; with free-form feeder batches that cache grew
    ~190 MB per step until OOM. Filler graphs are no larger than the largest real graph so
    the padded attention layout does not grow."""
    total = lambda key: sum(len(s[key]) for s in samples)
    n, e, k, c, el = sum(s["n"] for s in samples), total("src"), total("inj_fr"), total("ctl_a"), total("cel_inj")
    cap = max(s["n"] for s in samples)
    left = _round_up(n + 1, NODE_Q) - n
    pads = []
    while left:
        m = min(left, cap)
        pads.append(_pad_graph(m)); left -= m
    pads[0] = _pad_graph(pads[0]["n"], _round_up(e + 1, EDGE_Q) - e, _round_up(k + 1, INJ_Q) - k,
                         _round_up(c + 1, CTL_Q) - c, _round_up(el + 1, CTL_Q) - el)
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
    cat = lambda key: np.concatenate([s[key] for s in samples])
    cplx = lambda key: (_f32([s[key].real for s in samples]), _f32([s[key].imag for s in samples]))
    shift = lambda key, off=node_off: torch.from_numpy(np.concatenate([s[key] + o for s, o in zip(samples, off)]))
    u, vbase, ibase, ysum = cplx("u"), cplx("vbase"), cplx("ibase"), cplx("ysum")
    powers = cplx("powers")
    valid = torch.tensor([s["valid"] for s in samples])
    batch = torch.from_numpy(np.repeat(np.arange(len(samples)), [s["n"] for s in samples]))
    return {
        "x": torch.from_numpy(cat("x")), "edge_attr": torch.from_numpy(cat("edge_attr")),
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

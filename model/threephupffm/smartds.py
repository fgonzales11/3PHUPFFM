"""Build a model input from a trusted SMART-DS phase-terminal network pickle."""
from __future__ import annotations

import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import splu

from .data import CURVE_K, Feeder


class _NetworkTables(dict):
    def __setstate__(self, state):
        self.update(state[0])


class NetworkUnpickler(pickle.Unpickler):
    """Read legacy network and controller records without importing their solver."""

    def find_class(self, module, name):
        if (module, name) == ("pandapower.auxiliary", "pandapowerNet"):
            return _NetworkTables
        if module.endswith(".control.volt_var_control") and name in {"QVCurve", "QModelQVCurve", "VoltVarController"}:
            return SimpleNamespace
        if module.endswith((".control.shunt_controller", ".control.load_tap_changer_control")):
            return SimpleNamespace
        return super().find_class(module, name)


def read_network(path):
    """Read the original or plain-table export. Only use trusted pickle files."""
    with Path(path).open("rb") as stream:
        net = NetworkUnpickler(stream).load()
    if not isinstance(net, dict) or not {"bus", "line", "trafo1ph", "ext_grid_sequence"} <= net.keys():
        raise ValueError("Expected a SMART-DS pickle with phase-terminal network tables")
    return net


_ROT = np.exp(2j * np.pi / 3)
_SEQUENCE = np.array([[1, 1, 1], [1, _ROT**2, _ROT], [1, _ROT, _ROT**2]])
_SEQUENCE_INV = np.linalg.inv(_SEQUENCE)


def _active(table):
    return table.loc[table.in_service.astype(bool)]


def _line_parameters(net, line):
    if line.model_type == "matrix":
        standard = net["std_types"]["matrix"][line.std_type]
        parts = {}
        for key, unit in (("r", "ohm"), ("x", "ohm"), ("g", "us"), ("b", "us")):
            columns = [f"{key}_{i}_{unit}_per_km" for i in range(1, 5)]
            parts[key] = np.array([standard[c] for c in columns if standard.get(c) is not None])
        return parts["r"] + 1j * parts["x"], (parts["g"] + 1j * parts["b"]) * 1e-6
    if line.model_type == "sequence":
        standard = net["std_types"]["sequence"][line.std_type]
        z1 = complex(standard["r_ohm_per_km"], standard["x_ohm_per_km"])
        z0 = complex(standard["r0_ohm_per_km"], standard["x0_ohm_per_km"])
        c1, c0 = standard["c_nf_per_km"], standard["c0_nf_per_km"]
        z = _SEQUENCE @ np.diag([z0, z1, z1]) @ _SEQUENCE_INV
        y = _SEQUENCE @ np.diag([c0, c1, c1]) @ _SEQUENCE_INV
        return z, y * (2j * np.pi * net["f_hz"] * 1e-9)
    raise ValueError(f"Unsupported line model: {line.model_type}")


class _Admittance:
    """Assemble passive primitives, merging terminals joined by ideal switches."""

    def __init__(self, net):
        self.sn = float(net["sn_mva"])
        self.buses = _active(net["bus"])
        self.kv = self.buses.vn_kv.to_dict()
        self.lookup = {key: i for i, key in enumerate(self.kv)}
        switches = net["switch"]
        closed = switches.loc[switches.closed.astype(bool)]
        if (switches.et != "b").any():
            raise ValueError("Only bus-to-bus switches are supported")
        self.resistive = []
        ties = []
        for row in closed.itertuples():
            a, b = (row.bus, row.phase), (row.element, row.phase)
            if a not in self.lookup or b not in self.lookup:
                continue
            resistance = getattr(row, "r_ohm", 0)
            if not np.isfinite(resistance) or resistance < 0:
                raise ValueError("Closed switches require finite, nonnegative resistance")
            if resistance == 0:
                ties.append((self.lookup[a], self.lookup[b]))
            else:
                self.resistive.append((a, b, resistance))
        rows, cols = zip(*ties) if ties else ([], [])
        n = len(self.lookup)
        graph = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
        self.size, labels = connected_components(graph, directed=False)
        self.lookup = {key: labels[i] for key, i in self.lookup.items()}
        self.rows, self.cols, self.values = [], [], []
        self.fixed = {}

    def stamp(self, indices, values):
        r, c = np.nonzero(values)
        idx = np.asarray(indices, int)
        self.rows.extend(idx[r])
        self.cols.extend(idx[c])
        self.values.extend(values[r, c])

    def zbase(self, key):
        return self.kv[key] ** 2 / (3 * self.sn)

    def ground_and_switches(self):
        for key, row in self.buses.iterrows():
            if row.grounded:
                z = complex(row.grounding_r_ohm, row.grounding_x_ohm)
                i = self.lookup[key]
                if z == 0:
                    self.fixed[i] = 0j
                else:
                    self.stamp([i], np.array([[self.zbase(key) / z]]))
        link = np.array([[1, -1], [-1, 1]])
        for a, b, r in self.resistive:
            self.stamp([self.lookup[a], self.lookup[b]], link * (self.zbase(a) / r))

    def lines(self, net):
        for _, group in net["line"].groupby(level=0, sort=False):
            ends = [((r.from_bus, r.from_phase), (r.to_bus, r.to_phase)) for r in group.itertuples()]
            use = [i for i, (enabled, (a, b)) in enumerate(zip(group.in_service, ends))
                   if enabled and a in self.lookup and b in self.lookup]
            if not use:
                continue
            line = group.iloc[0]
            z, y = _line_parameters(net, line)
            n = len(ends)
            if z.shape != (n, n) or y.shape != z.shape:
                raise ValueError(f"{line.std_type}: line matrix dimensions disagree with its circuit rows")
            zbase = self.zbase(ends[0][0])
            series = np.linalg.inv(z * (line.length_km / zbase))
            diagonal = series + y * (line.length_km * zbase / 2)
            primitive = np.block([[diagonal, -series], [-series, diagonal]])
            indices = [self.lookup[ends[i][end]] for end in (0, 1) for i in use]
            take = use + [n + i for i in use]
            self.stamp(indices, primitive[np.ix_(take, take)])

    def transformers(self, table):
        table = _active(table)
        delta = (table.from_phase.ne(0) & table.to_phase.ne(0)).groupby(level="bus").all()
        for _, group in table.groupby(level=[0, 2], sort=False):
            ratios, admittance, terminals, floating = [], [], [], []
            magnetizing = 0j
            for (_, bus, _), row in group.iterrows():
                a, b = (bus, row.from_phase), (bus, row.to_phase)
                if a not in self.lookup or b not in self.lookup:
                    continue
                rated = row.vn_kv
                if row.to_phase == 0:
                    bus_kv = self.kv[b]
                    if abs(rated - bus_kv) < 0.01:
                        rated /= np.sqrt(3)
                    elif rated == bus_kv / 2:
                        rated *= 2 / np.sqrt(3)
                tap = 1 + row.tap_step_percent * row.tap_pos / 100
                ratios.append(self.kv[a] / (np.sqrt(3) * rated * tap))
                z = complex(row.vkr_percent, np.sqrt(row.vk_percent**2 - row.vkr_percent**2))
                admittance.append(100 * row.sn_mva / (self.sn * z))
                g = row.pfe_kw / (1e3 * self.sn)
                y = row.i0_percent * row.sn_mva / (100 * self.sn)
                magnetizing += g - 1j * np.sqrt(max(y**2 - g**2, 0))
                terminals.extend([self.lookup[a], self.lookup[b]])
                floating.extend([bool(delta.at[bus])] * 2)
            if not terminals:
                continue
            winding = np.asarray(admittance)
            # Eliminate the common core node by a Schur complement.
            core = winding.sum() + magnetizing
            primitive = np.diag(winding) - np.outer(winding, winding) / core
            ports = np.kron(np.diag(ratios), [[1., -1.]])
            y = ports.T @ primitive @ ports
            y += np.diag(np.asarray(floating) * abs(primitive[0, 0]) * 1e-6)
            self.stamp(terminals, y)

    def sources(self, net):
        source = _active(net["ext_grid_sequence"]).sort_index()
        direct = _active(net["ext_grid"]).sort_index()
        if len(source) and len(direct):
            raise ValueError("Select one active source representation")
        table = source if len(source) else direct
        if table.empty:
            raise ValueError("The feeder has no active source")
        if len(source) and (len(source) != 3 or list(source.index.get_level_values(-1)) != [0, 1, 2]):
            raise ValueError("The source requires all three sequence components")
        source_nodes = []
        for _, group in table.groupby(level=0, sort=False):
            keys = [(r.bus, r.from_phase) for r in group.itertuples()]
            nodes = [self.lookup[key] for key in keys]
            z = group.r_ohm.to_numpy() + 1j * group.x_ohm.to_numpy()
            voltage = group.vm_pu.to_numpy() * np.exp(1j * np.deg2rad(group.va_degree.to_numpy()))
            if len(source):
                if len(group) != 3 or np.any(z == 0):
                    raise ValueError("Expected three nonzero sequence impedances at one source")
                voltage = _SEQUENCE @ voltage
            if np.all(z == 0):
                fixed = nodes
            else:
                if np.any(z == 0):
                    raise ValueError("Mixed ideal and impedance source phases are unsupported")
                fixed = list(range(self.size, self.size + len(nodes)))
                self.size += len(nodes)
                y = np.diag(1 / z)
                if len(source):
                    y = _SEQUENCE @ y @ _SEQUENCE_INV
                base = self.zbase(keys[0])
                self.stamp(nodes + fixed, np.block([[y, -y], [-y, y]]) * base)
            self.fixed.update(zip(fixed, voltage))
            source_nodes.extend(fixed)
        return source_nodes

    def shunts(self, table):
        if table is None:
            return
        for row in _active(table).itertuples():
            key = (row.bus, row.from_phase)
            if row.closed and key in self.lookup:
                self.stamp([self.lookup[key]], np.array([[complex(row.p_mw, row.q_mvar) / self.sn]]))

    def matrix(self):
        y = sparse.csr_matrix((np.asarray(self.values, complex), (self.rows, self.cols)),
                              shape=(self.size, self.size))
        y.eliminate_zeros()
        if not np.isfinite(y.data).all():
            raise ValueError("The feeder contains nonfinite admittances")
        return y


def _injections(net, adm, mapping):
    positions, fr, to, load, powers = {}, [], [], [], []
    for name in ("asymmetric_load", "asymmetric_sgen"):
        table = _active(net[name])
        zip_columns = [c for c in table if c.startswith(("const_z_", "const_i_"))]
        if table[zip_columns].fillna(0).ne(0).any().any():
            raise ValueError("Only constant-PQ injections are supported")
        for key, row in table.iterrows():
            a, b = ((row.bus, phase) for phase in (row.from_phase, row.to_phase))
            start, end = (mapping[adm.lookup[k]] if k in adm.lookup else -1 for k in (a, b))
            if min(start, end) < 0 or start == end:
                raise ValueError(f"Disconnected or shorted injection: {name} {key}")
            positions[(name, key)] = len(fr)
            fr.append(start)
            to.append(end)
            is_load = name == "asymmetric_load"
            load.append(is_load)
            scaling = row.get("scaling", 1)
            scaling = scaling if np.isfinite(scaling) else 1
            powers.append(complex(row.p_mw, row.q_mvar) * scaling * (1 if is_load else -1) / adm.sn)
    return (np.asarray(fr, int), np.asarray(to, int), np.asarray(load, bool),
            np.asarray(powers, complex), positions)


def _control_arrays(net, terminals, positions, powers, sn):
    table = net["asymmetric_sgen"]
    a, b, scale, mode, xs, ys = [], [], [], [], [], []
    elements, owners, ratings, saturations = [], [], [], []
    for row in _active(net["controller"]).itertuples():
        ctl = row.object
        if not hasattr(ctl, "q_model"):
            continue
        if ctl.element != "asymmetric_sgen":
            raise ValueError("Volt-var control requires constant-PQ generation")
        keys = [tuple(key) for key in ctl.element_index]
        active = [(j, key) for j, key in enumerate(keys) if ("asymmetric_sgen", key) in positions]
        if not active:
            continue
        bus = table.at[keys[0], "bus"]
        connections = [(int(table.at[key, "from_phase"]), int(table.at[key, "to_phase"])) for key in keys]
        phase_nodes = [terminals.get((bus, p), -1) for p in (1, 2, 3)]
        delta = all(t != 0 for _, t in connections)
        if delta:
            a.append(phase_nodes)
            b.append(phase_nodes[1:] + phase_nodes[:1])
            scale.append([1 / np.sqrt(3)] * 3)
            wired = {frozenset(pair) for pair in connections}
            mode.append([0 if frozenset(pair) in wired else 1 for pair in ((1, 2), (2, 3), (3, 1))])
        else:
            if any(t != 0 for _, t in connections):
                raise ValueError("Mixed wye and delta inverter control is unsupported")
            a.append(phase_nodes)
            b.append([-1] * 3)
            scale.append([1.] * 3)
            mode.append([0 if len(keys) > 1 or p == connections[0][0] else 2 for p in (1, 2, 3)])
        if not any(kind == 0 and terminal >= 0 for kind, terminal in zip(mode[-1], a[-1])):
            raise ValueError("An active volt-var controller has no energized measurement")
        curve = getattr(ctl.q_model, "qv_curve", None)
        if curve is None:
            raise ValueError("Expected a Q(V) curve for each active volt-var controller")
        x, y = np.asarray(curve.vm_points_pu, float), np.asarray(curve.q_points_pu, float)
        if (x.ndim != 1 or x.shape != y.shape or not 2 <= len(x) <= CURVE_K
                or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0)):
            raise ValueError(f"Invalid Q(V) curve. Expected 2–{CURVE_K} ordered points")
        xs.append(np.r_[x, x[-1] + np.arange(1, CURVE_K - len(x) + 1)])
        ys.append(np.pad(y, (0, CURVE_K - len(y)), mode="edge"))
        limits = np.broadcast_to(np.asarray(ctl.saturate_sn_mva).reshape(-1), (len(keys),))
        for j, key in active:
            element = positions[("asymmetric_sgen", key)]
            rating, limit = table.at[key, "sn_mva"], limits[j]
            if not np.isfinite(rating) or rating <= 0 or not np.isfinite(limit) or limit <= 0:
                raise ValueError("Controlled generators require positive rating and saturation")
            elements.append(element)
            owners.append(len(xs) - 1)
            ratings.append(rating / sn)
            saturations.append(limit / rating)
            powers[element] = powers[element].real
    if len(elements) != len(set(elements)):
        raise ValueError("An injection can have only one active volt-var controller")
    return {
        "ctl_meas_a": np.asarray(a, int).reshape(-1, 3), "ctl_meas_b": np.asarray(b, int).reshape(-1, 3),
        "ctl_meas_scale": np.asarray(scale, float).reshape(-1, 3), "ctl_meas_mode": np.asarray(mode, int).reshape(-1, 3),
        "ctl_xs": np.asarray(xs, float).reshape(-1, CURVE_K), "ctl_ys": np.asarray(ys, float).reshape(-1, CURVE_K),
        "ctl_element": np.asarray(elements, int), "ctl_owner": np.asarray(owners, int),
        "ctl_sn": np.asarray(ratings), "ctl_sat": np.asarray(saturations),
    }


def _network_arrays(path):
    net = read_network(path)
    for key in ("asymmetric_gen", "trafo3w_real"):
        if net.get(key) is not None and len(_active(net[key])):
            raise ValueError(f"Unsupported active equipment: {key}")
    adm = _Admittance(net)
    adm.ground_and_switches()
    adm.lines(net)
    adm.transformers(net["trafo1ph"])
    sources = adm.sources(net)
    adm.shunts(net.get("asymmetric_shunt"))
    y = adm.matrix()

    # Include PQ circuits when identifying energized components, as they can
    # tie a neutral into the solved network even though they are not in Y.
    r, c = [], []
    for key in ("asymmetric_load", "asymmetric_sgen"):
        for row in _active(net[key]).itertuples():
            a, b = (row.bus, row.from_phase), (row.bus, row.to_phase)
            if a in adm.lookup and b in adm.lookup:
                r.append(adm.lookup[a])
                c.append(adm.lookup[b])
    graph = y.copy()
    graph.data[:] = 1
    graph += sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=y.shape)
    _, component = connected_components(graph, directed=False)
    live = np.flatnonzero(np.isin(component, component[sources]))
    mapping = np.full(adm.size, -1, int)
    mapping[live] = np.arange(len(live))
    y = y[live][:, live].tocsr()
    source_by_terminal = {mapping[i]: v for i, v in adm.fixed.items() if mapping[i] >= 0}
    fixed = np.array(sorted(source_by_terminal), int)
    v_fixed = np.array([source_by_terminal[i] for i in fixed])
    src_pos = np.flatnonzero(np.abs(v_fixed) > 1e-10)
    free = np.setdiff1d(np.arange(len(live)), fixed)
    if not len(free) or not len(src_pos):
        raise ValueError("Expected free terminals and a nonzero source voltage")
    lu = splu(y[free][:, free].tocsc())
    response = -lu.solve(y[free][:, fixed[src_pos]].toarray())

    buses = net["bus"]
    terminals = {key: mapping[adm.lookup[key]] if key in adm.lookup else -1 for key in buses.index}
    bus_ids = np.asarray(list(terminals), int)
    indices = np.array(list(terminals.values()), int)
    phase, kv = np.full(len(live), -1, int), np.full(len(live), np.nan)
    for (_, p), terminal, vn in zip(bus_ids, indices, buses.vn_kv):
        if terminal >= 0:
            phase[terminal], kv[terminal] = p, vn
    fr, to, is_load, powers, positions = _injections(net, adm, mapping)
    if not np.isfinite(powers).all():
        raise ValueError("The feeder contains nonfinite injection powers")
    arrays = {
        "y_data": y.data, "y_indices": y.indices, "y_indptr": y.indptr, "phase": phase, "vn_kv": kv,
        "free": free, "fixed": fixed, "src_pos": src_pos, "no_load_response": response,
        "inj_fr": fr, "inj_to": to, "inj_is_load": is_load, "sn_mva": adm.sn,
        "bus_index": bus_ids[:, 0], "bus_phase": bus_ids[:, 1], "bus_terminal": indices,
        "bus_name": buses.name.to_numpy(dtype=str),
        "baseline_powers": powers, "baseline_source": v_fixed[src_pos],
        **_control_arrays(net, terminals, positions, powers, adm.sn),
    }
    return arrays, lu


def load_smartds(path):
    """Return an inference-ready feeder at the operating point saved in a trusted pickle."""
    arrays, lu = _network_arrays(path)
    return Feeder.from_arrays(Path(path).stem, arrays, lu)

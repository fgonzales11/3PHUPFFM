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


class _Record(dict):
    """Stand-in for the solver's cache record (a dict with attribute access)."""

    def __setstate__(self, state):
        self.update(state)


class NetworkUnpickler(pickle.Unpickler):
    """Read legacy network and controller records without importing their solver."""

    def find_class(self, module, name):
        if (module, name) == ("pandapower.auxiliary", "pandapowerNet"):
            return _NetworkTables
        if module.endswith(".control.volt_var_control") and name in {"QVCurve", "QModelQVCurve", "VoltVarController"}:
            return SimpleNamespace
        if module.endswith((".control.shunt_controller", ".control.load_tap_changer_control",
                            ".control.line_drop_control")):
            return SimpleNamespace
        if (module, name) == ("dotted_dict", "DottedDict"):
            return _Record
        return super().find_class(module, name)


def read_network(path):
    """Read the original or plain-table export. Only use trusted pickle files."""
    with Path(path).open("rb") as stream:
        net = NetworkUnpickler(stream).load()
    if not isinstance(net, dict) or not {"bus", "line", "trafo1ph", "ext_grid_sequence"} <= net.keys():
        raise ValueError("Expected a SMART-DS pickle with phase-terminal network tables")
    return net


EXPORT_KEYS = ("bus", "line", "trafo1ph", "asymmetric_load", "asymmetric_sgen", "asymmetric_gen", "asymmetric_shunt",
               "ext_grid", "ext_grid_sequence", "switch", "controller", "std_types", "sn_mva", "f_hz")


def _plain(value):
    """Controller records as plain namespaces of data, without loggers or other objects."""
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return SimpleNamespace(**{k: _plain(v) for k, v in vars(value).items()
                                  if k not in ("logger", "matching_params") and not callable(v)})
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(v) for v in value)
    return value


def export_network(source, path, source_url=None, keep=()):
    """Save the tables and controller records that the loader reads (volt-var, regulator
    and capacitor controls included) as a plain pickle: pandas tables, NumPy values and
    namespaces only, so it opens without the software that wrote the original. `keep` names
    further tables to carry over, such as coordinates for plotting."""
    net = source if isinstance(source, dict) else read_network(source)
    out = {key: net[key] for key in (*EXPORT_KEYS, *keep) if key in net}
    out["controller"] = out["controller"].assign(object=[_plain(o) for o in out["controller"].object])
    url = source_url or net.get("source_url")
    if url:
        out["source_url"] = url
    with Path(path).open("wb") as stream:
        pickle.dump(out, stream, protocol=4)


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
        self.units = {}
        for unit, group in table.groupby(level=[0, 2], sort=False):
            ratios, admittance, terminals, floating, windings = [], [], [], [], []
            magnetizing = 0j
            for (_, bus, _), row in group.iterrows():
                a, b = (bus, row.from_phase), (bus, row.to_phase)
                if a not in self.lookup or b not in self.lookup:
                    continue
                rated = row.vn_kv
                if row.to_phase == 0:
                    bus_kv = self.kv[b]
                    # A rating within 1 % of the bus voltage is line-to-line (25 kV on a 24.94 kV bus).
                    if abs(rated - bus_kv) < max(0.01, 0.01 * bus_kv):
                        rated /= np.sqrt(3)
                    elif rated == bus_kv / 2:
                        rated *= 2 / np.sqrt(3)
                tap = 1 + row.tap_step_percent * row.tap_pos / 100
                ratios.append(self.kv[a] / (np.sqrt(3) * rated * tap))
                windings.append((bus, self.kv[a] / (np.sqrt(3) * rated), row))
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
            self.units[unit] = (windings, terminals, primitive, ratios)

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

    def shunts(self, table, controllers=()):
        """Stamp closed shunts. A bank with a switching controller is stamped at its saved
        state from its rating and kept in `self.banks`; a `fixed` one is always closed."""
        self.banks = []
        if table is None:
            return
        table = _active(table)
        rated = {}
        for ctl in controllers:
            if not hasattr(ctl, "shunt_indices"):
                continue
            keys = [key for key in map(tuple, ctl.shunt_indices) if key in table.index]
            if not keys:
                continue
            rows = table.loc[keys]
            modes = set(rows.control_mode)
            if not modes <= {"switched", "fixed"}:
                raise ValueError(f"Unsupported capacitor control mode: {sorted(map(str, modes))}")
            closed = "fixed" in modes or bool(rows.closed.astype(bool).all())
            if "fixed" not in modes and closed != bool(rows.closed.astype(bool).any()):
                raise ValueError("A switched capacitor bank requires one saved state for all its phases")
            if len(keys) > 3 or any(key in rated for key in keys):
                raise ValueError("Expected at most three phases and one controller per capacitor bank")
            rated.update({key: closed for key in keys})
            if "fixed" in modes:
                continue
            nodes = [(self.lookup[k], complex(r.max_p_mw, r.max_q_mvar) / self.sn) for k, r in
                     (((r.bus, r.from_phase), r) for r in rows.itertuples()) if k in self.lookup]
            self.banks.append({"nodes": nodes, "measured": list(map(tuple, ctl.bus_indices)), "closed": closed,
                               "row": keys[0][0],
                               "on": float(rows.v_threshold_on.iloc[0]), "off": float(rows.v_threshold_off.iloc[0])})
        for key, row in zip(table.index, table.itertuples()):
            terminal = (row.bus, row.from_phase)
            if terminal not in self.lookup:
                continue
            if key in rated:
                power = complex(row.max_p_mw, row.max_q_mvar) * rated[key]
            else:
                power = complex(row.p_mw, row.q_mvar) * bool(row.closed)
            if power:
                self.stamp([self.lookup[terminal]], np.array([[power / self.sn]]))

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


_LOCK = {"phase": 0, "gang": 0, "bidirectional": 0, "locked_forward": 1, "locked_reverse": 2}


def _bank_arrays(adm, mapping, terminals):
    term, y, meas, on, off, closed, rows = [], [], [], [], [], [], []
    for bank in adm.banks:
        nodes = [(mapping[i], value) for i, value in bank["nodes"] if mapping[i] >= 0]
        measured = [terminals.get(key, -1) for key in bank["measured"]]
        measured = [t for t in measured if t >= 0]
        if not nodes or not measured:
            continue                            # de-energised: nothing to switch
        if len(measured) > 3:
            raise ValueError("A capacitor bank measures at most three bus phases")
        pad = lambda values, fill: list(values) + [fill] * (3 - len(values))
        term.append(pad([i for i, _ in nodes], -1))
        y.append(pad([value for _, value in nodes], 0j))
        meas.append(pad(measured, -1))
        on.append(bank["on"]); off.append(bank["off"]); closed.append(bank["closed"]); rows.append(bank["row"])
    if not np.isfinite(on + off).all() or np.any(np.asarray(on) >= np.asarray(off)):
        raise ValueError("Capacitor thresholds require finite v_threshold_on < v_threshold_off")
    return {"cap_term": np.asarray(term, int).reshape(-1, 3), "cap_y": np.asarray(y, complex).reshape(-1, 3),
            "cap_meas": np.asarray(meas, int).reshape(-1, 3), "cap_von": np.asarray(on, float),
            "cap_voff": np.asarray(off, float), "cap_state0": np.asarray(closed, bool),
            "cap_row": np.asarray(rows, int)}


def _regulator_arrays(net, adm, mapping, terminals, source_buses):
    """Tap-changing regulators: one row per controlled single-phase unit (two windings, taps
    on the load side) and one gang / lock flag per controller."""
    table = net["trafo1ph"]
    unit = {k: [] for k in ("term", "prim", "ratio", "wind", "step", "min", "max", "tap0", "meas", "owner",
                            "lower", "upper", "row")}
    gang, lock = [], []
    for row in _active(net["controller"]).itertuples():
        ctl = row.object
        if not hasattr(ctl, "trafo_top_level_index"):
            continue
        index, bus, mode = int(ctl.trafo_top_level_index), int(ctl.tap_side_bus), getattr(ctl, "mode", "gang")
        direction = np.asarray(getattr(ctl, "tap_side_coeff", -1)) * np.asarray(getattr(ctl, "tap_sign", 1))
        if getattr(ctl, "side", "lv") != "lv" or np.any(direction != -1) or mode not in _LOCK:
            raise ValueError(f"Unsupported regulator control: side {getattr(ctl, 'side', None)}, mode {mode}")
        compensation = np.abs([getattr(ctl, "R_comp", 0), getattr(ctl, "X_comp", 0)]).max()
        if compensation and not getattr(ctl, "control_by_tap_side_voltage", False):
            raise ValueError("Regulators with line-drop compensation are unsupported")
        if index not in table.index.get_level_values(0) or bus in source_buses or "tap_min" not in table:
            continue
        circuits = [key[2] for key in table.index if key[:2] == (index, bus)]
        phases = np.asarray(ctl.tap_phases, int).reshape(-1)
        if len(phases) != len(circuits):
            raise ValueError("A regulator controller requires one phase per tap-side winding")
        ganged = mode == "gang" or getattr(ctl, "phasemode", "phase") != "phase"
        lower, upper = (np.broadcast_to(np.asarray(v, float).reshape(-1), len(circuits))
                        for v in (ctl.vm_lower_pu, ctl.vm_upper_pu))
        if ganged:
            lower, upper = np.full(len(circuits), lower.mean()), np.full(len(circuits), upper.mean())
        added = 0
        for j, circuit in enumerate(circuits):
            windings, nodes, primitive, ratios = adm.units.get((index, circuit), ((), (), None, ()))
            side = [k for k, (winding_bus, _, _) in enumerate(windings) if winding_bus == bus]
            measured = terminals.get((bus, int(phases[j])), -1)
            if len(windings) != 2 or len(side) != 1 or measured < 0 or min(mapping[nodes]) < 0:
                continue
            _, nominal, tapped = windings[side[0]]
            if not tapped.tap_max > tapped.tap_min or not tapped.tap_step_percent > 0:
                continue                        # no tap range: the unit stays where it is
            ratio = np.array(ratios, float)
            ratio[side[0]] = nominal
            for key, value in (("term", mapping[nodes]), ("prim", primitive), ("ratio", ratio), ("wind", side[0]),
                               ("step", tapped.tap_step_percent), ("min", tapped.tap_min), ("max", tapped.tap_max),
                               ("tap0", tapped.tap_pos), ("meas", measured), ("owner", len(gang)),
                               ("lower", lower[j]), ("upper", upper[j]), ("row", (index, bus, circuit))):
                unit[key].append(value)
            added += 1
        if added:
            gang.append(ganged); lock.append(_LOCK[mode])
    if not np.isfinite(unit["lower"] + unit["upper"]).all() or np.any(np.asarray(unit["lower"]) >= unit["upper"]):
        raise ValueError("Regulator voltage bands require finite vm_lower_pu < vm_upper_pu")
    if len(set(map(tuple, unit["term"]))) != len(unit["term"]):
        raise ValueError("A regulator unit can have only one active tap controller")
    integer = lambda key: np.asarray(unit[key], int)
    return {"reg_term": integer("term").reshape(-1, 4), "reg_prim": np.asarray(unit["prim"], complex).reshape(-1, 2, 2),
            "reg_ratio": np.asarray(unit["ratio"], float).reshape(-1, 2), "reg_wind": integer("wind"),
            "reg_step": np.asarray(unit["step"], float), "reg_min": integer("min"), "reg_max": integer("max"),
            "reg_tap0": integer("tap0"), "reg_meas": integer("meas"), "reg_owner": integer("owner"),
            "reg_lower": np.asarray(unit["lower"], float), "reg_upper": np.asarray(unit["upper"], float),
            "reg_gang": np.asarray(gang, bool), "reg_lock": np.asarray(lock, int),
            "reg_row": integer("row").reshape(-1, 3)}


def _with_entries(y, rows, cols):
    """Make every (row, col) a stored entry of Y, so a control state only changes values."""
    coo = y.tocoo()
    y = sparse.csr_matrix((np.r_[coo.data, np.zeros(len(rows))], (np.r_[coo.row, rows], np.r_[coo.col, cols])),
                          shape=y.shape)
    y.sort_indices()
    return y


def _network_arrays(source):
    net = source if isinstance(source, dict) else read_network(source)
    for key in ("asymmetric_gen", "trafo3w_real"):
        if net.get(key) is not None and len(_active(net[key])):
            raise ValueError(f"Unsupported active equipment: {key}")
    adm = _Admittance(net)
    adm.ground_and_switches()
    adm.lines(net)
    adm.transformers(net["trafo1ph"])
    sources = adm.sources(net)
    adm.shunts(net.get("asymmetric_shunt"), [row.object for row in _active(net["controller"]).itertuples()])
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
    source_buses = {bus for name in ("ext_grid", "ext_grid_sequence") for bus in _active(net[name]).bus}
    discrete = {**_bank_arrays(adm, mapping, terminals),
                **_regulator_arrays(net, adm, mapping, terminals, source_buses)}
    blocks = [np.repeat(discrete["reg_term"], 4, 1).ravel(), np.tile(discrete["reg_term"], 4).ravel()]
    banks = discrete["cap_term"][discrete["cap_term"] >= 0]
    if len(blocks[0]) or len(banks):
        y = _with_entries(y, np.r_[blocks[0], banks], np.r_[blocks[1], banks])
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
        **_control_arrays(net, terminals, positions, powers, adm.sn), **discrete,
    }
    return arrays, lu


def load_smartds(source, name=None):
    """Return an inference-ready feeder at the operating point saved in a trusted pickle
    (or in an already loaded dictionary of network tables)."""
    arrays, lu = _network_arrays(source)
    return Feeder.from_arrays(name or ("network" if isinstance(source, dict) else Path(source).stem), arrays, lu)

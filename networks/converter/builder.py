"""The tables that 3PHUPFFM loads, built from buses, lines, transformers and loads.

Every reader creates one :class:`Builder`, adds what it finds in its file and returns
:meth:`Builder.finish`. Phases are 1/2/3 for A/B/C and 0 for the neutral of a bus.
"""

from dataclasses import dataclass
import math
from types import SimpleNamespace
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

IDEAL_VK_PERCENT = 0.01      # stands in for a transformer impedance given as zero
FLOATING_STAR_OHM = 1e5      # keeps an isolated star point numerically referenced
SMALL_SOURCE_OHM = 1e-6      # the loader rejects a zero sequence impedance
PLAUSIBLE_PU = (0.5, 1.5)    # a power flow outside this range is a false solution

_ROT = np.exp(2j * np.pi / 3)
_SEQUENCE = np.array([[1, 1, 1], [1, _ROT**2, _ROT], [1, _ROT, _ROT**2]])   # zero, positive, negative

# table: (index levels, columns)
_TABLES = {
    "bus": ("index phase", "name vn_kv grounded grounding_r_ohm grounding_x_ohm in_service"),
    "line": ("index circuit", "name model_type std_type from_bus from_phase to_bus to_phase length_km max_i_ka "
                              "in_service"),
    "trafo1ph": ("index bus circuit", "name from_phase to_phase vn_kv sn_mva vk_percent vkr_percent pfe_kw i0_percent "
                                      "tap_pos tap_min tap_max tap_step_percent in_service"),
    "switch": ("index circuit", "name bus phase element et closed r_ohm"),
    "asymmetric_load": ("index circuit", "name bus from_phase to_phase p_mw q_mvar sn_mva scaling in_service"),
    "asymmetric_sgen": ("index circuit", "name bus from_phase to_phase p_mw q_mvar sn_mva scaling in_service"),
    "asymmetric_shunt": ("index circuit", "name bus from_phase to_phase p_mw q_mvar max_p_mw max_q_mvar control_mode "
                                          "closed v_threshold_on v_threshold_off in_service"),
    "ext_grid_sequence": ("index sequence", "name bus from_phase to_phase vm_pu va_degree r_ohm x_ohm in_service"),
    "ext_grid": ("index phase", "name bus from_phase to_phase vm_pu va_degree r_ohm x_ohm in_service"),
}


class ConversionError(ValueError):
    """The source model holds something that cannot be converted faithfully."""


class ConversionWarning(UserWarning):
    """The conversion relied on an assumption or changed how something is modelled."""


def warn(message):
    warnings.warn(message, ConversionWarning, stacklevel=3)


def listing(names, limit=8):
    names = [str(name) for name in names]
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def _each(value, count):
    return list(np.broadcast_to(np.asarray(value), (count,)))


class Builder:
    """Collects rows for the network tables; :meth:`finish` returns them as a dictionary.

    The power base defaults to the 100 MVA of the networks 3PHUPFFM was trained on.
    """

    def __init__(self, f_hz, sn_mva=100.0):
        self.f_hz, self.sn_mva = float(f_hz), float(sn_mva)
        self.rows = {table: [] for table in _TABLES}
        self.keys = {table: [] for table in _TABLES}
        self.count = dict.fromkeys(_TABLES, 0)
        self.std_types = {"matrix": {}, "sequence": {}}
        self.bus_name, self.bus_kv, self.bus_phases, self.xy = [], [], [], {}
        self.low_side, self.controllers = [], []      # (bus, phases) per transformer; control records
        self.held_mw = None

    def _add(self, table, rows, second=None):
        index = self.count[table]
        self.count[table] += 1
        self.rows[table].extend(rows)
        self.keys[table].extend((index, key) for key in (range(len(rows)) if second is None else second))
        return index

    # ---- buses and switches ---------------------------------------------------------

    def bus(self, name, vn_kv, phases=(1, 2, 3), neutral_ohm=0.0, xy=None, in_service=True):
        """Add a bus with a neutral; ``neutral_ohm=None`` leaves the neutral ungrounded."""
        if not (math.isfinite(vn_kv) and vn_kv > 0):
            raise ConversionError(f"Bus {name}: nominal voltage {vn_kv!r} is not positive")
        phases = (0, *sorted(set(phases) - {0}))
        rows = []
        for phase in phases:
            grounded = phase == 0 and neutral_ohm is not None
            rows.append({"name": str(name), "vn_kv": float(vn_kv), "grounded": grounded,
                         "grounding_r_ohm": float(neutral_ohm) if grounded else np.nan,
                         "grounding_x_ohm": 0.0 if grounded else np.nan, "in_service": bool(in_service)})
        index = self._add("bus", rows, phases)
        self.bus_name.append(str(name))
        self.bus_kv.append(float(vn_kv))
        self.bus_phases.append(phases[1:])
        if xy is not None and np.isfinite(xy).all():
            self.xy[index] = tuple(map(float, xy))
        return index

    def ground(self, bus, ohm):
        """Ground the neutral of ``bus`` through ``ohm``, in parallel with what it already has."""
        row = self.rows["bus"][self.keys["bus"].index((bus, 0))]
        present = complex(row["grounding_r_ohm"], row["grounding_x_ohm"]) if row["grounded"] else np.inf
        ohm = 0j if 0 in (ohm, present) else 1 / (1 / complex(ohm) + 1 / present)
        row.update(grounded=True, grounding_r_ohm=ohm.real, grounding_x_ohm=ohm.imag)

    def star_point(self, name, bus):
        """A twin of ``bus`` whose neutral is the isolated star point of one winding or load."""
        twin = self.bus(f"{name}:star", self.bus_kv[bus], self.bus_phases[bus], neutral_ohm=FLOATING_STAR_OHM)
        self.switch(f"{name}:star", bus, twin, self.bus_phases[bus])
        return twin

    def switch(self, name, a, b, phases, closed=True):
        """Ideal bus-to-bus switch; ``closed`` may be given per phase."""
        self._add("switch", [{"name": str(name), "bus": a, "phase": phase, "element": b, "et": "b",
                              "closed": bool(state), "r_ohm": 0.0}
                             for phase, state in zip(phases, _each(closed, len(phases)))])

    # ---- lines ----------------------------------------------------------------------

    def matrix_type(self, name, z, y=None, max_i_ka=None):
        """Register a line type from phase matrices in ohm/km and S/km; return its unique name."""
        z = np.atleast_2d(np.asarray(z, complex))
        y = np.zeros_like(z) if y is None else np.atleast_2d(np.asarray(y, complex))
        if len(z) > 4:
            raise ConversionError(f"Line type {name}: more than four conductors")
        if not (np.isfinite(z).all() and np.isfinite(y).all()) or np.linalg.matrix_rank(z) < len(z):
            raise ConversionError(f"Line type {name}: singular or nonfinite impedance matrix")
        data = {"max_i_ka": _each(np.inf if max_i_ka is None else max_i_ka, len(z))}
        for i in range(len(z)):
            data[f"r_{i + 1}_ohm_per_km"], data[f"x_{i + 1}_ohm_per_km"] = list(z[i].real), list(z[i].imag)
            data[f"g_{i + 1}_us_per_km"], data[f"b_{i + 1}_us_per_km"] = list(y[i].real * 1e6), list(y[i].imag * 1e6)
        return self._register("matrix", name, data)

    def sequence_type(self, name, r, x, c_nf=0.0, max_i_ka=None):
        """Register a line type whose zero sequence equals its positive sequence."""
        return self._register("sequence", name, {
            "r_ohm_per_km": r, "x_ohm_per_km": x, "c_nf_per_km": c_nf,
            "r0_ohm_per_km": r, "x0_ohm_per_km": x, "c0_nf_per_km": c_nf,
            "max_i_ka": np.inf if max_i_ka is None else max_i_ka})

    def _register(self, model, name, data):
        library, unique, n = self.std_types[model], str(name), 1
        while unique in library and library[unique] != data:
            n += 1
            unique = f"{name}__{n}"
        library[unique] = data
        return unique

    def line(self, name, a, b, phases, model_type, std_type, length_km, to_phases=None):
        """Add a line whose matrix rows follow ``phases``. Zero length becomes an ideal switch.

        ``to_phases`` gives the phases at ``b`` where they differ from those at ``a``.
        """
        if length_km == 0 and to_phases in (None, phases):
            return self.switch(name, a, b, phases)
        if not (math.isfinite(length_km) and length_km > 0):
            raise ConversionError(f"Line {name}: invalid length {length_km} km")
        if not math.isclose(self.bus_kv[a], self.bus_kv[b], rel_tol=1e-3):
            raise ConversionError(f"Line {name} joins {self.bus_kv[a]:g} kV and {self.bus_kv[b]:g} kV")
        rating = _each(self.std_types[model_type][std_type]["max_i_ka"], len(phases))
        return self._add("line", [{
            "name": str(name), "model_type": model_type, "std_type": std_type, "from_bus": a, "from_phase": phase,
            "to_bus": b, "to_phase": end, "length_km": float(length_km), "max_i_ka": float(limit),
            "in_service": True} for phase, end, limit in zip(phases, to_phases or phases, rating)])

    # ---- transformers ---------------------------------------------------------------

    def coils(self, name, hv, lv, hv_pairs, lv_pairs, sn_mva, vn_hv_kv, vn_lv_kv, vk_percent, vkr_percent,
              pfe_kw=0.0, i0_percent=0.0, tap_side="hv", tap_step_percent=0.0, tap_pos=0.0, tap_min=None,
              tap_max=None):
        """Add single-phase two-winding units; ratings are per unit and per coil.

        ``*_pairs`` list the (from, to) phases of each coil. Impedance and core losses are
        split evenly between the windings, as the loader expects.
        """
        count = len(hv_pairs)
        if vk_percent == 0:
            vk_percent, vkr_percent = IDEAL_VK_PERCENT, 0.0
        if not (0 <= vkr_percent <= vk_percent and sn_mva > 0 and min(vn_hv_kv, vn_lv_kv) > 0):
            raise ConversionError(f"Transformer {name}: invalid rating or impedance "
                                  f"(sn={sn_mva} MVA, vk={vk_percent} %, vkr={vkr_percent} %)")
        position = np.asarray(_each(tap_pos, count), float)
        tap = {"tap_pos": position, "tap_step_percent": tap_step_percent,
               "tap_min": min(0.0, position.min()) if tap_min is None else tap_min,
               "tap_max": max(0.0, position.max()) if tap_max is None else tap_max}
        return self.windings(name, sn_mva, [
            {"bus": bus, "pairs": pairs, "vn_kv": vn, "vk_percent": vk_percent / 2, "vkr_percent": vkr_percent / 2,
             **(tap if side == tap_side else {})}
            for side, bus, pairs, vn in (("hv", hv, hv_pairs, vn_hv_kv), ("lv", lv, lv_pairs, vn_lv_kv))],
            pfe_kw, i0_percent)

    def windings(self, name, sn_mva, windings, pfe_kw=0.0, i0_percent=0.0):
        """Add single-phase units with any number of windings, the regulated one second.

        Each winding is a dictionary with ``bus``, ``pairs`` (the (from, to) phases of its coil in
        every unit), ``vn_kv``, its own leg ``vk_percent`` and ``vkr_percent`` of the star equivalent
        and optionally ``tap_pos``, ``tap_min``, ``tap_max`` and ``tap_step_percent``.
        """
        scale = self._rating_scale(windings)
        index, share = self.count["trafo1ph"], len(windings)
        self.count["trafo1ph"] += 1
        self.low_side.append((windings[1]["bus"], [start or stop for start, stop in windings[1]["pairs"]]))
        for winding in windings:
            position = _each(winding.get("tap_pos", 0.0), len(winding["pairs"]))
            for circuit, (start, stop) in enumerate(winding["pairs"]):
                self.keys["trafo1ph"].append((index, winding["bus"], circuit))
                self.rows["trafo1ph"].append({
                    "name": str(name), "from_phase": start, "to_phase": stop,
                    "vn_kv": float(winding["vn_kv"] * scale),
                    "sn_mva": float(sn_mva), "vk_percent": winding["vk_percent"] / scale**2,
                    "vkr_percent": winding["vkr_percent"] / scale**2, "pfe_kw": pfe_kw * scale**2 / share,
                    "i0_percent": i0_percent * scale**2 / share, "tap_pos": float(position[circuit]),
                    "tap_min": winding.get("tap_min", 0), "tap_max": winding.get("tap_max", 0),
                    "tap_step_percent": winding.get("tap_step_percent", 0.0), "in_service": True})
        return index

    def _rating_scale(self, windings):
        """The loader takes a phase-to-neutral rating near the line-to-line voltage of its bus, or
        at half of it, for another way of writing the phase voltage. State a coil that is really
        rated like that on another rating, with the same ratio and ohms."""
        def misread(scale):
            for winding in windings:
                rated, bus_kv = winding["vn_kv"] * scale, self.bus_kv[winding["bus"]]
                if any(stop == 0 for _, stop in winding["pairs"]) and (
                        abs(rated - bus_kv) < max(0.01, 0.01 * bus_kv) or rated == bus_kv / 2):
                    return True
            return False
        return next(scale for scale in (1.0, 1 / math.sqrt(3), 0.9, 0.8, 0.7, 0.6) if not misread(scale))

    def transformer(self, name, hv, lv, hv_connection, lv_connection, shift_degree, sn_mva, vn_hv_kv, vn_lv_kv,
                    vk_percent, vkr_percent, pfe_kw=0.0, i0_percent=0.0, **tap):
        """Add a three-phase bank; ratings are three-phase and line-to-line.

        Connections are ``yn`` (star point on the bus neutral), ``y`` (isolated) or ``d``.
        The low side lags the high side by ``shift_degree``.
        """
        for connection in (hv_connection, lv_connection):
            if connection not in ("yn", "y", "d"):
                raise ConversionError(f"Transformer {name}: winding connection {connection!r} is not supported")
        pairs = _coil_ends(hv_connection[0], lv_connection[0], shift_degree)
        if pairs is None:
            raise ConversionError(f"Transformer {name}: a {shift_degree:g} degree shift is impossible with "
                                  f"{hv_connection}/{lv_connection} windings")
        if vk_percent == 0:
            warn(f"Transformer {name}: impedance is zero in the source; using {IDEAL_VK_PERCENT} %.")
        buses = [self.star_point(name, bus) if connection == "y" else bus
                 for bus, connection in ((hv, hv_connection), (lv, lv_connection))]
        rated = [vn if connection == "d" else vn / math.sqrt(3)
                 for vn, connection in ((vn_hv_kv, hv_connection), (vn_lv_kv, lv_connection))]
        i0_percent = max(i0_percent, pfe_kw / sn_mva / 10)
        return self.coils(name, *buses, *pairs, sn_mva / 3, *rated, vk_percent, vkr_percent, pfe_kw / 3, i0_percent,
                          **tap)

    def tap_control(self, trafo, lower_pu, upper_pu, mode="phase"):
        """Let a regulator with taps on its low side hold that side in a voltage band.

        ``mode`` is ``phase`` (every phase moves on its own) or ``gang`` (all move together).
        """
        bus, phases = self.low_side[trafo]
        self.controllers.append(SimpleNamespace(
            trafo_top_level_index=trafo, tap_side_bus=bus, tap_phases=phases, side="lv", mode=mode,
            vm_lower_pu=float(lower_pu), vm_upper_pu=float(upper_pu)))

    def bank_control(self, shunt, bus, phases, on_pu, off_pu):
        """Let a capacitor bank close at or below ``on_pu`` and open at or above ``off_pu``, by the
        mean voltage of ``phases`` at ``bus``."""
        rows = [(key, row) for key, row in zip(self.keys["asymmetric_shunt"], self.rows["asymmetric_shunt"])
                if key[0] == shunt]
        for _, row in rows:
            row.update(control_mode="switched", v_threshold_on=float(on_pu), v_threshold_off=float(off_pu))
        self.controllers.append(SimpleNamespace(shunt_indices=[key for key, _ in rows],
                                                bus_indices=[(bus, phase) for phase in phases]))

    def volt_var(self, generators, vm_points_pu, q_points_pu):
        """Let static generators at one bus follow one Q(V) curve, by their highest phase voltage.
        Q is per unit of the rating ``sn_mva`` of each, which also limits its apparent power."""
        found = [(key, row["sn_mva"]) for key, row in zip(self.keys["asymmetric_sgen"], self.rows["asymmetric_sgen"])
                 if key[0] in generators]
        keys, limits = zip(*found)
        self.controllers.append(SimpleNamespace(
            element="asymmetric_sgen", element_index=list(keys), saturate_sn_mva=np.array(limits),
            q_model=SimpleNamespace(qv_curve=SimpleNamespace(vm_points_pu=list(map(float, vm_points_pu)),
                                                             q_points_pu=list(map(float, q_points_pu))))))

    # ---- loads, generation, shunts and the source -----------------------------------

    def _injection(self, table, name, bus, start, stop, p_mw, q_mvar, in_service, sn_mva=None):
        n = len(start)
        return self._add(table, [{
            "name": str(name), "bus": bus, "from_phase": a, "to_phase": b, "p_mw": float(p), "q_mvar": float(q),
            "sn_mva": math.hypot(p, q) if sn_mva is None else float(sn_mva), "scaling": 1.0,
            "in_service": bool(in_service)}
            for a, b, p, q in zip(start, _each(stop, n), _each(p_mw, n), _each(q_mvar, n))])

    def load(self, name, bus, start, stop, p_mw, q_mvar, voltage_dependent=False, in_service=True):
        """Add constant-power loads between the phases ``start`` and ``stop``.

        3PHUPFFM has no voltage-dependent loads: ``voltage_dependent`` ones are held at the
        nominal power given here, and :meth:`finish` says how much load that concerns.
        """
        self._injection("asymmetric_load", name, bus, start, stop, p_mw, q_mvar, in_service)
        if voltage_dependent and in_service:
            self.held_mw = (self.held_mw or 0) + float(np.sum(_each(p_mw, len(start))))

    def sgen(self, name, bus, start, stop, p_mw, q_mvar, sn_mva=None):
        """Add static generation; ``sn_mva`` is the rating of each phase (default: its present power)."""
        return self._injection("asymmetric_sgen", name, bus, start, stop, p_mw, q_mvar, True, sn_mva)

    def shunt(self, name, bus, phases, p_mw, q_mvar, vn_ln_kv=None, closed=True):
        """Add phase-to-ground shunts rated at ``vn_ln_kv``; capacitors have positive ``q_mvar``."""
        scale = 1.0 if vn_ln_kv is None else (self.bus_kv[bus] / math.sqrt(3) / vn_ln_kv) ** 2
        n = len(phases)
        return self._add("asymmetric_shunt", [{
            "name": str(name), "bus": bus, "from_phase": phase, "to_phase": 0, "p_mw": p * scale * closed,
            "q_mvar": q * scale * closed, "max_p_mw": p * scale, "max_q_mvar": q * scale, "control_mode": "fixed",
            "closed": closed,
            "v_threshold_on": np.nan, "v_threshold_off": np.nan, "in_service": True}
            for phase, p, q in zip(phases, _each(p_mw, n), _each(q_mvar, n))])

    def source(self, name, bus, v_abc_pu, z1_ohm=0, z0_ohm=0, z2_ohm=None):
        """Add the voltage source from its phase voltages (phasors) behind sequence impedances."""
        voltage = np.linalg.solve(_SEQUENCE, np.asarray(v_abc_pu, complex))
        voltage[np.abs(voltage) < 1e-9] = 0
        rows = []
        for sequence, z in enumerate((z0_ohm, z1_ohm, z1_ohm if z2_ohm is None else z2_ohm)):
            z = complex(z) or complex(0, SMALL_SOURCE_OHM)
            rows.append({"name": str(name), "bus": bus, "from_phase": sequence + 1, "to_phase": 0,
                         "vm_pu": abs(voltage[sequence]), "va_degree": math.degrees(np.angle(voltage[sequence])),
                         "r_ohm": z.real, "x_ohm": z.imag, "in_service": True})
        self._add("ext_grid_sequence", rows)

    # ---- finishing ------------------------------------------------------------------

    def finish(self):
        """Return the network tables, with whatever has no supply switched off."""
        if self.count["ext_grid_sequence"] != 1:
            raise ConversionError(f"Expected one source, found {self.count['ext_grid_sequence']}")
        net = {table: pd.DataFrame(self.rows[table], columns=columns.split(), index=pd.MultiIndex.from_tuples(
            self.keys[table], names=levels.split())) if self.rows[table] else _empty(levels, columns)
            for table, (levels, columns) in _TABLES.items()}
        net.update(std_types=self.std_types, sn_mva=self.sn_mva, f_hz=self.f_hz)
        if self.xy:
            net["bus_geodata"] = pd.DataFrame.from_dict(self.xy, orient="index", columns=["x", "y"])
        _switch_off_unsupplied(net)
        if self.held_mw is not None:
            warn(f"{self.held_mw:.4g} MW of voltage-dependent load is held at its nominal power, because 3PHUPFFM "
                 "has only constant-power loads.")
        net["controller"] = pd.DataFrame({"in_service": True, "object": pd.Series(self.controllers, dtype=object)})
        return net


def _empty(levels, columns):
    levels = levels.split()
    index = pd.MultiIndex.from_arrays([np.zeros(0, int)] * len(levels), names=levels)
    return pd.DataFrame(columns=columns.split(), index=index)


def _coil_ends(hv, lv, shift_degree):
    """(from, to) phases of the three coils per side that make the low side lag by
    ``shift_degree``; sides are "y" or "d". None if no connection does."""
    phasor = {0: 0j, 1: 1 + 0j, 2: _ROT**2, 3: _ROT}
    high = [(1, 0), (2, 0), (3, 0)] if hv == "y" else [(1, 2), (2, 3), (3, 1)]
    target = np.angle(phasor[1] - phasor[high[0][1]], deg=True) + shift_degree
    choices = [(p, 0) for p in (1, 2, 3)] + [(0, p) for p in (1, 2, 3)] if lv == "y" else [
        (p, q) for p in (1, 2, 3) for q in (1, 2, 3) if p != q]
    for ends in choices:
        actual = np.angle(phasor[ends[0]] - phasor[ends[1]], deg=True)
        if np.isclose((actual - target + 180) % 360 - 180, 0, atol=1e-8):
            return high, [tuple((p - 1 + n) % 3 + 1 if p else 0 for p in ends) for n in range(3)]
    return None


# ---- supply -------------------------------------------------------------------------


def _supply(net):
    """Trace the network over the bus rows.

    Returns which rows are connected to the source, which are neutrals without a path to
    ground, and a label for every group of joined neutrals.
    """
    bus = net["bus"]
    position = {key: i for i, key in enumerate(bus.index)}
    on = bus.in_service.to_numpy(bool)
    edges, neutral_edges = [], []

    def join(a, b):
        i, j = position.get(a, -1), position.get(b, -1)
        if min(i, j) < 0:
            raise ConversionError(f"A connection uses phase {(a if i < 0 else b)[1]} of bus "
                                  f"{bus.at[((a if i < 0 else b)[0], 0), 'name']!r}, which does not have it")
        if on[i] and on[j]:
            (neutral_edges if a[1] == b[1] == 0 else edges).append((i, j))

    for row in net["line"].itertuples():
        join((row.from_bus, row.from_phase), (row.to_bus, row.to_phase))
    for row in net["switch"].itertuples():
        if row.closed:
            join((row.bus, row.phase), (row.element, row.phase))
    units = {}
    for (index, at, circuit), row in zip(net["trafo1ph"].index, net["trafo1ph"].itertuples()):
        units.setdefault((index, circuit), []).extend((at, phase) for phase in (row.from_phase, row.to_phase) if phase)
    for ends in units.values():
        for a, b in zip(ends, ends[1:]):
            join(a, b)

    def components(pairs):
        rows, cols = zip(*pairs) if pairs else ((), ())
        graph = sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(bus), len(bus)))
        return connected_components(graph, directed=False)[1]

    label = components(edges)
    source = net["ext_grid_sequence"]
    live = np.isin(label, [label[position[(row.bus, row.from_phase)]] for row in source.itertuples()]) & on
    phase = bus.index.get_level_values(1).to_numpy()
    neutral = components(neutral_edges)
    loose = (phase == 0) & on & ~np.isin(neutral, neutral[bus.grounded.to_numpy(bool) & on])
    return live, loose, neutral


def _switch_off_unsupplied(net):
    bus = net["bus"]
    live, *_ = _supply(net)
    position = {key: i for i, key in enumerate(bus.index)}
    on = bus.in_service.to_numpy(bool)
    number, phase = (bus.index.get_level_values(level).to_numpy() for level in (0, 1))
    supplied = set(number[live & (phase > 0)])
    dead = [index for index in dict.fromkeys(number[on]) if index not in supplied]
    if dead:
        warn(f"Buses without a supply are switched off ({len(dead)}): "
             f"{listing(bus.name.xs(0, level=1).loc[dead])}.")
        bus.loc[np.isin(number, dead), "in_service"] = False

    # A neutral with no path to ground has no reference voltage.
    # Ground each such group once, at a transformer if it has one.
    _, loose, group = _supply(net)
    if loose.any():
        at_unit = {key[1] for key, row in zip(net["trafo1ph"].index, net["trafo1ph"].itertuples())
                   if 0 in (row.from_phase, row.to_phase)}
        order = sorted(np.flatnonzero(loose), key=lambda i: number[i] not in at_unit)
        chosen = list({group[i]: i for i in reversed(order)}.values())
        warn(f"The neutral has no path to ground at {listing(bus.name[loose])}; "
             f"grounding it at {listing(bus.name.iloc[chosen])}.")
        rows = bus.index[chosen]
        bus.loc[rows, "grounded"] = True
        bus.loc[rows, ["grounding_r_ohm", "grounding_x_ohm"]] = 0.0

    for table, label, unit in (("asymmetric_load", "load", "MW"), ("asymmetric_sgen", "generation", "MW"),
                               ("asymmetric_shunt", "shunt", "Mvar")):
        frame, off = net[table], []
        for row in frame.itertuples():
            ends = [(row.bus, phase) for phase in (row.from_phase, row.to_phase) if phase]
            missing = [end for end in ends if end not in position]
            if missing:
                raise ConversionError(f"{row.name}: bus {bus.at[(row.bus, 0), 'name']!r} has no phase {missing[0][1]}")
            off.append(row.in_service and not all(live[position[end]] for end in ends))
        if any(off):
            lost = (frame.p_mw if unit == "MW" else frame.q_mvar)[off].sum()
            warn(f"{lost:.4g} {unit} of {label} has no supply and is switched off: "
                 f"{listing(dict.fromkeys(frame.name[off]))}.")
            frame.loc[off, "in_service"] = False


# ---- line constants -----------------------------------------------------------------


@dataclass(frozen=True)
class Conductor:
    """One conductor (or bundle, through its equivalent GMR and radius)."""

    x_m: float
    y_m: float
    r_ohm_per_km: float
    gmr_m: float
    radius_m: float


def _earth_return(distance_m, angle, f_hz, rho_ohmm):
    """Carson's earth-return correction (dR, dX) in ohm/km, up to the third-order term.

    ``distance_m`` runs from one conductor to the image of the other; ``angle`` is its
    angle from the vertical. The leading terms alone are the "modified Carson" formula.
    """
    scale = 4e-4 * 2 * np.pi * f_hz
    a = 4 * np.pi * np.sqrt(5) * 1e-4 * distance_m * np.sqrt(f_hz / rho_ohmm)
    b1, b2, b3 = np.sqrt(2) / 6, 1 / 16, np.sqrt(2) / 90
    log = np.log(a)
    resistance = (np.pi / 8 - b1 * a * np.cos(angle)
                  + b2 * a**2 * ((1.3659315 - log) * np.cos(2 * angle) + angle * np.sin(2 * angle))
                  + b3 * a**3 * np.cos(3 * angle))
    reactance = (0.5 * (0.6159315 - log) + b1 * a * np.cos(angle)
                 - b2 * np.pi / 4 * a**2 * np.cos(2 * angle) + b3 * a**3 * np.cos(3 * angle))
    return scale * resistance, scale * reactance


def overhead_matrices(conductors, f_hz, rho_ohmm=100.0):
    """Return ``(z, y)`` in ohm/km and S/km, one row per conductor, with earth return."""
    x, y, gmr, radius = (np.array([getattr(c, key) for c in conductors], float)
                         for key in ("x_m", "y_m", "gmr_m", "radius_m"))
    if min(y.min(), gmr.min(), radius.min()) <= 0:
        raise ValueError("Conductor heights, GMRs and radii must be positive")
    dx, dy = x[:, None] - x, y[:, None] - y
    spacing, image = np.hypot(dx, dy), np.hypot(dx, y[:, None] + y)
    off = ~np.eye(len(x), dtype=bool)
    if off.any() and spacing[off].min() <= 0:
        raise ValueError("Two conductors share one position")
    angle = np.arctan2(np.abs(dx), y[:, None] + y)
    per_km = 4e-4 * np.pi * f_hz                                  # omega mu0 / 2 pi
    earth_r, earth_x = _earth_return(image, angle, f_hz, rho_ohmm)
    z = earth_r + 1j * (per_km * np.log(image / np.where(off, spacing, gmr)) + earth_x)
    z = z + np.diag([c.r_ohm_per_km for c in conductors])
    potential = np.log(image / np.where(off, spacing, radius)) / (2 * np.pi * 8.8541878128e-12)
    return z, 2j * np.pi * f_hz * 1e3 * np.linalg.inv(potential)


def kron_reduce(z, y, keep):
    """Eliminate every conductor after the first ``keep`` as a continuously grounded neutral."""
    if keep == len(z):
        return z, y
    a, b, c, d = z[:keep, :keep], z[:keep, keep:], z[keep:, :keep], z[keep:, keep:]
    # A grounded conductor has zero voltage, so its admittance row and column simply drop out.
    return a - b @ np.linalg.solve(d, c), y[:keep, :keep]


def sequence_matrix(positive, zero, size=3):
    """Phase matrix of a symmetric line from its positive- and zero-sequence values."""
    mutual = (zero - positive) / 3
    return np.full((size, size), mutual, complex) + np.eye(size) * positive

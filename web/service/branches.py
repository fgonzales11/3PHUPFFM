"""Currents and powers of lines and transformers at given bus voltages."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy import sparse

from threephupffm.smartds import _active, _Admittance, _line_parameters, load_smartds, read_network

# A predicted current is left out where a voltage error of 0.00001 pu, about the model's
# mean error, would change it by more than this many amperes.
_SENSITIVE = 100


class Network(NamedTuple):
    feeder: object
    branches: Branches
    tables: dict


def load_network(path):
    return build_network(read_network(path), path.stem)


def build_network(tables, name):
    feeder = load_smartds(tables, name)
    return Network(feeder, Branches(tables, feeder), tables)


class Branches:
    """One row per phase of every line, at its `from` end, then of every transformer, at its
    primary side. `first` gives the first row of ("line", index) and ("transformer", index);
    the phases of an element follow in ascending order. Voltage regulators, which join
    buses of equal voltage, are not transformers here."""

    def __init__(self, net, feeder):
        self.feeder, self.first = feeder, {}
        self._terminal, self._kv = [], []           # of every row
        self._entries, self._tapped = [], []
        buses = feeder.buses
        self._at = {(int(b), int(p)): int(t) for b, p, t in zip(buses["bus_index"], buses["bus_phase"], buses["bus_terminal"])}
        admittance = _Admittance(net)
        self._lines(net, admittance)
        self._transformers(net, admittance)
        rows, columns, values = zip(*self._entries) if self._entries else ((), (), ())
        self._terminal, self._kv = np.array(self._terminal, int), np.array(self._kv, float)
        self._matrix = sparse.csr_matrix((values, (rows, columns)), shape=(len(self._terminal), feeder.n), dtype=complex)
        self._power = float(net["sn_mva"]) * 1000   # kW per phase at 1 pu
        self._base = self._power * np.sqrt(3) / self._kv        # A at 1 pu
        self._sensitive = abs(self._matrix).max(axis=1).toarray().ravel() * self._base * 1e-5 > _SENSITIVE

    def _row(self, bus, phase, kv):
        self._terminal.append(self._at.get((bus, phase), -1))
        self._kv.append(kv)
        return len(self._terminal) - 1

    def _add(self, row, keys, values):
        """Row of an admittance matrix; a terminal without voltage adds nothing."""
        for key, value in zip(keys, values):
            if self._at.get(key, -1) >= 0 and value:
                self._entries.append((row, self._at[key], value))

    def _lines(self, net, admittance):
        for index, rows in _active(net["line"]).groupby(level=0, sort=False):
            starts = [(int(b), int(p)) for b, p in zip(rows["from_bus"], rows["from_phase"])]
            ends = [(int(b), int(p)) for b, p in zip(rows["to_bus"], rows["to_phase"])]
            line, base = rows.iloc[0], admittance.zbase(starts[0])
            z, y = _line_parameters(net, line)
            series = np.linalg.inv(z * (line.length_km / base))
            near = series + y * (line.length_km * base / 2)
            self.first["line", int(index)] = len(self._terminal)
            for i in sorted(range(len(starts)), key=lambda i: starts[i][1]):
                if starts[i][1] > 0:
                    row = self._row(*starts[i], admittance.kv[starts[i]])
                    self._add(row, starts + ends, np.r_[near[i], -series[i]])

    def _transformers(self, net, admittance):
        admittance.transformers(net["trafo1ph"])
        kv = net["bus"]["vn_kv"].groupby(level=0).first()
        controlled = {(int(index), int(circuit)): i for i, (index, _, circuit) in enumerate(self.feeder.reg_row)}
        regulated = {index for index, _ in controlled}
        units = {}
        for (index, circuit), unit in admittance.units.items():
            units.setdefault(int(index), []).append((int(circuit), unit))
        for index in map(int, _active(net["trafo1ph"]).index.get_level_values(0).unique()):
            sides = sorted({int(w[0]) for _, (windings, *_) in units.get(index, ()) for w in windings}, key=lambda b: -kv[b])
            if not sides or (index in regulated and kv[sides[0]] == kv[sides[-1]]):
                continue
            blocks = []
            for circuit, (windings, _, primitive, ratios) in units[index]:
                keys = [(int(bus), int(p)) for bus, _, row in windings for p in (row.from_phase, row.to_phase)]
                ports = np.kron(np.diag(ratios), [[1.0, -1.0]])
                blocks.append((controlled.get((index, circuit)), keys, ports.T @ primitive @ ports))
            primary = sides[0]
            self.first["transformer", index] = len(self._terminal)
            row = {p: self._row(primary, p, kv[primary])
                   for p in sorted({p for _, keys, _ in blocks for bus, p in keys if bus == primary and p > 0})}
            for unit, keys, block in blocks:
                for k, (bus, phase) in enumerate(keys):
                    if bus == primary and phase > 0:
                        self._add(row[phase], keys, block[k])
                        if unit is not None:
                            self._tapped.append((row[phase], unit, k))

    def flows(self, v, state, predicted=False):
        """Current in A and power in kW into the element; None where there is no voltage. From
        predicted voltages also None for fuses and the like, whose impedance is so small
        that the result would be nothing but the voltage error."""
        current = self._matrix @ v
        if self._tapped and not state.same(self.feeder.saved_state):
            rows, units, ends = np.array(self._tapped).T
            change = self.feeder._stamps(state.tap) - self.feeder._stamps(self.feeder.saved_state.tap)
            np.add.at(current, rows, np.einsum("ij,ij->i", change[units, ends], v[self.feeder.reg_term[units]]))
        amps = np.abs(current) * self._base
        kw = (v[self._terminal] * np.conj(current)).real * self._power
        known = (self._terminal >= 0) & ~(predicted & self._sensitive)
        return {key: [round(float(x), 2) + 0.0 if k and np.isfinite(x) else None for x, k in zip(values, known)]
                for key, values in (("amps", amps), ("kw", kw))}

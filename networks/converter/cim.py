"""Networks from CIM files (IEC 61970 and 61968, RDF/XML).

Two profiles are read. Distribution feeders (CIM100, as OpenDSS, CIMHub and GridAPPS-D write them)
are one file in V, W and m that describes every phase. CGMES models are several files in kV, MW and
km that describe balanced networks; their loads are split equally over the phases.

Writers disagree in some places, and the file tells which one it is from:

* OpenDSS states the losses of transformer tests in kW instead of W, and older versions give only the
  reactance as ``leakageImpedance``.
* CGMES counts the power of machines and inverters as a load; feeder files count it as generation.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from xml.parsers import expat
import zipfile

import numpy as np

from .builder import (_SEQUENCE, Builder, Conductor, ConversionError, _coil_ends, kron_reduce, listing,
                      overhead_matrices, sequence_matrix, warn)

SQRT3 = math.sqrt(3)
RDF = "http://www.w3.org/1999/02/22-rdf-syntax-ns#"
FILES = (".xml", ".rdf")
EPSILON = 8.8541878128e-12
EARTH_OHMM = 100.0

_PHASE = {"A": 1, "B": 2, "C": 3, "N": 0, "s1": 1, "s2": 2}
_BETWEEN_LEGS = "s12"                                  # a 240 V load of a 120/240 V service
_NEXT = {1: 2, 2: 3, 3: 1}
_SWITCHES = ("Switch", "Breaker", "Disconnector", "Fuse", "Jumper", "LoadBreakSwitch", "ProtectedSwitch", "Recloser",
             "Sectionaliser", "DisconnectingCircuitBreaker", "Cut")
_SERIES = ("SeriesCompensator", "EquivalentBranch")
_LOADS = ("EnergyConsumer", "ConformLoad", "NonConformLoad", "StationSupply")
_MACHINES = ("SynchronousMachine", "ExternalNetworkInjection", "EquivalentInjection", "StaticVarCompensator")
_INJECTION_PHASES = ("EnergyConsumerPhase", "PowerElectronicsConnectionPhase")
_SHUNTS = ("LinearShuntCompensator", "ShuntCompensator")
_BRANCHES = ("ACLineSegment", *_SERIES, *_SWITCHES)
_CONVERTED = {*_BRANCHES, *_LOADS, *_MACHINES, *_SHUNTS, "PowerTransformer", "EnergySource", "AsynchronousMachine",
              "PowerElectronicsConnection"}
_WITHOUT_EFFECT = {"BusbarSection", "Junction", "Connector", "Ground", "GroundDisconnector", "SurgeArrester",
                   "CurrentTransformer", "PotentialTransformer", "PostLineSensor", "FaultIndicator", "WaveTrap",
                   "PetersenCoil", "GroundingImpedance"}


def from_cim(path, frequency=None):
    """Read a CIM file, or the files of one model in a folder or ``.zip``."""
    return _Converter(read_cim(path), frequency).convert()


# ---- the converter ----------------------------------------------------------------------


@dataclass
class _Winding:
    """One end of a transformer; impedances are in percent of the rating of the first end."""

    end: object
    terminal: object
    kind: str                                   # yn, y, d, or i for a coil with its own two ends
    phases: tuple
    kv: float
    mva: float
    r: float = 0.0
    x: float = 0.0
    clock: int = 0
    tap: dict = field(default_factory=dict)


class _Converter:
    def __init__(self, model, frequency):
        self.model, self.notes = model, defaultdict(list)
        nominal = [v for base in model.of("BaseVoltage") if (v := base.number("BaseVoltage.nominalVoltage"))]
        if not nominal:
            raise ConversionError("The file has no base voltages (BaseVoltage)")
        # No feeder has a highest voltage below 1.2 kV, and no network one above 1200 kV.
        si = max(nominal) > 1200
        self.kilo, self.mega, self.km = (1e-3, 1e-6, 1e-3) if si else (1.0, 1.0, 1.0)
        self.radians = si
        if not si and not model.header:
            warn(f"The highest base voltage in the file is {max(nominal):g}, which is taken as kV.")
        self.generation = -1 if model.header else 1            # the sign of the power of a generator
        self.f_hz = self._frequency(frequency)

    def _frequency(self, given):
        stated = {f for base in self.model.of("BaseFrequency") if (f := base.number("BaseFrequency.frequency"))}
        if given or len(stated) == 1:
            return given or stated.pop()
        assumed = 50.0 if self.model.header else 60.0
        warn(f"The file does not state one frequency; {assumed:g} Hz is assumed.")
        return assumed

    def convert(self):
        self._read_terminals()
        self._read_transformers()
        self._choose_source()
        self._build_buses()
        for line in self._active("ACLineSegment"):
            self._line(line)
        for branch in self._active(*_SERIES):
            self._series(branch)
        for switch in self._active(*_SWITCHES):
            self._switch(switch)
        for name, windings, iron in self.transformers:
            self._transformer(name, windings, iron)
        for load in self._active(*_LOADS):
            self._load(load)
        for machine in self._active("AsynchronousMachine"):
            p, q = (self.mega * machine.number(f"RotatingMachine.{key}") for key in "pq")
            self.build.load(machine.name, self._at(machine), *self._balanced(machine), p / 3, q / 3)
        for shunt in self._active(*_SHUNTS):
            self._shunt(shunt)
        self._sources()
        for unit in self._active("PowerElectronicsConnection"):
            self._inverter(unit)
        for note, names in self.notes.items():
            warn(f"{note}: {listing(dict.fromkeys(names))}.")
        return self.build.finish()

    # ---- topology -------------------------------------------------------------------

    def _read_terminals(self):
        """Find the equipment in service and the node at each of its terminals."""
        model, attached = self.model, defaultdict(list)
        for terminal in model.of("Terminal"):
            owner = terminal.ref("Terminal.ConductingEquipment")
            if owner is not None:
                attached[owner.id].append(terminal)
        self.terminals, unsupported, out = {}, [], []
        for key, terminals in attached.items():
            item = model.things[key]
            if item.kind in _WITHOUT_EFFECT:
                continue
            if not item.flag("Equipment.inService", item.flag("Equipment.normallyInService", True)):
                out.append(item.name)
            elif item.kind not in _CONVERTED:
                unsupported.append(f"{item.kind} {item.name}")
            else:
                order = [t.number("ACDCTerminal.sequenceNumber", t.number("Terminal.sequenceNumber"))
                         for t in terminals]
                self.terminals[key] = [t for _, t in sorted(zip(order, terminals), key=lambda pair: pair[0])]
        if unsupported:
            raise ConversionError(f"Equipment in service without an equivalent in 3PHUPFFM: {listing(unsupported)}")
        if out:
            warn(f"Equipment out of service is left out: {listing(out)}.")
        used = [t for terminals in self.terminals.values() for t in terminals]
        kinds = [k for k in ("Terminal.ConnectivityNode", "Terminal.TopologicalNode")
                 if any(k in t.values for t in used)]
        if not kinds:
            raise ConversionError("No equipment in this file is connected to a node. A CGMES model consists of several "
                                  "files (EQ, SSH, TP): convert the folder or .zip that holds all of them")
        # Every terminal in the same terms: the nodes of the equipment, or else those of the topology.
        complete = [k for k in kinds if all(t.ref(k) is not None for t in used)]
        self.node_kind = (complete or kinds)[0]
        absent = [model.things[item].name for item, ends in self.terminals.items()
                  if any(self.node_kind in t.values and t.ref(self.node_kind) is None for t in ends)]
        if absent:
            raise ConversionError("This equipment is connected to nodes that the files do not contain. Add the missing "
                                  f"files, such as the boundary set of a CGMES model: {listing(absent)}")
        self.node = {}
        for item in list(self.terminals):
            ends = self.terminals[item]
            name = model.things[item].name
            nodes = [t.ref(self.node_kind) for t in ends]
            if any(node is None for node in nodes):
                self.notes["Equipment with a terminal that has no node is left out"].append(name)
                del self.terminals[item]
                continue
            self.node.update((t.id, node.id) for t, node in zip(ends, nodes))
            on = [self._connected(t) for t in ends]
            if not any(on) or (len(ends) == 1 and not all(on)):
                self.notes["Disconnected equipment is left out"].append(name)
                del self.terminals[item]
        for item, terminals in self.terminals.items():
            kind = model.things[item].kind
            if kind in _BRANCHES and len(terminals) != 2:
                raise ConversionError(f"{kind} {model.things[item].name} has {len(terminals)} terminals instead of two")

    @staticmethod
    def _connected(terminal):
        return terminal.flag("ACDCTerminal.connected", terminal.flag("Terminal.connected", True))

    def _active(self, *kinds):
        return [item for item in self.model.of(*kinds) if item.id in self.terminals]

    def _parts(self, kind, item):
        """The per-phase objects of an element, in order: [(phase tokens, object)]."""
        found = []
        for part in self.model.back(f"{kind}.{kind.removesuffix('Phase')}", item):
            token = part.kind_of(f"{kind}.phase") or part.kind_of(f"{kind}.phaseSide1")
            if token not in _PHASE and (token != _BETWEEN_LEGS or kind not in _INJECTION_PHASES):
                raise ConversionError(f"{item.kind} {item.name}: phase {token!r} is not supported")
            found.append((token, part))
        return sorted(found, key=lambda pair: pair[1].number(f"{kind}.sequenceNumber"))

    def _line_phases(self, line):
        """Phase tokens of a line in the order of its matrix rows."""
        return tuple(token for token, _ in self._parts("ACLineSegmentPhase", line)) or ("A", "B", "C")

    def _build_buses(self):
        """Create a bus for every node, with the voltage and the phases that its equipment implies."""
        votes, phases, parent = defaultdict(Counter), defaultdict(set), {}

        def root(node):
            while parent.setdefault(node, node) != node:
                parent[node] = node = parent[parent[node]]
            return node

        def vote(node, base):
            if base is not None and (volts := base.number("BaseVoltage.nominalVoltage")):
                votes[node][round(volts * self.kilo, 9)] += 1

        for item_id, terminals in self.terminals.items():
            item = self.model.things[item_id]
            nodes = [self.node[t.id] for t in terminals]
            for node in nodes:
                root(node)
            if item.kind == "PowerTransformer":
                continue
            base = item.ref("ConductingEquipment.BaseVoltage") or self._container_voltage(item)
            tokens = self._equipment_phases(item)
            for node in nodes:
                vote(node, base)
                phases[node].update(_PHASE[token] for token in tokens)
            if item.kind in _BRANCHES:
                parent[root(nodes[0])] = root(nodes[1])
        coils, earthed = defaultdict(list), {self.node[self.terminals[self.slack.id][0].id]}
        for _, windings, _ in self.transformers:
            for winding in windings:
                node = self.node[winding.terminal.id]
                vote(node, winding.end.ref("TransformerEnd.BaseVoltage"))
                phases[node].update(winding.phases)
                three = len(set(winding.phases) - {0}) == 3 or 0 not in winding.phases
                coils[node].append(winding.kv if three else winding.kv * SQRT3)
                # A star winding holds the phases to earth, unless the only other ones are floating stars.
                if 0 in winding.phases and winding.kind in ("yn", "i") and any(
                        other.kind != "y" for other in windings if other is not winding):
                    earthed.add(node)
        for node in list(parent):
            thing = self.model.things[node]
            vote(node, thing.ref("TopologicalNode.BaseVoltage"))
            if not votes[node]:
                vote(node, self._container_voltage(thing))

        groups = defaultdict(list)
        for node in parent:
            groups[root(node)].append(node)
        self.kv, self.unearthed, unknown = {}, set(), []
        for nodes in groups.values():
            found, rated = Counter(), sorted(kv for node in nodes for kv in coils[node])
            if not earthed.intersection(nodes):
                self.unearthed.update(nodes)
            for node in nodes:
                found += votes[node]
            if not found and not rated:
                unknown += [self.model.things[node].name for node in nodes]
                continue
            usual = rated[len(rated) // 2] if rated else None
            kv = found.most_common(1)[0][0] if found else usual
            if rated:
                # Files may state the phase voltage, or 240 V for a 120/240 V service; a bus here has sqrt(3)
                # times the voltage from phase to neutral.
                kv = min((kv, kv * SQRT3, kv * SQRT3 / 2), key=lambda v: abs(math.log(v / usual)))
            self.kv.update(dict.fromkeys(nodes, kv))
        if unknown:
            raise ConversionError(f"These nodes have no nominal voltage: {listing(unknown)}")

        self.build = Builder(self.f_hz)
        places = self._places()
        self.bus = {node: self.build.bus(self.model.things[node].name, self.kv[node], phases[node], xy=places.get(node))
                    for node in parent}

    def _equipment_phases(self, item):
        if item.kind == "ACLineSegment":
            return self._line_phases(item)
        part = {"EnergyConsumer": "EnergyConsumerPhase",
                "PowerElectronicsConnection": "PowerElectronicsConnectionPhase",
                "LinearShuntCompensator": "ShuntCompensatorPhase", "ShuntCompensator": "ShuntCompensatorPhase"}.get(
                    item.kind, "SwitchPhase" if item.kind in _SWITCHES else None)
        tokens = [token for token, _ in self._parts(part, item)] if part else []
        tokens = tuple(leg for token in tokens for leg in (("s1", "s2") if token == _BETWEEN_LEGS else (token,)))
        return tokens or ("A", "B", "C")

    def _container_voltage(self, thing):
        holder = thing.ref("Equipment.EquipmentContainer") or thing.ref("ConnectivityNode.ConnectivityNodeContainer")
        if holder is not None and holder.kind == "Bay":
            holder = holder.ref("Bay.VoltageLevel")
        return holder.ref("VoltageLevel.BaseVoltage") if holder is not None else None

    def _places(self):
        """Coordinates of the nodes, from the points of the equipment there."""
        points = defaultdict(list)
        for point in self.model.of("PositionPoint"):
            where = point.ref("PositionPoint.Location")
            if where is not None:
                xy = (point.number("PositionPoint.xPosition"), point.number("PositionPoint.yPosition"))
                points[where.id].append((point.number("PositionPoint.sequenceNumber"), xy))
        found = {}
        # A line knows its two ends; a transformer or load only where it stands.
        for item in sorted(self.terminals, key=lambda key: len(self.terminals[key]) != 2):
            where = self.model.things[item].ref("PowerSystemResource.Location")
            path = [xy for _, xy in sorted(points[where.id])] if where is not None else []
            if path and any(any(xy) for xy in path):
                nodes = [self.node[t.id] for t in self.terminals[item]]
                for node, xy in ((nodes[0], path[0]), (nodes[-1], path[-1])):
                    if any(xy):
                        found.setdefault(node, xy)
        return found

    def _at(self, item, side=0):
        """The bus at a terminal; a new, unconnected one where that terminal is disconnected."""
        terminal = item if item.kind == "Terminal" else self.terminals[item.id][side]
        bus = self.bus[self.node[terminal.id]]
        if self._connected(terminal):
            return bus
        name = terminal.ref("Terminal.ConductingEquipment").name
        return self.build.bus(f"{name}:open", self.build.bus_kv[bus], self.build.bus_phases[bus])

    # ---- lines and switches ---------------------------------------------------------

    def _line(self, line):
        tokens = self._line_phases(line)
        impedance = line.ref("ACLineSegment.PerLengthImpedance")
        spacing = line.ref("ACLineSegment.WireSpacingInfo")
        length = line.number("Conductor.length") * self.km
        per_km, limit = 1 / self.km, self._limit(line)
        if impedance is not None and impedance.kind == "PerLengthPhaseImpedance":
            z, y = self._matrix(impedance, per_km)
            name = impedance.name
        elif impedance is not None:
            z, y = self._sequence(impedance, "PerLengthSequenceImpedance", per_km)
            z, y, tokens, name = *self._sized(z, y, tokens), impedance.name
        elif spacing is not None:
            z, y, rated = self._wires(line, spacing)
            limit, name = limit or rated, spacing.name
        else:
            z, y = self._sequence(line, "ACLineSegment", 1)
            z, y, tokens, name, length = *self._sized(z, y, tokens), line.name, 1.0
        phases = [_PHASE[token] for token in tokens]
        if len(z) == len(phases) - phases.count(0):            # the neutral is already eliminated
            phases = [phase for phase in phases if phase]
        if len(z) != len(phases):
            raise ConversionError(f"Line {line.name} has {len(phases)} conductors, but its impedance {name} has "
                                  f"{len(z)}")
        if 0 in phases:
            order = sorted(range(len(phases)), key=lambda i: phases[i] == 0)
            keep = len(phases) - phases.count(0)
            z, y = kron_reduce(z[np.ix_(order, order)], y[np.ix_(order, order)], keep)
            phases = [phase for phase in phases if phase]
            self.notes["The neutral conductor of these lines counts as grounded at every bus"].append(line.name)
        ends = self._at(line, 0), self._at(line, 1)
        if not z.any():
            self.notes["Lines without impedance are closed switches"].append(line.name)
            return self.build.switch(line.name, *ends, phases)
        # A type per line code: rounding hides the last digits of the elimination.
        z, y = (np.vectorize(lambda v: complex(f"{v:.12g}"))(m) for m in (z, y))
        kind = self.build.matrix_type(name, z, y, limit)
        self.build.line(line.name, *ends, tuple(phases), "matrix", kind, length)

    def _sized(self, z, y, tokens):
        """Phase matrices from (positive, zero) sequence values, for the phases of a line."""
        tokens = tuple(token for token in tokens if token != "N")
        return *(sequence_matrix(*pair, len(tokens)) for pair in (z, y)), tokens

    def _sequence(self, thing, prefix, scale):
        """((z1, z0), (y1, y0)) of a line or a line code."""
        r, x, g, b, r0, x0, g0, b0 = (thing.number(f"{prefix}.{key}", None)
                                      for key in ("r", "x", "gch", "bch", "r0", "x0", "g0ch", "b0ch"))
        z, y = complex(r or 0, x or 0), complex(g or 0, b or 0)
        z0, y0 = complex(r0 or 0, x0 or 0), complex(g0 or 0, b0 or 0)
        if not z0 and z:
            self.notes["Lines without a zero-sequence impedance take the positive-sequence value"].append(thing.name)
            z0, y0 = z, y0 or y
        elif g0 is None and b0 is None:
            y0 = y
        return (z * scale, z0 * scale), (y * scale, y0 * scale)

    def _matrix(self, impedance, scale):
        cells = self.model.back("PhaseImpedanceData.PhaseImpedance", impedance)
        size = int(impedance.number("PerLengthPhaseImpedance.conductorCount")) or \
            round((math.sqrt(8 * len(cells) + 1) - 1) / 2)
        z, y = np.full((size, size), np.nan, complex), np.zeros((size, size), complex)
        triangle = [(i, j) for i in range(size) for j in range(i + 1)]
        for cell in cells:
            row, column = (int(cell.number(f"PhaseImpedanceData.{key}")) - 1 for key in ("row", "column"))
            if row < 0 or column < 0:                      # before CIM100 the cells were only numbered
                place = int(cell.number("PhaseImpedanceData.sequenceNumber")) - 1
                row, column = triangle[place] if 0 <= place < len(triangle) else (size, size)
            if max(row, column) >= size:
                raise ConversionError(f"Line impedance {impedance.name}: cell {row + 1}, {column + 1} is outside its "
                                      f"{size} conductors")
            r, x, g, b = (cell.number(f"PhaseImpedanceData.{key}") * scale for key in "rxgb")
            z[row, column] = z[column, row] = complex(r, x)
            y[row, column] = y[column, row] = complex(g, b)
        if np.isnan(z).any():
            raise ConversionError(f"Line impedance {impedance.name} is incomplete")
        return z, y

    def _wires(self, line, spacing):
        """Matrices in ohm/km and S/km from the position and the data of every wire."""
        places = {int(p.number("WirePosition.sequenceNumber")): (p.number("WirePosition.xCoord"),
                                                                 p.number("WirePosition.yCoord"))
                  for p in self.model.back("WirePosition.WireSpacingInfo", spacing)}
        conductors, wires, rating = [], [], []
        bundle, apart = (spacing.number(f"WireSpacingInfo.phaseWire{key}") for key in ("Count", "Spacing"))
        for _, phase in self._parts("ACLineSegmentPhase", line):
            wire = phase.ref("ACLineSegmentPhase.WireInfo")
            place = places.get(int(phase.number("ACLineSegmentPhase.sequenceNumber")))
            if wire is None or place is None:
                raise ConversionError(f"Line {line.name}: the data or the position of a wire is missing")
            count = max(int(bundle), 1)
            r = next((value for key in ("rAC50", "rAC75", "rAC25", "rDC20")
                      if (value := wire.number(f"WireInfo.{key}"))), 0)
            gmr, radius = wire.number("WireInfo.gmr"), wire.number("WireInfo.radius")
            if count > 1:                                  # equivalent of a symmetric bundle
                ring = apart / (2 * math.sin(math.pi / count))
                gmr, radius = ((count * size * ring ** (count - 1)) ** (1 / count) for size in (gmr, radius))
            if min(gmr, radius) <= 0:
                raise ConversionError(f"Wire {wire.name} has no radius or GMR")
            conductors.append(Conductor(*place, r * 1000 / count, gmr, radius))
            wires.append(wire)
            rating.append(wire.number("WireInfo.ratedCurrent") * count / 1000)
        limit = min(filter(None, rating), default=None)
        kinds = {wire.kind for wire in wires}
        try:
            if kinds == {"ConcentricNeutralCableInfo"}:
                return *_concentric(conductors, wires, self.f_hz), limit
            if kinds == {"OverheadWireInfo"}:
                return *overhead_matrices(conductors, self.f_hz, EARTH_OHMM), limit
        except (ValueError, ZeroDivisionError) as exc:
            raise ConversionError(f"Line {line.name}: {exc}") from exc
        raise ConversionError(f"Line {line.name}: wires of type {listing(sorted(kinds))} are not supported")

    def _limit(self, item):
        """The lowest current limit at the terminals, in kA."""
        amps = [value for terminal in self.terminals[item.id]
                for limits in [terminal.ref("ACDCTerminal.OperationalLimitSet"),
                               *self.model.back("OperationalLimitSet.Terminal", terminal)] if limits is not None
                for limit in self.model.back("OperationalLimit.OperationalLimitSet", limits)
                if limit.kind == "CurrentLimit" and (value := limit.number("CurrentLimit.value", limit.number("CurrentLimit.normalValue"))) > 0]
        return min(amps) / 1000 if amps else None

    def _series(self, branch):
        z, y = self._sequence(branch, branch.kind, 1)
        ends = self._at(branch, 0), self._at(branch, 1)
        if not z[0]:
            return self.build.switch(branch.name, *ends, (1, 2, 3))
        kind = self.build.matrix_type(branch.name, sequence_matrix(*z), sequence_matrix(*y))
        self.build.line(branch.name, *ends, (1, 2, 3), "matrix", kind, 1.0)

    def _switch(self, switch):
        is_open = switch.flag("Switch.open", switch.flag("Switch.normalOpen", False))
        phases, closed = [], []
        for token, part in self._parts("SwitchPhase", switch):
            if (part.kind_of("SwitchPhase.phaseSide2") or token) != token:
                raise ConversionError(f"{switch.kind} {switch.name} connects phases of different names")
            if token != "N":
                phases.append(_PHASE[token])
                normal = part.flag("SwitchPhase.normalOpen", None)
                closed.append(part.flag("SwitchPhase.closed", not (is_open if normal is None else normal)))
        a, b = self._at(switch, 0), self._at(switch, 1)
        if a != b:
            self.build.switch(switch.name, a, b, phases or (1, 2, 3), closed if phases else not is_open)

    # ---- transformers ---------------------------------------------------------------

    def _read_transformers(self):
        """Bring every transformer or tank to windings with impedances: (name, windings, iron losses)."""
        self._read_conventions()
        self.transformers = []
        for unit in self._active("PowerTransformer"):
            tanks = self.model.back("TransformerTank.PowerTransformer", unit)
            if tanks:
                self.transformers += [self._tank(unit, tank) for tank in tanks]
                continue
            ends = sorted(self.model.back("PowerTransformerEnd.PowerTransformer", unit), key=_number_of_end)
            if len(ends) < 2:
                raise ConversionError(f"Transformer {unit.name} has {len(ends)} windings")
            self.transformers.append(self._power_transformer(unit, ends))

    def _read_conventions(self):
        """Find the unit of the losses and the meaning of the leakage in the short-circuit tests."""
        losses, below = [], False
        for test in self.model.of("ShortCircuitTest"):
            ends = [test.ref("ShortCircuitTest.EnergisedEnd"), test.ref("ShortCircuitTest.GroundedEnds")]
            if None in ends:
                continue
            size, volts, ohm = zip(*((end.number(f"TransformerEndInfo.{key}") for key in ("ratedS", "ratedU", "r"))
                                     for end in ends))
            if min(size) <= 0 or min(volts) <= 0:
                continue
            per_unit = [r * size[0] / v**2 for r, v in zip(ohm, volts)]
            if (loss := test.number("ShortCircuitTest.loss")) and sum(per_unit):
                losses.append(loss / sum(per_unit) / size[0])
            leakage = test.number("ShortCircuitTest.leakageImpedance") * size[0] / volts[0] ** 2
            below |= 0 < leakage < 0.99 * sum(per_unit)
        # With kW, the losses are a thousandth of what the winding resistances give.
        self.watt = 1000.0 if losses and float(np.median(losses)) < 0.03 else 1.0
        self.reactances = below                       # an impedance is never smaller than its resistance

    def _winding(self, unit, end, kind, phases, volts, rating, clock):
        terminal = end.ref("TransformerEnd.Terminal")
        if terminal is None or terminal.id not in self.node:
            raise ConversionError(f"Transformer {unit.name}: a winding is not connected to a terminal")
        if min(volts, rating) <= 0:
            raise ConversionError(f"Transformer {unit.name}: rated voltage or power is missing")
        return _Winding(end, terminal, kind, phases, volts * self.kilo, rating * self.mega, clock=int(clock),
                        tap=self._tap(unit, end))

    def _connection(self, unit, code, grounded):
        """``yn``, ``y`` or ``d`` of a three-phase winding."""
        if code in ("Y", "Yn"):
            return "yn" if (code == "Yn" if grounded is None else grounded) else "y"
        if code == "D":
            return "d"
        raise ConversionError(f"Transformer {unit.name}: winding connection {code!r} is not supported")

    def _tank(self, unit, tank):
        """One tank with the nameplate and test data of its type."""
        info = tank.ref("TransformerTank.TransformerTankInfo") or next(
            (found for asset in self.model.back("Asset.PowerSystemResources", tank)
             if (found := asset.ref("Asset.AssetInfo")) is not None and found.kind == "TransformerTankInfo"), None)
        plates = {} if info is None else {_number_of_end(plate, "TransformerEndInfo"): plate for plate in
                                          self.model.back("TransformerEndInfo.TransformerTankInfo", info)}
        ends = sorted(self.model.back("TransformerTankEnd.TransformerTank", tank), key=_number_of_end)
        if len(ends) < 2 or any(_number_of_end(end) not in plates for end in ends):
            raise ConversionError(f"Transformer {tank.name}: the data of its windings (TransformerTankInfo) is missing")
        plates, windings = [plates[_number_of_end(end)] for end in ends], []
        for end, plate in zip(ends, plates):
            clock = plate.number("TransformerEndInfo.phaseAngleClock")
            phases, three = _coil(tank, end, clock)
            grounded = end.flag("TransformerEnd.grounded", None)
            connection = plate.kind_of("TransformerEndInfo.connectionKind")
            kind = self._connection(tank, connection, grounded) if three else "i"
            windings.append(self._winding(tank, end, kind, phases, plate.number("TransformerEndInfo.ratedU"),
                                          plate.number("TransformerEndInfo.ratedS"), clock if three else 0))
        first = plates[0].number("TransformerEndInfo.ratedS")
        base = [plate.number("TransformerEndInfo.ratedU") ** 2 / first / 100 for plate in plates]      # ohm per percent
        for winding, plate, ohm in zip(windings, plates, base):
            winding.r = plate.number("TransformerEndInfo.r") / ohm
        number = {plate.id: i for i, plate in enumerate(plates)}
        leakage = {}
        for i, plate in enumerate(plates):
            for test in self.model.back("ShortCircuitTest.EnergisedEnd", plate):
                for other in test.refs("ShortCircuitTest.GroundedEnds"):
                    if other.id in number:
                        j = number[other.id]
                        z, r = test.number("ShortCircuitTest.leakageImpedance") / base[i], windings[i].r + windings[j].r
                        if not r and (loss := test.number("ShortCircuitTest.loss")):
                            r = 100 * loss * self.watt / (test.number("TransformerTest.basePower") or first)
                            windings[i].r = windings[j].r = r / 2
                        leakage[min(i, j), max(i, j)] = z if self.reactances else math.sqrt(max(z**2 - r**2, 0))
        self._share(tank, windings, leakage)
        core, current = 0.0, 0.0
        for test in self.model.back("NoLoadTest.EnergisedEnd", plates[0]):
            core = 100 * test.number("NoLoadTest.loss") * self.watt / first
            current = test.number("NoLoadTest.excitingCurrent")
        return tank.name, windings, (core, max(core, current))

    def _power_transformer(self, unit, ends):
        """A three-phase transformer with the impedances of its equivalent circuit."""
        def get(end, key):
            return end.number(f"PowerTransformerEnd.{key}")

        windings = [self._winding(
            unit, end, self._connection(unit, end.kind_of("PowerTransformerEnd.connectionKind"),
                                        end.flag("TransformerEnd.grounded", None)), (0, 1, 2, 3),
            get(end, "ratedU"), get(end, "ratedS") or get(ends[0], "ratedS"), get(end, "phaseAngleClock"))
            for end in ends]
        rating = windings[0].mva
        base = [winding.kv ** 2 / rating / 100 for winding in windings]                # ohm per percent
        number = {end.id: i for i, end in enumerate(ends)}
        mesh = {}
        for i, end in enumerate(ends):
            windings[i].r = get(end, "r") / base[i]
            for item in self.model.back("TransformerMeshImpedance.FromTransformerEnd", end):
                for other in item.refs("TransformerMeshImpedance.ToTransformerEnd"):
                    if other.id in number:
                        mesh[i, number[other.id]] = item, base[i]
        zero = []                                         # (positive, zero) sequence impedances
        if mesh:
            leakage = {}
            for (i, j), (item, ohm) in mesh.items():
                r, x, r0, x0 = (item.number(f"TransformerMeshImpedance.{key}") / ohm for key in ("r", "x", "r0", "x0"))
                if not windings[i].r + windings[j].r:
                    windings[i].r = windings[j].r = r / 2
                leakage[min(i, j), max(i, j)] = x
                zero.append((complex(r, x), complex(r0, x0)))
            self._share(unit, windings, leakage)
        else:
            for winding, end, ohm in zip(windings, ends, base):
                star = end.ref("TransformerEnd.StarImpedance")
                source, prefix = (end, "PowerTransformerEnd") if star is None else (star, "TransformerStarImpedance")
                r, x, r0, x0 = (source.number(f"{prefix}.{key}") / ohm for key in ("r", "x", "r0", "x0"))
                winding.r, winding.x = r, x
                zero.append((complex(r, x), complex(r0, x0)))
            if len(windings) == 2:                         # often given at one end only
                for key in ("r", "x"):
                    half = sum(getattr(winding, key) for winding in windings) / 2
                    for winding in windings:
                        setattr(winding, key, half)
        positive, sequence = (sum(values) for values in zip(*zero))
        if sequence and any(w.kind == "yn" for w in windings) and abs(sequence - positive) > .02 * abs(positive):
            self.notes["Transformer zero-sequence impedance is set to the positive-sequence value"].append(unit.name)
        core = [(100 * thing.number(f"{prefix}.g") * winding.kv ** 2 / rating,
                 100 * thing.number(f"{prefix}.b") * winding.kv ** 2 / rating)
                for winding, end in zip(windings, ends)
                for thing, prefix in [(end, "PowerTransformerEnd"),
                                      *((a, "TransformerCoreAdmittance") for a in [
                                          *self.model.back("TransformerCoreAdmittance.TransformerEnd", end),
                                          *filter(None, [end.ref("TransformerEnd.CoreAdmittance")])])]]
        loss, magnetising = (sum(values) for values in zip(*core))
        return unit.name, windings, (loss, math.hypot(loss, magnetising))

    def _share(self, unit, windings, leakage):
        """Split the reactances between pairs of windings over the windings (star equivalent)."""
        if len(windings) > 3:
            raise ConversionError(f"Transformer {unit.name}: {len(windings)} windings; at most three can be converted")
        if (0, 1) not in leakage or (len(windings) == 3 and (0, 2) not in leakage):
            raise ConversionError(f"Transformer {unit.name}: the impedance between its windings is missing")
        if len(windings) == 2:
            shares = [leakage[0, 1] / 2] * 2
        else:
            hl, ht = leakage[0, 1], leakage[0, 2]
            if (1, 2) not in leakage:
                self.notes["Transformers without a short-circuit test between the second and third winding take the "
                           "mean of the other two"].append(unit.name)
            lt = leakage.get((1, 2), (hl + ht) / 2)
            shares = [(hl + ht - lt) / 2, (hl + lt - ht) / 2, (ht + lt - hl) / 2]
            if min(shares) < -1e-6 * max(shares):
                raise ConversionError(f"Transformer {unit.name}: the star equivalent of its impedances has a negative "
                                      "reactance, which 3PHUPFFM cannot represent")
        for winding, share in zip(windings, shares):
            winding.x = max(share, 0.0)

    def _tap(self, unit, end):
        for changer in self.model.back("PhaseTapChanger.TransformerEnd", end):
            if self._step(changer) != changer.number("TapChanger.neutralStep"):
                raise ConversionError(f"Transformer {unit.name}: a phase-shifting tap changer away from its neutral "
                                      "position is not supported")
        for changer in self.model.back("RatioTapChanger.TransformerEnd", end):
            neutral, step = (changer.number(key) for key in (
                "TapChanger.neutralStep", "RatioTapChanger.stepVoltageIncrement"))
            position = self._step(changer) - neutral
            if changer.ref("RatioTapChanger.RatioTapChangerTable") is not None and position:
                self.notes["Tap changers with a table are read with their step size alone"].append(unit.name)
            if step:
                return {"tap_pos": position, "tap_step_percent": step,
                        "tap_min": min(changer.number("TapChanger.lowStep") - neutral, position),
                        "tap_max": max(changer.number("TapChanger.highStep") - neutral, position)}
        return {}

    def _step(self, changer):
        for state in self.model.back("SvTapStep.TapChanger", changer):
            return state.number("SvTapStep.position")
        keys = ("TapChanger.step", "TapChanger.normalStep", "TapChanger.neutralStep")
        return next((value for key in keys if (value := changer.number(key, None)) is not None), 0.0)

    def _transformer(self, name, windings, iron):
        three = windings[0].kind != "i"
        if any((winding.kind != "i") != three for winding in windings):
            raise ConversionError(f"Transformer {name}: windings with one and with three phases are mixed")
        pairs = self._wiring(name, windings) if three else [[winding.phases] for winding in windings]
        count, rows = 3 if three else 1, []
        for winding, ends in zip(windings, pairs):
            z = complex(winding.r, winding.x)
            if not z:
                self.notes["Transformer windings without impedance get a very small one"].append(name)
                z = 1e-4j
            star = three and winding.kind != "d"
            rows.append({"bus": self._star(name, winding) if star or 0 in ends[0] else self._at(winding.terminal),
                         "pairs": ends, "vn_kv": winding.kv / (SQRT3 if star else 1), "vk_percent": abs(z),
                         "vkr_percent": z.real, **winding.tap})
        mva, (core, current) = windings[0].mva, iron
        index = self.build.windings(name, mva / count, rows, core * mva * 10 / count, current)
        for number, winding in enumerate(windings):
            for changer in self.model.back("RatioTapChanger.TransformerEnd", winding.end):
                self._tap_control(name, index, windings, number, changer)

    def _wiring(self, name, windings):
        """The (from, to) phases of the coils of every winding, from the clock numbers."""
        first, pairs = windings[0], []
        for winding in windings[1:]:
            clock = winding.clock - first.clock
            if not clock and (first.kind == "d") != (winding.kind == "d"):
                self.notes["Star-delta transformers without a clock number are taken to lag by 30 degrees"].append(name)
                clock = 1
            ends = _coil_ends(first.kind[0], winding.kind[0], 30 * clock)
            if ends is None:
                raise ConversionError(f"Transformer {name}: clock number {clock} is impossible with "
                                      f"{first.kind}/{winding.kind} windings")
            pairs = [*(pairs or [ends[0]]), ends[1]]
        return pairs

    def _star(self, name, winding):
        """The bus whose neutral is the star point of a winding."""
        bus = self._at(winding.terminal)
        if winding.kind == "y":
            return self.build.star_point(name, bus)
        ground = complex(*(winding.end.number(f"TransformerEnd.{key}") for key in ("rground", "xground")))
        if not ground or winding.kind == "i":
            return bus
        star = self.build.bus(f"{name}:star", self.build.bus_kv[bus], self.build.bus_phases[bus], neutral_ohm=None)
        self.build.switch(f"{name}:star", bus, star, self.build.bus_phases[bus])
        self.build.ground(star, ground)
        return star

    def _tap_control(self, name, index, windings, number, changer):
        control = changer.ref("TapChanger.TapChangerControl")
        if control is None or not (control.flag("RegulatingControl.enabled", True)
                                   and changer.flag("TapChanger.controlEnabled", True)):
            return
        terminal, winding = control.ref("RegulatingControl.Terminal"), windings[number]
        suits = (number == 1 and len(windings) == 2 and winding.kind != "d" and 0 in winding.phases
                 and control.kind_of("RegulatingControl.mode") == "voltage"
                 and not control.flag("TapChangerControl.lineDropCompensation", False)
                 and terminal is not None and self.node.get(terminal.id) == self.node[winding.terminal.id])
        if suits:
            base = self.kv[self.node[winding.terminal.id]] / SQRT3
            target, band = (control.number(f"RegulatingControl.target{key}") * self.kilo / base
                            for key in ("Value", "Deadband"))
            info = changer.ref("TapChanger.TapChangerInfo") or next(
                (asset.ref("Asset.AssetInfo") for asset in self.model.back("Asset.PowerSystemResources", changer)), None)
            ratio = changer.number("TapChanger.ptRatio") or (info.number("TapChangerInfo.ptRatio") if info is not None else 0)
            # The target is at the voltage transformer, from phase to ground or between phases.
            for scale in (ratio or 1, 1, 1 / SQRT3):
                if 0.8 < target * scale < 1.2 and band > 0:
                    mode = "phase" if winding.kind == "i" else "gang"
                    return self.build.tap_control(index, (target - band / 2) * scale, (target + band / 2) * scale, mode)
        self.notes["Regulators that 3PHUPFFM cannot model (line-drop compensation, a remote or unusual measurement) "
                   "keep their saved tap"].append(name)

    # ---- loads, generation and shunts -----------------------------------------------

    def _coils(self, item, tokens, connection):
        """(from, to) phases for every phase object of a load or generator, or for all three phases."""
        if _BETWEEN_LEGS in tokens:
            return [(1, 2) if token == _BETWEEN_LEGS else (_PHASE[token], 0) for token in tokens]
        phases = [_PHASE[token] for token in tokens if token != "N"] or [1, 2, 3]
        if connection == "I" and len(phases) == 2:
            return [tuple(phases)] * 2
        if connection != "D" and (tokens or not self._unearthed(item)):
            return [(phase, 0) for phase in phases]
        if {"s1", "s2"} & set(tokens):
            return [(1, 2)] * len(phases)
        if len(phases) == 2 and len(self.build.bus_phases[self._at(item)]) < 3:       # one coil, stated in two halves
            return [(phases[0], phases[1]) if _NEXT[phases[0]] == phases[1] else (phases[1], phases[0])] * 2
        return [(phase, _NEXT[phase]) for phase in phases]

    def _unearthed(self, item):
        """Whether nothing holds the phases to earth there; a balanced element then has no earth connection either."""
        return self.node[self.terminals[item.id][0].id] in self.unearthed

    def _balanced(self, item):
        """(from, to) phases of a three-phase element without phase data."""
        return (1, 2, 3), (2, 3, 1) if self._unearthed(item) else 0

    def _powers(self, item, kind, connection):
        """{(from, to): MVA} from the phase objects, or from the total."""
        parts = [(token, part) for token, part in self._parts(kind, item) if token != "N"]
        prefix = {"EnergyConsumerPhase": "EnergyConsumer"}.get(kind, "PowerElectronicsConnection")
        coils = self._coils(item, [token for token, _ in parts], connection)
        total = complex(*(item.number(f"{prefix}.{key}", item.number(f"{prefix}.{key}fixed")) for key in "pq"))
        shares = [total / len(coils)] * len(coils)
        if parts and any(f"{kind}.{key}" in part.values for _, part in parts for key in "pq"):
            shares = [complex(part.number(f"{kind}.p"), part.number(f"{kind}.q")) for _, part in parts]
        powers = defaultdict(complex)
        for coil, share in zip(coils, shares):
            powers[coil] += share * self.mega
        return powers

    def _load(self, load):
        connection = load.kind_of("EnergyConsumer.phaseConnection") or "Y"
        powers = self._powers(load, "EnergyConsumerPhase", connection)
        bus = self._at(load)
        if len(powers) == 3 and connection == "Y" and load.flag("EnergyConsumer.grounded", True) is False:
            bus = self.build.star_point(load.name, bus)
        start, stop = zip(*powers)
        p, q = zip(*((power.real, power.imag) for power in powers.values()))
        self.build.load(load.name, bus, start, stop, p, q, self._voltage_dependent(load))

    @staticmethod
    def _voltage_dependent(load):
        response = load.ref("EnergyConsumer.LoadResponse")
        if response is None:
            return False
        exponent = response.flag("LoadResponseCharacteristic.exponentModel", False)
        keys = ("VoltageExponent",) if exponent else ("ConstantImpedance", "ConstantCurrent")
        return any(response.number(f"LoadResponseCharacteristic.{power}{key}") for power in "pq" for key in keys)

    def _inverter(self, unit):
        powers = self._powers(unit, "PowerElectronicsConnectionPhase",
                              unit.kind_of("PowerElectronicsConnection.phaseConnection") or "Y")
        rating = unit.number("PowerElectronicsConnection.ratedS") * self.mega / len(powers)
        start, stop = zip(*powers)
        p, q = zip(*((self.generation * power.real, self.generation * power.imag) for power in powers.values()))
        if any(p) or any(q) or rating:
            self.build.sgen(unit.name, self._at(unit), start, stop, p, q, rating or None)
        if "volt/var" in (unit.text("IdentifiedObject.description") or "").lower() or \
                unit.kind_of("PowerElectronicsConnection.controlMode") == "dynamic":
            self.notes["Volt-var control of inverters, whose curve is not in the file, is left out"].append(unit.name)

    def _shunt(self, shunt):
        parts = [(token, part) for token, part in self._parts("ShuntCompensatorPhase", shunt) if token != "N"]
        connection = shunt.kind_of("ShuntCompensator.phaseConnection") or "Y"
        base = self.kv[self.node[self.terminals[shunt.id][0].id]] ** 2 / 3            # MVA per S, phase to ground

        def sections(thing, prefix):
            found = [thing.number(f"{prefix}.{key}", None) for key in ("sections", "normalSections")]
            return next((value for value in found if value is not None), 1)

        state = next((s.number("SvShuntCompensatorSections.sections") for s in
                      self.model.back("SvShuntCompensatorSections.ShuntCompensator", shunt)),
                     sections(shunt, "ShuntCompensator"))
        phases, power, closed = [1, 2, 3], [], bool(state)
        if parts:
            phases = [_PHASE[token] for token, _ in parts]
            for _, part in parts:
                count = part.number("ShuntCompensatorPhase.maximumSections", 1) or 1
                power.append(count * complex(*(part.number(f"LinearShuntCompensatorPhase.{k}PerSection") for k in "gb")))
            on = [bool(sections(part, "ShuntCompensatorPhase")) for _, part in parts]
            closed = closed and all(on)
            if any(on) and not all(on):
                raise ConversionError(f"Capacitor {shunt.name}: phases with different states are not supported")
        else:
            power = [(state or 1) * complex(*(shunt.number(f"LinearShuntCompensator.{k}PerSection") for k in "gb"))] * 3
        if any(control.flag("RegulatingControl.enabled", True) for control in [
                *self.model.back("RegulatingControl.RegulatingCondEq", shunt),
                *shunt.refs("RegulatingCondEq.RegulatingControl")]):
            self.notes["Switched capacitors keep their saved state"].append(shunt.name)
        bus, power = self._at(shunt), np.array(power)
        if connection == "D":
            return self._delta_bank(shunt.name, bus, phases, power, closed)
        if not shunt.flag("ShuntCompensator.grounded", True) and len(phases) == 3:
            bus = self.build.star_point(shunt.name, bus)
        self.build.shunt(shunt.name, bus, phases, power.real * base, power.imag * base, closed=closed)

    def _delta_bank(self, name, bus, phases, y, closed):
        """A delta is the charging of a very short line to a bus of its own; ``y`` is stated per phase of
        the equivalent star, or per coil for single phases."""
        if not closed:
            return
        coils = [(phase, _NEXT[phase]) for phase in phases]
        y = y / 3 if len(phases) == 3 else y
        used = sorted({phase for coil in coils for phase in coil})
        matrix = np.zeros((len(used), len(used)), complex)
        for (a, b), value in zip(coils, y):
            i, j = used.index(a), used.index(b)
            matrix[np.ix_([i, j], [i, j])] += value * np.array([[1, -1], [-1, 1]])
        end = self.build.bus(f"{name}:bank", self.build.bus_kv[bus], used)
        kind = self.build.matrix_type(name, np.eye(len(used)) * 1e-6 / abs(matrix).max(), matrix)
        self.build.line(name, bus, end, tuple(used), "matrix", kind, 1.0)

    # ---- sources --------------------------------------------------------------------

    def _choose_source(self):
        generating = [s for s in self._active("EnergySource") if s.number("EnergySource.activePower")]
        sources = [s for s in self._active("EnergySource") if s not in generating]
        ranked = [(item.number(f"{prefix}.referencePriority"), item)
                  for kind, prefix in (("SynchronousMachine", "SynchronousMachine"),
                                       ("ExternalNetworkInjection", "ExternalNetworkInjection"))
                  for item in self._active(kind)]
        ranked = [(rank, item) for rank, item in ranked if rank > 0]
        if ranked:
            best = min(rank for rank, _ in ranked)
            found = [item for rank, item in ranked if rank == best]
        else:
            found = sources or self._active("ExternalNetworkInjection")
        if len(found) != 1:
            raise ConversionError(f"3PHUPFFM has one source; the file has {len(found)}: "
                                  f"{listing(item.name for item in found) or 'none'}")
        self.slack = found[0]

    def _sources(self):
        slack, node = self.slack, self.node[self.terminals[self.slack.id][0].id]
        if slack.kind == "EnergySource":
            get = {key: slack.number(f"EnergySource.{key}", 0.0) for key in (
                "voltageMagnitude", "nominalVoltage", "voltageAngle", "voltageMagnitude0", "voltageAngle0",
                "voltageMagnitude2", "voltageAngle2", "r", "x", "r0", "x0", "r2", "x2")}
            turn = 1 if self.radians else math.pi / 180

            def phasor(size, angle):
                return size * self.kilo / self.kv[node] * np.exp(1j * turn * angle)

            positive = phasor(get["voltageMagnitude"] or get["nominalVoltage"], get["voltageAngle"])
            sequence = np.array([phasor(get["voltageMagnitude0"], get["voltageAngle0"]), positive,
                                 phasor(get["voltageMagnitude2"], get["voltageAngle2"])])
            z = [complex(get[f"r{k}"], get[f"x{k}"]) for k in ("", "0", "2")]
            self.build.source(slack.name, self._at(slack), _SEQUENCE @ sequence, z[0], z[1], z[2] or None)
        else:
            size, angle = self._held_voltage(slack, node)
            sequence = np.array([0, size * np.exp(1j * math.radians(angle)), 0])
            self.build.source(slack.name, self._at(slack), _SEQUENCE @ sequence)
            self.notes["The reference source is ideal; its internal impedance is left out"].append(slack.name)
        for item in self._active(*_MACHINES, "EnergySource"):
            if item is slack:
                continue
            prefix = {"SynchronousMachine": "RotatingMachine"}.get(item.kind, item.kind)
            keys = ("activePower", "reactivePower") if item.kind == "EnergySource" else ("p", "q")
            power = [self.generation * self.mega * item.number(f"{prefix}.{key}") / 3 for key in keys]
            for state in self.model.back("SvPowerFlow.Terminal", self.terminals[item.id][0]):
                power = [-self.mega * state.number(f"SvPowerFlow.{key}") / 3 for key in "pq"]
            if item.ref("RegulatingCondEq.RegulatingControl") is not None and item.flag("RegulatingCondEq.controlEnabled", True):
                self.notes["Voltage-controlled sources, which 3PHUPFFM does not have, are fixed at their stored "
                           "power"].append(item.name)
            if any(power):
                rating = item.number("RotatingMachine.ratedS") * self.mega / 3
                self.build.sgen(item.name, self._at(item), *self._balanced(item), *power, rating or None)

    def _held_voltage(self, slack, node):
        """The voltage of the reference in pu and degrees: as solved, or else its set point."""
        topological = self.model.things[node]
        topological = topological.ref("ConnectivityNode.TopologicalNode") or topological
        if self.terminals[slack.id][0].ref("Terminal.TopologicalNode") is not None:
            topological = self.terminals[slack.id][0].ref("Terminal.TopologicalNode")
        for state in self.model.back("SvVoltage.TopologicalNode", topological):
            if size := state.number("SvVoltage.v"):
                return size * self.kilo / self.kv[node], state.number("SvVoltage.angle")
        control = slack.ref("RegulatingCondEq.RegulatingControl")
        if control is not None and control.number("RegulatingControl.targetValue"):
            return control.number("RegulatingControl.targetValue") * self.kilo / self.kv[node], 0.0
        self.notes["The file does not state the voltage of the reference source; its nominal voltage is "
                   "used"].append(slack.name)
        return 1.0, 0.0


def _number_of_end(end, prefix="TransformerEnd"):
    return int(end.number(f"{prefix}.endNumber"))


def _coil(tank, end, clock):
    """The (from, to) phases of a single coil and False, or the phases of a three-phase winding and True."""
    ordered = end.kind_of("TransformerTankEnd.orderedPhases")
    code = ordered or end.kind_of("TransformerTankEnd.phases") or ""
    names = re.findall(r"s12|s1|s2|[ABCN]", code)
    names = [part for name in names for part in (("s1", "s2") if name == "s12" else (name,))]
    split = bool({"s1", "s2"} & set(names))
    live = [name for name in names if name != "N"]
    if len(live) == 3:
        return (0, 1, 2, 3), True
    if not live or "".join(names) != code.replace("s12", "s1s2") or (len(live) == 2 and len(names) == 3 and not split):
        raise ConversionError(f"Transformer {tank.name}: winding phases {code!r} are not supported")
    if clock not in (0, 6):
        raise ConversionError(f"Transformer {tank.name}: clock number {clock:g} is impossible for a single coil")
    if ordered and len(names) == 2:
        return (_PHASE[names[0]], _PHASE[names[1]]), False       # the order already gives the polarity
    start, stop = (_PHASE[live[0]], _PHASE[live[1]] if len(live) == 2 else 0)
    if (start, stop) == (1, 3):                                   # the third coil of a delta runs from C to A
        start, stop = stop, start
    return ((stop, start) if clock == 6 else (start, stop)), False


def _concentric(conductors, cables, f_hz):
    """Matrices of buried cables, with the concentric neutrals grounded and eliminated (Kersting)."""
    n, omega = len(cables), 2 * math.pi * f_hz
    depth = 658.5 * math.sqrt(EARTH_OHMM / f_hz)                  # of the equivalent earth return, in m
    r, gmr, ring, y = [c.r_ohm_per_km for c in conductors], [c.gmr_m for c in conductors], [], []
    for conductor, cable in zip(conductors, cables):
        def get(key, prefix="ConcentricNeutralCableInfo"):
            return cable.number(f"{prefix}.{key}")

        count, strand = get("neutralStrandCount"), get("neutralStrandRadius")
        radius = get("diameterOverNeutral") / 2 - strand
        outer = get("diameterOverInsulation", "CableInfo") / 2
        inner = outer - get("insulationThickness", "WireInfo")
        permittivity = get("relativePermittivity", "CableInfo") or 2.3
        if min(count, strand, get("neutralStrandGmr"), get("neutralStrandRDC20"), radius, inner, outer - inner) <= 0:
            raise ValueError(f"the data of cable {cable.name} is incomplete")
        ring.append(radius)
        r.append(get("neutralStrandRDC20") * 1000 / count)
        gmr.append((get("neutralStrandGmr") * count * radius ** (count - 1)) ** (1 / count))
        y.append(2j * math.pi * EPSILON * permittivity * omega * 1000 / math.log(outer / inner))
    distance = np.zeros((2 * n, 2 * n))
    for i in range(2 * n):
        for j in range(2 * n):
            a, b = conductors[i % n], conductors[j % n]
            distance[i, j] = gmr[i] if i == j else ring[i % n] if i % n == j % n else math.hypot(a.x_m - b.x_m, a.y_m - b.y_m)
    if distance.min() <= 0:
        raise ValueError("two cables share one position")
    z = np.diag(r) + math.pi**2 * f_hz * 1e-4 + 1j * omega * 2e-4 * np.log(depth / distance)
    return kron_reduce(z, np.diag(y + [0] * n), n)


# ---- the files ------------------------------------------------------------------------


class Thing:
    """One CIM object. Attributes go by their full name, such as ``Equipment.inService``."""

    def __init__(self, model, key):
        self.model, self.id, self.kind, self.values = model, key, None, {}

    @property
    def name(self):
        return self.text("IdentifiedObject.name") or self.id

    def text(self, name):
        return self.values.get(name, (None,))[0]

    def number(self, name, default=0.0):
        text = self.text(name)
        if text in (None, ""):
            return default
        try:
            value = float(text)
        except ValueError:
            value = math.nan
        if not math.isfinite(value):
            raise ConversionError(f"{self.kind} {self.name}: {name} = {text!r} is not a number")
        return value

    def flag(self, name, default):
        text = self.text(name)
        return default if text in (None, "") else text.lower() in ("true", "1")

    def kind_of(self, name):
        """The value of an enumeration without its type: ``Y`` for ``WindingConnection.Y``."""
        text = self.text(name)
        return text.rsplit("#", 1)[-1].rsplit(".", 1)[-1] if text else None

    def refs(self, name):
        return [self.model.things[key] for text in dict.fromkeys(self.values.get(name, ()))
                if (key := _key(text)) in self.model.things and self.model.things[key].kind]

    def ref(self, name):
        return next(iter(self.refs(name)), None)


class Model:
    """The objects of one or more CIM files, by identifier and by class."""

    def __init__(self):
        self.things, self.header, self._kinds, self._back = {}, False, None, {}

    def of(self, *kinds):
        if self._kinds is None:
            self._kinds = defaultdict(list)
            for thing in self.things.values():
                self._kinds[thing.kind].append(thing)
        return [thing for kind in kinds for thing in self._kinds.get(kind, ())]

    def back(self, name, target):
        """The objects whose reference ``name`` leads to ``target``."""
        if name not in self._back:
            found = self._back[name] = defaultdict(list)
            for thing in self.things.values():
                for other in thing.refs(name) if name in thing.values else ():
                    found[other.id].append(thing)
        return self._back[name].get(target.id, [])


def _key(text):
    """An identifier without the marks that tell its kinds apart (``#_x``, ``_x`` and ``urn:uuid:x``)."""
    return re.sub(r"^(.*#|urn:uuid:)?_?", "", text, count=1)


def read_cim(path):
    """Read every file of a model; objects described in several files are joined."""
    path, model = Path(path), Model()
    try:
        if path.is_dir():
            files = sorted(p for p in path.rglob("*") if p.suffix.lower() in FILES and p.is_file()
                           and not p.name.startswith("."))
            for file in files:
                with file.open("rb") as stream:
                    _parse(stream, file.name, model)
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                files = sorted(name for name in archive.namelist() if name.lower().endswith(FILES)
                               and not name.startswith("__MACOSX"))
                for name in files:
                    with archive.open(name) as stream:
                        _parse(stream, name, model)
        else:
            files = [path]
            with path.open("rb") as stream:
                _parse(stream, path.name, model)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:            # damaged or encrypted
        raise ConversionError(f"{path}: not a readable archive ({exc})") from exc
    if not files:
        raise ConversionError(f"{path}: holds no CIM files ({', '.join(FILES)})")
    if not model.of("Terminal"):
        raise ConversionError(f"{path}: describes no connected equipment. If it is one of several files of a model, "
                              "convert the folder or .zip that holds all of them")
    return model


def _parse(stream, label, model):
    """Add the objects of one RDF/XML file. Entities are refused: CIM has none, and they can grow without limit."""
    parser = expat.ParserCreate(namespace_separator=" ")
    parser.buffer_text = True
    depth, thing, prop, text = 0, None, None, []

    def local(tag):
        space, _, name = tag.rpartition(" ")
        return space, name

    def start(tag, attributes):
        nonlocal depth, thing, prop
        depth += 1
        space, name = local(tag)
        if depth == 1 and (space, name) != (RDF, "RDF"):
            raise ConversionError(f"{label}: not a CIM file; its first element is {name!r} instead of RDF")
        if depth == 2:
            if name == "DifferenceModel":
                raise ConversionError(f"{label}: holds only the changes to a model, not the model")
            identifier = attributes.get(f"{RDF} ID") or attributes.get(f"{RDF} about")
            if name == "FullModel":
                model.header = True
            elif identifier:
                key = _key(identifier)
                thing = model.things.setdefault(key, Thing(model, key))
                if name != "Description":
                    thing.kind = thing.kind or name
        elif depth == 3 and thing is not None:
            prop = name
            text.clear()
            target = attributes.get(f"{RDF} resource")
            if target is not None:
                if (space, name) == (RDF, "type"):
                    thing.kind = thing.kind or target.rsplit("#", 1)[-1]
                thing.values.setdefault(name, []).append(target)
                prop = None
        elif depth == 4 and thing is not None:
            raise ConversionError(f"{label}: {thing.kind} {thing.name} holds an object of its own, which is not supported")

    def end(tag):
        nonlocal depth, thing, prop
        if depth == 3 and prop is not None:
            thing.values.setdefault(prop, []).append("".join(text).strip())
            prop = None
        elif depth == 2:
            thing = None
        depth -= 1

    def characters(data):
        if prop is not None:
            text.append(data)

    def doctype(*_):
        raise ConversionError(f"{label}: has a document type declaration, which CIM files do not use")

    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler, parser.StartDoctypeDeclHandler = characters, doctype
    try:
        parser.ParseFile(stream)
    except expat.ExpatError as exc:
        raise ConversionError(f"{label}: not readable as XML ({exc})") from exc

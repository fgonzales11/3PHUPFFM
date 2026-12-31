"""PowerFactory networks from a DGS text export.

PowerFactory joins every element end to a terminal through a cubicle, which states which
conductor of the element lands on which conductor of the terminal. Neutrals and earth are
separate: a line with a neutral conductor keeps it as a fourth wire, and equipment
connected to earth uses the ground rather than that wire.
"""

from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np

from .builder import (Builder, Conductor, ConversionError, kron_reduce, listing, overhead_matrices, sequence_matrix,
                      warn)

_LOAD_CODES = {0: "3PH-'D'", 1: "3PH-'Y'", 2: "3PH PH-E", 3: "3PH-'YN'", 4: "2PH PH-E", 5: "2PH-'YN'", 7: "1PH PH-PH",
               8: "1PH PH-N", 9: "1PH PH-E"}
# number of phases, where the far end goes: other phase, neutral, earth or an isolated star
_LOADS = {"3PH-'D'": (3, "phase"), "3PH-'Y'": (3, "star"), "3PH PH-E": (3, "earth"), "3PH-'YN'": (3, "neutral"),
          "2PH PH-E": (2, "earth"), "2PH-'YN'": (2, "neutral"), "1PH PH-PH": (2, "phase"),
          "1PH PH-N": (1, "neutral"), "1PH PH-E": (1, "earth")}
_SHUNTS = {0: (3, "phase"), 1: (3, "star"), 2: (3, "neutral"), 3: (2, "phase"), 4: (2, "neutral"), 5: (2, "phase"),
           6: (1, "neutral"), 7: (1, "earth")}
_LETTERS = {"A": 0, "B": 1, "C": 2, "N": 3, "SP": 0, "SP1": 0, "SP2": 1, "DP1": 0, "DP2": 1}
# ElmGenstat.phtech; one-phase units need their connection, three-phase ones are balanced
_GENERATORS = {0: (3, "earth"), 1: (3, "earth"), 2: (1, "earth"), 3: (1, "neutral"), 4: (2, "phase")}
_TWO_ENDED = ("ElmLne", "ElmTr2", "ElmCoup", "RelFuse")
_ONE_ENDED = ("ElmLod", "ElmShnt", "ElmXnet", "ElmSym", "ElmGenstat")
# equipment that matters even when no cubicle refers to it
_EQUIPMENT = (*_TWO_ENDED[:3], *_ONE_ENDED, "ElmLodlv", "ElmLodmv", "ElmAsm", "ElmPvsys", "ElmSvs", "ElmTr3", "ElmTr4",
              "ElmVsc", "ElmVscmono", "ElmRec", "ElmRecmono", "ElmSind", "ElmScap", "ElmZpu", "ElmVac", "ElmIac")


def from_powerfactory(path):
    """Convert a DGS export of a PowerFactory network."""
    return _Converter(read_dgs(path)).convert()


@dataclass
class _End:
    """One end of an element: its terminal and the terminal conductors its own conductors use."""

    terminal: str
    conductors: tuple          # terminal-local numbers in the order of the element's phases
    neutral: bool
    closed: bool
    absolute: bool             # conductors are named A, B, C rather than by position


class _Converter:
    def __init__(self, tables):
        self.tables = tables
        self.by_id = {self._id(record): record for records in tables.values() for record in records}
        self.notes = defaultdict(list)

    @staticmethod
    def _id(record):
        return record.FID or record.ID

    def _active(self, table):
        return [r for r in self.tables.get(table, []) if not r.outserv and self._id(r) in self.ends]

    def _type(self, element, *kinds):
        found = self.by_id.get(element.typ_id)
        if found is None or (kinds and found.table not in kinds):
            raise ConversionError(f"{element.label}: its type {'is missing' if found is None else found.label} "
                                  f"{'from the export' if found is None else 'is not supported'}")
        return found

    # ---- topology -------------------------------------------------------------------

    def convert(self):
        self._read_ends()
        self.f_hz = self._frequency()
        self._resolve_phases()
        self._orient_transformers()
        self._choose_source()
        self._find_grounds()
        self._build_buses()
        for line in self._active("ElmLne"):
            self._line(line)
        for transformer in self._active("ElmTr2"):
            self._transformer(transformer)
        for coupler in self._active("ElmCoup") + self._active("RelFuse"):
            self._coupler(coupler)
        for load in self._active("ElmLod"):
            self._load(load)
        for shunt in self._active("ElmShnt"):
            self._shunt(shunt)
        self._sources()
        for note, names in self.notes.items():
            warn(f"{note}: {listing(dict.fromkeys(names))}.")
        return self.build.finish()

    def _frequency(self):
        """Nominal frequency of the grids in use; projects often keep unused grids around."""
        found = set()
        for record in {end.terminal for ends in self.ends.values() for end in ends.values()}:
            record = self.by_id[record]
            while record is not None and record.table != "ElmNet":
                record = self.by_id.get(record.fold_id)
            if record is not None and record.frnom:
                found.add(record.frnom)
        found = found or {net.frnom for net in self.tables.get("ElmNet", []) if net.frnom}
        if len(found) != 1:
            raise ConversionError(f"Expected one nominal frequency, found {listing(sorted(found)) or 'none'}")
        return found.pop()

    def _read_ends(self):
        open_cubicles = {s.fold_id for s in self.tables.get("StaSwitch", []) if s.on_off == 0}
        self.ends, unsupported, unknown, attached = defaultdict(dict), {}, [], set()
        for cubicle in self.tables.get("StaCubic", []):
            element, terminal = self.by_id.get(cubicle.obj_id), self.by_id.get(cubicle.fold_id)
            if terminal is None or terminal.table != "ElmTerm":
                continue
            if element is None:
                if cubicle.obj_id and not terminal.outserv:
                    unknown.append(f"{cubicle.loc_name} at {terminal.loc_name}")
                continue
            attached.add(self._id(element))
            if element.table not in (*_TWO_ENDED, *_ONE_ENDED):
                if element.table.startswith("Elm") and not element.outserv:
                    unsupported[self._id(element)] = element.label
                continue
            if element.outserv or terminal.outserv:
                continue
            count = self._phase_count(element)
            letters = re.findall(r"SP1|SP2|DP1|DP2|SP|[ABCN]", (cubicle.cPhInfo or "").upper())
            if letters:
                present = {_LETTERS[letter] for letter in letters}
            else:
                present = {cubicle.number(f"it2p{i + 1}", i) for i in range(count)}
                # Without conductor names, an earthed star point is taken not to touch the neutral wire.
                if element.table != "ElmShnt" or element.ctech == 6 or element.number("cgnd"):
                    present.add(3)
            order = [cubicle.number(f"it2p{i + 1}", i) for i in range(3)]
            order = [int(p) for i, p in enumerate(order) if p in present and p not in order[:i]]
            order += sorted(present - set(order))
            side = int(cubicle.number("obj_bus")) if element.table in _TWO_ENDED else 0
            if side in self.ends[self._id(element)]:
                raise ConversionError(f"{element.label}: end {side} is connected twice")
            self.ends[self._id(element)][side] = _End(
                self._id(terminal), tuple(p for p in order if p != 3)[:count], 3 in present,
                self._id(cubicle) not in open_cubicles, not letters or bool(set(letters) & set("ABC")))
        for table, holder in (("ElmLodlvp", "a load inside a line"), ("ElmLnesec", "a line section")):
            for part in self.tables.get(table, []):
                parent = self.by_id.get(part.fold_id)
                if not part.outserv and parent is not None and parent.table == "ElmLne" and not parent.outserv:
                    unsupported[self._id(part)] = f"{part.label} ({holder}, {parent.loc_name})"
        if unknown:
            raise ConversionError(f"The export refers to connected equipment that it does not contain: "
                                  f"{listing(unknown)}. Add the missing classes to the DGS export")
        if unsupported:
            raise ConversionError(f"Equipment in service that is not supported: {listing(unsupported.values())}")
        for table in _EQUIPMENT:
            for element in self.tables.get(table, []):
                if not element.outserv and self._id(element) not in attached:
                    self.notes["Equipment that is not connected to a terminal is left out"].append(element.label)
        for key in list(self.ends):
            element, ends = self.by_id[key], self.ends[key]
            if element.table in _TWO_ENDED and (len(ends) < 2 or not any(end.closed for end in ends.values())):
                if len(ends) < 2:
                    self.notes["Elements with an unconnected end are left out"].append(element.loc_name)
                del self.ends[key]
            elif element.table in _ONE_ENDED and not ends[0].closed:
                self.notes["Disconnected elements are left out"].append(element.loc_name)
                del self.ends[key]

    def _phase_count(self, element):
        """Phase conductors at each end of an element (without the neutral)."""
        if element.table == "ElmLod":
            return self._load_kind(element)[0]
        if element.table == "ElmShnt":
            return self._shunt_kind(element)[0]
        if element.table == "ElmLne":
            kind = self._type(element)
            if kind.table == "TypLne":
                return int(kind.number("nlnph", 3))
            if kind.table == "TypTow":
                return int(max(kind.vector("nphas"), default=3))
        if element.table == "ElmTr2":
            return min(int(self._type(element, "TypTr2").number("nt2ph", 3)), 3)
        if element.table == "ElmCoup":
            return int(element.number("nphase", 3))
        if element.table == "ElmGenstat":
            return self._generator_kind(element)[0]
        return 3

    def _resolve_phases(self):
        """Give every terminal conductor its phase, following lines away from A/B/C terminals."""
        self.phase, near, queue = {}, defaultdict(list), deque()

        def assign(terminal, local, phase):
            known = self.phase.get((terminal, local))
            if known is None:
                self.phase[terminal, local] = phase
                queue.append((terminal, local))
            elif known != phase:
                raise ConversionError(f"{self.by_id[terminal].label}: conductor {local + 1} is phase {'ABC'[known - 1]} "
                                      f"on one path and {'ABC'[phase - 1]} on another")

        for key, ends in self.ends.items():
            for end in ends.values():
                if end.absolute:
                    for local in end.conductors:
                        self.phase[end.terminal, local] = local + 1
            if len(ends) == 2:
                for a, b in zip(ends[0].conductors, ends[1].conductors):
                    near[ends[0].terminal, a].append((ends[1].terminal, b))
                    near[ends[1].terminal, b].append((ends[0].terminal, a))
        queue.extend(self.phase)
        while queue:
            here = queue.popleft()
            for terminal, local in near[here]:
                assign(terminal, local, self.phase[here])
        unknown = {end.terminal for ends in self.ends.values() for end in ends.values()
                   for local in end.conductors if (end.terminal, local) not in self.phase}
        if unknown:
            names = listing(self.by_id[t].loc_name for t in unknown)
            raise ConversionError(f"Cannot tell which phases these terminals carry: {names}")

    def _phases(self, end):
        return tuple(self.phase[end.terminal, local] for local in end.conductors)

    def _orient_transformers(self):
        """Check rated winding voltages against the terminals; swap ends that only fit reversed."""
        for unit in self._active("ElmTr2"):
            kind, ends = self._type(unit, "TypTr2"), self.ends[self._id(unit)]
            rated = kind.need("utrn_h"), kind.need("utrn_l")
            across = [1 if self._phase_count(unit) == 3 or len(ends[side].conductors) == 2 else math.sqrt(3)
                      for side in (0, 1)]
            at = [self.by_id[ends[side].terminal].number("uknom") / across[side] for side in (0, 1)]
            if min(*rated, *at) <= 0:
                raise ConversionError(f"{unit.label}: rated or terminal voltage is missing")

            drawn, reverse = ([abs(math.log(v / r)) for v, r in zip(voltages, rated)] for voltages in (at, at[::-1]))
            if max(drawn) < 0.5 and sum(drawn) <= sum(reverse) + 0.02:
                continue
            if max(reverse) >= 0.5:
                raise ConversionError(f"{unit.label}: rated {rated[0]:g}/{rated[1]:g} kV but its terminals are "
                                      f"{at[0]:g}/{at[1]:g} kV")
            self.notes["Transformers whose rated voltages fit their terminals the other way round are "
                       "reversed"].append(unit.loc_name)
            ends[0], ends[1] = ends[1], ends[0]

    def _choose_source(self):
        grids = [(e, e.bustp == "SL") for e in self._active("ElmXnet")]
        machines = [(e, e.ip_ctrl == 1) for t in ("ElmSym", "ElmGenstat") for e in self._active(t)]
        slack = [e for e, reference in grids + machines if reference] or [e for e, _ in grids]
        if len(slack) != 1:
            names = listing(e.loc_name for e in slack) or "none"
            raise ConversionError(f"3PHUPFFM needs exactly one reference source (slack); found {len(slack)}: {names}")
        self.slack = slack[0]

    def _find_grounds(self):
        """Terminals whose neutral is a wire of its own, and the ones where it is earthed."""
        self.wired, self.earthed = set(), set()
        for line in self._active("ElmLne"):
            if self._has_neutral(line):
                self.wired.update(end.terminal for end in self.ends[self._id(line)].values())
        links = [self.ends[self._id(c)] for c in self._active("ElmCoup") + self._active("RelFuse") if c.on_off != 0]
        while True:                                       # a coupler extends the neutral wire
            grown = {end.terminal for ends in links if all(end.neutral for end in ends.values())
                     and any(end.terminal in self.wired for end in ends.values()) for end in ends.values()}
            if grown <= self.wired:
                break
            self.wired |= grown
        self.earthed.add(self.ends[self._id(self.slack)][0].terminal)
        for transformer in self._active("ElmTr2"):
            kind = self._type(transformer, "TypTr2")
            for side, letter in ((0, "h"), (1, "l")):
                end = self.ends[self._id(transformer)][side]
                if self._phase_count(transformer) < 3:
                    earthed = transformer.number(f"i_ea{letter}v") and len(end.conductors) < 2
                else:
                    earthed = "N" in (getattr(kind, f"tr2cn_{letter}") or "") and end.neutral and not transformer.number(f"cgnd_{letter}")
                if earthed:
                    self.earthed.add(end.terminal)

        for shunt in self._active("ElmShnt"):
            end = self.ends[self._id(shunt)][0]
            if end.neutral and shunt.ctech in (2, 4) and not shunt.number("cgnd"):     # star point earthed on the spot
                self.earthed.add(end.terminal)

    def _has_neutral(self, line):
        """Whether a line brings a neutral wire that its type describes."""
        if not all(end.neutral for end in self.ends[self._id(line)].values()):
            return False
        kind = self._type(line)
        return kind.table == "TypTow" and len(kind.vector("nphas")) == 2 and kind.vector("nphas")[1] == 1

    def _build_buses(self):
        self.build = Builder(self.f_hz)
        phases = defaultdict(set)
        for (terminal, _), phase in self.phase.items():
            phases[terminal].add(phase)
        self.bus, self.spare = {}, {}
        for terminal, found in phases.items():
            record = self.by_id[terminal]
            if record.number("systype") == 1:
                raise ConversionError(f"{record.label} is a DC terminal, which is not supported")
            position = (record.number("GPSlon"), record.number("GPSlat"))
            floating = terminal in self.wired and terminal not in self.earthed
            self.bus[terminal] = self.build.bus(record.loc_name, record.number("uknom"), found,
                                                neutral_ohm=None if floating else 0.0,
                                                xy=position if any(position) else None)

    def _bus(self, element, side):
        """The bus at one end; a new, unconnected one where the switch of that end is open."""
        end = self.ends[self._id(element)][side]
        bus = self.bus[end.terminal]
        if end.closed:
            return bus
        return self.build.bus(f"{element.loc_name}:open", self.build.bus_kv[bus], self._phases(end),
                              neutral_ohm=None if end.neutral and end.terminal in self.wired else 0.0)

    def _earth(self, terminal):
        """A bus with the phases of ``terminal`` whose return is the earth, not the neutral wire."""
        bus = self.bus[terminal]
        if terminal in self.earthed or terminal not in self.wired:
            return bus
        if terminal not in self.spare:
            phases = self.build.bus_phases[bus]
            self.spare[terminal] = self.build.bus(f"{self.by_id[terminal].loc_name}:earth", self.build.bus_kv[bus], phases)
            self.build.switch(f"{self.by_id[terminal].loc_name}:earth", bus, self.spare[terminal], phases)
        return self.spare[terminal]

    # ---- branches -------------------------------------------------------------------

    def _line(self, line):
        ends, kind = self.ends[self._id(line)], self._type(line)
        phases = self._phases(ends[0])
        if phases != self._phases(ends[1]):
            raise ConversionError(f"{line.label}: its ends use different phases")
        parallel = max(line.number("nlnum", 1), 1)
        if kind.table == "TypLne":
            z, y, rating = self._typical_line(kind, len(phases))
            if kind.number("nneutral") and all(end.neutral for end in ends.values()):
                self.notes["The neutral wire of these line types has no data of its own; the lines are modelled "
                           "without it"].append(kind.loc_name)
        elif kind.table == "TypTow":
            neutral = self._has_neutral(line)
            z, y, rating = self._tower(kind, len(phases), neutral)
            phases = (*phases, 0) if neutral else phases
        else:
            raise ConversionError(f"{line.label}: line type {kind.label} is not supported. Export the line with an "
                                  "equivalent TypLne or TypTow")
        derating = line.number("fline", 1) or 1
        name = self.build.matrix_type(kind.loc_name if parallel == 1 else f"{kind.loc_name} x{parallel:g}",
                                      z / parallel, y * parallel, [r * parallel * derating or np.inf for r in rating])
        self.build.line(line.loc_name, self._bus(line, 0), self._bus(line, 1), phases, "matrix", name,
                        line.need("dline"))

    def _typical_line(self, kind, n):
        scale = self.f_hz / (kind.number("frnom") or self.f_hz)
        omega = 2 * math.pi * self.f_hz

        def value(given, basic, unit):
            """An attribute at the nominal frequency, or the inductance or capacitance behind it."""
            stated = kind.number(given, None)
            return kind.need(basic) * unit if stated is None and kind.number(basic, None) is not None \
                else kind.need(given) * scale

        z1 = complex(kind.need("rline"), value("xline", "lline", omega * 1e-3))
        z0 = complex(kind.number("rline0"), value("xline0", "lline0", omega * 1e-3)
                     if (kind.xline0, kind.lline0) != (None, None) else 0)
        if z1 == 0:
            raise ConversionError(f"{kind.label} has no impedance")
        if z0 == 0 or abs(z0) > 1e4 * abs(z1):
            self.notes["These line types have no usable zero-sequence impedance; the positive-sequence value is "
                       "used"].append(kind.loc_name)
            z0 = z1
        y1, y0 = (1e-6 * complex(kind.number(f"gline{end}"), value(f"bline{end}", f"cline{end}", omega)
                                 if (kind.number(f"bline{end}", None), kind.number(f"cline{end}", None)) != (None, None)
                                 else 0) for end in ("", "0"))
        if (kind.bline, kind.cline) == (None, None):
            self.notes["The export has no capacitance (bline or cline) for these line types; none is "
                       "modelled"].append(kind.loc_name)
        return sequence_matrix(z1, z0, n), sequence_matrix(y1, y0 or y1, n), [kind.number("sline")] * n

    def _tower(self, kind, n, neutral):
        """Impedance of a tower from its geometry: phases, then the neutral wire, then earth wires."""
        counts, places, wires = kind.vector("nphas"), kind.matrix("xy_c"), kind.vector("pcond_c")
        if kind.number("i_mode") or not counts or len(places) < len(counts) or len(wires) < len(counts):
            raise ConversionError(f"{kind.label}: only towers described by their geometry are supported")
        if len(counts) != 1 + (len(counts) == 2 and counts[1] == 1) or counts[0] != n:
            raise ConversionError(f"{kind.label}: {listing(f'{c:g}' for c in counts)} conductors per circuit do not "
                                  f"suit a line with {n} phases")
        conductors, rating = [], []

        def add(identifier, x, y):
            wire = self.by_id.get(identifier)
            if wire is None or None in (x, y):
                raise ConversionError(f"{kind.label}: conductor data is missing")
            strands = max(int(wire.number("ncsub", 1)), 1)
            radius = wire.need("diaco") / 2000
            gmr = wire.number("erpha") / 1000 or radius * math.exp(-0.25)
            if strands > 1:                                    # equivalent of a symmetric bundle
                ring = wire.number("dsubc") / (2 * math.sin(math.pi / strands))
                gmr, radius = ((strands * r * ring ** (strands - 1)) ** (1 / strands) for r in (gmr, radius))
            conductors.append(Conductor(x, y, wire.need("rpha") / strands, gmr, radius))
            rating.append(wire.number("sline") * strands)

        for circuit, count in enumerate(counts):
            row, half = places[circuit], len(places[circuit]) // 2
            for i in range(int(count)):
                add(wires[circuit], row[i], row[half + i])
        for wire, row in zip(kind.vector("pcond_e"), kind.matrix("xy_e")):
            add(wire, *row[:2])
        conductivity = kind.number("gearth")                   # in uS/cm
        try:
            z, y = overhead_matrices(conductors, self.f_hz, 1e4 / conductivity if conductivity > 0 else 100.0)
        except ValueError as exc:
            raise ConversionError(f"{kind.label}: {exc}") from exc
        keep = n + neutral                 # a neutral wire that is not modelled counts as earthed
        z, y = kron_reduce(z, y, keep)
        if (kind.number("iTransMode") or any(kind.vector("ktrto"))) and n > 1:
            z, y = (_transpose(m, n) for m in (z, y))
        return z, y, rating[:keep]

    def _transformer(self, unit):
        kind, ends = self._type(unit, "TypTr2"), self.ends[self._id(unit)]
        if unit.number("i_auto"):
            raise ConversionError(f"{unit.label}: autotransformers are not supported")
        parallel = max(unit.number("ntnum", 1), 1)
        sn, loss = kind.need("strn") * parallel, kind.need("pcutr") * parallel
        if sn <= 0:
            raise ConversionError(f"{kind.label}: rated power is missing")
        vk = kind.need("uktr")
        vkr = min(loss / sn / 10, vk)
        vk, vkr = self._tap_impedance(unit, kind, vk, vkr)
        rated = kind.number("utrn_h"), kind.number("utrn_l")
        iron = kind.number("pfe") * parallel, kind.number("curmg")
        tap = self._tap(unit, kind)
        single = self._phase_count(unit) < 3
        if single:
            buses, pairs = [], []
            for side, letter in ((0, "h"), (1, "l")):
                phases, bus = self._phases(ends[side]), self._bus(unit, side)
                if len(phases) == 2 and unit.number(f"i_ea{letter}v"):
                    raise ConversionError(f"{unit.label}: a phase-to-phase winding with an earthed end is not supported")
                buses.append(bus)
                pairs.append([phases if len(phases) == 2 else (phases[0], 0)])
            trafo = self.build.coils(unit.loc_name, *buses, *pairs, sn, *rated, vk, vkr, *iron, **tap)
        else:
            connections, buses = [], []
            for side, letter in ((0, "h"), (1, "l")):
                connection, bus = (getattr(kind, f"tr2cn_{letter}") or "").lower(), self._bus(unit, side)
                if connection == "yn":
                    if unit.number(f"re0tr_{letter}") or unit.number(f"xe0tr_{letter}"):
                        raise ConversionError(f"{unit.label}: a star-point grounding impedance is not supported")
                    isolated, end = unit.number(f"cgnd_{letter}"), ends[side]
                    if end.terminal in self.wired and not end.neutral:
                        connection, bus = ("y", bus) if isolated else (
                            "yn", self._earth(end.terminal) if end.closed else bus)
                    elif not end.closed and isolated and not end.neutral:
                        connection = "y"
                    elif end.terminal not in self.wired and isolated:
                        connection = "y"
                connections.append(connection)
                buses.append(bus)
            turns = [self._phases(ends[side]) for side in (0, 1)]
            if turns[0] != turns[1]:
                raise ConversionError(f"{unit.label}: its two sides connect to the phases in a different order")
            clock = kind.need("nt2ag") * (1 if turns[0] in ((1, 2, 3), (2, 3, 1), (3, 1, 2)) else -1)
            zero = complex(kind.number("ur0tr"), math.sqrt(max(kind.number("uk0tr") ** 2 - kind.number("ur0tr") ** 2, 0)))
            positive = complex(vkr, math.sqrt(max(vk**2 - vkr**2, 0)))
            if "yn" in connections and abs(zero - positive) > 0.02 * abs(positive):
                self.notes["Transformer zero-sequence impedance is set to the positive-sequence value"].append(unit.loc_name)
            trafo = self.build.transformer(unit.loc_name, *buses, *connections, 30 * clock % 360, sn,
                                           *rated, vk, vkr, *iron, **tap)
        if unit.number("ntrcn"):
            low, high = unit.number("usp_low"), unit.number("usp_up")
            remote = {node for node in (unit.cpCtrlNode, unit.p_rem) if node and node in self.by_id}
            if remote <= {ends[1].terminal} and tap.get("tap_side") == "lv" and unit.number("t2ldc") == 1 and 0 < low < high:
                self.build.tap_control(trafo, low, high, "phase" if single else "gang")
            else:
                self.notes["Automatic tap changers that 3PHUPFFM cannot model keep their saved taps"].append(unit.loc_name)

    def _tap_impedance(self, unit, kind, vk, vkr):
        """Short-circuit voltages at the present tap, where the type states them per tap."""
        neutral = kind.number("nntap0")
        position = unit.number("nntap", neutral)
        if kind.itapch == 0 or not kind.number("itapzdep") or position == neutral:
            return vk, vkr
        limit = "mn" if position < neutral else "mx"
        share = (position - neutral) / ((kind.need(f"ntp{limit}") - neutral) or 1)
        far = kind.need(f"ukt{limit}")
        if far <= 0:
            raise ConversionError(f"{kind.label}: its impedance depends on the tap but ukt{limit} is {far:g}")
        far_r = kind.number(f"ukrt{limit}", None)
        if far_r is None:
            far_r = kind.need(f"pcut{limit}") / kind.need("strn") / 10
        vk = vk + share * (far - vk)
        return vk, min(vkr + share * (far_r - vkr), vk)

    def _tap(self, unit, kind):
        neutral, step = kind.number("nntap0"), kind.number("dutap")
        position = unit.number("nntap", neutral) - neutral
        if kind.itapch == 0:
            return {}
        if kind.number("itapch2") and unit.number("nntap2", kind.number("nntap02")) != kind.number("nntap02"):
            raise ConversionError(f"{unit.label}: a second tap changer away from its neutral position is not supported")
        if kind.number("tapchtype"):
            if position:
                raise ConversionError(f"{unit.label}: a phase-shifting or symmetrical tap changer away from its "
                                      "neutral position is not supported")
            return {}
        if not step:
            return {}
        if kind.number("phitr") % 180 and position:
            raise ConversionError(f"{unit.label}: a tap changer that shifts the phase is not supported")
        if kind.number("phitr") % 360:
            step = -step
        return {"tap_side": "lv" if kind.number("tap_side") else "hv", "tap_step_percent": abs(step),
                "tap_pos": position if step > 0 else -position,
                "tap_min": min(s * (kind.number(n) - neutral) for s in [np.sign(step)] for n in ("ntpmn", "ntpmx")),
                "tap_max": max(s * (kind.number(n) - neutral) for s in [np.sign(step)] for n in ("ntpmn", "ntpmx"))}

    def _coupler(self, coupler):
        ends = self.ends[self._id(coupler)]
        phases = self._phases(ends[0])
        if phases != self._phases(ends[1]):
            raise ConversionError(f"{coupler.label}: its ends use different phases")
        if all(end.neutral and end.terminal in self.wired for end in ends.values()):
            phases = (*phases, 0)
        closed = coupler.on_off != 0 and all(end.closed for end in ends.values())
        self.build.switch(coupler.loc_name, self.bus[ends[0].terminal], self.bus[ends[1].terminal], phases, closed)

    # ---- injections -----------------------------------------------------------------

    def _load_kind(self, load):
        kind = self.by_id.get(load.typ_id)
        text = load.phtech if isinstance(load.phtech, str) else _LOAD_CODES.get(
            load.phtech if load.phtech is not None else kind.phtech if kind is not None else 0)
        if text not in _LOADS:
            raise ConversionError(f"{load.label}: connection {load.phtech or (kind and kind.phtech)!r} is not supported")
        return _LOADS[text]

    def _connect(self, element, count, far):
        """Bus and (from, to) phases of an injection."""
        end = self.ends[self._id(element)][0]
        phases, bus = self._phases(end), self.bus[end.terminal]
        if len(phases) != count:
            raise ConversionError(f"{element.label}: needs {count} phases but its terminal offers {len(phases)}")
        if far == "phase":
            pairs = [phases] if count == 2 else list(zip(phases, phases[1:] + phases[:1]))
        else:
            pairs = [(phase, 0) for phase in phases]
            bus = self._earth(end.terminal) if far == "earth" else self.build.star_point(element.loc_name, bus) \
                if far == "star" else bus
        return bus, list(zip(*pairs))

    def _generator_kind(self, unit):
        if unit.number("phtech") not in _GENERATORS:
            raise ConversionError(f"{unit.label}: phase technology {unit.phtech} is not supported")
        return _GENERATORS[int(unit.number("phtech"))]

    @staticmethod
    def _power(element, kind):
        """Active and reactive power, from the apparent power and power factor where not stated."""
        p, q = element.number(f"p{kind}", None), element.number(f"q{kind}", None)
        if p is None or q is None:
            s, factor = element.number(f"s{kind}", None), element.number(f"cos{kind}", None)
            if s is None and p is not None and factor:
                s = abs(p) / factor
            if s is None or factor is None:
                raise ConversionError(f"{element.label}: its power is missing; add p{kind} and q{kind} to the DGS export")
            p = s * factor if p is None else p
            q = math.sqrt(max(s**2 - p**2, 0)) * (-1 if element.number("pf_recap") else 1) if q is None else q
        return p, q

    def _load(self, load):
        count, far = self._load_kind(load)
        bus, (start, stop) = self._connect(load, count, far)
        n = len(start)
        if not (load.number("i_sym") and n > 1):
            p, q = ([value / n] * n for value in self._power(load, "lini"))
        else:
            p, q = ([load.need(f"{part}{phase}") for phase in "rst"[:n]] for part in ("plini", "qlini"))
        scale = load.number("scale0", 1.0)
        self.build.load(load.loc_name, bus, start, stop, [scale * v for v in p], [scale * v for v in q],
                        voltage_dependent=self._voltage_dependent(load))

    def _voltage_dependent(self, load):
        """Whether any part of the load type changes with the voltage."""
        kind = self.by_id.get(load.typ_id)
        for letter in "PQ" if kind is not None else "":
            if getattr(kind, f"a{letter}") is None:
                continue
            a, b = kind.number(f"a{letter}"), kind.number(f"b{letter}")
            for share, name, usual in ((a, "0", 0), (b, "1", 1), (1 - a - b, "", 2)):
                if abs(share) >= 1e-5 and kind.number(f"k{letter.lower()}u{name}", usual):
                    return True
        return False

    def _shunt_kind(self, shunt):
        if shunt.number("ctech") not in _SHUNTS:
            raise ConversionError(f"{shunt.label}: connection {shunt.ctech} is not supported")
        return _SHUNTS[int(shunt.number("ctech"))]

    @staticmethod
    def _step(shunt, name):
        """Reactive power of one step, or its share of the total where only that is stated."""
        step, total = shunt.number(name, None), shunt.number("qtotn", None)
        if step or total is None:
            return shunt.need(name)
        return total / max(shunt.number("ncapx", 1), 1)

    def _shunt(self, shunt):
        count, far = self._shunt_kind(shunt)
        steps, kind = shunt.number("ncapa", 1), shunt.number("shtype")
        if kind == 2:                                          # capacitor
            q = steps * self._step(shunt, "qcapn")
            p = q * shunt.number("tandc")
        elif kind == 1:                                        # reactor
            q = -steps * abs(self._step(shunt, "qrean"))
            p = -q / shunt.number("grea") if shunt.number("grea") else 0.0
        else:
            raise ConversionError(f"{shunt.label}: only plain capacitors and reactors are supported")
        if q == 0:
            if steps:
                self.notes["Shunts with a rating of zero are left out"].append(shunt.loc_name)
            return
        end = self.ends[self._id(shunt)][0]
        phases, rated = self._phases(end), shunt.number("ushnm")
        if len(phases) != count or rated <= 0:
            raise ConversionError(f"{shunt.label}: its phases or rated voltage do not suit its connection")
        solid = end.neutral and (end.terminal in self.earthed or end.terminal not in self.wired)
        floating = far in ("phase", "star") or (far == "neutral" and not solid and (
            shunt.ctech == 6 or shunt.number("cgnd")))
        if floating:
            # The loader connects every shunt to earth.
            if count < 3:
                raise ConversionError(f"{shunt.label}: a one- or two-phase shunt that is not connected to earth is "
                                      "not supported")
            self.notes["Balanced shunts without an earth connection are modelled as earthed star"].append(shunt.loc_name)
        self.build.shunt(shunt.loc_name, self.bus[end.terminal], phases, p / count, q / count, rated / math.sqrt(3))

    def _sources(self):
        slack = self.slack
        if self._phases(self.ends[self._id(slack)][0]) != (1, 2, 3):
            raise ConversionError(f"{slack.label}: the reference source must connect to phases A, B and C in that order")
        angle = slack.number("phiini") + np.array([0, -120, 120])
        self.build.source(slack.loc_name, self.bus[self.ends[self._id(slack)][0].terminal],
                          slack.number("usetp", 1.0) * np.exp(1j * np.radians(angle)), 0, 0)
        self.notes["The reference source is ideal; its internal impedance is left out"].append(slack.loc_name)
        for element in [e for t in ("ElmXnet", "ElmSym", "ElmGenstat") for e in self._active(t) if e is not slack]:
            units = 1 if element.table == "ElmXnet" else max(element.number("ngnum", 1), 1)
            sign = -1 if element.number("i_mot") else 1
            p, q = (sign * units * value * element.number("scale0", 1.0) for value in self._power(element, "gini"))
            if element.av_mode == "constv" or element.bustp == "PV":
                self.notes["Voltage-controlled sources, which 3PHUPFFM does not have, are fixed at their stored "
                           "reactive power"].append(element.loc_name)
            if p or q:
                count, far = self._generator_kind(element) if element.table == "ElmGenstat" else (3, "earth")
                bus, (start, stop) = self._connect(element, count, far)
                self.build.sgen(element.loc_name, bus, start, stop, p / len(start), q / len(start))


def _transpose(matrix, n):
    """Average the first ``n`` conductors as if the line were perfectly transposed."""
    result = matrix.copy()
    off = ~np.eye(n, dtype=bool)
    block = matrix[:n, :n]
    result[:n, :n] = np.where(off, block[off].mean(), np.diag(block).mean())
    result[:n, n:] = matrix[:n, n:].mean(axis=0)
    result[n:, :n] = matrix[n:, :n].mean(axis=1, keepdims=True)
    return result


# ---- DGS text files ------------------------------------------------------------------

_ATTRIBUTE = re.compile(r"(?P<name>[^():;]+)(?P<index>(?::[^():;]+)*)\((?P<type>\w)(?::\d+)?\)\s*$")


class Record:
    """One object. Attributes read as ``record.name``; absent ones are None.

    Vector and matrix attributes (``name:0``, ``name:1:2``) are read with :meth:`vector`
    and :meth:`matrix`.
    """

    def __init__(self, table, values, arrays):
        self.table, self._values, self._arrays = table, values, arrays

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return self._values.get(name)

    def number(self, name, default=0.0):
        value = self._values.get(name)
        if isinstance(value, str):
            raise ConversionError(f"{self.label}: {name} = {value!r} is not a number")
        return default if value is None else value

    def need(self, name):
        """A number the conversion cannot do without."""
        value = self.number(name, None)
        if value is None:
            raise ConversionError(f"{self.label}: {name} is missing; add it to the DGS export")
        return value

    def vector(self, name):
        cells = self._arrays.get(name, {})
        return [cells[key] for key in sorted(cells) if len(key) == 1 and cells[key] is not None]

    def matrix(self, name):
        cells = {key: value for key, value in self._arrays.get(name, {}).items() if len(key) == 2 and value is not None}
        rows = 1 + max((key[0] for key in cells), default=-1)
        columns = 1 + max((key[1] for key in cells), default=-1)
        return [[cells.get((i, j)) for j in range(columns)] for i in range(rows)]

    @property
    def label(self):
        return f"{self.table} {self.loc_name!r}"


def _text(path):
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def read_dgs(path):
    """Return ``{class name: [Record, ...]}``."""
    tables, columns, table = defaultdict(list), None, None
    for number, line in enumerate(_text(path).splitlines(), 1):
        if not line.strip() or line.startswith("*"):
            continue
        if line.startswith("$$"):
            table, *header = line[2:].rstrip().split(";")
            columns = []
            for title in header:
                match = _ATTRIBUTE.fullmatch(title.strip())
                if match is None:
                    if title.strip():
                        raise ConversionError(f"{path}, line {number}: cannot read the attribute {title!r}")
                    continue
                index = match["index"].lstrip(":")
                size = index.upper().startswith("SIZE")
                key = None if size else tuple(int(i) for i in index.split(":")) if re.fullmatch(r"[\d:]+", index) else ()
                columns.append((match["name"], key, match["type"].lower()))
            tables[table]                                      # an empty table still exists
            continue
        if columns is None:
            raise ConversionError(f"{path}: not a DGS file (line {number} comes before any $$ table header)")
        values, arrays = {}, defaultdict(dict)
        for (name, key, kind), cell in zip(columns, _cells(line)):
            value = _value(cell.strip(), kind)
            if key == ():
                values[name] = value
            elif key is not None:
                arrays[name][key] = value
        tables[table].append(Record(table, values, arrays))
    if columns is None:
        raise ConversionError(f"{path}: not a DGS file (no $$ table headers)")
    return tables


def _cells(line):
    """Split at semicolons outside double quotes."""
    if '"' not in line:
        return line.split(";")
    return next(csv.reader([line], delimiter=";"))


def _value(cell, kind):
    """A number where the header promises one; text that is not a number is kept for later."""
    if cell == "":
        return None
    try:
        if kind in "rfd":
            return float(cell.replace(",", "."))               # some exports use decimal commas
        if kind == "i":
            return int(float(cell.replace(",", ".")))
    except ValueError:
        pass
    return cell

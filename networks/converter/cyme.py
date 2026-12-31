"""CYME (CYMDIST) studies, from any of the files that :mod:`.cyme_files` reads.

A CYME section joins two nodes and carries a chain of devices: at its "from" end, in the
middle (usually the line) and at its "to" end. Every device in the chain becomes one
branch, with extra buses between them.
"""

from collections import defaultdict, deque
import math
from pathlib import Path

import numpy as np

from .builder import (Builder, Conductor, ConversionError, kron_reduce, listing, overhead_matrices, sequence_matrix,
                      warn)
from .cyme_files import CONNECTIONS, FIXED_TAP, POSITIONS, read_study

PHASES = {0: (), 1: (1,), 2: (2,), 3: (3,), 4: (1, 2), 5: (1, 3), 6: (2, 3), 7: (1, 2, 3)}
_DELTA = {1: (1, 2), 2: (2, 3), 3: (3, 1), 4: (1, 2), 5: (3, 1), 6: (2, 3)}

# Device type numbers confirmed on a real study. Any other device is found through the
# table that lists its number.
_KNOWN = {3: "CYMOVERHEADBYPHASE", 4: "CYMREGULATOR", 5: "CYMTRANSFORMER", 13: "CYMSWITCH",
          17: "CYMSHUNTCAPACITOR", 20: "CYMLOAD", 23: "CYMOVERHEADLINEUNBALANCED"}
_SWITCHES = ("CYMSWITCH", "CYMBREAKER", "CYMFUSE", "CYMRECLOSER", "CYMSECTIONALIZER")
_LINES = ("CYMOVERHEADBYPHASE", "CYMOVERHEADLINEUNBALANCED", "CYMOVERHEADLINE", "CYMUNDERGROUNDLINE")
_ATTACHED = ("CYMLOAD", "CYMSHUNTCAPACITOR")
_SUPPORTED = (*_LINES, "CYMREGULATOR", "CYMTRANSFORMER", *_SWITCHES, *_ATTACHED)
_WINDINGS = {code: tuple({"Yg": "yn", "Y": "y", "D": "d"}[side] for side in name.split("_"))
             for code, name in CONNECTIONS.items() if "O" not in name}          # without the open deltas


def from_cyme(path, network=None, frequency=60.0, source_impedance=False, load_model=None, load_year=None):
    """Convert a CYME study: a database (SQLite or Access .mdb), a self-contained study (.sxst) or an ASCII
    export, given as its folder or as any of its three files.

    ``network`` selects one feeder by its NetworkId. The source holds its operating voltage
    at the source node; ``source_impedance=True`` puts the study's source impedance behind it.
    ``load_model`` (LoadModelId) and ``load_year`` choose among alternative sets of customer
    loads; they are needed only when the study holds several.
    """
    study = _Study(path, network)
    try:
        return _Converter(study, frequency, source_impedance, load_model, load_year).convert()
    except IndexError as exc:                     # a row raises this for an absent column
        raise ConversionError(f"{path}: a column this converter needs is missing ({exc})") from exc


class _Study:
    """Read access to the tables, limited to the chosen network."""

    def __init__(self, path, network):
        self.path, self.network = Path(path), network
        self.data = read_study(self.path, _TABLES)
        if not self.data.get("CYMSECTION"):
            raise ConversionError(f"{path}: no CYME sections found; expected the tables of a CYME study")
        if network is not None:
            known = sorted({str(row["NetworkId"]) for row in self.data["CYMSECTION"]})
            if network not in known:
                raise ConversionError(f"Network {network!r} is not in the study; it has {listing(known)}")

    def rows(self, table):
        rows = self.data.get(table, [])
        if self.network is not None and rows and _has(rows[0], "NetworkId"):
            rows = [row for row in rows if row["NetworkId"] == self.network]
        return rows

    def by_device(self, table):
        return {(row["NetworkId"], row["DeviceNumber"]): row for row in self.rows(table)}

    def equipment(self, table, identifier, label):
        for row in self.data.get(table, []):
            if row["EquipmentId"] == identifier:
                return row
        raise ConversionError(f"{label}: equipment {identifier!r} is not in {table}")


_TABLES = {"CYMSECTION", "CYMSECTIONDEVICE", "CYMNODE", "CYMSOURCE", "CYMEQUIVALENTSOURCE", "CYMCUSTOMERLOAD",
           "CYMCONSUMERCLASS", "CYMCONSUMERCLASSLOADMODEL", "CYMLDCSETTINGS", "CYMEQSOURCE", "CYMEQREGULATOR", "CYMEQTRANSFORMER",
           "CYMEQCONDUCTOR", "CYMEQGEOMETRICALARRANGEMENT", "CYMEQOVERHEADLINE", "CYMEQCABLE",
           "CYMEQOVERHEADLINEUNBALANCED", *_SUPPORTED}


def _number(row, column, default=0.0):
    value = row[column]
    if value is None or value == "":
        return default
    try:
        return float(value)
    except ValueError as exc:
        raise ConversionError(f"{column} = {value!r} is not a number") from exc


def _has(row, column):
    """Whether this version's table has the column, in whatever case."""
    try:
        row[column]
    except IndexError:
        return False
    return True


def _optional(row, column, default=0.0):
    """A number from a column that only some versions have."""
    return _number(row, column, default) if _has(row, column) else default


def _text(row, column):
    return row[column] if _has(row, column) else None


def _phases(value, label):
    try:
        return PHASES[int(value)]
    except (KeyError, TypeError, ValueError) as exc:
        raise ConversionError(f"{label}: unknown phase code {value!r}") from exc


class _Converter:
    def __init__(self, study, f_hz, source_impedance=False, load_model=None, load_year=None):
        self.load_choice = (("LoadModelId", "load_model", load_model), ("LoadYear", "load_year", load_year))
        self.study, self.f_hz, self.source_impedance = study, f_hz, source_impedance
        self.devices = {table: study.by_device(table) for table in _SUPPORTED}
        self.line_types = {}
        self.notes = defaultdict(list)
        self.unsupplied = defaultdict(float)          # kW of loads on phases that are not there

    # ---- topology -------------------------------------------------------------------

    def convert(self):
        study = self.study
        sections = {(row["NetworkId"], row["SectionId"]): row for row in study.rows("CYMSECTION")}
        chains = {key: ([], [], [], []) for key in sections}      # from end, middle, to end, attached
        for row in study.rows("CYMSECTIONDEVICE"):
            key = (row["NetworkId"], row["SectionId"])
            if key not in chains:
                raise ConversionError(f"Device {row['DeviceNumber']} is on section {key[1]!r}, which does not exist")
            table, device = self._device(row)
            place = int(_number(row, "Location"))
            slot = 3 if table in _ATTACHED else {1: 0, 2: 2}.get(place, 1)
            chains[key][slot].append((table, device, place))
        for chain in chains.values():
            chain[1].sort(key=lambda item: item[0] not in _LINES)

        source_node, source = self._source()
        kv = self._voltages(sections, chains, source_node, source["kv"])
        phases = defaultdict(set)
        for row in sections.values():
            found = _phases(row["Phase"], f"Section {row['SectionId']}")
            phases[row["FromNodeId"]].update(found)
            phases[row["ToNodeId"]].update(found)
        if source_node not in phases:
            raise ConversionError(f"The source node {source_node!r} is not connected to any section")

        self.build = build = Builder(self.f_hz)
        xy = {row["NodeId"]: (_number(row, "X", math.nan), _number(row, "Y", math.nan)) for row in study.rows("CYMNODE")}
        self.bus = {node: build.bus(node, kv[node][0], found, xy=xy.get(node)) for node, found in phases.items()}
        build.source("source", self.bus[source_node], source["v"] / (kv[source_node][0] / math.sqrt(3)),
                     source["z1"], source["z0"], source["z2"])
        for key, row in sections.items():
            self._section(row, chains[key], kv, self.away.get(key, True))
        self._report()
        return build.finish()

    def _device(self, row):
        key, kind = (row["NetworkId"], row["DeviceNumber"]), row["DeviceType"]
        if not isinstance(kind, str) or kind.isdigit():            # a file without type numbers names the table
            kind = int(_number(row, "DeviceType", -1))
        tables = [_KNOWN[kind]] if kind in _KNOWN else [kind] if kind in _SUPPORTED else [
            table for table in _SUPPORTED if table not in _KNOWN.values() and key in self.devices[table]]
        if kind not in _KNOWN and not tables:         # e.g. distributed loads share the load table
            tables = [table for table in ("CYMLOAD",) if key in self.devices[table]]
        if len(tables) != 1 or key not in self.devices.get(tables[0], ()):
            raise ConversionError(f"Device {row['DeviceNumber']!r} on section {row['SectionId']!r} (CYME device type "
                                  f"{kind}) is not supported")
        return tables[0], self.devices[tables[0]][key]

    def _voltages(self, sections, chains, source_node, source_kv):
        """Nominal voltage of every node, walking outwards from the source through transformers."""
        kv, near = {source_node: (source_kv, True)}, defaultdict(list)
        for key, row in sections.items():
            near[row["FromNodeId"]].append((row["ToNodeId"], key, True))
            near[row["ToNodeId"]].append((row["FromNodeId"], key, False))
        self.primary_first, self.away = {}, {}

        def walk(start):
            queue = deque([start])
            while queue:
                node = queue.popleft()
                for other, key, forward in near[node]:
                    if other in kv:
                        continue
                    level = kv[node][0]
                    chain = [item for part in chains[key][:3] for item in part]
                    for table, device, _ in chain if forward else reversed(chain):
                        if table == "CYMTRANSFORMER":
                            level = self._across(device, level, forward, near_node=node)
                    kv[other] = (level, kv[node][1])
                    self.away[key] = forward
                    queue.append(other)

        walk(source_node)
        for node in list(near):
            if node not in kv:                        # not connected to the source at all
                kv[node] = (source_kv, False)
                walk(node)
        return kv

    def _across(self, device, level, forward, near_node):
        """Voltage on the far side of a transformer; also records which end is its primary."""
        unit = self.study.equipment("CYMEQTRANSFORMER", device["EquipmentId"], f"Transformer {device['DeviceNumber']}")
        rated = _number(unit, "PrimaryVoltageKVLL"), _number(unit, "SecondaryVoltageKVLL")
        if min(rated) <= 0:
            raise ConversionError(f"Transformer {device['DeviceNumber']}: rated voltages {rated} kV are not valid")
        off = [abs(math.log(level / v)) for v in rated]
        if math.isclose(*off, abs_tol=0.02):
            primary_near = device["NormalFeedingNodeId"] in (None, "", near_node)
        else:
            primary_near = off[0] < off[1]
        self.primary_first[(device["NetworkId"], device["DeviceNumber"])] = primary_near == forward
        return rated[1] if primary_near else rated[0]

    def _section(self, row, chain, kv, away):
        """Build one section; ``away`` tells whether From lies nearer the source than To."""
        build, name = self.build, row["SectionId"]
        phases = _phases(row["Phase"], f"Section {name}")
        start, end = self.bus[row["FromNodeId"]], self.bus[row["ToNodeId"]]
        series = [item for part in chain[:3] for item in part]
        if start == end:
            if series:
                raise ConversionError(f"Section {name} starts and ends at node {row['FromNodeId']!r}")
        elif not phases:
            raise ConversionError(f"Section {name} has no phases")
        elif not series:
            build.switch(name, start, end, phases)
        here, level = start, kv[row["FromNodeId"]][0]
        for i, (table, device, _) in enumerate(series):
            if table == "CYMTRANSFORMER":
                unit = self.study.equipment("CYMEQTRANSFORMER", device["EquipmentId"], device["DeviceNumber"])
                key = (device["NetworkId"], device["DeviceNumber"])
                first = self.primary_first.get(key)
                if first is None:                      # both ends were reached another way round
                    self._across(device, level, True, row["FromNodeId"])
                    first = self.primary_first[key]
                level = _number(unit, "SecondaryVoltageKVLL" if first else "PrimaryVoltageKVLL")
            there = end if i == len(series) - 1 else build.bus(f"{name}:{i + 1}", level, phases)
            feeding = _text(device, "NormalFeedingNodeId")
            if table == "CYMREGULATOR" and (feeding == row["ToNodeId"] or feeding != row["FromNodeId"] and not away):
                self._series(table, device, there, here, phases)      # its regulated side is the From node
            else:
                self._series(table, device, here, there, phases)
            here = there

        has_line = any(table in _LINES for table, _, _ in series)
        for table, device, place in chain[3]:
            # Something in the middle of a line is shared between its ends; otherwise the
            # section only connects its two nodes and the far end is the right place.
            places = [start] if place == 1 else [start, end] if place == 0 and has_line else [end]
            for bus in dict.fromkeys(places):
                add = self._load if table == "CYMLOAD" else self._capacitor
                add(device, bus, phases, 1 / len(dict.fromkeys(places)))

    def _series(self, table, device, a, b, phases):
        name = device["DeviceNumber"]
        in_service = int(_number(device, "Status")) == 0
        if not in_service:
            self.notes["Out-of-service devices are modelled as open"].append(name)
        if table in _SWITCHES:
            closed = _phases(device["ClosedPhase"], f"Switch {name}")
            self.build.switch(name, a, b, phases, [in_service and phase in closed for phase in phases])
        elif not in_service:
            pass
        elif table in _LINES:
            self._line(table, device, a, b, phases)
        elif table == "CYMREGULATOR":
            self._regulator(device, a, b, phases)
        else:
            self._transformer(device, a, b, phases)

    # ---- lines ----------------------------------------------------------------------

    def _line(self, table, device, a, b, phases):
        name, length = device["DeviceNumber"], _number(device, "Length") / 1000
        if length == 0:
            self.build.switch(name, a, b, phases)
            return
        if table == "CYMOVERHEADBYPHASE":
            key = (table, phases, *(device[column] for column in (
                "PhaseConductorIdA", "PhaseConductorIdB", "PhaseConductorIdC", "NeutralConductorId",
                "ConductorSpacingId", "ConductorPosition", "EarthResistivity")))
        else:
            identifier = device["CableId" if table == "CYMUNDERGROUNDLINE" else "LineId"]
            parallel = int(_number(device, "NumberOfCableInParallel", 1)) if table == "CYMUNDERGROUNDLINE" else 1
            key = (table, phases, identifier, max(parallel, 1))
        if key not in self.line_types:
            compute = {"CYMOVERHEADBYPHASE": self._by_phase, "CYMOVERHEADLINEUNBALANCED": self._unbalanced}.get(
                table, self._balanced)
            try:
                label, z, y, rating = compute(table, device, phases)
            except ValueError as exc:
                raise exc if isinstance(exc, ConversionError) else ConversionError(f"Line {name}: {exc}") from exc
            rating = [value / 1000 if value > 0 else np.inf for value in rating]
            self.line_types[key] = self.build.matrix_type(label, z, y, rating)
        self.build.line(name, a, b, phases, "matrix", self.line_types[key], length)

    def _by_phase(self, _, device, phases):
        """Impedance from the conductors, their places on the pole and the earth resistivity."""
        label = f"Line {device['DeviceNumber']}"
        spacing = self.study.equipment("CYMEQGEOMETRICALARRANGEMENT", device["ConductorSpacingId"], label)
        if _number(spacing, "NbConductorsPerPhase", 1) > 1:
            raise ConversionError(f"{label}: bundled conductors are not supported")
        position = int(_number(device, "ConductorPosition", -1))
        if not 0 <= position < len(POSITIONS) or not set(phases) <= set(POSITIONS[position]):
            raise ConversionError(f"{label}: conductor position {position} does not suit phases "
                                  f"{''.join('ABC'[p - 1] for p in phases)}")
        order = POSITIONS[position]

        def conductor(identifier, place):
            data = self.study.equipment("CYMEQCONDUCTOR", identifier, label)
            x, y = _number(spacing, f"{place}_Horizontal"), _number(spacing, f"{place}_Vertical")
            if y <= 0:
                raise ConversionError(f"{label}: spacing {spacing['EquipmentId']!r} has no height for {place}")
            wire = Conductor(x, y, _number(data, "R25"), _number(data, "GMR") / 100, _number(data, "Diameter") / 200)
            return wire, _number(data, "NominalRating")

        wires, ratings = [], []
        for phase in phases:
            identifier = device[f"PhaseConductorId{'ABC'[phase - 1]}"]
            if identifier in (None, "", "NONE"):
                raise ConversionError(f"{label}: phase {'ABC'[phase - 1]} has no conductor")
            wire, rating = conductor(identifier, f"Conductor{'ABC'[order.index(phase)]}")
            wires.append(wire)
            ratings.append(rating)
        if _text(device, "NeutralConductorId2") not in (None, "", "NONE"):
            raise ConversionError(f"{label}: a second neutral conductor is not supported")
        if device["NeutralConductorId"] not in (None, "", "NONE"):
            wires.append(conductor(device["NeutralConductorId"], "NeutralConductor")[0])
        z, y = overhead_matrices(wires, self.f_hz, _number(device, "EarthResistivity") or 100.0)
        label = f"{device['ConductorSpacingId']}:{device[f'PhaseConductorId{chr(64 + phases[0])}']}:{position}"
        return label, *kron_reduce(z, y, len(phases)), ratings

    def _unbalanced(self, _, device, phases):
        line = self.study.equipment("CYMEQOVERHEADLINEUNBALANCED", device["LineId"], f"Line {device['DeviceNumber']}")

        def matrix(own, mutual):
            pairs = {(1, 2): "AB", (2, 3): "BC", (1, 3): "CA"}
            return np.array([[_number(line, f"{own}{'ABC'[i - 1]}") if i == j
                              else _number(line, f"{mutual}{pairs[min(i, j), max(i, j)]}")
                              for j in phases] for i in phases])

        z = matrix("SelfResistance", "MutualResistance") + 1j * matrix("SelfReactance", "MutualReactance")
        y = 1e-6 * (matrix("ShuntConductance", "MutualShuntConductance")
                    + 1j * matrix("ShuntSusceptance", "MutualShuntSusceptance"))
        return device["LineId"], z, y, [_number(line, f"NominalRating{'ABC'[p - 1]}") for p in phases]

    def _balanced(self, table, device, phases):
        cable = table == "CYMUNDERGROUNDLINE"
        identifier = device["CableId" if cable else "LineId"]
        line = self.study.equipment("CYMEQCABLE" if cable else "CYMEQOVERHEADLINE", identifier,
                                    f"Line {device['DeviceNumber']}")
        parallel = max(int(_number(device, "NumberOfCableInParallel", 1)), 1) if cable else 1

        def value(sequence, real, imaginary):
            return complex(_number(line, f"{sequence}{real}"), _number(line, f"{sequence}{imaginary}"))

        z1 = value("PositiveSequence", "Resistance", "Reactance")
        z0 = value("ZeroSequence", "Resistance", "Reactance")
        if z1 == 0:
            raise ConversionError(f"Line {device['DeviceNumber']}: equipment {identifier!r} has no impedance")
        if z0 == 0:
            self.notes["Zero-sequence impedance is missing and set to the positive-sequence value"].append(identifier)
            z0 = z1
        y1 = 1e-6 * complex(_number(line, "PosSeqShuntConductance"), _number(line, "PosSeqShuntSusceptance"))
        y0 = 1e-6 * complex(_number(line, "ZeroSequenceShuntConductance"),
                            _number(line, "ZeroSequenceShuntSusceptance")) or y1
        n = len(phases)
        return (identifier, sequence_matrix(z1, z0, n) / parallel, sequence_matrix(y1, y0, n) * parallel,
                [_number(line, "NominalRating") * parallel] * n)

    # ---- transformers and regulators ------------------------------------------------

    def _transformer(self, device, a, b, phases):
        name = device["DeviceNumber"]
        unit = self.study.equipment("CYMEQTRANSFORMER", device["EquipmentId"], f"Transformer {name}")
        if not self.primary_first[(device["NetworkId"], name)]:
            a, b = b, a
        code = int(_number(device, "TransformerConnection", -1))
        if code not in _WINDINGS:
            raise ConversionError(f"Transformer {name}: connection code {code} is not supported")
        connections = _WINDINGS[code]
        for side, connection in zip(("Primary", "Secondary"), connections):
            if "yn" == connection and (_number(device, f"{side}GroundingResistance")
                                       or _number(device, f"{side}GroundingReactance")):
                raise ConversionError(f"Transformer {name}: a neutral grounding impedance is not supported")
        sn = _number(unit, "NominalRatingKVA") / 1000
        vk, ratio = _number(unit, "PosSeqImpedancePercent"), _number(unit, "XRRatio")
        vkr = vk / math.hypot(1, ratio) if ratio else 0.0
        zero = _number(unit, "ZeroSeqImpedancePercent")
        if zero and not math.isclose(zero, vk, rel_tol=0.01):
            self.notes["Transformer zero-sequence impedance is set to the positive-sequence value"].append(name)
        rated = [_number(unit, f"{side}VoltageKVLL") * (_number(device, f"{side}TapSettingPercent", 100) or 100) / 100
                 for side in ("Primary", "Secondary")]
        losses = _number(unit, "NoLoadLossesKW")
        magnetising = _optional(unit, "MagnetizingCurrent")
        if len(phases) < 3:
            if connections != ("yn", "yn"):
                raise ConversionError(f"Transformer {name}: a {'/'.join(connections)} bank needs three phases")
            # The rating of a single-phase unit is that of the unit, not of a bank.
            size = sn if int(_number(unit, "PhaseType")) == 1 else sn / 3
            pairs = [(phase, 0) for phase in phases]
            self.build.coils(name, a, b, pairs, pairs, size, *(v / math.sqrt(3) for v in rated), vk, vkr,
                             losses if int(_number(unit, "PhaseType")) == 1 else losses / 3, magnetising)
            return
        if int(_number(unit, "PhaseType")) == 1:
            sn, losses = 3 * sn, 3 * losses
        mixed = (connections[0] == "d") != (connections[1] == "d")
        shift = 0
        if mixed:
            # ANSI: the higher voltage leads the lower one by 30 degrees.
            shift = 30 if rated[0] >= rated[1] else -30
            self.notes["The high side is taken to lead the low side by the standard 30 degrees"].append(name)
        elif _number(device, "PhaseShift"):
            self.notes["A non-standard phase shift is ignored"].append(name)
        self.build.transformer(name, a, b, *connections, shift % 360, sn, *rated, vk, vkr, losses, magnetising)

    def _regulator(self, device, a, b, phases):
        """Single-phase regulators as near-ideal units that carry the saved tap on the far side."""
        name = device["DeviceNumber"]
        unit = self.study.equipment("CYMEQREGULATOR", device["EquipmentId"], f"Regulator {name}")
        if int(_number(device, "ConnectionConfiguration")) != 0:
            raise ConversionError(f"Regulator {name}: only wye-connected regulators are supported")
        taps, kv = _number(unit, "NumberOfTaps"), _number(unit, "RatedKVLN")
        boost, buck = _number(device, "BoostPercent"), _number(device, "BuckPercent")
        if taps <= 0 or boost + buck <= 0 or kv <= 0:
            raise ConversionError(f"Regulator {name}: taps, range or rated voltage are missing")
        step = (boost + buck) / taps
        # The unit is a ratio around the voltage it sits at, whatever its name plate says.
        nominal = self.build.bus_kv[a] / math.sqrt(3)
        pairs = [(phase, 0) for phase in phases]
        position = [_number(device, f"TapPosition{'ABC'[phase - 1]}") for phase in phases]
        trafo = self.build.coils(name, a, b, pairs, pairs, 1.0, nominal, nominal, 0, 0, tap_side="lv",
                                 tap_step_percent=step, tap_pos=position, tap_min=-round(buck / step),
                                 tap_max=round(boost / step))
        if _optional(device, "SettingOption") == FIXED_TAP:
            self.notes["Regulators on a fixed tap keep it"].append(name)
            return
        settings = next((row for row in self.study.rows("CYMLDCSETTINGS")
                         if (row["NetworkId"], row["DeviceNumber"]) == (device["NetworkId"], name)
                         and int(_number(row, "Forward")) == 1), None)
        if settings is None:
            self.notes["Regulators without control settings keep their saved taps"].append(name)
            return
        letters = ["ABC"[phase - 1] for phase in phases]
        if any(_optional(settings, f"{part}{letter}") for part in ("Rset", "Xset") for letter in letters):
            self.notes["Regulators with line-drop compensation, which 3PHUPFFM cannot model, keep their saved "
                       "taps"].append(name)
            return
        bands = {(_number(settings, f"SetVoltage{letter}"), _number(settings, f"Bandwidth{letter}"))
                 for letter in letters}
        ratio = _number(device, "PTRatio")
        if len(bands) != 1 or not all(next(iter(bands))) or ratio <= 0:
            self.notes["Regulators whose phases have different or missing settings keep their saved taps"].append(name)
            return
        target, width = bands.pop()
        per_unit = ratio / (1000 * nominal)
        gang = int(_number(unit, "PhaseType")) != 1 and len(phases) > 1
        self.build.tap_control(trafo, (target - width / 2) * per_unit, (target + width / 2) * per_unit,
                               "gang" if gang else "phase")

    # ---- loads, capacitors and source -----------------------------------------------

    def _customer_loads(self):
        """Customer loads of one load model and year; adding up alternatives would multiply the load."""
        rows = self.study.rows("CYMCUSTOMERLOAD")
        for column, option, wanted in self.load_choice:
            found = {row[column] for row in rows if _has(row, column)}
            if column == "LoadYear" and wanted is None and len(found) > 1:
                # Each customer may have a year of its own; only several years for one are alternatives.
                years = defaultdict(set)
                for row in rows:
                    years[row["NetworkId"], row["DeviceNumber"], _text(row, "CustomerNumber")].add(row[column])
                found = max(years.values(), key=len)
            found = sorted(found, key=str)
            if wanted is not None:
                rows = [row for row in rows if _has(row, column) and str(row[column]) == str(wanted)]
            if len(found) > 1 and wanted is None or wanted is not None and not rows:
                raise ConversionError(f"The study holds loads for {column} {listing(found) or 'none'}; choose one with "
                                      f"{option} / --{option.replace('_', '-')}")
        return rows

    def _load(self, device, bus, phases, share):
        name, network = device["DeviceNumber"], device["NetworkId"]
        connection = int(_number(device, "ConnectionConfiguration"))
        if connection not in (0, 1, 2, 3, 4):
            raise ConversionError(f"Load {name}: connection code {connection} is not supported")
        if not hasattr(self, "customers"):
            self.customers = defaultdict(list)
            for row in self._customer_loads():
                self.customers[row["NetworkId"], row["DeviceNumber"]].append(row)
            self.classes = {(row["ConsumerClassId"], row["LoadModelId"]): row
                            for row in self.study.rows("CYMCONSUMERCLASSLOADMODEL")}
            self.basic = {row["ConsumerClassId"]: row for row in self.study.rows("CYMCONSUMERCLASS")}
        for row in self.customers[network, name]:
            code = int(_number(row, "Phase"))
            if connection >= 2:
                ends = [_DELTA[1], _DELTA[2], _DELTA[3]] if code == 7 else [_DELTA[code]] if code in _DELTA else []
            else:
                ends = [(phase, 0) for phase in _phases(code, f"Load {name}")]
            if not ends:
                raise ConversionError(f"Load {name}: phase code {code} is not valid")
            power = self._power(row, name, bus, connection >= 2, len(ends)) * share / len(ends)
            if power == 0:
                continue
            supplied = [end for end in ends if set(end) - {0} <= set(phases)]
            if len(supplied) < len(ends):
                self.unsupplied[name] += power.real * (len(ends) - len(supplied))
                ends = supplied
            if not ends:
                continue
            self.build.load(name, bus, *zip(*ends), power.real / 1000, power.imag / 1000,
                            voltage_dependent=self._voltage_dependent(row, name),
                            in_service=int(_number(row, "Status")) == 0)

    def _power(self, row, name, bus, delta, circuits):
        """Load in kW + j kvar from whichever pair of numbers CYME stores."""
        kind, first, second = int(_number(row, "LoadValueType")), _number(row, "LoadValue1"), _number(row, "LoadValue2")
        if kind == 0:
            return complex(first, second)
        if kind not in (1, 2, 3):
            raise ConversionError(f"Load {name}: load value type {kind} is not supported")
        factor = second / 100
        if not 0 < abs(factor) <= 1:
            raise ConversionError(f"Load {name}: power factor {second} % is not valid")
        reactive = math.copysign(math.sqrt(1 - factor**2), factor)
        if kind == 2:
            return complex(first, first * reactive / abs(factor))
        apparent = first
        if kind == 3:
            apparent = first * circuits * self.build.bus_kv[bus] / (1 if delta else math.sqrt(3))
        return apparent * complex(abs(factor), reactive)

    def _voltage_dependent(self, row, name):
        """Whether the load model has a constant-impedance, constant-current or exponential part."""
        model = self.classes.get((row["ConsumerClassId"], row["LoadModelId"]),
                                 self.basic.get(row["ConsumerClassId"]))
        if model is None:
            self.notes["Loads without a load model are constant power"].append(name)
            return False
        return bool(_number(model, "IsExponentialModel")) or any(
            _number(model, f"{part}_{axis}") for part in ("ConstantImpedanceZ", "ConstantCurrentI") for axis in "PQ")

    def _capacitor(self, device, bus, phases, share):
        name = device["DeviceNumber"]
        if int(_number(device, "Status")) != 0:
            return
        controlled = int(_number(device, "CapacitorControlType")) != 0
        closed = _phases(device["CurrentClosedPhase"] or 0, f"Capacitor {name}") if controlled else ()
        value = {}
        for phase in phases:
            letter = "ABC"[phase - 1]
            reactive, losses = _number(device, f"KVAR{letter}"), _number(device, f"Losses{letter}")
            if phase in closed:
                reactive += _number(device, f"SwitchedKVAR{letter}")
                losses += _optional(device, f"SwitchedLosses{letter}")
            if reactive:
                value[phase] = complex(losses, reactive)
        if not value:
            return
        if controlled:
            self.notes["Switched capacitors keep their saved state"].append(name)
        rated = _number(device, "KVLN")
        if rated <= 0:
            raise ConversionError(f"Capacitor {name}: rated voltage is missing")
        if int(_number(device, "ConnectionConfiguration")) != 0:
            if len(value) < 3 or len(set(value.values())) > 1:
                raise ConversionError(f"Capacitor {name}: an unbalanced bank without a grounded star point is not "
                                      "supported")
            self.notes["Balanced delta or floating-star capacitors are modelled as grounded star"].append(name)
        self.build.shunt(name, bus, tuple(value), [v.real / 1000 * share for v in value.values()],
                         [v.imag / 1000 * share for v in value.values()], rated)

    def _source(self):
        """The one voltage source: its node and nominal voltage, phasors and impedances."""
        used = {row[end] for row in self.study.rows("CYMSECTION") for end in ("FromNodeId", "ToNodeId")}
        models = defaultdict(list)
        for row in self.study.rows("CYMEQUIVALENTSOURCE"):
            if row["NodeId"] in used:
                models[row["NodeId"]].append(row)
        # Older versions keep the voltages only in the equivalent source of the same node.
        found = [(row, False) for row in self.study.rows("CYMSOURCE")
                 if _has(row, "OperatingVoltageA") or row["NodeId"] not in models]
        nodes = {row["NodeId"] for row, _ in found}
        found += [(self._source_model(node, rows), True) for node, rows in models.items() if node not in nodes]
        if len(found) != 1:
            names = listing([row["NodeId"] for row, _ in found]) or "none"
            raise ConversionError(f"Expected one source but found {len(found)} (at nodes: {names}). "
                                  "Choose one feeder with network (--network).")
        row, equivalent = found[0]
        label = f"Source at node {row['NodeId']}"
        if equivalent:
            data, kv = row, _number(row, "KVLL")
            size = [_number(row, f"OperatingVoltage{i}") for i in (1, 2, 3)]
            angle = [_number(row, f"OperatingAngle{i}") for i in (1, 2, 3)]
        else:
            data = self.study.equipment("CYMEQSOURCE", row["EquipmentId"], label)
            kv = _number(data, "NominalKVLL")
            size = [_number(row, f"OperatingVoltage{letter}") for letter in "ABC"]
            angle = [_number(data, "VoltagePhaseAngle") + turn for turn in (0, -120, 120)]
        if kv <= 0 or min(size) <= 0:
            raise ConversionError(f"{label}: nominal or operating voltage is missing")
        if int(_number(data, "ImpedanceUnit")) != 0:
            raise ConversionError(f"{label}: only source impedances in ohm are supported")
        level = "Second" if _optional(row, "UseSecondLevelImpedance") else "First"
        if _has(data, f"{level}LevelR1"):
            z1, z2, z0 = (complex(_number(data, f"{level}LevelR{i}"), _number(data, f"{level}LevelX{i}")) for i in "120")
        else:
            z1, z2, z0 = (complex(_number(data, f"{name}SequenceResistance"), _number(data, f"{name}SequenceReactance"))
                          if name != "Negative" or _has(data, "NegativeSequenceResistance") else 0
                          for name in ("Positive", "Negative", "Zero"))
        if not self.source_impedance and any((z1, z2, z0)):
            self.notes["The source holds its operating voltage and its impedance is left out (keep it with "
                       "source_impedance / --source-impedance)"].append(row["NodeId"])
            z1 = z2 = z0 = 0
        return row["NodeId"], {"kv": kv, "v": np.array(size) * np.exp(1j * np.radians(angle)),
                               "z1": z1, "z2": z2 or z1, "z0": z0}

    def _source_model(self, node, rows):
        """The equivalent source of one load model; most studies state the same for all of them."""
        wanted = self.load_choice[0][2]
        chosen = [row for row in rows if wanted is None or not _has(row, "LoadModelId")
                  or str(row["LoadModelId"]) == str(wanted)] or rows
        if len({tuple(sorted((k, str(v)) for k, v in dict(row).items() if k.lower() != "loadmodelid")) for row in chosen}) > 1:
            raise ConversionError(f"Source at node {node}: its voltage depends on the load model; choose one with "
                                  "load_model / --load-model")
        return chosen[0]

    def _report(self):
        if self.unsupplied:
            warn(f"{sum(self.unsupplied.values()):.6g} kW of load is left out, being on phases that their section does "
                 f"not have: {listing(self.unsupplied)}.")
        for note, names in self.notes.items():
            warn(f"{note}: {listing(dict.fromkeys(names))}.")

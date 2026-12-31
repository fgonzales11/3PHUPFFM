"""PSS/E RAW cases, versions 30 to 35.

The case becomes MATPOWER matrices (see :func:`.matpower.from_matrices`): off-nominal winding
ratios and impedances are converted per CW, CZ and CM, a three-winding transformer becomes
three branches that meet at a star bus, and automatic taps and switched shunts keep the state
in the file. Equipment that is left out is named in a warning.
"""

from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
import re

import numpy as np

from .builder import ConversionError, listing, warn
from .matpower import (BASE_KV, BR_B, BR_R, BR_STATUS, BR_X, BRANCH_COLS, BS, BUS_COLS, BUS_I, BUS_TYPE, F_BUS,
                       GEN_BUS, GEN_COLS, GEN_STATUS, GS, NONE, PD, PG, PQ, PV, QD, QG, RATE_A, REF, SHIFT, T_BUS, TAP,
                       VA, VG, VM, dc_line_generators, from_matrices)

VERSIONS = range(30, 36)
_ZERO_IMPEDANCE = 1e-4                    # PSS/E's default threshold THRSHZ in pu
_SMALLEST_IMPEDANCE = 1e-5                # branches below this are ideal in any case

_VERSION_IN_COMMENT = re.compile(r"PSS(?:/|\(R\)|\(TM\)|®|\s)*E[\s-]*(\d{2})", re.IGNORECASE)
_THRSHZ = re.compile(r"THRSHZ\s*=\s*([-+0-9.EeDd]+)", re.IGNORECASE)


def from_psse(path, base_kv=None):
    """Convert a PSS/E RAW case. ``base_kv`` is used for buses whose BASKV is zero."""
    return _Converter(_read_case(_text(Path(path)))).convert(base_kv)


# --------------------------------------------------------------------------
# Records


class _Quoted(str):
    """A field written as a quoted string."""


def split_record(text):
    """Split one line into its fields and the comment after ``/``.

    Commas and blanks separate fields; ``,,`` leaves one empty (None). Quoted strings may hold
    commas, blanks and slashes, and a doubled quote stands for the quote character.
    """
    fields, i, filled = [], 0, False          # filled: this comma-delimited slot has its value
    while i < len(text):
        char = text[i]
        if char == ",":
            if not filled:
                fields.append(None)
            filled = False
            i += 1
        elif char.isspace():
            i += 1
        elif char == "/":
            return fields, text[i + 1:]
        else:
            quoted = re.compile(rf"{char}((?:[^{char}]|{char}{char})*)(?:{char}|$)").match(text, i) \
                if char in "'\"" else None
            if quoted:
                fields.append(_Quoted(quoted[1].replace(char * 2, char)))
                i = quoted.end()
            else:
                plain = re.compile(r"[^,\s/'\"]+").match(text, i)
                fields.append(plain[0])
                i = plain.end()
            filled = True
    return fields, ""


def _to_float(token):
    return float(token.strip().replace("D", "E").replace("d", "e"))         # Fortran exponents


def _is_number(token):
    try:
        return token is not None and not isinstance(token, _Quoted) and math.isfinite(_to_float(token))
    except ValueError:
        return False


class _Record:
    """One line of a section, read by field position. Omitted fields take their default."""

    def __init__(self, line, section, fields):
        self.line, self.section, self.fields = line, section, fields

    def error(self, message):
        return ConversionError(f"PSS/E RAW line {self.line} ({self.section.replace('_', ' ')} data): {message}")

    def need(self, count):
        if len(self.fields) < count:
            raise self.error(f"expected at least {count} fields, found {len(self.fields)}")
        return self

    def text(self, i, default=""):
        value = self.fields[i] if i < len(self.fields) else None
        return default if value is None else value.strip() or default

    def number(self, i, default=0.0):
        text = self.text(i)
        if not text:
            return default
        try:
            value = _to_float(text)
        except ValueError:
            raise self.error(f"field {i + 1} ({text!r}) is not a number") from None
        if not math.isfinite(value):
            raise self.error(f"field {i + 1} ({text!r}) is not a finite number")
        return value

    def integer(self, i, default=0):
        value = self.number(i, default)
        if value != int(value):
            raise self.error(f"field {i + 1} ({value:g}) should be a whole number")
        return int(value)


# --------------------------------------------------------------------------
# Sections


@dataclass
class _Case:
    version: int
    base: float
    f_hz: float
    threshold: float = _ZERO_IMPEDANCE
    sections: dict = field(default_factory=dict)


def _section_names(version):
    return [name for name, known in (
        ("bus", True), ("load", True), ("fixed_shunt", version >= 31), ("generator", True), ("branch", True),
        ("switching_device", version >= 34), ("transformer", True), ("area", True), ("two_terminal_DC", True),
        ("VSC_DC", True), ("switched_shunt", version <= 30), ("impedance_correction", True),
        ("multi_terminal_DC", True), ("multi_section_line", True), ("zone", True), ("inter_area", True),
        ("owner", True), ("FACTS", True), ("switched_shunt", version >= 31), ("GNE", version >= 32),
        ("induction_machine", version >= 33)) if known]


def _text(path):
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        raise ConversionError(f"{path}: not a PSS/E RAW text file")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    return raw.decode("latin-1")


def _read_case(text):
    # Only these end a line; str.splitlines knows more characters, which names may contain.
    lines = [(number, line) for number, line in enumerate(re.split(r"\r\n|\r|\n", text), 1)
             if not line.lstrip().startswith("@!")]
    while lines and not lines[0][1].strip():
        del lines[0]
    if not lines:
        raise ConversionError("The PSS/E RAW file is empty")
    if lines[0][1].lstrip().startswith(("{", "[")):
        raise ConversionError("This looks like a RAWX (JSON) file; only RAW text files can be read")
    fields, comment = split_record(lines[0][1])
    head = _Record(lines[0][0], "case identification", fields)
    if not fields or not all(value is None or _is_number(value) for value in fields[:3]):
        raise head.error("expected IC, SBASE, REV, ...; this does not look like a PSS/E RAW file")
    version, named = head.integer(2), _VERSION_IN_COMMENT.search(comment)
    if version == 0:
        version = int(named[1]) if named else 33
        if not named:
            warn("The case does not state its RAW version; it is read as version 33.")
    if version not in VERSIONS:
        raise ConversionError(f"PSS/E RAW version {version} is not supported; versions {VERSIONS[0]} to "
                              f"{VERSIONS[-1]} are")
    case = _Case(version, head.number(1, 100.0), head.number(5) or 60.0)
    if case.base <= 0:
        raise head.error("the system base SBASE must be positive")

    remaining = iter(lines[3:])                                 # two title lines follow the first

    def section(name):
        """Records up to the ``0`` that ends the section or the ``Q`` that ends the file."""
        nonlocal remaining
        records = []
        for number, line in remaining:
            fields, _ = split_record(line)
            if len(fields) == 1 and not isinstance(fields[0], _Quoted) and fields[0] in ("0", "Q", "q"):
                if fields[0] != "0":
                    remaining = iter(())
                break
            if fields:
                while fields and fields[-1] is None:
                    fields.pop()
                records.append(_Record(number, name, fields))
        return records

    buses = section("bus")
    if version >= 34 and (not buses or not _is_number(buses[0].fields[0])):         # system-wide data come first
        stated = _THRSHZ.search(" ".join(str(value) for record in buses for value in record.fields))
        if stated:
            case.threshold = _to_float(stated[1])
        buses = section("bus")
    for name in _section_names(version):
        case.sections[name] = buses if name == "bus" else section(name)
    return case


# --------------------------------------------------------------------------
# Conversion


class _Converter:
    def __init__(self, case):
        self.case, self.base, self.notes = case, case.base, Counter()
        self.branches = []

    def convert(self, base_kv):
        self._buses(base_kv)
        self._loads_and_shunts()
        self._branches()
        self._transformers()
        generators = np.vstack([dc_line_generators(self.bus, self._dc_lines()), self._generators()])
        self._left_out()
        for note, count in self.notes.items():
            warn(f"{note} ({count}).")
        return from_matrices(self.base, self.case.f_hz, self.bus, generators,
                             np.array(self.branches).reshape(-1, BRANCH_COLS), self.names)

    def records(self, section):
        return self.case.sections.get(section, [])

    def _groups(self, section, size):
        """Records that take several lines each; ``size`` may depend on the first of them."""
        records, start = self.records(section), 0
        while start < len(records):
            count = size(records[start]) if callable(size) else size
            if start + count > len(records):
                raise records[start].error(f"incomplete record; expected {count} lines")
            yield records[start:start + count]
            start += count

    def _at(self, record, i):
        """Row of the bus in field ``i``; a negative number marks the metered end."""
        number = abs(record.integer(i))
        if number not in self.row:
            raise record.error(f"bus {number} is not in the bus data")
        return self.row[number]

    def _pair(self, record):
        a, b = self._at(record, 0), self._at(record, 1)
        if a == b:
            raise record.error(f"it connects bus {abs(record.integer(0))} to itself")
        return a, b

    # ---- buses, loads and shunts ----------------------------------------------------

    def _buses(self, base_kv):
        old, records = self.case.version <= 30, self.records("bus")         # version 30 has shunts GL, BL here
        if not records:
            raise ConversionError("The PSS/E case has no bus data")
        self.row, self.names, self.bus = {}, [], np.zeros((len(records), BUS_COLS))
        for i, record in enumerate(records):
            number = record.integer(0)
            if number <= 0 or number in self.row:
                raise record.error(f"bus number {number} is {'used twice' if number in self.row else 'not positive'}")
            kv = record.number(2) or base_kv
            if not kv:
                raise record.error(f"bus {number} has no base voltage; give one with base_kv (--base-kv)")
            self.row[number] = i
            self.names.append(" ".join(record.text(1, str(number)).split()))
            self.bus[i, [BUS_I, BUS_TYPE, VM, VA, BASE_KV]] = (
                number, record.integer(3, 1), record.number(8 if old else 7, 1.0), record.number(9 if old else 8), kv)
            if old:
                self.bus[i, [GS, BS]] = record.number(4), record.number(5)
        repeated = {name for name, count in Counter(self.names).items() if count > 1}
        self.names = [f"{name} ({number})" if name in repeated else name for name, number in zip(self.names, self.row)]

    def _loads_and_shunts(self):
        self.dispersed = []
        for record in self.records("load"):
            i = self._at(record, 0)
            if record.integer(2, 1) != 1:
                continue
            p, q, p_current, q_current, p_admittance, q_admittance = (record.number(k) for k in range(5, 11))
            self.bus[i, [PD, QD]] += p + p_current + p_admittance, q + q_current - q_admittance
            if any((p_current, q_current, p_admittance, q_admittance)):
                self.notes["Voltage-dependent loads are held at their nominal power, because 3PHUPFFM has only "
                           "constant-power loads"] += 1
            if self.case.version >= 34 and _is_number(record.text(16, "0")) and record.number(16) == 1:
                self.dispersed.append((record.integer(0), record.number(14), record.number(15), np.nan))
        for record in self.records("fixed_shunt"):
            if record.integer(2, 1) == 1:
                self.bus[self._at(record, 0), [GS, BS]] += record.number(3), record.number(4)
        version = self.case.version
        mode, status, initial = (2, 4, 11) if version >= 35 else (1, 3, 9) if version >= 32 else (1, None, 7)
        for record in self.records("switched_shunt"):
            i = self._at(record, 0)
            if status is None or record.integer(status, 1) == 1:
                self.bus[i, BS] += record.number(initial)
                self.notes["Switched shunts keep their initial susceptance"] += record.integer(mode, 1) != 0

    # ---- branches -------------------------------------------------------------------

    def _add_branch(self, a, b, z, charging=0.0, rating=0.0, ratio=1.0, shift=0.0, on=True):
        row = np.zeros(BRANCH_COLS)
        row[[F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, TAP, SHIFT, BR_STATUS]] = (
            self.bus[a, BUS_I], self.bus[b, BUS_I], z.real, z.imag, charging, rating, ratio, shift, on)
        self.branches.append(row)

    def _branches(self):
        for record in self.records("branch"):
            a, b = self._pair(record.need(5))
            z = complex(record.number(3), record.number(4))
            # From version 34 on a name and twelve ratings stand here; some writers keep the old layout.
            named = self.case.version >= 34 and not (
                len(record.fields) < 26 and _is_number(record.fields[6] if len(record.fields) > 6 else None))
            rating, end = (7, 19) if named else (6, 9)
            on = record.integer(end + 4, 1) == 1
            if z.real == 0 and abs(z.imag) <= self.case.threshold or abs(z) < _SMALLEST_IMPEDANCE:
                self.notes["Branches with (almost) no impedance are ideal switches"] += 1
                z = 0j
            self._add_branch(a, b, z, record.number(5), record.number(rating), on=on)
            for i, at in ((a, end), (b, end + 2)) if on else ():
                self.bus[i, [GS, BS]] += record.number(at) * self.base, record.number(at + 1) * self.base
        for record in self.records("switching_device"):
            named = len(record.fields) > 3 and isinstance(record.fields[3], _Quoted)
            self._add_branch(*self._pair(record), 0j, on=record.integer(5 if named else 16, 1) == 1)

    def _transformers(self):
        for head, impedance, *windings in self._groups("transformer", lambda record: 5 if record.integer(2) else 4):
            at = [self._at(head, k) for k in range(len(windings))]
            if len(set(at)) < len(at):
                raise head.error("it connects a bus to itself")
            codes = [head.integer(k, 1) for k in (4, 5, 6)]
            for k, valid in enumerate((3, 3, 2)):
                if not 1 <= codes[k] <= valid:
                    self.notes["Transformer codes CW, CZ or CM that are out of range are read as 1"] += 1
                    codes[k] = 1
            ratio, nominal, shift, rating = zip(*(
                self._winding(record, codes[0], self.bus[i, BASE_KV], side < 1 or len(at) == 3)
                for side, (record, i) in enumerate(zip(windings, at))))
            z = [self._impedance(impedance, 3 * k, codes[1], nominal[k] / self.bus[at[k], BASE_KV])
                 for k in range(3 if len(at) == 3 else 1)]
            status = head.integer(11, 1)
            if status:                                       # magnetising admittance, at the first bus
                self.bus[at[0], [GS, BS]] += self._magnetising(head, impedance, codes[2],
                                                               self.bus[at[0], BASE_KV] / nominal[0])
            if len(at) == 2:
                self._add_branch(*at, z[0] * ratio[1] ** 2, rating=rating[0], ratio=ratio[0] / ratio[1],
                                 shift=shift[0], on=status in (1, 3))
                continue
            # The star bus has the voltage of the first winding; a status of 2, 3 or 4 opens one winding.
            star = np.zeros(BUS_COLS)
            star[[BUS_I, BUS_TYPE, VM, VA, BASE_KV]] = (self.bus[:, BUS_I].max() + 1, PQ if status else NONE,
                                                        *self.bus[at[0], [VM, VA, BASE_KV]])
            star[VA] -= shift[0]
            self.bus = np.vstack([self.bus, star])
            self.names.append(f"{head.text(10) or 'transformer ' + '-'.join(self.names[i] for i in at)}:star")
            z12, z23, z31 = z
            for k, leg in enumerate(((z12 + z31 - z23) / 2, (z12 + z23 - z31) / 2, (z23 + z31 - z12) / 2)):
                self._add_branch(at[k], len(self.bus) - 1, leg, rating=rating[k], ratio=ratio[k], shift=shift[k],
                                 on=status != 0 and {2: 1, 3: 2, 4: 0}.get(status) != k)

    def _winding(self, record, code, base_kv, has_controls):
        """Ratio in pu of the bus voltage, nominal voltage in kV, phase angle and rating."""
        nominal = record.number(1) or base_kv
        ratio = record.number(0) or (base_kv if code == 2 else 1.0)
        if ratio < 0:
            raise record.error("the winding voltage WINDV must be positive")
        ratio *= {1: 1.0, 2: 1 / base_kv, 3: nominal / base_kv}[code]
        if not has_controls:                                 # second winding of a two-winding unit
            return ratio, nominal, 0.0, 0.0
        control, table = (6, 13) if self.case.version < 34 else (15, 22 if self.case.version == 34 else 23)
        self.notes["Transformers with automatic control keep their saved taps and angles"] += record.integer(control) > 0
        self.notes["Transformer impedance correction tables are not applied"] += record.integer(table) > 0
        return ratio, nominal, record.number(2), record.number(3)

    def _impedance(self, record, i, code, per_bus_voltage):
        """Impedance between two windings in pu of the system base and the bus voltage."""
        r, x, size = record.number(i), record.number(i + 1), record.number(i + 2, self.base)
        if code == 1:
            return complex(r, x)
        if size <= 0:
            raise record.error("the winding base SBASE must be positive")
        if code == 3:                                        # load loss in W and magnitude in pu
            r = r / 1e6 / size
            x = math.copysign(math.sqrt(max(x * x - r * r, 0.0)), x)
        return complex(r, x) * self.base / size * per_bus_voltage**2

    def _magnetising(self, head, impedance, code, per_winding_voltage):
        """Magnetising conductance and susceptance in MW and Mvar at the bus voltage."""
        g, b = head.number(7), head.number(8)
        if code == 1:
            return g * self.base, b * self.base
        loss = g / 1e6                                       # no-load loss in W, exciting current in pu
        apparent = b * (impedance.number(2) or self.base) * per_winding_voltage**2
        return loss, -math.sqrt(max(apparent**2 - loss**2, 0.0))

    # ---- generators and DC lines ----------------------------------------------------

    def _generators(self):
        rows, shifted = [], self.case.version >= 35          # version 35 inserts a field after IREG
        for record in self.records("generator"):
            i = self._at(record, 0)
            if record.integer(14 + shifted, 1) != 1 or self.bus[i, BUS_TYPE] == NONE:
                continue
            setpoint, remote = record.number(6, 1.0), abs(record.integer(7))
            if remote not in (0, record.integer(0)) and self.bus[i, BUS_TYPE] == PV:
                self.notes["Generators that regulate a remote bus hold their own bus at its saved voltage"] += 1
                setpoint = self.bus[i, VM]
            rows.append((record.integer(0), record.number(2), record.number(3), setpoint,
                         record.number(16 + shifted, 9999.0)))
        swing = np.flatnonzero(self.bus[:, BUS_TYPE] == REF)
        if not len(swing) and rows:
            number = max(rows, key=lambda row: row[4] if row[4] < 9999 else row[1])[0]
            self.bus[self.row[number], BUS_TYPE] = REF
            warn(f"The case has no swing bus, so bus {self.names[self.row[number]]} with the largest generator is "
                 "the reference.")
        for i in swing:
            if self.bus[i, BUS_I] not in {row[0] for row in rows}:
                warn(f"Swing bus {self.names[i]} has no generator in service; it holds its saved voltage.")
                rows.append((self.bus[i, BUS_I], 0.0, 0.0, self.bus[i, VM], 0.0))
        rows = [row[:4] for row in rows] + self.dispersed
        generators = np.zeros((len(rows), GEN_COLS))
        generators[:, GEN_STATUS] = 1
        if rows:
            generators[:, [GEN_BUS, PG, QG, VG]] = rows
        # Where setpoints differ PSS/E's first unit wins, but the matrices follow the last one.
        return generators[::-1]

    def _dc_lines(self):
        """DC lines with their scheduled power and estimated losses; the file has no DC solution."""
        lines = []
        for head, rectifier, inverter in self._groups("two_terminal_DC", 3):
            mode, setting, volts = head.integer(1), head.number(3), head.number(4)
            if mode not in (1, 2):
                continue
            if volts <= 0:
                raise head.error("the scheduled DC voltage VSCHD must be positive")
            power = abs(setting) * (1 if mode == 1 else volts / 1000)
            loss = (power / volts) ** 2 * head.number(2)
            # A negative setting schedules the power at the inverter.
            lines.append((rectifier, inverter, *((power + loss, power) if setting < 0 else (power, power - loss))))
        for head, *ends in self._groups("VSC_DC", 3):
            if head.integer(1, 1) == 0:
                continue
            kinds = [end.integer(1) for end in ends]
            if sorted(kinds) != [1, 2]:
                raise head.error("one converter must control the DC voltage and one the power (TYPE 1 and 2)")
            volt, power = ends[kinds.index(1)], ends[kinds.index(2)]
            volts, setting = volt.number(3), power.number(3)
            if volts <= 0:
                raise volt.error("the scheduled DC voltage DCSET must be positive")
            amps = 1000 * abs(setting) / volts
            loss = (amps / 1000) ** 2 * head.number(2) + sum(
                max(end.number(5) + end.number(6) * amps, end.number(7)) / 1000 for end in ends)
            # A positive setting feeds the AC system at the converter that controls the power.
            lines.append((volt, power, setting + loss, setting) if setting > 0
                         else (power, volt, -setting, -setting - loss))
        found = []
        for a, b, p_in, p_out in lines:
            i, j = self._at(a, 0), self._at(b, 0)
            if NONE not in self.bus[[i, j], BUS_TYPE]:
                found.append((*self.bus[[i, j], BUS_I], p_in, p_out, *self.bus[[i, j], VM]))
        return found

    # ---- what is left out -----------------------------------------------------------

    def _left_out(self):
        names = [name.replace("_", " ") for name in ("multi_terminal_DC", "FACTS", "GNE", "induction_machine")
                 if self.records(name)]
        if names:
            warn(f"The case has {listing(names)} data. This equipment is left out, so the converted network differs "
                 "from the case.")
        self.notes = +self.notes                             # drop the notes that never applied

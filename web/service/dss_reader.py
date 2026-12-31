"""Read an OpenDSS circuit without the OpenDSS engine, which would run what a visitor sends.

The script is read, never executed: only statements that define a circuit are understood, and
whatever this file cannot represent is an error or a warning, not a guess. The properties, defaults
and formulas are those of OpenDSS, and the result is what the converter of 3PHUPFFM
(networks/converter/opendss.py) builds with OpenDSS itself. One thing differs: there is no OpenDSS
solution here, so regulators and capacitor banks are settled with the solver of 3PHUPFFM, by the
rule that OpenDSS uses.

Nodes 1 to 3 of a bus are its phases, node 0 is ground and node 4 is its own neutral.
"""

from collections import Counter, deque
import math
from pathlib import Path
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse, special
from scipy.sparse.csgraph import connected_components

from networks.converter.builder import FLOATING_STAR_OHM, Builder, ConversionError, kron_reduce, listing, warn
from threephupffm.data import ControlState
from threephupffm.physics import cci_solve
from threephupffm.smartds import load_smartds

SQRT3 = math.sqrt(3)
METRES = {"no": 1000.0, "mi": 1609.344, "kf": 304.8, "km": 1000.0, "m": 1.0, "me": 1.0, "ft": 0.3048, "in": 0.0254,
          "cm": 0.01, "mm": 0.001}                                                   # by the first two letters
DEFAULT_BASES = (0.208, 0.48, 12.47, 24.9, 34.5, 115.0, 230.0)
CURVE_POINTS = 8                      # the most a Q(V) curve can have in 3PHUPFFM
MAX_CONTROL_PASSES = 200
LEFT_OUT = ("Only volt-var control at the inverter's own bus, with a curve in terms of the inverter's full rating "
            "(RefReactivePower=VARMAX), can be converted; these inverters keep the power given in the script")

# The properties of each class in the order of OpenDSS, which gives values without a name their meaning
# and settles what an abbreviated name stands for.
WIRE = "rdc rac runits gmrac gmrunits radius radunits normamps emergamps diam seasons ratings capradius like"
PROPERTIES = {kind: names.split() for kind, names in {
    "line": "bus1 bus2 linecode length phases r1 x1 r0 x0 c1 c0 rmatrix xmatrix cmatrix switch rg xg rho geometry units "
            "spacing wires earthmodel cncables tscables b1 b0 seasons ratings linetype normamps emergamps faultrate "
            "pctperm repair basefreq enabled like",
    "linecode": "nphases r1 x1 r0 x0 c1 c0 units rmatrix xmatrix cmatrix basefreq normamps emergamps faultrate pctperm "
                "repair kron rg xg rho neutral b1 b0 seasons ratings linetype like",
    "cndata": "k diastrand gmrstrand rstrand epsr inslayer diains diacable " + WIRE + " semiconlayer",
    "tsdata": "diashield tapelayer tapelap epsr inslayer diains diacable " + WIRE,
    "linegeometry": "nconds nphases cond wire x h units normamps emergamps reduce spacing wires cncable tscable cncables "
                    "tscables seasons ratings linetype like",
    "linespacing": "nconds nphases x h units like",
    "wiredata": WIRE,
    "transformer": "phases windings wdg bus conn kv kva tap %r rneut xneut buses conns kvs kvas taps xhl xht xlt "
                   "xscarray thermal n m flrise hsrise %loadloss %noloadloss normhkva emerghkva sub maxtap mintap "
                   "numtaps subname %imag ppm_antifloat %rs bank xfmrcode xrconst x12 x13 x23 leadlag wdgcurrents core "
                   "rdcohms seasons ratings normamps emergamps faultrate pctperm repair basefreq enabled like",
    "xfmrcode": "phases windings wdg conn kv kva tap %r rneut xneut conns kvs kvas taps xhl xht xlt xscarray thermal n m "
                "flrise hsrise %loadloss %noloadloss normhkva emerghkva maxtap mintap numtaps %imag ppm_antifloat %rs "
                "x12 x13 x23 rdcohms seasons ratings like",
    "load": "phases bus1 kv kw pf model yearly daily duty growth conn kvar rneut xneut status class vminpu vmaxpu "
            "vminnorm vminemerg xfkva allocationfactor kva %mean %stddev cvrwatts cvrvars kwh kwhdays cfactor cvrcurve "
            "numcust zipv %seriesrl relweight vlowpu puxharm xrharm spectrum basefreq enabled like",
    "capacitor": "bus1 bus2 phases kvar kv conn cmatrix cuf r xl harm numsteps states normamps emergamps faultrate "
                 "pctperm repair basefreq enabled like",
    "reactor": "bus1 bus2 phases kvar kv conn rmatrix xmatrix parallel r x rp z1 z2 z0 z rcurve lcurve lmh normamps "
               "emergamps faultrate pctperm repair basefreq enabled like",
    "generator": "phases bus1 kv kw pf kvar model vminpu vmaxpu yearly daily duty dispmode dispvalue conn status class "
                 "vpu maxkvar minkvar pvfactor forceon kva mva xd xdp xdpp h d usermodel userdata shaftmodel shaftdata "
                 "dutystart debugtrace balanced xrdp usefuel fuelkwh %fuel %reserve refuel dynamiceq dynout spectrum "
                 "basefreq enabled like",
    "pvsystem": "phases bus1 kv irradiance pmpp %pmpp temperature pf conn kvar kva %cutin %cutout effcurve p-tcurve %r "
                "%x model vminpu vmaxpu balanced limitcurrent yearly daily duty tyearly tdaily tduty class usermodel "
                "userdata debugtrace varfollowinverter dutystart wattpriority pfpriority %pminnovars %pminkvarmax "
                "kvarmax kvarmaxabs kvdc kp pitol safevoltage safemode dynamiceq dynout controlmode amplimit "
                "amplimitgain spectrum basefreq enabled like",
    "storage": "phases bus1 kv conn kw kvar pf kva %cutin %cutout effcurve varfollowinverter kvarmax kvarmaxabs "
               "wattpriority pfpriority %pminnovars %pminkvarmax kwrated %kwrated kwhrated kwhstored %stored %reserve "
               "state %discharge %charge %effcharge %effdischarge %idlingkw %idlingkvar %r %x model vminpu vmaxpu "
               "balanced limitcurrent yearly daily duty dispmode dischargetrigger chargetrigger timechargetrig class "
               "dynadll dynadata usermodel userdata debugtrace kvdc kp pitol safevoltage safemode dynamiceq dynout "
               "controlmode amplimit amplimitgain spectrum basefreq enabled like",
    "regcontrol": "transformer winding vreg band ptratio ctprim r x bus delay reversible revvreg revband revr revx "
                  "tapdelay debugtrace maxtapchange inversetime tapwinding vlimit ptphase revthreshold revdelay "
                  "revneutral eventlog remoteptratio tapnum reset ldc_z rev_z cogen basefreq enabled like",
    "capcontrol": "element terminal capacitor type ptratio ctratio onsetting offsetting delay voltoverride vmax vmin "
                  "delayoff deadtime ctphase ptphase vbus eventlog usermodel userdata pctminkvar reset controlsignal "
                  "basefreq enabled like",
    "invcontrol": "derlist mode combimode vvc_curve1 hysteresis_offset voltage_curvex_ref avgwindowlen voltwatt_curve "
                  "dbvmin dbvmax argralowv argrahiv dynreacavgwindowlen deltaq_factor voltagechangetolerance "
                  "varchangetolerance voltwattyaxis rateofchangemode lpftau risefalllimit deltap_factor eventlog "
                  "refreactivepower activepchangetolerance monvoltagecalc monbus monbusesvbase voltwattch_curve "
                  "wattpf_curve wattvar_curve vv_refreactivepower pvsystemlist vsetpoint controlmodel basefreq enabled "
                  "like",
    "xycurve": "npts points yarray xarray csvfile sngfile dblfile x y xshift yshift xscale yscale like",
    "vsource": "bus1 basekv pu angle frequency phases mvasc3 mvasc1 x1r1 x0r0 isc3 isc1 r1 x1 r0 x0 scantype sequence "
               "bus2 z1 z0 z2 puz1 puz0 puz2 basemva yearly daily duty model puzideal spectrum basefreq enabled like",
    "swtcontrol": "switchedobj switchedterm action lock delay normal state reset basefreq enabled like",
}.items()}
CONVERTED = {"vsource", "line", "transformer", "load", "generator", "pvsystem", "storage", "capacitor", "reactor"}
# Classes that describe the course of time, protection or measurement; none is part of a snapshot.
WITHOUT_EFFECT = {"loadshape", "growthshape", "priceshape", "tshape", "spectrum", "tcc_curve", "fuse", "relay",
                  "recloser", "monitor", "energymeter", "sensor", "storagecontroller", "gendispatcher", "expcontrol",
                  "dynamicexp"}
CABLES = {"wire": "wiredata", "cncable": "cndata", "tscable": "tsdata"}     # and their plurals, which fill a list
PER_UNIT_LENGTH = ("r1", "x1", "r0", "x0", "c1", "c0", "b1", "b0", "rmatrix", "xmatrix", "cmatrix")
# The commands of OpenDSS in its order, for abbreviations. Those that neither define the circuit nor
# change it (they solve, report, plot or set up OpenDSS itself) are passed over.
COMMANDS = """new edit more m ~ select save show solve enable disable plot reset compile set dump open close // redirect help
quit ? next panel sample clear about calcvoltagebases setkvbase buildy get init export fileedit voltages currents powers
seqvoltages seqcurrents seqpowers losses phaselosses cktlosses allocateloads formedit totals capacity classes userclasses
zsc zsc10 zscrefresh ysc puvoltages varvalues varnames buscoords makebuslist makeposseq reduce interpolate alignfile top
rotate vdiff summary distribute di_plot comparecases yearlycurves cd visualize closedi doscmd estimate reconductor
_initsnap _solvenocontrol _samplecontrols _docontrolactions _showcontrolqueue _solvedirect _solvepflow addbusmarker uuids
setloadandgenkv cvrtloadshapes nodediff rephase setbusxy updatestorage obfuscate latlongcoords batchedit pstcalc variable
reprocessbuses clearbusmarkers relcalc var cleanup finishtimestep nodelist newactor wait remove calcincmatrix
calcincmatrix_o tear_circuit connect disconnect refine_buslevels calclaplacian exportoverloads exportvviolations allpceatbus
allpdeatbus totalpowers comhelp giscoords clearall abort clone exit""".split()
CHANGING = {"allocateloads", "makeposseq", "reduce", "rotate", "distribute", "estimate", "reconductor", "rephase",
            "setloadandgenkv", "remove", "tear_circuit", "connect", "clone"}


# ---- values -------------------------------------------------------------------------

_TOKEN = re.compile(r"""[\s,]*(?:"(?P<a>[^"]*)(?:"|$)|'(?P<b>[^']*)(?:'|$)|\((?P<c>[^)]*)(?:\)|$)|\[(?P<d>[^\]]*)(?:\]|$)"""
                    r"""|\{(?P<e>[^}]*)(?:\}|$)|(?P<bare>=?(?:(?!//)[^\s,=!])+))\s*(?P<named>=)?""")
_BINARY = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a / b,
           "^": lambda a, b: a ** b, "atan2": lambda a, b: math.degrees(math.atan2(a, b))}
_UNARY = {"sqrt": math.sqrt, "sqr": lambda a: a * a, "ln": math.log, "log10": math.log10, "exp": math.exp,
          "inv": lambda a: 1 / a, "sin": lambda a: math.sin(math.radians(a)), "cos": lambda a: math.cos(math.radians(a)),
          "tan": lambda a: math.tan(math.radians(a)), "asin": lambda a: math.degrees(math.asin(a)),
          "acos": lambda a: math.degrees(math.acos(a)), "atan": lambda a: math.degrees(math.atan(a))}


class _Text(str):
    """A value, with whether it stood in quotes or brackets."""
    quoted = False


def _tokens(text):
    """[(name or None, value)] of a statement or of a list in brackets, up to a comment."""
    found, name, at = [], None, 0
    while match := _TOKEN.match(text, at):
        at = match.end()
        value = _Text(next(part for part in match.group("a", "b", "c", "d", "e", "bare") if part is not None).strip())
        value.quoted = match["bare"] is None
        if match["named"] and name is None:
            name = value.lower()
            continue
        found.append((name, value))
        name = None
    return found


def _items(value):
    return [item for _, item in _tokens(value)]


def _number(value):
    """A number, or the result of the reverse Polish arithmetic that OpenDSS accepts in brackets."""
    try:
        return float(value)
    except ValueError:
        pass
    stack = []
    try:
        for word in value.replace(",", " ").lower().split():
            if word in _BINARY:
                b, a = stack.pop(), stack.pop()
                stack.append(_BINARY[word](a, b))
            elif word in _UNARY:
                stack.append(_UNARY[word](stack.pop()))
            elif word == "pi":
                stack.append(math.pi)
            elif word == "swap":
                stack[-1], stack[-2] = stack[-2], stack[-1]
            else:
                stack.append(float(word))
        return stack[-1]
    except (ArithmeticError, IndexError, ValueError):
        raise ValueError(f"{str(value)!r} is not a number") from None


def _numbers(value):
    if re.match(r"\s*(file|sngfile|dblfile)\s*=", value, re.I):
        raise ValueError("lists in separate files cannot be read")
    return [_number(item) for item in _items(value.replace("|", " "))]


def _matrix(value, size):
    """A symmetric matrix, given in full or as its lower triangle with rows separated by ``|``."""
    matrix = np.zeros((size, size))
    for i, row in enumerate(value.split("|")[:size]):
        for j, entry in enumerate(_numbers(row)[:size]):
            matrix[i, j] = matrix[j, i] = entry
    return matrix


def _yes(value):
    return value.strip().lower()[:1] in ("y", "t", "1")


def _is_delta(value):
    return value.strip().lower()[:1] == "d" or value.strip().lower() == "ll"


def _metres(value):
    unit = value.strip().lower()[:2]
    if unit not in METRES:
        raise ValueError(f"unknown unit {str(value)!r}")
    return unit


def _terminal(text, phases, conductors):
    """(bus, nodes) of a terminal; nodes that are not given are 1, 2, ... and then ground."""
    bus, *nodes = text.strip().lower().split(".")
    try:
        nodes = [int(node) for node in nodes if node][:conductors]
    except ValueError:
        raise ValueError(f"{str(text)!r} is not a bus") from None
    return bus, nodes + [k + 1 if k < phases else 0 for k in range(len(nodes), conductors)]


# ---- the script ---------------------------------------------------------------------


class _Element:
    """One object of the script: what was assigned to it, in order."""

    def __init__(self, kind, name):
        self.kind, self.name = kind, name
        self.given = []                                    # (property, value)
        self.open = set()                                  # (terminal, conductor); conductor 0 is all of them

    def __str__(self):
        return f"{self.kind.capitalize()}.{self.name}"

    def get(self, name, default=""):
        """The last value of a property."""
        return next((value for key, value in reversed(self.given) if key == name), default)

    def number(self, name, default):
        value = self.get(name, None)
        return default if value is None else _number(value)

    @property
    def enabled(self):
        return _yes(self.get("enabled", "yes"))


def plain(name):
    """A file name without what the upload may have taken out of it."""
    return re.sub(r"[^\w.-]", "", name).lower()


class _Script:
    """The objects and options that a script and the files it refers to define."""

    def __init__(self, path, folder):
        self.root, self.folder = path.parent, folder       # no file outside `folder` is read
        self.elements = {}                                 # class: {lower-case name: element}
        self.options = {"defaultbasefrequency": 60.0}
        self.circuit = self.active = None
        self.xy, self.bus_kv, self.variables, self.ignored_shapes = {}, {}, {}, False
        self.files, self.reading = None, []                # all files, and those being read
        self.missing = []                                  # files that the script reads and that are not there
        try:
            self.read(path)
        except ConversionError:
            if not self.missing:                           # else that is the likely reason
                raise
        if self.missing:
            several = len(self.missing) > 1
            raise ConversionError(f"{path.name} also reads {listing(self.missing)}, which {'are' if several else 'is'} not "
                                  f"among the files. Import {'them' if several else 'it'} together with the script, or "
                                  "all as a .zip")
        if not self.xy:                                    # often named only in a script that runs the model
            maps = [entry for entry in self.root.rglob("*") if re.search(r"bus_?(coord|xy)", entry.name, re.I)]
            if len(maps) == 1:
                self.coordinates(maps[0])
        if self.circuit is None:
            raise ConversionError(f"{path.name}: the script defines no circuit. If it belongs to a model of several "
                                  "files, start from the one with \"New Circuit\"")

    def of(self, kind):
        """The enabled elements of a class."""
        return [element for element in self.elements.get(kind, {}).values() if element.enabled]

    def find(self, kind, name, user):
        element = self.elements.get(kind, {}).get(name.strip().lower())
        if element is None:
            raise ConversionError(f"{user} refers to {kind} {str(name)!r}, which the script does not define")
        return element

    # ---- files and statements -------------------------------------------------------

    def locate(self, name, folder):
        """A file named in the script. Scripts come from systems that ignore case, and the files may
        have been put in one folder, so the name alone is enough if only one file has it."""
        parts = [part for part in re.split(r"[\\/]+", name.strip()) if part not in ("", ".")]
        at = folder
        for part in parts:
            match = at.parent if part == ".." else next(
                (entry for entry in (at.iterdir() if at.is_dir() else ()) if entry.name.lower() == part.lower()), None)
            if match is None or not match.is_relative_to(self.folder):
                break
            at = match
        else:
            if at.is_file():
                return at
        if self.files is None:
            self.files = [entry for entry in self.root.rglob("*") if entry.is_file()]
        same = [entry for entry in self.files if parts and plain(entry.name) == plain(parts[-1])
                and entry not in self.reading]
        if len(same) > 1:
            raise ConversionError(f"The script reads {name.strip()!r}, and several files have that name. Import the folder "
                                  "as a .zip, which keeps them apart")
        return same[0] if same else None

    def read(self, path):
        if path in self.reading:
            raise ConversionError(f"{path.name}: the files refer to one another without end")
        self.reading.append(path)
        within = False
        text = path.read_bytes().decode("utf-8-sig", "replace")
        for number, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if within or line.startswith("/*"):
                within = "*/" not in line
                continue
            if not line or line.startswith(("!", "//")):
                continue
            try:
                self.statement(line, path)
            except (ValueError, ArithmeticError, IndexError) as exc:
                if isinstance(exc, ConversionError) and getattr(exc, "placed", False):
                    raise
                error = ConversionError(f"{path.name}, line {number}: {exc}")
                error.placed = True
                raise error from exc
        self.reading.pop()

    def statement(self, line, path):
        if line[0] == "~":
            line = "more " + line[1:]
        elif line[0] == "?":
            return
        word = re.match(r"[^\s=,]+", line)
        verb, rest = word[0].lower(), line[word.end():]
        verb = verb if verb in COMMANDS else next((name for name in COMMANDS if name.startswith(verb)), verb)
        if re.match(r"\s*=", rest):                        # Class.name.property=value
            kind, name, prop = (word[0].split(".", 1) + [""])[:2] + [""] if word[0].count(".") < 2 else (
                word[0].split(".", 1)[0], *word[0].split(".", 1)[1].rsplit(".", 1))
            if not prop:
                raise ValueError(f"cannot tell what {word[0]!r} is")
            return self.assign(self.element(f"{kind}.{name}"), _tokens(f"{prop}{rest}"))
        words = [(name, self.replaced(value)) for name, value in _tokens(rest)]
        if verb in ("new", "edit"):
            return self.edit(words, create=verb == "new")
        if verb in ("more", "m"):
            if self.active is None:
                raise ValueError("there is nothing to continue")
            return self.assign(self.active, words)
        if verb == "set":
            return self.set(words)
        if verb in ("redirect", "compile", "buscoords"):
            file = self.locate(words[0][1], path.parent)
            if file is not None:
                return self.read(file) if verb != "buscoords" else self.coordinates(file)
            if verb == "buscoords":
                return warn(f"The bus coordinates ({words[0][1].strip()}) are not among the files.")
            name = re.split(r"[\\/]", words[0][1].strip())[-1]
            return None if name in self.missing else self.missing.append(name)
        if verb in ("clear", "clearall"):
            self.elements, self.circuit, self.active, self.xy, self.bus_kv = {}, None, None, {}, {}
            return
        if verb in ("open", "close"):
            element, terminal, conductor = self.element(words[0][1]), *(
                int(_number(value)) for _, value in (words[1:] + [(None, "1"), (None, "0")][len(words) - 1:])[:2])
            if element.kind != "line":
                raise ValueError(f"only lines can be opened, not {element}")
            if verb == "open":
                element.open.add((terminal, conductor))
            else:
                element.open = {end for end in element.open if end[0] != terminal or conductor not in (0, end[1])}
            return
        if verb in ("enable", "disable"):
            return self.element(words[0][1]).given.append(("enabled", "yes" if verb == "enable" else "no"))
        if verb == "batchedit":
            kind, _, pattern = words[0][1].partition(".")
            for name, element in self.elements.get(kind.lower(), {}).items():
                if re.search(pattern, name, re.I):
                    self.assign(element, words[1:])
            return
        if verb == "setkvbase":
            given = self.named(words, ("bus", "kvll", "kvln"))
            self.bus_kv[given["bus"].lower()] = _number(given["kvll"]) if "kvll" in given else _number(given["kvln"]) * SQRT3
            return
        if verb == "setbusxy":
            given = self.named(words, ("bus", "x", "y"))
            self.xy[given["bus"].lower()] = _number(given["x"]), _number(given["y"])
            return
        if verb == "var":
            for name, value in words:
                try:                                       # arithmetic is worked out here
                    self.variables[name] = repr(_number(value)) if value.quoted else str(value)
                except ValueError:
                    self.variables[name] = str(value)
            return
        if verb not in COMMANDS or verb in CHANGING:
            raise ValueError(f"the command {word[0]!r} is not supported here")

    @staticmethod
    def named(words, order):
        return {name or order[k]: value for k, (name, value) in enumerate(words)}

    def replaced(self, value):
        """The value with the script's variables (@name) put in."""
        if "@" not in value or not self.variables:
            return value
        text = _Text(re.sub(r"@[^\s.,^)\]}|]+", lambda name: self.variables.get(name[0].lower(), name[0]), value))
        text.quoted = value.quoted
        return text

    def coordinates(self, path):
        for line in path.read_bytes().decode("utf-8-sig", "replace").splitlines():
            fields = _items(line)
            try:
                self.xy[fields[0].lower()] = float(fields[1]), float(fields[2])
            except (IndexError, ValueError):               # a heading or an empty line
                continue

    # ---- objects and options --------------------------------------------------------

    def element(self, text):
        kind, _, name = text.strip().partition(".")
        kind = kind.lower()
        found = self.elements.get("vsource" if kind == "circuit" else kind, {}).get(
            "source" if kind == "circuit" else name.lower())
        if found is None:
            raise ValueError(f"{str(text)!r} is not defined")
        return found

    def edit(self, words, create):
        if not words or words[0][0] not in (None, "object"):
            raise ValueError("expected Class.name")
        if not create:
            self.active = self.element(words[0][1])
            return self.assign(self.active, words[1:])
        kind, _, name = words[0][1].partition(".")
        kind = {"tshape": "tshape", "tempshape": "tshape", "wire": "wiredata"}.get(kind.lower(), kind.lower())
        if kind == "circuit":
            if self.circuit is not None:
                raise ValueError("a second circuit without Clear")
            self.circuit, self.f_hz = str(name), self.options["defaultbasefrequency"]
            kind, name = "vsource", "source"
        elif self.circuit is None and kind in CONVERTED:
            raise ValueError("the circuit has to be defined first (New Circuit)")
        self.active = self.elements.setdefault(kind, {}).setdefault(name.lower(), _Element(kind, str(name)))
        if kind == "vsource" and name == "source" and not self.active.given:
            self.active.given.append(("bus1", _Text("sourcebus")))
        self.active.given.append(("created_hz", _Text(self.options["defaultbasefrequency"])))
        if kind == "line":
            self.active.given.append(("earthmodel", _Text(self.options.get("earthmodel", "deri"))))
        self.assign(self.active, words[1:])

    def assign(self, element, words):
        """Record the properties that one statement gives."""
        order = PROPERTIES.get(element.kind)
        if order is None:                                  # of a class that is not converted
            element.given.extend((name, value) for name, value in words if name in ("enabled", "useactual"))
            return
        position = 0
        for name, value in words:
            value = self.replaced(value)
            if name is None:
                if position >= len(order):
                    raise ValueError(f"too many values for {element}")
                name = order[position]
            elif name not in order:
                full = next((prop for prop in order if prop.startswith(name)), None)
                if full is None:
                    raise ValueError(f"{element} has no property {name!r}")
                name = full
            position = order.index(name) + 1
            if name == "like":
                other = self.find(element.kind, value, str(element))
                element.given.extend(item for item in other.given if item[0] not in ("bus", "buses", "bus1", "bus2",
                                                                                      "enabled"))
                if element.kind == "line":
                    element.given.append(("copied", ""))
            elif name in ("yearly", "daily", "duty") and element.kind == "load":
                shape = self.elements.get("loadshape", {}).get(value.lower())
                if shape is not None and _yes(shape.get("useactual", "no")):
                    self.ignored_shapes = True
            else:
                element.given.append((name, value))
        if element.kind == "vsource":
            element.given.append(("", ""))                 # the end of a statement

    def set(self, words):
        for name, value in words:
            if name is None:
                continue
            if name in ("defaultbasefrequency", "frequency", "loadmult", "genmult"):
                self.options[name] = _number(value)
                if name == "frequency":
                    self.f_hz = _number(value)
            elif name == "voltagebases":
                self.options[name] = _numbers(value)
            elif name in ("earthmodel", "controlmode"):
                self.options[name] = value.lower()
            elif name == "allocationfactors":
                for load in self.elements.get("load", {}).values():
                    load.given.append(("allocationfactor", value))
            elif name in ("year", "%growth") and _number(value):
                raise ValueError("load growth over years is not supported here")


# ---- objects, with the defaults and the order of assignment of OpenDSS ---------------


def _sequence(phases, positive, zero):
    return np.full((phases, phases), (zero - positive) / 3, complex) + np.eye(phases) * positive


class _Impedance:
    """Series impedance in ohm and capacitance in nF per unit length of a line or line code."""

    def __init__(self, base_hz):
        self.phases, self.base_hz, self.unit = 3, base_hz, "no"
        self.sequence = {"r1": .058, "x1": .1206, "r0": .1784, "x0": .4047, "c1": 3.4, "c0": 1.6}
        self.r = self.x = self.c = None                    # matrices; None while the sequence values hold
        self.rg, self.xg, self.rho, self.amps = .01805, .155081, 100.0, 400.0
        self.neutral, self.c_given, self.changed, self.label = 3, False, False, None

    def assign(self, name, value):
        """Take a property that lines and line codes share; return whether it was one."""
        if name in self.sequence or name in ("b1", "b0"):
            if name[0] == "b":                             # microsiemens
                self.sequence["c" + name[1]] = _number(value) / (2 * math.pi * self.base_hz) * 1000
            else:
                self.sequence[name] = _number(value)
            self.r = self.x = self.c = None
            self.changed = True
        elif name in ("rmatrix", "xmatrix", "cmatrix"):
            self.matrices()
            setattr(self, name[0], _matrix(value, self.phases))
        elif name in ("rg", "xg", "rho"):
            setattr(self, name, _number(value))
        elif name == "normamps":
            self.amps = _number(value)
        elif name == "basefreq":
            self.base_hz = _number(value)
        else:
            return False
        self.c_given |= name in ("c1", "c0", "b1", "b0", "cmatrix")
        return True

    def matrices(self):
        if self.r is None:
            s = self.sequence
            z = _sequence(self.phases, complex(s["r1"], s["x1"]), complex(s["r0"], s["x0"]))
            self.r, self.x, self.c = z.real, z.imag, _sequence(self.phases, s["c1"], s["c0"]).real

    def at(self, f_hz):
        """(z, y) per unit length at a frequency."""
        self.matrices()
        ratio = f_hz / self.base_hz
        earth = 0.5 * self.xg / math.log(658.5 * math.sqrt(self.rho / self.base_hz)) * math.log(ratio)
        z = self.r + self.rg * (ratio - 1) + 1j * (self.x - earth) * ratio
        return z, 2j * math.pi * f_hz * self.c * 1e-9


class _Winding(SimpleNamespace):
    def __init__(self):
        super().__init__(bus="", delta=False, kv=12.47, kva=1000.0, tap=1.0, r=0.2, rneut=-1.0, xneut=0.0,
                         max=1.1, min=0.9, steps=32)


class _Objects:
    """The meaning of the script's elements: OpenDSS applies properties in the order they are given."""

    def __init__(self, script):
        self.script, self.codes = script, {}

    def base_hz(self, element):
        return element.number("created_hz", 60.0)

    def cached(self, element, build):
        if element not in self.codes:
            self.codes[element] = build(element)
        return self.codes[element]

    # ---- lines ----------------------------------------------------------------------

    def line_code(self, element):
        code = _Impedance(self.base_hz(element))
        code.label = element.name
        for name, value in element.given:
            if name == "nphases":
                if int(_number(value)) != code.phases:
                    code.phases = code.neutral = int(_number(value))
                    code.r = code.x = code.c = None
            elif name == "units":
                code.unit = _metres(value)
            elif name == "neutral":
                code.neutral = int(_number(value))
            elif name == "kron":
                if not _yes(value) or code.r is None or not code.neutral:
                    continue
                keep = [k for k in range(code.phases) if k != code.neutral - 1]
                last = [k for k in range(code.phases) if k not in keep]
                z = code.r + 1j * code.x
                z = z[np.ix_(keep, keep)] - z[np.ix_(keep, last)] @ np.linalg.solve(z[np.ix_(last, last)],
                                                                                    z[np.ix_(last, keep)])
                # The neutral carries no charge of its own once it is grounded.
                code.phases, code.r, code.x, code.c = len(keep), z.real, z.imag, code.c[np.ix_(keep, keep)]
                code.neutral = 0
            else:
                code.assign(name, value)
        return code

    def line(self, element):
        """Phases, conductors, total impedance (ohm) and admittance (S), length and rating."""
        own, script = _Impedance(self.base_hz(element)), self.script
        length, unit, per, source, switch = 1.0, "no", "no", "own", False
        spacing, wires = None, []
        model, rho = "deri", None
        for name, value in element.given:
            if name in PER_UNIT_LENGTH:
                own.assign(name, value)
                source, own.label, unit, per = "own", None, "no", "no"
            elif own.assign(name, value):
                if name == "rho":
                    rho = own.rho
            elif name == "phases":
                if own.r is None:
                    own.phases = int(_number(value))
                elif int(_number(value)) != own.phases:
                    raise ConversionError(f"{element}: the number of phases differs from its line code or matrices")
            elif name == "length":
                length = _number(value)
            elif name == "units":
                unit = _metres(value)
                if source == "own" and per != "no" and unit != per:
                    raise ConversionError(f"{element}: its units change after its impedance is given")
                if source == "own":
                    per = unit
            elif name == "linecode":
                code = self.cached(script.find("linecode", value, element), self.line_code)
                own.phases, own.r, own.x, own.c, own.sequence = code.phases, code.r, code.x, code.c, dict(code.sequence)
                own.base_hz, own.rg, own.xg, own.rho, own.amps = code.base_hz, code.rg, code.xg, code.rho, code.amps
                own.changed, own.label, source, per = False, code.label, "code", code.unit
            elif name == "geometry":
                source, geometry = "geometry", script.find("linegeometry", value, element)
            elif name == "spacing":
                source, spacing = "geometry", script.find("linespacing", value, element)
                geometry = None
            elif name in ("wires", "cncables", "tscables"):
                wires.append((name, value))
            elif name == "earthmodel":
                model = value.lower()
            elif name == "switch" and _yes(value):
                own = _Impedance(own.base_hz)
                own.phases = self.count(element, "phases", 3)
                own.sequence = dict(r1=1.0, x1=1.0, r0=1.0, x0=1.0, c1=1.1, c0=1.0)
                own.changed, length, unit, per, source, switch = True, 0.001, "no", "no", "own", True
            elif name == "switch":
                switch = False
            elif name == "copied":                         # OpenDSS does not copy units
                unit = per = "no"
        if source == "geometry":
            z, y, amps, label = self.geometry(element, geometry, spacing, wires, model, rho)
            metres = length * (METRES[unit] if unit != "no" else 1.0)
            amps = amps if element.get("normamps", None) is None else own.amps
            return SimpleNamespace(phases=len(z), z=z * metres, y=y * metres, km=metres / 1000, amps=amps, switch=False,
                                   label=label)
        if own.r is None:
            s = own.sequence
            if own.changed and not own.c_given and unit != "no":     # the defaults are per 1000 ft
                s.update(c1=s["c1"] * METRES[unit] / METRES["kf"], c0=s["c0"] * METRES[unit] / METRES["kf"])
            if own.phases == 1:
                s.update(r0=s["r1"], x0=s["x1"], c0=s["c1"])
        z, y = own.at(script.f_hz)
        amount = length if "no" in (unit, per) else length * METRES[unit] / METRES[per]
        km = length * METRES[unit if unit != "no" else per] / 1000
        return SimpleNamespace(phases=own.phases, z=z * amount, y=y * amount, km=km, amps=own.amps, switch=switch,
                               label=own.label)

    @staticmethod
    def count(element, name, default):
        return int(element.number(name, default))

    def wire(self, element):
        """Resistances in ohm/m, GMR and radii in m."""
        rdc = rac = gmr = radius = cap = amps = None
        units = {}
        for name, value in element.given:
            if name in ("runits", "gmrunits", "radunits"):
                units[name] = METRES[_metres(value)] if _metres(value) != "no" else 1.0
                units.setdefault({"gmrunits": "radunits", "radunits": "gmrunits"}.get(name, name), units[name])
            elif name == "rdc":
                rdc = _number(value)
                rac = 1.02 * rdc if rac is None else rac
            elif name == "rac":
                rac = _number(value)
                rdc = rac / 1.02 if rdc is None else rdc
            elif name == "gmrac":
                gmr = _number(value)
                radius = gmr / 0.7788 if radius is None else radius
            elif name in ("radius", "diam"):
                radius = _number(value) / (2 if name == "diam" else 1)
                gmr = 0.7788 * radius if gmr is None else gmr
                cap = radius if cap is None else cap
            elif name == "capradius":
                cap = _number(value)
            elif name == "normamps":
                amps = _number(value)
        if None in (rdc, gmr):
            raise ConversionError(f"{element} has no resistance or radius")
        per, gmr_unit, radius_unit = (units.get(key, 1.0) for key in ("runits", "gmrunits", "radunits"))
        wire = SimpleNamespace(rdc=rdc / per, rac=rac / per, gmr=gmr * gmr_unit, amps=amps, shield=None,
                               cap=(radius if cap is None else cap) * radius_unit)
        if element.kind == "wiredata":
            return wire
        size = {name: element.number(name, 0.0) * radius_unit for name in (
            "diastrand", "diacable", "diains", "inslayer", "diashield", "tapelayer")}
        needed = ("diastrand", "diacable") if element.kind == "cndata" else ("diashield", "tapelayer")
        inner = size["diains"] / 2 - size["inslayer"]
        if min(size[name] for name in needed + ("diains", "inslayer")) <= 0 or inner <= 0:
            raise ConversionError(f"{element}: {', '.join(needed)}, diains and inslayer must be given and fit together")
        if element.kind == "cndata":                       # k strands on a circle
            strands = element.number("k", 2)
            strand_gmr = (element.number("gmrstrand", 0.0) * gmr_unit
                          or 0.7788 * element.number("diastrand", 0.0) / 2 * gmr_unit)
            wire.around = (size["diacable"] - size["diastrand"]) / 2
            wire.shield = element.number("rstrand", 0.0) / per / strands
            wire.shield_gmr = (strand_gmr * strands * wire.around ** (strands - 1)) ** (1 / strands)
            wire.apart = lambda distance: (distance ** strands - wire.around ** strands) ** (1 / strands)
        else:                                              # a lapped copper tape
            wire.around = wire.shield_gmr = (size["diashield"] - size["tapelayer"]) / 2
            wire.shield = 0.3183 * 2.3718e-8 / (size["diashield"] * size["tapelayer"] * math.sqrt(
                50 / (100 - element.number("tapelap", 20.0))))
            wire.apart = lambda distance: distance
        field = math.log(size["diains"] / 2 / inner)
        if element.kind == "cndata" and not _yes(element.get("semiconlayer", "yes")):
            field = math.log(wire.around / inner) - math.log(strands * size["diastrand"] / 2 / wire.around) / strands
        wire.farad = 2 * math.pi * 8.854e-12 * element.number("epsr", 2.3) / field      # per m
        return wire

    def places(self, spacing):
        """Conductors, phases and positions in m of a line spacing."""
        x, h, unit = [], [], METRES["ft"]
        for name, value in spacing.given:
            if name in ("x", "h"):
                x, h = (_numbers(value), h) if name == "x" else (x, _numbers(value))
            elif name == "units":
                unit = METRES[_metres(value)]
        size = self.count(spacing, "nconds", 3)
        if not len(x) == len(h) == size:
            raise ConversionError(f"{spacing} does not give the position of every conductor")
        return size, self.count(spacing, "nphases", 3), np.array(x) * unit, np.array(h) * unit

    @staticmethod
    def conductors(kind, value, given, phases):
        """The conductors after a list of wires or cables. Wires given after cables are the neutrals."""
        listed = [(CABLES[kind[:-1]], name) for name in _items(value)]
        cables = kind == "wires" and any(wire and wire[0] != "wiredata" for wire in given[:phases])
        return given[:phases] + listed if cables else listed

    def geometry(self, line, element, spacing, wires, model, rho):
        """Impedance and admittance per m of an overhead line or cable from its construction."""
        script, label = self.script, (element or line).name
        if element is None:
            size, phases, x, h = self.places(spacing)
            names, reduce, amps = [], True, None
            for kind, value in wires:
                names = self.conductors(kind, value, names, phases)
        else:
            size = self.count(element, "nconds", 3)
            phases, names, x, h, unit = self.count(element, "nphases", 3), [None] * size, *np.zeros((2, size)), {}
            at, last, reduce, amps = 0, METRES["ft"], False, None
            for name, value in element.given:
                if name == "cond":
                    at = int(_number(value)) - 1
                    unit.setdefault(at, last)
                elif name in CABLES:
                    names[at] = (CABLES[name], value)
                elif name[:-1] in CABLES:
                    names = self.conductors(name, value, names, phases)
                elif name in ("x", "h"):
                    (x if name == "x" else h)[at] = _number(value)
                elif name == "units":
                    unit[at] = last = METRES[_metres(value)]
                elif name == "reduce":
                    reduce = _yes(value)
                elif name == "normamps":
                    amps = _number(value)
                elif name == "spacing":
                    _, _, x, h = self.places(script.find("linespacing", value, element))
                    unit = dict.fromkeys(range(size), 1.0)
            scale = np.array([unit.get(k, METRES["ft"]) for k in range(size)])
            x, h = x * scale, h * scale
        if len(names) != size or None in names:
            raise ConversionError(f"{element or line}: a conductor has no wire data")
        data = [self.cached(script.find(kind, name, element or line), self.wire) for kind, name in names]
        buried = [wire.shield is not None for wire in data]
        if any(buried) and not (all(buried[:phases]) and not any(buried[phases:])):
            raise ConversionError(f"{element or line}: cables and overhead wires cannot be mixed in its phases")
        if min(h) <= 0 and not any(buried) or not all(h):
            raise ConversionError(f"{element or line}: a conductor is not above ground")
        w, mu0 = 2 * math.pi * script.f_hz, 12.56637e-7
        rdc, rac, gmr, radius = (np.array([getattr(wire, key) for wire in data]) for key in ("rdc", "rac", "gmr", "cap"))
        h = abs(h) if any(buried) else h
        rho = rho or 100.0
        apart, above = x[:, None] - x, h[:, None] + h
        distance, diagonal = np.hypot(apart, h[:, None] - h), np.eye(size, dtype=bool)
        if (distance[~diagonal] <= 0).any():
            raise ConversionError(f"{element or line}: two conductors are at the same place")
        if model.startswith("d"):                          # Deri, with skin effect in the wires
            depth = 1 / np.sqrt(1j * w * mu0 / rho)
            earth = 1j * w * mu0 / (2 * math.pi) * np.log(np.sqrt((above + 2 * depth) ** 2 + apart ** 2))
            alpha = (1 + 1j) * np.sqrt(script.f_hz * mu0 / rdc)
            inner = (1 + 1j) * special.ive(0, alpha) / special.ive(1, alpha) * np.sqrt(rdc * script.f_hz * mu0) / 2
        elif model.startswith("c") or model.startswith("s"):     # Carson, simplified
            earth = w * mu0 / 8 + 1j * w * mu0 / (2 * math.pi) * math.log(658.8530451057239 * math.sqrt(rho / script.f_hz))
            inner = rac
        else:
            raise ConversionError(f"{line}: the earth model {model!r} cannot be used here")
        z = earth - 1j * w * mu0 / (2 * math.pi) * np.log(np.where(diagonal, gmr, distance)) + np.diag(inner.real)
        if any(buried):
            earth = np.broadcast_to(earth, z.shape)
            return *self.shielded(data, phases, z, earth, distance, w, mu0, reduce), self.ampacity(amps, data), label
        image = np.where(diagonal, 2 * h, np.hypot(apart, above))
        y = 1j * w * 2 * math.pi * 8.854e-12 * np.linalg.inv(np.log(image / np.where(diagonal, radius, distance)))
        if reduce:
            z, y = kron_reduce(z, y, phases)
        return z, y, self.ampacity(amps, data), label

    @staticmethod
    def ampacity(amps, data):
        return amps or next((wire.amps for wire in data if wire.amps), 400.0)

    @staticmethod
    def shielded(data, phases, z, earth, distance, w, mu0, reduce):
        """Impedance and admittance per m of cables whose shields are earthed. ``z`` is that of the
        cores and bare neutrals alone."""
        size, own = len(z), np.arange(phases)
        spread = distance[:phases].copy()                  # from each shield to each conductor
        for i, cable in enumerate(data[:phases]):
            spread[i] = [cable.around if i == j else cable.apart(d) for j, d in enumerate(distance[i])]
        between = distance[:phases, :phases].copy()
        between[own, own] = [cable.shield_gmr for cable in data[:phases]]
        log = 1j * w * mu0 / (2 * math.pi)
        coupling = earth[:phases] - log * np.log(spread)
        shields = earth[:phases, :phases] - log * np.log(between) + np.diag([cable.shield for cable in data[:phases]])
        z = z - coupling.T @ np.linalg.solve(shields, coupling)
        y = np.zeros((size, size), complex)
        y[own, own] = [1j * w * cable.farad for cable in data[:phases]]
        if reduce and size > phases:                       # the bare neutrals carry no charge
            z = z[:phases, :phases] - z[:phases, phases:] @ np.linalg.solve(z[phases:, phases:], z[phases:, :phases])
            y = y[:phases, :phases]
        return z, y

    # ---- transformers ---------------------------------------------------------------

    def transformer(self, element, code=False):
        unit = SimpleNamespace(phases=3, windings=[_Winding(), _Winding()], x=[7.0, 35.0, 30.0], core=0.0,
                               magnetising=0.0, lead=False)
        at = 0
        single = {"conn": ("delta", _is_delta), "kv": ("kv", _number), "tap": ("tap", _number), "%r": ("r", _number),
                  "rneut": ("rneut", _number), "xneut": ("xneut", _number), "maxtap": ("max", _number),
                  "mintap": ("min", _number), "numtaps": ("steps", _number), "bus": ("bus", str)}
        several = {"conns": ("delta", _is_delta), "kvs": ("kv", _number), "kvas": ("kva", _number),
                   "taps": ("tap", _number), "%rs": ("r", _number), "buses": ("bus", str)}
        for name, value in element.given:
            if name == "phases":
                unit.phases = int(_number(value))
            elif name == "windings":
                if int(_number(value)) > 3:
                    raise ConversionError(f"{element}: {int(_number(value))} windings; at most three can be converted")
                unit.windings = [_Winding() for _ in range(int(_number(value)))]
                at = min(at, len(unit.windings) - 1)
            elif name == "wdg":
                at = int(_number(value)) - 1
                if not 0 <= at < len(unit.windings):
                    raise ConversionError(f"{element} has no winding {at + 1}")
            elif name in single:
                key, read = single[name]
                setattr(unit.windings[at], key, read(value))
            elif name in several:
                key, read = several[name]
                for at, item in enumerate(_items(value)[:len(unit.windings)]):     # the last one stays active
                    setattr(unit.windings[at], key, read(item))
            elif name == "kva":
                unit.windings[at].kva = _number(value)
                if at == 0 or len(unit.windings) == 2:     # the other windings follow the first
                    for winding in unit.windings:
                        winding.kva = _number(value)
            elif name == "%loadloss":
                unit.windings[0].r = unit.windings[1].r = _number(value) / 2
            elif name in ("xhl", "x12", "xht", "x13", "xlt", "x23"):
                unit.x[{"l": 0, "2": 0}.get(name[2], 1) if name[1] in "h1" else 2] = _number(value)
            elif name == "xscarray":
                given = _numbers(value)
                unit.x[:len(given)] = given
            elif name == "%noloadloss":
                unit.core = _number(value)
            elif name == "%imag":
                unit.magnetising = _number(value)
            elif name == "leadlag":
                unit.lead = value.lower().startswith(("lead", "euro"))
            elif name == "xfmrcode":
                other = self.cached(self.script.find("xfmrcode", value, element), self.transformer)
                buses, unit.phases, unit.x = [w.bus for w in unit.windings], other.phases, list(other.x)
                unit.windings = [_Winding() for _ in other.windings]
                for k, (winding, source) in enumerate(zip(unit.windings, other.windings)):
                    vars(winding).update(vars(source), bus=buses[k] if k < len(buses) else "")
                unit.core, unit.magnetising = other.core, other.magnetising
        return unit

    # ---- power ------------------------------------------------------------------------

    def load(self, element):
        """(kW, kvar) in all."""
        kw, kvar, pf, kva, xfkva, share = 10.0, None, 0.88, None, 0.0, 0.5
        kwh, days, factor, rule = 0.0, 30.0, 4.0, "kw"
        for name, value in element.given:
            if name == "kw":
                kw, rule = _number(value), "kw"
            elif name == "pf":
                pf = _number(value)
            elif name == "kvar":
                kvar, rule = _number(value), "kvar"
            elif name == "kva":
                kva, rule = _number(value), "kva"
            elif name in ("xfkva", "allocationfactor"):
                xfkva, share = (_number(value), share) if name == "xfkva" else (xfkva, _number(value))
                rule = "xfkva"
                kw = xfkva * share * abs(pf) if xfkva > 0 else kw
            elif name in ("kwh", "kwhdays", "cfactor"):
                kwh, days, factor = (_number(value) if name == key else old for key, old in (
                    ("kwh", kwh), ("kwhdays", days), ("cfactor", factor)))
                rule, kw = "kwh", kwh / (days * 24) * factor
        if rule == "kva":
            kw = kva * abs(pf)
        if rule != "kvar":
            kvar = kw * math.sqrt(1 / pf ** 2 - 1) * (-1 if pf < 0 else 1)
        scale = 1.0 if element.get("status").lower()[:1] in ("f", "e") else self.script.options.get("loadmult", 1.0)
        return kw * scale, kvar * scale

    def generator(self, element):
        kw, kvar, pf = 1000.0, 60.0, 0.88
        for name, value in element.given:
            if name == "kvar":
                kvar = _number(value)
                pf = (kw / math.hypot(kw, kvar) if kw or kvar else 1.0) * (-1 if kw * kvar < 0 else 1)
            elif name in ("kw", "pf"):
                kw, pf = (_number(value), pf) if name == "kw" else (kw, _number(value))
                kvar = kw * math.sqrt(max(1 / pf ** 2 - 1, 0)) * (-1 if pf < 0 else 1) if pf else kvar
        scale = 1.0 if element.get("status").lower().startswith("f") else self.script.options.get("genmult", 1.0)
        return kw * scale, kvar * scale

    def curve(self, name, user):
        """(x, y) of an XYCurve."""
        x, y, scale = [], [], {"xshift": 0.0, "yshift": 0.0, "xscale": 1.0, "yscale": 1.0}
        for key, value in self.script.find("xycurve", name, user).given:
            if key == "xarray":
                x = _numbers(value)
            elif key == "yarray":
                y = _numbers(value)
            elif key == "points":
                x, y = _numbers(value)[::2], _numbers(value)[1::2]
            elif key in scale:
                scale[key] = _number(value)
            elif key in ("csvfile", "sngfile", "dblfile"):
                raise ConversionError(f"XYCurve.{name}: curves in separate files cannot be read here")
        count = min(len(x), len(y))
        return (np.array(x[:count]) * scale["xscale"] + scale["xshift"],
                np.array(y[:count]) * scale["yscale"] + scale["yshift"])

    def at_curve(self, name, user, x):
        """The curve at x, continued beyond its ends as OpenDSS does."""
        xs, ys = self.curve(name, user)
        if len(xs) < 2:
            return float(ys[0]) if len(ys) else 1.0
        k = min(max(int(np.searchsorted(xs, x)) - 1, 0), len(xs) - 2)
        return float(ys[k] + (ys[k + 1] - ys[k]) * (x - xs[k]) / (xs[k + 1] - xs[k]))

    def inverter(self, element):
        """(kW, kvar, rated kVA, most kvar injected and absorbed) of a PV system or storage."""
        rated = element.number("kwrated", 25.0)
        kva = element.number("kva", 500.0 if element.kind == "pvsystem" else rated)
        most = element.number("kvarmax", kva)
        least = element.number("kvarmaxabs", most)
        on = True
        if element.kind == "pvsystem":
            peak = element.number("pmpp", 500.0)
            panel = peak * element.number("irradiance", 1.0)
            if element.get("p-tcurve"):
                panel *= self.at_curve(element.get("p-tcurve"), element, element.number("temperature", 25.0))
            on = panel >= element.number("%cutout", 20.0) / 100 * kva
            kw = panel * (self.at_curve(element.get("effcurve"), element, panel / kva) if element.get("effcurve") else 1.0)
            kw = min(kw, peak * element.number("%pmpp", 100.0) / 100) if on else 0.0
        else:
            kw, state = 0.0, "idling"
            full, reserve = element.number("kwhrated", 50.0), element.number("%reserve", 20.0)
            stored = full
            for name, value in element.given:
                if name == "state":
                    state = value.lower()
                elif name == "kw":
                    kw = _number(value)
                    state = "charging" if kw < 0 else "discharging" if kw > 0 else "idling"
                    element_share = abs(kw) / rated * 100 if rated else 0.0
                elif name == "kwhstored":
                    stored = _number(value)
                elif name == "%stored":
                    stored = full * _number(value) / 100
            own = "kw" in dict(element.given)
            if state.startswith("c") and stored < full:
                kw = -rated * (element_share if own else element.number("%charge", 100.0)) / 100
            elif state.startswith("d") and stored > full * reserve / 100:
                kw = rated * (element_share if own else element.number("%discharge", 100.0)) / 100
            else:
                kw = -rated * element.number("%idlingkw", 1.0) / 100
            if element.get("effcurve") and kw:
                share = self.at_curve(element.get("effcurve"), element, abs(kw) / kva)
                kw = kw * share if kw > 0 else kw / share
        rule = next((name for name, _ in reversed(element.given) if name in ("pf", "kvar")), "pf")
        if rule == "kvar":
            kvar = element.number("kvar", 0.0)
        else:
            pf = element.number("pf", 1.0)
            kvar = kw * math.sqrt(max(1 / pf ** 2 - 1, 0)) * (-1 if pf < 0 else 1) if pf else 0.0
        kvar = min(max(kvar, -least), most)
        if not on and _yes(element.get("varfollowinverter", "no")):
            kvar = 0.0
        if math.hypot(kw, kvar) > kva:
            if rule == "pf" and _yes(element.get("pfpriority", "no")):
                kw, kvar = kw * kva / math.hypot(kw, kvar), kvar * kva / math.hypot(kw, kvar)
            elif _yes(element.get("wattpriority", "no")):
                kw = math.copysign(min(abs(kw), kva), kw)
                kvar = math.copysign(math.sqrt(kva ** 2 - kw ** 2), kvar)
            else:
                kvar = min(max(kvar, -kva), kva)
                kw = math.copysign(math.sqrt(kva ** 2 - kvar ** 2), kw)
        return kw, kvar, kva, most, least

    # ---- capacitors and reactors ------------------------------------------------------

    def passive(self, element):
        """Phases, whether it is in delta, and the admittance matrix over its conductors in S."""
        script, delta = self.script, _is_delta(element.get("conn", "wye"))
        phases = self.count(element, "phases", 3)
        kv = element.number("kv", 12.47) / (1 if delta or phases not in (2, 3) else SQRT3)
        w, base_w = 2 * math.pi * script.f_hz, 2 * math.pi * element.number("basefreq", self.base_hz(element))
        if element.kind == "capacitor":
            branch = self.bank(element, phases, kv, w, base_w)
        else:
            branch = self.coil(element, phases, kv, w / base_w)
        if isinstance(branch, np.ndarray):                 # phase matrix: of a delta it is the whole element
            y = branch if delta else np.block([[branch, -branch], [-branch, branch]])
            return phases, delta, y
        size = (phases + 1 if phases < 3 else phases) if delta else 2 * phases
        y = np.zeros((size, size), complex)
        for p in range(phases):
            a, b = (p, (p + 1) % size) if delta else (p, p + phases)
            y[[a, b], [a, b]] += branch
            y[[a, b], [b, a]] -= branch
        return phases, delta, y

    def steps(self, element):
        """The states of the steps of a capacitor bank, 1 for closed."""
        count, states = self.count(element, "numsteps", 1), None
        for name, value in element.given:
            if name == "states":
                states = [int(_number(item)) for item in _items(value)]
        return ((states or [1] * count) + [1] * count)[:count]

    def bank(self, element, phases, kv, w, base_w):
        states = self.steps(element)
        count, rule = len(states), "kvar"
        given = {"kvar": [1200.0], "cuf": [0.0], "r": [0.0], "xl": [0.0], "harm": [0.0]}
        before = {}                                        # how many steps there were when a value was given
        now, tuned = 1, False
        for name, value in element.given:
            if name == "numsteps":
                now = int(_number(value))
            elif name in given:
                given[name], before[name] = _numbers(value), now
                rule = name if name in ("kvar", "cuf") else rule
                tuned = name == "harm" or (tuned and name != "xl")
            elif name == "cmatrix":
                rule = "cmatrix"
        if rule == "cmatrix":
            if count > 1 or any(given["r"] + given["xl"]):
                raise ConversionError(f"{element}: steps or a series impedance with a capacitance matrix")
            return 1j * w * 1e-6 * _matrix(element.get("cmatrix"), phases) * states[0]
        total = 0j
        for k, state in enumerate(states):
            if not state:
                continue
            kvar = given["kvar"][0] / (count if before.get("kvar", 1) == 1 and len(given["kvar"]) == 1 else 1)
            c = kvar / phases * 1000 / (base_w * (kv * 1000) ** 2) if rule == "kvar" else 1e-6 * given["cuf"][
                min(k, len(given["cuf"]) - 1)]
            r, x, harmonic = (given[key][min(k, len(given[key]) - 1)] for key in ("r", "xl", "harm"))
            if rule == "kvar" and count > 1:
                r, x = (v * (count if before.get(key, 1) == 1 else 1) for key, v in (("r", r), ("xl", x)))
            if tuned:
                x = 1 / (base_w * c) / harmonic ** 2 if harmonic else 0.0
            if x and not r:
                r = abs(x) / 1000
            total += 1 / (complex(r, x * w / base_w) + 1 / (1j * w * c)) if c else 0
        return total

    def coil(self, element, phases, kv, ratio):
        rule, r, x, parallel = "kvar", 0.0, 0.0, None
        sequence = {}
        for name, value in element.given:
            if name in ("kvar", "x", "z", "lmh", "rmatrix", "xmatrix", "z1"):
                rule = {"z": "x", "lmh": "x", "xmatrix": "matrix", "rmatrix": "matrix"}.get(name, name)
            if name == "r":
                r = _number(value)
            elif name == "x":
                x = _number(value)
            elif name == "lmh":
                x = _number(value) / 1000 * 2 * math.pi * element.number("basefreq", self.base_hz(element))
            elif name == "z":
                r, x = _numbers(value)
            elif name == "rp":
                parallel = _number(value)
            elif name in ("z1", "z2", "z0"):
                sequence[name] = complex(*_numbers(value))
            elif name in ("rcurve", "lcurve") and value:
                raise ConversionError(f"{element}: its impedance depends on the frequency through a curve")
        if rule == "matrix":
            r, x = (_matrix(element.get(key, "0"), phases) for key in ("rmatrix", "xmatrix"))
            if _yes(element.get("parallel", "no")):
                return sum(np.linalg.inv(part) for part in (r.astype(complex), 1j * x * ratio) if np.any(part))
            return np.linalg.inv(r + 1j * x * ratio)
        if rule == "z1":
            z1 = sequence["z1"]
            z2, z0 = sequence.get("z2", z1), sequence.get("z0", z1)
            if abs(z2 - z1) > 1e-9 * abs(z1):
                raise ConversionError(f"{element}: its negative-sequence impedance differs from the positive one")
            z = _sequence(phases, z1, z0)
            return np.linalg.inv(z.real + 1j * z.imag * ratio)
        if rule == "kvar":
            x = kv ** 2 * 1000 / (element.number("kvar", 100.0) / phases)
        z = complex(r, x * ratio)
        if parallel is not None:
            z = 1 / (1 / z + 1 / parallel)
        if not z:
            raise ConversionError(f"{element} has no impedance")
        return 1 / z

    # ---- the source -------------------------------------------------------------------

    def source(self, element):
        """Phases, kV and (z1, z0, z2) in ohm of the voltage source."""
        kv, base_mva, phases, rule = 115.0, 100.0, 3, "mva"
        mva3, mva1, isc3, isc1, ratio1, ratio0 = 2000.0, 2100.0, 10000.0, 10500.0, 4.0, 3.0
        z, pu = {"1": 1.65 + 6.6j, "0": 1.9 + 5.7j, "2": 1.65 + 6.6j}, {}
        given = set()
        # OpenDSS brings the short-circuit data and the impedances into line after every statement.
        for name, value in [("", ""), *element.given, ("", "")]:
            if not name:
                factor = 1.0 if phases == 1 else SQRT3
                if rule == "ohm":
                    z.update((key, value * kv ** 2 / base_mva) for key, value in pu.items())
                    if phases == 1:
                        z["0"] = z["2"] = z["1"]
                    if not z["1"]:
                        raise ConversionError(f"{element} has no impedance")
                    isc3 = kv * 1000 / SQRT3 / abs(z["1"])
                    isc1 = kv * 1000 / factor / (abs(2 * z["1"] + z["0"]) / 3)
                    mva3, mva1 = SQRT3 * kv * isc3 / 1000, factor * kv * isc1 / 1000
                    continue
                if rule == "mva":
                    isc3, isc1 = mva3 * 1000 / (SQRT3 * kv), mva1 * 1000 / (factor * kv)
                else:
                    mva3, mva1 = SQRT3 * kv * isc3 / 1000, factor * kv * isc1 / 1000
                x = kv ** 2 / mva3 / math.sqrt(1 + 1 / ratio1 ** 2)
                r = x / ratio1
                a, b = 1 + ratio0 ** 2, 4 * (r + x * ratio0)
                c = 4 * (r ** 2 + x ** 2) - (3 * kv * 1000 / factor / isc1) ** 2
                if b * b < 4 * a * c:
                    raise ConversionError(f"{element}: its short-circuit levels do not give a zero-sequence impedance")
                r0 = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
                z = {"1": complex(r, x), "0": complex(r0, r0 * ratio0), "2": complex(r, x)}
            elif name == "basekv":
                kv = _number(value)
            elif name == "phases":
                phases = int(_number(value))
            elif name == "basemva":
                base_mva = _number(value)
            elif name in ("mvasc3", "mvasc1"):
                mva3, mva1, rule = (_number(value), mva1, "mva") if name[-1] == "3" else (mva3, _number(value), "mva")
            elif name in ("isc3", "isc1"):
                isc3, isc1, rule = (_number(value), isc1, "isc") if name[-1] == "3" else (isc3, _number(value), "isc")
            elif name == "x1r1":
                ratio1 = _number(value)
            elif name == "x0r0":
                ratio0 = _number(value)
            elif name in ("r1", "x1", "r0", "x0"):
                old, new, rule = z[name[1]], _number(value), "ohm"
                z[name[1]] = complex(new, old.imag) if name[0] == "r" else complex(old.real, new)
                if name == "r1":
                    z["2"] = complex(new, z["2"].imag)
                elif name == "x1":
                    z["2"] = complex(z["2"].real, new)
            elif name in ("z1", "z0", "z2", "puz1", "puz0", "puz2"):
                rule, target, key = "ohm", pu if name[0] == "p" else z, name[-1]
                target[key] = complex(*_numbers(value))
                given.add(name)
                if key == "1":
                    target.update((other, target["1"]) for other in "02" if name[:-1] + other not in given)
        return phases, kv, z["1"], z["0"], z["2"]


# ---- the network --------------------------------------------------------------------


class _Circuit:
    """Builds the tables. The structure follows networks/converter/opendss.py."""

    def __init__(self, script):
        self.script, self.read = script, _Objects(script)
        self.net = Builder(script.f_hz)
        self.notes = {}                                    # message: names of the elements it applies to
        self.nodes, self.index, self.twin = {}, {}, {}     # by OpenDSS bus
        self.units, self.banks, self.regulators, self.ends = {}, {}, [], {}

    def note(self, message, name):
        self.notes.setdefault(message, []).append(str(name))

    def tables(self):
        script = self.script
        unknown = [element for kind in script.elements for element in script.of(kind)
                   if kind not in PROPERTIES and kind not in WITHOUT_EFFECT]
        if unknown:
            raise ConversionError(f"Equipment without an equivalent in 3PHUPFFM: {listing(unknown)}")
        for switch in script.of("swtcontrol"):
            present, wanted = "c", "c"                     # "state" acts at once, the others at the next solve
            for name, value in switch.given:
                if name == "state":
                    present = value[:1].lower()
                if name in ("state", "action", "normal"):
                    wanted = value[:1].lower()
            if (present if _yes(switch.get("lock") or "no") else wanted) == "o":
                script.element(switch.get("switchedobj")).open.add((switch.number("switchedterm", 1), 0))
        self.lines = {line: self.read.line(line) for line in script.of("line")}
        self.transformers = {unit: self.read.transformer(unit) for unit in script.of("transformer")}
        self.passives = {part: self.read.passive(part) for kind in ("capacitor", "reactor") for part in script.of(kind)}
        self.connect()
        self.add_buses()
        self.add_source()
        for line in self.lines:
            self.add_line(line)
        for unit in self.transformers:
            self.add_transformer(unit)
        for part in self.passives:
            (self.add_bank if part.kind == "capacitor" else self.add_passive)(part)
        for load in script.of("load"):
            kw, kvar = self.read.load(load)
            count = self.read.count(load, "phases", 3)
            self.net.load(load.name, *self.injection(load), kw / count / 1000, kvar / count / 1000,
                          int(load.number("model", 1)) not in (1, 6))
        self.add_generation()
        for control in script.of("regcontrol"):
            self.add_regulator(control)
        for control in script.of("capcontrol"):
            self.add_bank_control(control)
        if script.ignored_shapes:
            warn("Load shapes in kW are left out; the loads keep the kW and kvar given for them.")
        net = self.net.finish()
        self.settle(net)
        for message, names in self.notes.items():
            warn(f"{message}: {listing(names)}.")
        return net

    # ---- buses and terminals --------------------------------------------------------

    def connect(self):
        """Find the (bus, nodes) at every terminal."""
        read, script = self.read, self.script
        for line, data in self.lines.items():
            self.ends[line] = [_terminal(line.get(key), data.phases, data.phases) for key in ("bus1", "bus2")]
        for unit, data in self.transformers.items():
            self.ends[unit] = [_terminal(w.bus, data.phases, data.phases + 1) for w in data.windings]
        for part, (phases, delta, y) in self.passives.items():
            first = part.get("bus1")
            self.ends[part] = [_terminal(first, phases, len(y))] if delta else [
                _terminal(first, phases, phases),
                _terminal(part.get("bus2") or first.split(".")[0] + ".0" * phases, phases, phases)]
        for kind in ("load", "generator", "pvsystem", "storage"):
            for element in script.of(kind):
                phases = read.count(element, "phases", 3)
                size = phases if _is_delta(element.get("conn", "wye")) and phases > 2 else phases + 1
                self.ends[element] = [_terminal(element.get("bus1"), phases, size)]
        for element in script.of("vsource"):
            phases, first = read.count(element, "phases", 3), element.get("bus1")
            self.ends[element] = [_terminal(first, phases, phases),
                                  _terminal(element.get("bus2") or first.split(".")[0] + ".0" * phases, phases, phases)]
        for element, ends in self.ends.items():
            for bus, nodes in ends:
                if not bus:
                    raise ConversionError(f"{element} is not connected to a bus")
                used = self.nodes.setdefault(bus, set())
                if element.kind == "transformer" and len(nodes) == 4 and self.transformers[element].windings[
                        ends.index((bus, nodes))].delta:
                    nodes = nodes[:3]
                used.update(node for node in nodes if node)
        for name, nodes in self.nodes.items():
            if not nodes <= {1, 2, 3, 4}:
                raise ConversionError(f"Bus {name} has nodes {sorted(nodes)}; only 1 to 3 (phases), 4 (neutral) and 0 "
                                      "(ground) can be converted")

    def nominal(self):
        """The line-to-line voltage that the source gives each bus through the transformer ratings."""
        links = {}
        for element, ends in self.ends.items():
            if element.kind in ("line", "capacitor", "reactor") and ends[0][0] != ends[-1][0] and not (
                    element.kind == "line" and self.is_open(element)):
                for (a, _), (b, _) in (ends, ends[::-1]):
                    links.setdefault(a, []).append((b, 1.0))
        for element, data in self.transformers.items():
            across = []                                    # line-to-line voltage of the bus at the coil's rating
            for w, (_, nodes) in zip(data.windings, self.ends[element]):
                between = (w.delta and data.phases > 1) or (0 < nodes[0] < 4 and 0 < nodes[-1] < 4 and data.phases == 1)
                rated = w.kv * w.tap / (SQRT3 if data.phases > 1 and not w.delta else 1)
                across.append(rated * (1 if between else SQRT3))
            for (a, _), kv_a in zip(self.ends[element], across):
                for (b, _), kv_b in zip(self.ends[element], across):
                    if a != b:
                        links.setdefault(a, []).append((b, kv_b / kv_a))
        source = self.script.of("vsource")[0]
        start = self.ends[source][0][0]
        phases, kv, *_ = self.read.source(source)
        found, queue = {start: kv * source.number("pu", 1.0) * (1 if phases > 1 else SQRT3)}, deque([start])
        while queue:
            at = queue.popleft()
            for bus, ratio in links.get(at, ()):
                if bus not in found:
                    found[bus] = found[at] * ratio
                    queue.append(bus)
        return found

    def ratings(self):
        """The line-to-line voltages that the source and transformers are rated for."""
        bases = {self.read.source(source)[1] * (1 if self.read.count(source, "phases", 3) > 1 else SQRT3)
                 for source in self.script.of("vsource")}
        for data in self.transformers.values():
            for w in data.windings:
                bases |= {w.kv} if data.phases > 1 else {w.kv, w.kv * SQRT3}
        return sorted(bases)

    def add_buses(self):
        script, names = self.script, list(self.nodes)
        sources = script.of("vsource")
        if len(sources) != 1:
            raise ConversionError(f"3PHUPFFM has one source; the circuit has {len(sources)}: "
                                  f"{listing(source.name for source in sources)}")
        nominal, ratings, base = self.nominal(), self.ratings(), {}
        choices = script.options.get("voltagebases") or ratings
        for name, kv in nominal.items():
            near = lambda values: min(values, key=lambda v: abs(1 - kv / v))
            base[name] = script.bus_kv.get(name) or near(choices)
            if not 0.7 < kv / base[name] < 1.4:
                base[name] = near(ratings)
                self.note("The voltage bases in the script do not fit these buses, which take a source or transformer "
                          "rating as theirs", name)
        # Whatever lines and switches join shares one base, also where it has no supply.
        number = {name: i for i, name in enumerate(names)}
        joined = [(number[ends[0][0]], number[ends[-1][0]]) for element, ends in self.ends.items()
                  if element.kind in ("line", "capacitor", "reactor")]
        rows, columns = zip(*joined) if joined else ((), ())
        graph = sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(names),) * 2)
        group, choice = connected_components(graph, directed=False)[1], {}
        for name, kv in base.items():
            choice.setdefault(group[number[name]], Counter())[kv] += 1
        for i, name in enumerate(names):
            kv = choice[group[i]].most_common(1)[0][0] if group[i] in choice else max(base.values())
            neutral = FLOATING_STAR_OHM if 4 in self.nodes[name] else 0.0
            self.index[name] = self.net.bus(name, kv, self.nodes[name] - {4}, neutral, script.xy.get(name))

    def at(self, element, bus, nodes):
        """The converted bus and phases for conductors on ``nodes`` of an OpenDSS bus.

        The neutral of a converted bus is node 4 where there is one. Equipment that uses ground at
        such a bus goes on a twin with the same phases and a grounded neutral.
        """
        index = self.index[bus]
        if 0 in nodes and 4 in self.nodes[bus]:
            if 4 in nodes:
                raise ConversionError(f"{element} connects to both the neutral and the ground of bus {bus}")
            if bus not in self.twin:
                phases = self.net.bus_phases[index]
                self.twin[bus] = self.net.bus(f"{bus}:ground", self.net.bus_kv[index], phases)
                self.net.switch(f"{bus}:ground", index, self.twin[bus], phases)
            index = self.twin[bus]
        return index, [node % 4 for node in nodes]

    # ---- source, lines and passive elements -------------------------------------------

    def add_source(self):
        source, = self.script.of("vsource")
        (bus, nodes), *other = self.ends[source]
        if sorted(nodes) != [1, 2, 3] or any(any(to) for _, to in other):
            raise ConversionError(f"{source} is not connected from three phases to ground")
        index, _ = self.at(source, bus, nodes)
        _, kv, z1, z0, z2 = self.read.source(source)
        turn = -1 if source.get("sequence", "pos").lower().startswith("n") else 1
        angle = math.radians(source.number("angle", 0.0)) - turn * 2 * np.pi / 3 * np.arange(3)
        voltage = source.number("pu", 1.0) * kv / self.net.bus_kv[index] * np.exp(1j * angle)
        self.net.source(source.name, index, voltage[np.argsort(nodes)], z1, z0, z2)

    def closed(self, line):
        """Whether each conductor of a line is closed at both ends."""
        return [not line.open & {(end, k) for end in (1, 2) for k in (0, p + 1)}
                for p in range(self.lines[line].phases)]

    def is_open(self, line):
        return not any(self.closed(line))

    def add_line(self, line):
        data, ends, name = self.lines[line], self.ends[line], line.name
        count, closed = data.phases, self.closed(line)
        if not all(closed):
            self.note("Open in the script and open here", name)
        (a, start), (b, stop) = (self.at(line, *end) for end in ends)
        if data.switch and ends[0][1] == ends[1][1] and 0 not in ends[0][1]:
            return self.net.switch(name, a, b, start, closed)
        if data.km <= 0:
            raise ConversionError(f"{line}: its length is not positive")
        z, y = data.z / data.km, data.y / data.km
        loose = [k for k in range(count) if ends[0][1][k] or ends[1][1][k]]
        if len(loose) < count:                             # a conductor grounded at both ends
            kept, grounded = np.ix_(loose, loose), [k for k in range(count) if k not in loose]
            z = z[kept] - z[np.ix_(loose, grounded)] @ np.linalg.solve(z[np.ix_(grounded, grounded)],
                                                                       z[np.ix_(grounded, loose)])
            y, start, stop, closed = y[kept], *([items[k] for k in loose] for items in (start, stop, closed))
        if not all(closed):
            end = self.net.bus(f"{name}:open", self.net.bus_kv[b], self.net.bus_phases[b])
            self.net.switch(name, end, b, stop, closed)
            b = end
        self.series(name, a, b, start, stop, z, y, data.label or name, data.km, data.amps / 1000)

    def series(self, name, a, b, start, stop, z, y, type_name, length_km=1.0, max_i_ka=None):
        """Add a line; ``z`` and ``y`` are per km, or in all with the default length."""
        z, y = (np.vectorize(lambda v: complex(f"{v:.10g}"))(m) for m in (z, y))      # one type per line code
        kind = self.net.matrix_type(type_name, z, y, max_i_ka)
        self.net.line(name, a, b, start, "matrix", kind, length_km, stop)

    def add_passive(self, part):
        """Add a reactor, or a capacitor without control, from its admittance."""
        name, (_, _, y), ends = part.name, self.passives[part], self.ends[part]
        if not np.any(y):
            return
        every = np.array([node for _, nodes in ends for node in nodes])
        ends = [(bus, nodes) for bus, nodes in ends if any(nodes)] or ends[:1]
        if len({bus for bus, _ in ends}) > 1:
            (a, start), (b, stop) = (self.at(part, *end) for end in ends)
            count = len(start)
            return self.series(name, a, b, start, stop, np.linalg.inv(-y[:count, count:]), np.zeros((count, count)),
                               name)
        bus = ends[0][0]
        nodes = [int(node) for node in np.unique(every) if node]
        if not nodes:
            return
        member = np.array([every == node for node in nodes], float)
        y = member @ y @ member.T
        if nodes == [4]:
            return self.net.ground(self.index[bus], 1 / y[0, 0])
        size = abs(y).max()
        if 4 not in nodes and abs(y - np.diag(np.diag(y))).max() < 1e-9 * size:
            at, phases = self.at(part, bus, [*nodes, 0])
            power = np.diag(y) * self.net.bus_kv[at] ** 2 / 3
            return self.net.shunt(name, at, phases[:-1], power.real, power.imag)
        # Shunts in the tables run from phase to ground. The charging of a line has any connection,
        # so a delta or a floating star is the charging of a very short line to a bus of its own.
        at, phases = self.at(part, bus, nodes)
        end = self.net.bus(f"{name}:bank", self.net.bus_kv[at], phases, FLOATING_STAR_OHM if 4 in nodes else 0.0)
        self.series(name, at, end, phases, phases, np.eye(len(nodes)) * 1e-6 / size, y, name)

    def add_bank(self, part):
        """Add a capacitor; a star to ground is kept with its state, so that a control can switch it."""
        (count, delta, _), (first, *other) = self.passives[part], self.ends[part]
        states = self.read.steps(part)
        plain = not {"cuf", "cmatrix", "r", "xl", "harm"} & set(dict(part.given))
        if delta or len(states) > 1 or not plain or 0 in first[1] or any(any(to) for _, to in other):
            return self.add_passive(part)
        at, phases = self.at(part, first[0], [*first[1], 0])
        rated = part.number("kv", 12.47) / (SQRT3 if count in (2, 3) else 1)
        self.banks[part.name.lower()] = self.net.shunt(
            part.name, at, phases[:-1], 0.0, part.number("kvar", 1200.0) / count / 1000, rated, closed=bool(states[0]))

    # ---- transformers ---------------------------------------------------------------

    def add_transformer(self, element):
        data, ends, name = self.transformers[element], self.ends[element], element.name
        phases, windings = data.phases, data.windings
        if len(windings) < 2:
            raise ConversionError(f"{element} has only one winding")
        if len(windings) == 2:
            x = [data.x[0] / 2] * 2
        else:                                              # the star equivalent of the three short-circuit tests
            hl, ht, lt = data.x
            x = [(hl + ht - lt) / 2, (hl + lt - ht) / 2, (ht + lt - hl) / 2]
            if min(x) < -1e-9:
                raise ConversionError(f"{element}: the star equivalent of XHL={hl:g}, XHT={ht:g} and XLT={lt:g} % has a "
                                      "negative reactance, which 3PHUPFFM cannot represent")
        # OpenDSS states every impedance on the rating of the first winding.
        z = [complex(w.r, max(reactance, 0.0)) or 1e-4j for w, reactance in zip(windings, x)]
        kva, core, magnetising = windings[0].kva / phases, data.core, data.magnetising
        step = self.delta_step(data)
        rows, coils = [], []
        for w, impedance, (bus, nodes) in zip(windings, z, ends):
            if w.delta and phases > 1:                     # each coil runs to the next or to the previous phase
                following = [(p + step) % phases if phases > 2 else (p + step if p + step >= 0 else 2)
                             for p in range(phases)]
            else:
                following = [phases] * phases
            index, at = self.at(element, bus, nodes[:phases] if w.delta and phases > 2 else nodes)
            pairs = [(at[p], at[q]) for p, q in enumerate(following)]
            percent = 100 * (w.max - w.min) / max(w.steps, 1)
            tap = {"tap_pos": 100 * (w.tap - 1) / percent, "tap_step_percent": percent,
                   "tap_min": round(100 * (w.min - 1) / percent),
                   "tap_max": round(100 * (w.max - 1) / percent)} if percent > 0 else {}
            if tap and abs(tap["tap_pos"] - round(tap["tap_pos"])) < 1e-6:
                tap["tap_pos"] = round(tap["tap_pos"])
            if any(a == b for a, b in pairs):
                raise ConversionError(f"{element} is short-circuited")
            rated = w.kv / (SQRT3 if phases > 1 and not w.delta else 1)
            rows.append({"bus": index, "pairs": pairs, "vn_kv": rated, "vk_percent": abs(impedance),
                         "vkr_percent": impedance.real, **tap})
            coils.append(SimpleNamespace(bus=index, pairs=pairs, volts=rated * 1000, tap=w.tap, step=percent / 100,
                                         least=w.min, most=w.max, delta=w.delta))
            if not w.delta and nodes[-1] == 4 and w.rneut >= 0:
                self.net.ground(self.index[bus], complex(w.rneut, w.xneut))
        index = self.net.windings(name, kva / 1000, rows, core / 100 * kva, math.hypot(core, magnetising))
        admittance = np.array([100 / value for value in z])
        self.units[name.lower()] = SimpleNamespace(
            index=index, name=name, phases=phases, coils=coils, va=kva * 1000,
            y=np.diag(admittance) - np.outer(admittance, admittance) / (
                admittance.sum() + complex(core, -magnetising) / 100))

    @staticmethod
    def delta_step(data):
        """1 if delta coils run to the next phase, -1 if to the previous one."""
        first, second = data.windings[:2]
        if first.delta == second.delta:
            return 1
        high = first if first.kv >= second.kv else second
        return -1 if high.delta != data.lead else 1

    # ---- loads and generation ---------------------------------------------------------

    def injection(self, element):
        """Bus and phases (from, to) of the coils of a load or generator."""
        (bus, nodes), = self.ends[element]
        delta, count = _is_delta(element.get("conn", "wye")), self.read.count(element, "phases", 3)
        pairs = [(p, (p + 1) % len(nodes)) if delta else (p, len(nodes) - 1) for p in range(count)]
        index, at = self.at(element, bus, nodes)
        ends = [(at[a], at[b]) if at[a] else (at[b], at[a]) for a, b in pairs]
        if any(a == b for a, b in ends):
            raise ConversionError(f"{element} is short-circuited")
        return index, *zip(*ends)

    def add_generation(self):
        script, curves, groups, watched = self.script, self.inverter_curves(), {}, {}
        for element in script.of("generator"):
            kw, kvar = self.read.generator(element)
            count = self.read.count(element, "phases", 3)
            if int(element.number("model", 1)) == 3:
                self.note("Generators that hold their voltage are held at the kvar given in the script", element.name)
            self.net.sgen(element.name, *self.injection(element), kw / count / 1000, kvar / count / 1000)
        if script.of("storage"):
            for control in script.of("storagecontroller"):
                self.note("Storage controllers have no equivalent in 3PHUPFFM; the storage keeps the state and power given "
                          "in the script", control.name)
        for element in (*script.of("pvsystem"), *script.of("storage")):
            bus, start, stop = self.injection(element)
            kw, kvar, kva, most, least = self.read.inverter(element)
            count = len(start)
            index = self.net.sgen(element.name, bus, start, stop, kw / count / 1000, kvar / count / 1000,
                                  kva / count / 1000)
            curve = curves.get(f"{element.kind}.{element.name.lower()}")
            if curve is None:
                continue
            control, x, y, monitored, monitored_volts, average = curve
            # The curve is in pu of the inverter's rated voltage and reactive power.
            rated = element.number("kv", 12.47) / (SQRT3 if stop[0] == 0 and count > 1 else 1)
            if monitored and (not monitored_volts or max(abs(v / 1000 / rated - 1) for v in monitored_volts) > 1e-2):
                self.note(LEFT_OUT, control)
                continue
            x = x * rated / (self.net.bus_kv[bus] / (SQRT3 if stop[0] == 0 else 1))
            y = np.array([q * (least if q < 0 else most) / kva for q in y])
            own = self.ends[element][0][0]
            key = (control, own) if monitored else (control, own, element.name)
            groups.setdefault(key, (x, y, [], monitored))[2].append(index)
            watched.setdefault(key, set()).update((own, frozenset(pair) - {0}) for pair in zip(start, stop))
            if len(watched[key]) > 1 and average:
                self.note("OpenDSS controls these inverters by the average of several phases; 3PHUPFFM uses the highest",
                          control)
        for key, (x, y, members, monitored) in groups.items():
            if monitored and monitored != watched[key]:
                self.note(LEFT_OUT, key[0])
            else:
                self.net.volt_var(members, x, y)

    def inverter_curves(self):
        """{inverter: (control, voltages, reactive powers, monitored (bus, phases), their rated voltages,
        whether the average of the phases counts)} for volt-var controls."""
        script, found = self.script, {}
        for name, control in script.elements.get("expcontrol", {}).items():
            self.note(LEFT_OUT, control.name)
        for control in script.of("invcontrol"):
            curve, mode = control.get("vvc_curve1"), control.get("mode").lower()
            x, y = self.read.curve(curve, control) if curve else ((), ())
            reference = control.get("refreactivepower") or control.get("vv_refreactivepower") or "varaval"
            suits = (mode == "voltvar" and not control.get("combimode")
                     and control.get("voltage_curvex_ref", "rated").lower() == "rated"
                     and control.number("hysteresis_offset", 0.0) == 0 and reference.lower().startswith("varmax")
                     and 2 <= len(x) <= CURVE_POINTS and np.all(np.diff(x) > 0))
            if not suits:
                self.note(LEFT_OUT, control.name)
                continue
            monitored = [_terminal(item, 0, item.count(".")) for item in _items(control.get("monbus"))]
            monitored = {(bus, frozenset(nodes) - {0}) for bus, nodes in monitored}
            inverters = [item.lower() for key in ("derlist", "pvsystemlist") for item in _items(control.get(key))] or [
                f"{element.kind}.{element.name.lower()}" for kind in ("pvsystem", "storage") for element in script.of(kind)]
            for inverter in inverters:
                inverter = inverter if "." in inverter else f"pvsystem.{inverter}"
                found[inverter] = (control.name, x, y, monitored, _numbers(control.get("monbusesvbase")),
                                   control.get("monvoltagecalc", "avg").lower() != "max")
        return found

    # ---- controls ---------------------------------------------------------------------

    def add_regulator(self, control):
        unit = self.units.get(control.get("transformer").lower())
        if unit is None:
            raise ConversionError(f"{control} refers to transformer {str(control.get('transformer'))!r}, which the script "
                                  "does not define or has disabled")
        if _yes(control.get("reversible", "no")):
            self.note("Regulators that reverse with the power flow are held to their forward settings", control.name)
        if self.script.options.get("controlmode", "static").startswith("off"):
            return self.note("Controls are off in the script; these regulators keep their taps", control.name)
        winding = self.read.count(control, "winding", 1)
        tapped = self.read.count(control, "tapwinding", winding)
        if not (1 <= winding <= len(unit.coils) and 1 <= tapped <= len(unit.coils)):
            raise ConversionError(f"{control}: its transformer has no such winding")
        phase = control.get("ptphase", "1").strip().lower()
        record = SimpleNamespace(
            name=control.name, unit=unit, at=winding - 1, tapped=tapped - 1, phase=phase,
            vreg=control.number("vreg", 120.0), band=control.number("band", 3.0), ratio=control.number("ptratio", 60.0),
            z=complex(control.number("r", 0.0), control.number("x", 0.0)), size=control.number("ldc_z", 0.0),
            amps=control.number("ctprim", 300.0), limit=control.number("vlimit", 0.0),
            most=self.read.count(control, "maxtapchange", 16), delay=control.number("delay", 15.0),
            inverse=_yes(control.get("inversetime", "no")), remote=None, following=False)
        if control.get("tapnum"):                          # the position to start from
            unit.coils[record.tapped].tap = 1 + _number(control.get("tapnum")) * unit.coils[record.tapped].step
        remote = control.get("bus").strip()
        if remote:
            bus, nodes = _terminal(remote, unit.phases, unit.phases)
            if bus not in self.index:
                raise ConversionError(f"{control} measures at bus {bus!r}, which is not in the circuit")
            index, at = self.at(control, bus, nodes)
            pairs = [(p, at[(k + 1) % len(at)]) if unit.coils[record.at].delta and len(at) > 1 else (p, 0)
                     for k, p in enumerate(at)]
            record.remote, record.ratio = (index, pairs), control.number("remoteptratio", record.ratio)
        self.regulators.append(record)
        pairs = unit.coils[1].pairs
        if (record.z or record.size) and not remote:
            reason = "line-drop compensation"
        elif remote:
            reason = "a remote bus"
        elif not winding == tapped == 2 or len(unit.coils) != 2 or any(stop for _, stop in pairs):
            reason = "taps or a measurement elsewhere than on a second winding from phase to neutral"
        else:
            bus, _ = self.net.low_side[unit.index]
            volts = self.net.bus_kv[bus] * 1000 / SQRT3 / record.ratio
            band = [(record.vreg + side * record.band / 2) / volts for side in (-1, 1)]
            if unit.phases > 1:
                self.note("OpenDSS regulates these by one phase; 3PHUPFFM keeps the lowest and the highest phase in the "
                          "band", control.name)
            record.following = True
            return self.net.tap_control(unit.index, *band, mode="gang" if unit.phases > 1 else "phase")
        self.note(f"Regulators with {reason} are set to the tap that they would take here and stay at it", control.name)

    def add_bank_control(self, control):
        bank = self.banks.get(control.get("capacitor").lower())
        kind, phase = control.get("type", "current").strip().lower(), control.get("ptphase", "1").strip().lower()
        on, off = control.number("onsetting", 300.0), control.number("offsetting", 200.0)
        if on >= off:                                      # not a voltage band, such as the defaults 300 and 200
            on, off = control.number("vmin", 115.0), control.number("vmax", 126.0)
        if not kind.startswith("volt") or bank is None or phase in ("max", "min") or on >= off:
            return self.note("Capacitor controls other than by voltage are left out; the banks stay as the script sets "
                             "them", control.name)
        if control.get("vbus"):
            bus = control.get("vbus").lower().split(".")[0]
            nodes = sorted(self.nodes.get(bus, ()))
        else:
            element = self.script.element(control.get("element"))
            ends = self.ends.get(element)
            bus, nodes = ends[self.read.count(control, "terminal", 1) - 1] if ends else ("", [])
        if bus not in self.index:
            raise ConversionError(f"{control} measures at an element that is not in the circuit")
        index, at = self.at(control, bus, [node for node in nodes if node % 4])
        phases = at if phase == "avg" else [at[min(int(phase), len(at)) - 1]]
        volts = self.net.bus_kv[index] * 1000 / SQRT3 / control.number("ptratio", 60.0)
        self.net.bank_control(bank, index, phases, on / volts, off / volts)

    # ---- settling the controls --------------------------------------------------------

    def settle(self, net):
        """Bring the regulators and voltage-controlled banks to rest, and write their positions."""
        table, controllers = net["trafo1ph"], net["controller"]
        live = net["bus"].in_service
        if self.script.options.get("controlmode", "static").startswith("t"):
            return                                         # they wait for time to pass, so nothing has moved yet
        self.regulators = [r for r in self.regulators if live[r.unit.coils[r.tapped].bus, 0]]
        for r in self.regulators:
            coil = r.unit.coils[r.tapped]
            r.least, r.top = (round((edge - 1) / coil.step) if coil.step > 0 else 0 for edge in (coil.least, coil.most))
            r.tap = min(max(round((coil.tap - 1) / coil.step), r.least), r.top) if coil.step > 0 else 0
            r.rows = [(r.unit.index, coil.bus, circuit) for circuit in range(r.unit.phases)]
        switched = any(hasattr(control, "shunt_indices") for control in controllers.object)
        if not self.regulators and not switched:
            return
        # For the search every regulator is given a control, which lets the solver change its tap cheaply.
        spare = [SimpleNamespace(trafo_top_level_index=r.unit.index, tap_side_bus=r.unit.coils[1].bus, side="lv",
                                 tap_phases=[a or b for a, b in r.unit.coils[1].pairs], mode="gang", vm_lower_pu=0.5,
                                 vm_upper_pu=2.0)
                 for r in self.regulators if not r.following and r.tapped == 1 and len(r.unit.coils) == 2]
        trial = dict(net, controller=pd.DataFrame({"in_service": True, "object": pd.Series(
            [*controllers.object, *spare], dtype=object)}))
        network = _Trial(trial, self.regulators)
        reason = self.search(network)
        network.write(net)
        if reason:
            warn(f"{reason}; taps and banks are held as they were last.")
            net["controller"] = controllers.iloc[[not hasattr(c, "trafo_top_level_index") and not hasattr(
                c, "shunt_indices") for c in controllers.object]]

    def search(self, network):
        """Move the taps as OpenDSS does, and then let the controls that stay active act by the rule of
        3PHUPFFM. Return why that did not come to rest, if it did not."""
        seen, by_rule = set(), set()
        for _ in range(MAX_CONTROL_PASSES):
            if not network.solve():
                return "The power flow does not converge while the controls act"
            due = []                                       # (delay, regulator, tap)
            for r in self.regulators:
                if r.name not in by_rule:
                    steps, delay = self.move(network, r)
                    tap = min(max(r.tap + steps, r.least), r.top)
                    due += [(delay, r, tap)] if tap != r.tap else []
            for delay, r, tap in due:                      # the quickest act, and then all measure again
                if delay <= min(due, key=lambda move: move[0])[0]:
                    r.tap = tap
            if not due:
                changed = network.step()
                if changed is None:
                    return None
                by_rule |= changed
            state = network.key()
            if state in seen:
                return "The controls in the script keep switching"
            seen.add(state)
        return "The controls in the script do not settle"

    def move(self, network, r):
        """The tap change that OpenDSS makes at once, 70 % of what the middle of the band asks for, and
        the delay before it."""
        coil = r.unit.coils[r.at]
        bus, pairs = r.remote or (coil.bus, coil.pairs)
        volts = np.array([network.volts(bus, a) - network.volts(bus, b) for a, b in pairs]) / r.ratio
        if r.phase in ("max", "min"):
            at = int(getattr(np, "arg" + r.phase)(abs(volts)))
        else:
            at = min(int(r.phase) if r.phase.isdigit() else 1, len(volts)) - 1
        measured = volts[at]
        if (r.z or r.size) and r.remote is None:
            current = self.current(network, r, at) / r.amps          # into the winding
            measured = abs(measured) - abs(current) * r.size if r.size else measured + r.z * current
        need = r.vreg - abs(measured)
        if r.limit > 0 and abs(volts[at]) > r.limit:
            need = r.limit - abs(volts[at])
        elif abs(need) <= r.band / 2:
            return 0, 0.0
        step = r.unit.coils[r.tapped].step
        if step <= 0:
            return 0, 0.0
        delay = r.delay / min(10.0, 2 * abs(need) / r.band) if r.inverse and r.band > 0 else r.delay
        steps = round(need * r.ratio / coil.volts / step) * (1 if r.tapped == r.at else -1)
        return int(math.copysign(min(max(int(0.7 * abs(steps)), 1), r.most), steps)) if steps else 0, delay

    def current(self, network, r, conductor):
        """Current in A into a conductor of the measured winding."""
        total = 0j
        for circuit in range(r.unit.phases):
            taps = [1 + r.tap * coil.step if k == r.tapped else coil.tap for k, coil in enumerate(r.unit.coils)]
            volts = np.array([(network.volts(coil.bus, coil.pairs[circuit][0]) - network.volts(
                coil.bus, coil.pairs[circuit][1])) / coil.volts / tap for coil, tap in zip(r.unit.coils, taps)])
            amps = (r.unit.y @ volts)[r.at] * r.unit.va / r.unit.coils[r.at].volts / taps[r.at]
            pairs = r.unit.coils[r.at].pairs
            total += amps * ((circuit == conductor) - (pairs[circuit][1] == pairs[conductor][0]))
        return total


class _Trial:
    """The network while its controls are brought to rest."""

    def __init__(self, net, regulators):
        self.net, self.regulators, self.voltage, self.held = net, regulators, None, None
        self.write(net)
        self.load()

    def load(self):
        self.feeder = load_smartds(self.net)
        self.cap = np.array(self.feeder.saved_state.cap, bool) if self.voltage is None else self.cap
        buses = self.feeder.buses
        self.terminal = {(int(bus), int(phase)): int(at) for bus, phase, at in zip(
            buses["bus_index"], buses["bus_phase"], buses["bus_terminal"])}
        owner = {row: r for r in self.regulators for row in r.rows}
        self.owner = [owner[tuple(row)] for row in map(tuple, np.asarray(self.feeder.reg_row).tolist())]
        self.fixed = [r for r in self.regulators if all(r is not other for other in self.owner)]
        self.held = [r.tap for r in self.fixed]
        table = self.net["bus"].vn_kv
        self.scale = {bus: kv * 1000 / SQRT3 for bus, kv in table.xs(0, level=1).items()}

    def state(self):
        return ControlState(np.array([r.tap for r in self.owner], np.int64), self.cap)

    def key(self):
        return tuple(r.tap for r in self.regulators), self.cap.tobytes()

    def solve(self):
        if [r.tap for r in self.fixed] != self.held:       # these taps are part of the network itself
            self.write(self.net)
            self.load()
        feeder, state = self.feeder, self.state()
        cold = feeder.base_voltage(feeder.baseline_source, state)
        for start in (self.voltage, cold):
            if start is not None and len(start) == len(cold):
                self.voltage, _, solved, _ = cci_solve(feeder, start, feeder.baseline_powers, state=state)
                if solved:
                    return True
        return False

    def volts(self, bus, phase):
        at = self.terminal.get((bus, phase), -1)
        return self.voltage[at] * self.scale[bus] if at >= 0 else 0j

    def step(self):
        """Let the controls that the tables keep act once; the names of the regulators that moved, or
        None if nothing did."""
        state = self.state()
        after = self.feeder.control_step(self.voltage, state)
        moved = {r.name: int(tap) for r, tap in zip(self.owner, after.tap) if r.following and tap != r.tap}
        if not moved and np.array_equal(after.cap, state.cap):
            return None
        for r in self.regulators:
            r.tap = moved.get(r.name, r.tap)
        self.cap = np.array(after.cap, bool)
        return set(moved)

    def write(self, net):
        for r in self.regulators:
            net["trafo1ph"].loc[net["trafo1ph"].index.isin(r.rows), "tap_pos"] = float(r.tap)
        if self.voltage is None:
            return
        shunts = net["asymmetric_shunt"]
        for row, closed in zip(self.feeder.cap_row, self.cap):
            bank = shunts.index.get_level_values(0) == row
            shunts.loc[bank, "closed"] = bool(closed)
            shunts.loc[bank, "q_mvar"] = shunts.loc[bank, "max_q_mvar"] * float(closed)


def from_dss(path, folder=None):
    """The tables of the circuit that a script defines. It reads other files only inside
    `folder`, which is that of the script unless given."""
    path = Path(path).resolve()
    return _Circuit(_Script(path, Path(folder or path.parent).resolve())).tables()

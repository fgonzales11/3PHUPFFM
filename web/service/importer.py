"""Networks that visitors send: from the chosen files to tables that 3PHUPFFM loads.

The readers are those of `networks.converter`, except for OpenDSS scripts: there the OpenDSS
engine runs them, here `dss_reader` only reads them. Nothing in a file is ever run, and the
files are read in a process of its own with a time limit: `python -m service.importer FOLDER`.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import resource
import subprocess
import sys
import tempfile
import traceback
import warnings
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from networks.converter import ConversionWarning, check, convert
from threephupffm import smartds

from . import dss_reader

MAX_BYTES = 50_000_000              # of one upload
MAX_FILES = 500
MAX_UNPACKED_BYTES = 300_000_000
MAX_UNPACKED_FILES = 5_000
MAX_TERMINALS = 20_000              # one per phase or neutral of a bus
MAX_NOTES = 50
SECONDS = 90
FORMATS = {".dss": "OpenDSS", ".m": "MATPOWER", ".mat": "MATPOWER", ".raw": "PSS/E", ".dgs": "PowerFactory",
           ".xml": "CIM", ".rdf": "CIM"}
SUFFIXES = tuple(FORMATS)
CIM = (".xml", ".rdf")
PICKLES = (".pkl", ".pickle")       # not imported: opening one can run code


class ImportProblem(ValueError):
    """The chosen files cannot be imported; the message tells the user why."""


# ---------------------------------------------------------------------------
# Pickles
# ---------------------------------------------------------------------------
# Visitors cannot send any. The networks of the list are pickles, and so is the file in which the process
# below hands over its tables; that process has read a stranger's files, so its answer is opened with care.
# What pandas tables are made of. Pickles of older versions name the same things elsewhere.
_NUMPY = {"dtype", "ndarray", "_reconstruct", "scalar", "_frombuffer"}
_NUMPY_MODULES = {"numpy", *(f"numpy.{core}.{part}" for core in ("core", "_core") for part in ("multiarray", "numeric"))}
_PANDAS = {
    "pandas._libs.internals": {"_unpickle_block"},
    "pandas._libs.arrays": {"__pyx_unpickle_NDArrayBacked"},
    "pandas.core.frame": {"DataFrame"},
    "pandas.core.series": {"Series"},
    "pandas.core.indexes.base": {"Index", "_new_Index"},
    "pandas.core.indexes.multi": {"MultiIndex"},
    "pandas.core.indexes.range": {"RangeIndex"},
    "pandas.core.indexes.numeric": {"Int64Index", "UInt64Index", "Float64Index"},
    "pandas.core.indexes.category": {"CategoricalIndex"},
    "pandas.core.internals.managers": {"BlockManager", "SingleBlockManager"},
    "pandas.core.internals.blocks": {"new_block"},
    "pandas.core.arrays.categorical": {"Categorical"},
    "pandas.core.arrays.string_": {"StringArray", "StringDtype"},
    "pandas.core.arrays.integer": {"IntegerArray", "Int32Dtype", "Int64Dtype"},
    "pandas.core.arrays.floating": {"FloatingArray", "Float64Dtype"},
    "pandas.core.arrays.boolean": {"BooleanArray", "BooleanDtype"},
    "pandas.core.dtypes.dtypes": {"CategoricalDtype"},
}
_PLAIN = {("builtins", name) for name in ("bool", "bytearray", "complex", "dict", "float", "frozenset", "int", "list",
                                          "object", "range", "set", "slice", "str", "tuple")} | {
    ("types", "SimpleNamespace"), ("collections", "OrderedDict"), ("copyreg", "_reconstructor"),
    ("_codecs", "encode")}


class _Ignored:
    """Stands in for every other object in a pickle. It takes what it is given and does nothing."""

    def __new__(cls, *_, **__):
        return object.__new__(cls)

    def __init__(self, *_, **__):
        pass

    def __call__(self, *_, **__):
        return self

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update({key: value for key, value in state.items() if isinstance(key, str)})

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass

    def extend(self, values):
        pass

    add = append


class _Guard(pickle.Unpickler):
    """Hands out only the names above, so that opening a pickle cannot import or run anything else."""

    def find_class(self, module, name):
        module = module.replace("__builtin__", "builtins").replace("copy_reg", "copyreg")
        if (module in _NUMPY_MODULES and name in _NUMPY or name in _PANDAS.get(module, ())
                or (module, name) in _PLAIN):
            return super().find_class(module, name)
        return _Ignored


class SafeUnpickler(smartds.NetworkUnpickler, _Guard):
    """The package's reader of network pickles, with its fallback replaced by :class:`_Guard`."""


smartds.NetworkUnpickler = SafeUnpickler      # used by read_network, and so by every pickle opened here


def is_pickle(path: Path) -> bool:
    """By its name, or by its first bytes if it was given another one. (Pickles of protocols 0 and 1 are plain
    text without a mark; the readers of the other types refuse them like any text they do not know.)"""
    with path.open("rb") as file:
        start = file.read(2)
    return path.suffix.lower() in PICKLES or len(start) == 2 and start[0] == 0x80 and 2 <= start[1] <= 5


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def unpack(body: bytes, folder: Path) -> None:
    """Write the files of a request to `folder`. The first line of the body lists them as
    JSON, `[{"name": ..., "size": ...}]`; their contents follow in that order."""
    head, _, content = body.partition(b"\n")
    try:
        files = [(str(file["name"]), int(file["size"])) for file in json.loads(head)]
    except (KeyError, TypeError, ValueError) as error:
        raise ImportProblem("The request does not list its files") from error
    if not 0 < len(files) <= MAX_FILES or min(size for _, size in files) < 0 or sum(size for _, size in files) != len(content):
        raise ImportProblem(f"The files are incomplete, or more than {MAX_FILES}")
    at = 0
    for name, size in files:
        name = re.sub(r"[\x00-\x1f]", "", re.split(r"[\\/]", name)[-1])[-200:]
        if name.strip(". ") and not name.startswith("."):
            if (folder / name).exists():
                raise ImportProblem(f"Two files are called {name}. Import the folder as a .zip, which keeps them apart")
            (folder / name).write_bytes(content[at:at + size])
        at += size


def collect(folder: Path) -> list[Path]:
    """Unpack the archives in `folder` and return all files."""
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() != ".zip":
            continue
        target = folder / f"{path.stem} (zip)"
        try:
            with zipfile.ZipFile(path) as archive:
                members = [m for m in archive.infolist() if not m.is_dir() and "__MACOSX" not in m.filename]
                if len(members) > MAX_UNPACKED_FILES or sum(m.file_size for m in members) > MAX_UNPACKED_BYTES:
                    raise ImportProblem(f"{path.name} is too large to unpack here "
                                        f"(limit {MAX_UNPACKED_BYTES // 10**6} MB, {MAX_UNPACKED_FILES:,} files)")
                for member in members:
                    archive.extract(member, target)       # drops leading slashes and ".."
        except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as error:     # RuntimeError: a password
            raise ImportProblem(f"{path.name} cannot be unpacked: {error}") from error
    return sorted(file for file in folder.rglob("*") if file.is_file() and not file.name.startswith("."))


_CIRCUIT = re.compile(r"^\s*new\s+(?:object\s*=\s*)?[\"']?circuit\.", re.I | re.M)
_REFERENCE = re.compile(r"^\s*(?:redirect|compile)\s*[=\s]\s*(\"[^\"]+\"|'[^']+'|\([^)]+\)|\[[^\]]+\]|\{[^}]+\}|[^\s!]+)",
                        re.I | re.M)


def _main_script(scripts: list[Path]) -> Path:
    """The OpenDSS file to start from: it defines the circuit, itself or through a file it reads. A file
    called master comes first, then the only one that no other file reads."""
    texts = {path: path.read_text(encoding="utf-8", errors="replace") for path in scripts}
    plain = dss_reader.plain
    reads = {path: {plain(re.split(r"[\\/]", name.strip("\"'()[]{} "))[-1]) for name in _REFERENCE.findall(text)}
             for path, text in texts.items()}
    defining = [path for path, text in texts.items() if _CIRCUIT.search(text)]
    if not defining:
        raise ImportProblem("None of the .dss files defines a circuit (\"New Circuit...\"). Choose the main file together "
                            "with the files it reads")
    direct, more = list(defining), list(defining)
    while more:
        names = {plain(path.name) for path in defining}
        more = [path for path in scripts if path not in defining and reads[path] & names]
        defining += more
    for choice in ([path for path in defining if path.stem.lower() == "master"],
                   [path for path in defining if "master" in path.stem.lower()],
                   [path for path in defining if not any(plain(path.name) in reads[other] for other in defining
                                                         if other != path)],
                   direct):
        if len(choice) == 1:
            return choice[0]
    names = sorted({path.name for path in direct})
    raise ImportProblem(f"Several files define a circuit: {', '.join(names[:6])}{' and more' if len(names) > 6 else ''}. "
                        "Choose the main one and the files it reads, or the main one next to the .zip")


def main_file(files: list[Path], folder: Path) -> Path:
    """The file that holds the network. One chosen next to an archive goes before those inside. For a CIM
    model in several files it is the folder that holds them all. Pickles are never chosen."""
    pickles = dict.fromkeys(path for path in files if is_pickle(path))
    networks = [path for path in files if path.suffix.lower() in SUFFIXES and path not in pickles]
    if not networks:
        problem = f"{next(iter(pickles)).name} is a pickle file, which cannot be imported" if pickles else "No network among the files"
        raise ImportProblem(f"{problem}. These types can be imported: {', '.join(SUFFIXES)}, or a .zip with them")
    others = [path for path in networks if path.suffix.lower() not in CIM]     # XML files also go along with these
    if not others:
        return networks[0] if len(networks) == 1 else Path(os.path.commonpath([path.parent for path in networks]))
    networks = [path for path in others if path.parent == folder] or others
    scripts = [path for path in networks if path.suffix.lower() == ".dss"]
    if scripts and len(scripts) == len(networks):
        return scripts[0] if len(scripts) == 1 else _main_script(scripts)
    if len(networks) > 1:
        raise ImportProblem("Import one network at a time. Found " + ", ".join(path.name for path in networks[:6])
                            + (" and more" if len(networks) > 6 else ""))
    return networks[0]


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------
def read(path: Path, folder: Path) -> tuple[dict, list[str]]:
    """The tables of a network and what the reader had to assume."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if path.suffix.lower() == ".dss":
            net = dss_reader.from_dss(path, folder)
        else:
            net = convert(path)
        notes = [str(item.message) for item in caught if issubclass(item.category, ConversionWarning)]
    if len(net["bus"]) > 2 * MAX_TERMINALS:
        raise ImportProblem(f"{path.name} is too large for this page, which takes {MAX_TERMINALS:,} terminals "
                            "(one per phase or neutral of a bus)")
    net = complete(net)
    result = check(net)
    if not result["solved"]:
        notes.insert(0, result["reason"][:1].upper() + result["reason"][1:] + ".")
    return net, list(dict.fromkeys(notes))


def complete(net: dict) -> dict:
    """Add what the loader can do without but the page shows: names, positions, and an empty table of switches."""
    net = dict(net)
    for table, kind in (("bus", "bus"), ("line", "line"), ("trafo1ph", "transformer"), ("asymmetric_load", "load"),
                        ("asymmetric_sgen", "generator"), ("asymmetric_shunt", "shunt")):
        frame = net.get(table)
        if isinstance(frame, pd.DataFrame) and "name" not in frame:
            net[table] = frame.assign(name=[f"{kind} {number}" for number in frame.index.get_level_values(0)])
    if net.get("switch") is None:
        net["switch"] = pd.DataFrame(columns=["name", "bus", "phase", "element", "et", "closed", "r_ohm"],
                                     index=pd.MultiIndex.from_tuples([], names=["index", "circuit"]))
    elif "name" not in net["switch"]:
        net["switch"] = net["switch"].assign(name=[f"switch {number}" for number in net["switch"].index.get_level_values(0)])
    for table in ("asymmetric_load", "asymmetric_sgen"):
        if "scaling" not in net[table]:
            net[table] = net[table].assign(scaling=1.0)
    if net.get("controller") is None:
        net["controller"] = pd.DataFrame({"object": pd.Series(dtype=object)})
    place(net)
    return net


def place(net: dict) -> None:
    """Give every bus a position in `bus_geo`: longitude and latitude if the coordinates in the file look like
    them, x and y in km scaled to `SIZE_KM` for others, and a drawing as a tree without any. A bus without
    coordinates is put at the nearest bus that has some."""
    given, columns = net.get("bus_geodata"), ("x", "y")
    buses = sorted({int(bus) for bus in net["bus"].index.get_level_values(0)})
    known = {}
    if isinstance(given, pd.DataFrame) and set(columns) <= set(given):
        xy = given[list(columns)].groupby(level=0).first().apply(pd.to_numeric, errors="coerce").dropna()
        xy = xy[np.isfinite(xy).all(axis=1) & (xy != 0).any(axis=1)]           # 0, 0 means not set
        known = {int(bus): (float(x), float(y)) for bus, x, y in xy.itertuples() if int(bus) in set(buses)}
    near = _neighbours(net)
    earth = False
    if len(known) < max(2, len(buses) // 10) or len(set(known.values())) < 2:
        known = _tree(net, near, buses)
    else:
        x, y = np.array(list(known.values())).T
        # Feet, metres or pixels can also be small numbers; those of a feeder on Earth lie close together.
        earth = (abs(x).max() <= 180 and abs(y).max() <= 85 and max(np.ptp(x), np.ptp(y)) < 3
                 and min(abs(x).min(), abs(y).min()) > 1)
        if not earth:
            size = max(np.ptp(x), np.ptp(y)) / SIZE_KM
            known = {bus: ((a - x.min()) / size, (b - y.min()) / size) for bus, (a, b) in known.items()}
        reached = list(known)
        for bus in reached:                                    # grows while it is read
            for other in near[bus]:
                if other not in known:
                    known[other] = known[bus]
                    reached.append(other)
        middle = tuple(np.mean(list(known.values()), axis=0))
        known = {bus: known.get(bus, middle) for bus in buses}
    net["bus_geo"] = pd.DataFrame.from_dict(known, orient="index", columns=["Longitude", "Latitude"] if earth else ["x", "y"])


SIZE_KM = 5.0


def _neighbours(net: dict) -> dict:
    near, line, switch = defaultdict(list), net["line"], net["switch"]
    links = [*zip(line.from_bus, line.to_bus)]
    links += [(a, b) for a, b, kind in zip(switch.bus, switch.element, switch.et) if str(kind) == "b"]
    for _, group in net["trafo1ph"].groupby(level=0):
        ends = list(dict.fromkeys(group.index.get_level_values("bus")))
        links += [(ends[0], other) for other in ends[1:]]
    for a, b in links:
        near[int(a)].append(int(b))
        near[int(b)].append(int(a))
    return near


def _tree(net: dict, near: dict, buses: list) -> dict:
    """Positions by distance from the source, with the ends of the branches side by side."""
    source = int(net["ext_grid_sequence"]["bus"].iloc[0])
    depth, children, order = {}, defaultdict(list), []
    for start in (source, *buses):                         # the others: parts that are not connected
        if start in depth:
            continue
        depth[start], first = 0, len(order)
        order.append(start)
        for bus in _walk(order, first):
            for other in near[bus]:
                if other not in depth:
                    depth[other] = depth[bus] + 1
                    children[bus].append(other)
                    order.append(other)
    side, seen, stack = {}, 0, [bus for bus in reversed(order) if depth[bus] == 0]
    path = []
    while stack:
        bus = stack.pop()
        path.append(bus)
        if not children[bus]:
            side[bus] = seen
            seen += 1
        stack.extend(reversed(children[bus]))
    for bus in reversed(path):
        if children[bus]:
            side[bus] = (side[children[bus][0]] + side[children[bus][-1]]) / 2
    deepest, widest = max(max(depth.values()), 1), max(seen - 1, 1)
    return {bus: (SIZE_KM * depth[bus] / deepest, -SIZE_KM * side[bus] / widest) for bus in buses}


def _walk(order, first):
    """The entries from `first` on, with those added meanwhile."""
    while first < len(order):
        yield order[first]
        first += 1


def label(path: Path, folder: Path) -> str:
    """The name of the file, or of its folder for a Master.dss, or what the files of a CIM model have in common."""
    if path == folder:
        names = {file.stem for file in path.rglob("*") if file.suffix.lower() in CIM}
        stem = os.path.commonprefix(sorted(names)).strip(" _-.") or "CIM model"
    elif path.is_dir():
        stem = path.name.removesuffix(" (zip)")
    else:
        stem = path.parent.name.removesuffix(" (zip)") \
            if path.stem.lower() == "master" and path.parent != folder else path.stem
    return re.sub(r"\s+", " ", "".join(c if c.isprintable() else " " for c in stem)).strip()[:40] or "network"


# ---------------------------------------------------------------------------
# In a process of its own
# ---------------------------------------------------------------------------
def load(body: bytes) -> tuple[dict, dict]:
    """The tables of the network in a request, and `{"label", "subset", "notes"}`."""
    with tempfile.TemporaryDirectory() as place_, tempfile.TemporaryDirectory() as out:
        folder, target = Path(place_).resolve(), Path(out) / "network.pkl"
        unpack(body, folder)
        try:
            done = subprocess.run([sys.executable, "-m", "service.importer", str(folder), str(target)],
                                  capture_output=True, text=True, timeout=SECONDS)
        except subprocess.TimeoutExpired as error:
            raise ImportProblem(f"Reading the network took more than {SECONDS} seconds") from error
        lines = done.stdout.splitlines()
        if done.returncode or not lines:
            print(done.stderr[-2000:], file=sys.stderr)
            raise ImportProblem("The network could not be read. It may be too large for this page")
        about = json.loads(lines[-1])
        if "error" in about:
            raise ImportProblem(about["error"])
        return smartds.read_network(target), about


def main(folder: Path, target: Path) -> dict:
    try:
        path = main_file(collect(folder), folder)
        net, notes = read(path, folder)
        smartds.export_network(net, target, keep=("bus_geo",))
        if len(notes) > MAX_NOTES:
            notes[MAX_NOTES:] = [f"And {len(notes) - MAX_NOTES} more."]
        return {"label": label(path, folder), "subset": "CIM" if path.is_dir() else FORMATS[path.suffix.lower()],
                "notes": notes}
    except MemoryError:                                    # compact networks need the most
        return {"error": "The network needs more memory than this page can give it"}
    except Exception as error:
        if not isinstance(error, ValueError) or not str(error):
            traceback.print_exc()
            return {"error": f"The network could not be read ({type(error).__name__})"}
        return {"error": str(error).replace(f"{folder}/", "").replace(f"{folder}: ", "")[:1000]}


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS))
    if sys.platform == "linux":
        resource.setrlimit(resource.RLIMIT_DATA, (3 * 2**30, 3 * 2**30))
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2]))))

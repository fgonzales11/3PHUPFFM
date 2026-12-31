"""Convert network models from other tools to the tables that 3PHUPFFM loads.

From the root of the repository::

    python -m networks.converter Master.dss feeder.pkl

or in Python::

    from networks.converter import convert
    from threephupffm.smartds import load_smartds

    feeder = load_smartds(convert("Master.dss"))

To add a format, write a ``from_<tool>(path, ...)`` function that fills a
:class:`.builder.Builder`, and list it in :data:`FORMATS`.
"""

from importlib import import_module
import inspect
from pathlib import Path
import pickle
import sys

import numpy as np
import pandas as pd

try:
    import threephupffm  # noqa: F401  (installed with pip)
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))      # fall back to the checkout

from threephupffm.physics import cci_solve
from threephupffm.smartds import EXPORT_KEYS, load_smartds, read_network

from .builder import PLAUSIBLE_PU, ConversionError, ConversionWarning, warn

# name: (file suffixes, reader)
FORMATS = {
    "cim": ((".xml", ".rdf", ".zip"), "cim.from_cim"),
    "cyme": ((".db", ".sqlite", ".sqlite3", ".mdb", ".sxst", ".txt"), "cyme.from_cyme"),
    "matpower": ((".m", ".mat"), "matpower.from_matpower"),
    "multiconductor": ((".pkl", ".pickle"), "from_multiconductor"),
    "opendss": ((".dss",), "opendss.from_opendss"),
    "powerfactory": ((".dgs",), "powerfactory.from_powerfactory"),
    "psse": ((".raw",), "psse.from_psse"),
}


def convert(path, format=None, **options):
    """Read a network model and return its tables, ready for ``load_smartds``.

    The file suffix selects the format unless ``format`` names one of :data:`FORMATS`.
    ``options`` go to the reader of that format, for example ``network="F1"`` for CYME.
    Assumptions are reported as :class:`ConversionWarning`; what cannot be converted raises
    :class:`ConversionError`.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if format is None and path.is_dir():                 # a CYME text export, or the files of one CGMES model
        inside = {child.suffix.lower() for child in path.iterdir()}
        format = "cyme" if ".txt" in inside and not inside & set(FORMATS["cim"][0]) else "cim"
    if format is None:
        format = next((name for name, (suffixes, _) in FORMATS.items() if suffix in suffixes), None)
    if suffix == ".accdb":
        raise ConversionError(f"{path}: .accdb databases are not supported; save it as an Access 2000-2003 .mdb")
    if format not in FORMATS:
        raise ConversionError(f"{path}: cannot recognise this file type. Known are " + "; ".join(
            f"{name} ({', '.join(suffixes)})" for name, (suffixes, _) in FORMATS.items()))
    if not (path.is_file() or (format in ("cim", "cyme") and path.is_dir())):
        raise ConversionError(f"{path}: file not found")
    module, _, function = FORMATS[format][1].rpartition(".")
    reader = getattr(import_module(f".{module}", __name__), function) if module else globals()[function]
    unknown = sorted(options.keys() - inspect.signature(reader).parameters.keys())
    if unknown:
        raise ConversionError(f"{', '.join(unknown)} does not apply to {format} files")
    return reader(path, **options)


def from_multiconductor(path):
    """Take the tables out of a multiconductor or SMART-DS pickle. Only open files you trust."""
    try:
        source = read_network(path)
    except (AttributeError, EOFError, ImportError, IndexError, KeyError, ValueError, pickle.UnpicklingError) as exc:
        raise ConversionError(f"{path}: not a readable network pickle ({exc})") from exc
    net = {key: source[key] for key in (*EXPORT_KEYS, "bus_geodata", "source_url") if source.get(key) is not None}
    for table in ("asymmetric_load", "asymmetric_sgen"):
        frame = net[table] = net[table].copy()
        shares = [column for column in frame if column.startswith(("const_z_", "const_i_"))]
        dependent = frame[shares].fillna(0).ne(0).any(axis=1) & frame.in_service.astype(bool)
        if dependent.any():
            warn(f"{frame.p_mw[dependent].sum():.4g} MW in {table} depends on the voltage and is held at its nominal "
                 "power, because 3PHUPFFM has only constant-power loads.")
            frame[shares] = 0.0
    return net


def check(net):
    """Load a converted network as 3PHUPFFM does, solve it exactly and summarise the result.

    ``partial_buses`` counts the buses without all three phases and ``unbalance_percent`` is the
    largest negative-sequence voltage at the others.
    """
    try:
        feeder = load_smartds(net)
        source = feeder.baseline_source
        voltage, _, solved, _ = cci_solve(feeder, feeder.base_voltage(source), feeder.baseline_powers)
    except (KeyError, RuntimeError, ValueError) as exc:             # RuntimeError: a singular matrix
        return {"solved": False, "reason": f"3PHUPFFM cannot load the network: {exc}"}
    buses = feeder.buses
    live = (buses["bus_terminal"] >= 0) & (buses["bus_phase"] > 0)
    at, phase, names = buses["bus_index"][live], buses["bus_phase"][live], buses["bus_name"][live]
    voltage = voltage[buses["bus_terminal"][live]]
    size = abs(voltage)
    low, high = float(size.min()), float(size.max())
    reason = "" if solved else "the power flow does not converge"
    if solved and not PLAUSIBLE_PU[0] < low <= high < PLAUSIBLE_PU[1]:
        reason = f"the power flow ends at implausible voltages, {low:.2f} to {high:.2f} pu"
    elif solved and "case_vm_pu" in net:
        case = net["case_vm_pu"]                                      # by bus, or by bus and phase
        keys = at if case.index.nlevels == 1 else pd.MultiIndex.from_arrays([at, phase])
        expected = case.reindex(keys).to_numpy()                      # NaN at buses that the converter added
        worst = np.nanargmax(abs(size - expected))
        if abs(size - expected)[worst] > 1e-3:
            reason = (f"3PHUPFFM's exact solver ends at another solution than the power flow of the case itself: "
                      f"{size[worst]:.3f} instead of {expected[worst]:.3f} pu at bus {names[worst]}")
    load, generation = (net[table][net[table].in_service.astype(bool)] for table in ("asymmetric_load",
                                                                                      "asymmetric_sgen"))
    numbers, row, phases = np.unique(at, return_inverse=True, return_counts=True)
    abc = np.zeros((len(numbers), 3), complex)
    abc[row, phase - 1] = voltage
    a = np.exp(2j * np.pi / 3)
    positive, negative = abs(abc[phases == 3] @ np.array([[1, 1], [a, a * a], [a * a, a]])).T
    return {"solved": not reason, "reason": reason, "buses": len(numbers), "partial_buses": int((phases < 3).sum()),
            "unbalance_percent": float(100 * np.max(negative / positive, initial=0.0)),
            "load_mw": float(load.p_mw.sum()), "load_mvar": float(load.q_mvar.sum()),
            "generation_mw": float(generation.p_mw.sum()), "vm_min_pu": low, "vm_max_pu": high,
            "vm_min_bus": str(names[size.argmin()])}

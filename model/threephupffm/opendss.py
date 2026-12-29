"""Import SMART-DS distribution feeders from their OpenDSS files.

    python -m threephupffm.opendss SFO.zip --out networks/sfo --list feeders.txt

Reads each feeder's `Master.dss` straight from a folder or zip archive (nothing is unpacked
and OpenDSS is not needed) and writes the phase-terminal tables that `load_smartds` reads.
Anything the reader does not know is an error, never a silent omission.

- Lines keep their full R, X and C matrices. A line whose code names a switching device is an
  ideal switch, open when `enabled=n`.
- Centre-tapped service transformers become one primary coil (phase-neutral or phase-phase)
  and two 120 V coils. Phases 1 and 2 of a service are its legs, not phases A and B.
- Loads are constant power. A two-wire `delta` service load is connected between the legs:
  OpenDSS itself reads that notation as an open delta to ground, half of it at 58 % voltage.
- Capacitor controls use their Vmin / Vmax as switching thresholds; regulators are ganged.

The reading of the files follows a converter written for the SMART-DS Austin feeders.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .corpus import STANDARD_RANGE
from .physics import settle
from .smartds import export_network, load_smartds
from .synthetic import Tables, save_state

SQRT3 = np.sqrt(3)
DEVICES = {"padswitch": "LBS", "elbswitch": "LBS", "loadbreak_switch": "LBS", "disconnect_switch": "DS",
           "goab_disswitch": "DS", "disswitch": "DS", "breaker": "CB", "recloser": "RC", "fuse": "FU"}
DEVICE = re.compile("|".join(DEVICES), re.I)
PROPERTY = re.compile(r'([%\w.\-]+)\s*=\s*(\([^)]*\)|\[[^\]]*\]|"[^"]*"|[^\s,]+)')
KNOWN = {"circuit", "line", "linecode", "transformer", "load", "capacitor", "capcontrol", "regcontrol", "fuse"}


def _statements(folder, name):
    for line in (folder / name).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.split("!")[0].strip()
        if line.lower().startswith("redirect "):
            yield from _statements(folder, line.split(None, 1)[1])
        elif line:
            yield line


def read_circuit(folder):
    """`{class: {name: [(property, value), ...]}}` of a Master.dss and all it redirects to."""
    found = defaultdict(dict)
    for line in _statements(folder, "Master.dss"):
        if line.lower().startswith("new "):
            head, _, text = line[4:].partition(" ")
            kind, _, name = head.lower().partition(".")
            found[kind].setdefault(name, []).extend((k.lower(), v) for k, v in PROPERTY.findall(text))
        elif line.startswith("~"):
            raise ValueError("Continued statements are unsupported")
    if unknown := set(found) - KNOWN:
        raise ValueError(f"Unsupported OpenDSS elements: {sorted(unknown)}")
    return found


def _terminal(text):
    bus, *nodes = text.lower().split(".")
    return bus, tuple(int(n) for n in nodes)


def _matrix(text):
    return np.array([[float(v) for v in row.split()] for row in text.strip("()[]").split("|")])


def _line_code(properties, hz):
    p = dict(properties)
    if p["units"].lower() != "km":
        raise ValueError(f"Line code in {p['units']}")
    z = _matrix(p["rmatrix"]) + 1j * _matrix(p["xmatrix"])
    n = len(z)                      # without a Cmatrix OpenDSS keeps C1 = 3.4 and C0 = 1.6 nF
    c = _matrix(p["cmatrix"]) if "cmatrix" in p else np.full((n, n), -0.6) + 3.4 * np.eye(n)
    if z.shape != (n, n) or c.shape != (n, n) or n != int(p["nphases"]):
        raise ValueError("Line code matrices disagree with its phases")
    return z, c * (2 * np.pi * hz * 1e-3), float(p["normamps"])      # ohm/km, uS/km, A


_LISTS = {"buses": "bus", "kvs": "kv", "kvas": "kva", "conns": "conn", "%rs": "%r"}


def _windings(properties):
    windings, common, active = defaultdict(dict), {}, 0
    for key, value in properties:
        if key == "wdg":
            active = int(value) - 1
        elif key in _LISTS:
            for i, part in enumerate(re.split(r"[\s,]+", value.strip("()[] "))):
                windings[i][_LISTS[key]] = part
                active = i          # as in OpenDSS: a list leaves its last winding active
        elif key in ("bus", "kv", "kva", "conn", "%r"):
            windings[active][key] = value
        else:
            common[key] = value
    if "tap" in common or "%imag" in common:
        raise ValueError("Transformer with a fixed tap or magnetising current")
    count = int(common["windings"])
    if sorted(windings) != list(range(count)) or len({float(w["kva"]) for w in windings.values()}) != 1:
        raise ValueError("Unexpected transformer windings")
    if "%loadloss" in common and any("%r" not in w for w in windings.values()):
        raise ValueError("Winding resistance only given as load loss")
    return [windings[i] for i in range(count)], common


def _transformer_units(properties, bus_of):
    """Single-phase units for `Tables.transformer`, `{bus: line-to-line kV}`, and the two buses."""
    w, common = _windings(properties)
    kva, phases = float(w[0]["kva"]), int(common["phases"])
    r, xhl = [float(v.get("%r", 0.2)) for v in w], float(common.get("xhl", 7.0))
    ends, conn, kv = [_terminal(v["bus"]) for v in w], [v.get("conn", "wye").lower() for v in w], [float(v["kv"]) for v in w]
    iron = float(common.get("%noloadloss", 0.0)) / 100 * kva
    coil = lambda bus, a, b, volts, mva, r, x, loss: (bus, a, b, volts, mva, r, x, loss, loss / mva / 10 * (1 + 1e-9))
    if phases == 1 and len(w) == 3 and ends[1][1] == (1, 0) and ends[2][1] == (0, 2) and ends[1][0] == ends[2][0]:
        (hv, nodes), (lv, _) = ends[0], ends[1]
        nodes = tuple(n for n in nodes if n)
        if len(nodes) != (2 if conn[0] == "delta" else 1) or conn[1:] != ["wye", "wye"]:
            raise ValueError("Unexpected service transformer connection")
        xht, xlt = float(common["xht"]), float(common["xlt"])
        x = (xhl + xht - xlt) / 2, (xhl + xlt - xht) / 2, (xht + xlt - xhl) / 2
        if min(x) < 0:
            raise ValueError("Negative winding reactance")
        a, b = nodes if len(nodes) == 2 else (nodes[0], 0)
        units = [[coil(hv, a, b, kv[0], kva / 1e3, r[0], x[0], iron / 3)]
                 + [coil(lv, *leg, kv[k], kva / 2e3, r[k] / 2, x[k] / 2, iron / 3) for k, leg in ((1, (1, 0)), (2, (0, 2)))]]
        return units, {hv: kv[0] * (1 if b else SQRT3), lv: kv[1] * SQRT3}, (hv, lv), {hv: nodes, lv: (1, 2)}
    if phases == 3 and len(w) == 2 and all(e[1] in ((), (1, 2, 3), (1, 2, 3, 0)) for e in ends) \
            and conn in (["wye", "wye"], ["delta", "wye"], ["delta", "delta"]):
        units = []
        for k in range(3):
            # On delta-wye the wye side lags by 30 degrees; on delta-delta there is no shift.
            pairs = [(k + 1, 0) if c == "wye" else (k + 1, (k + 2) % 3 + 1) for c in conn]
            units.append([coil(ends[s][0], *pairs[s], kv[s] / (SQRT3 if conn[s] == "wye" else 1), kva / 3e3, r[s], xhl / 2, iron / 6)
                          for s in (0, 1)])
        return units, {ends[s][0]: kv[s] for s in (0, 1)}, (ends[0][0], ends[1][0]), {e[0]: (1, 2, 3) for e in ends}
    raise ValueError(f"Unsupported transformer: {phases} phases, {conn}, {[e[1] for e in ends]}")


def import_feeder(folder, hz=60):
    """Network tables of the feeder in `folder` (a `Path` or `zipfile.Path`), as published:
    capacitor banks closed, regulators in neutral."""
    circuit = read_circuit(folder)
    tables, phases, level, up = Tables(hz), defaultdict(set), {}, {}

    def root(bus):
        while up.setdefault(bus, bus) != bus:
            up[bus] = up[up[bus]]
            bus = up[bus]
        return bus

    codes = {name: _line_code(p, hz) for name, p in circuit["linecode"].items()}
    fused = {dict(p)["monitoredobj"].lower().removeprefix("line.") for p in circuit["fuse"].values()}
    lines, switches = [], []
    for name, properties in circuit["line"].items():
        p = dict(properties)
        (a, pa), (b, pb) = _terminal(p["bus1"]), _terminal(p["bus2"])
        code, km, closed = p["linecode"].lower(), float(p["length"]), p["enabled"].lower().startswith("y")
        if pa != pb or len(pa) != int(p["phases"]) or len(pa) != len(codes[code][0]) or 0 in pa or p["units"].lower() != "km":
            raise ValueError(f"Line {name}: unexpected connection")
        phases[a].update(pa); phases[b].update(pa)
        up[root(a)] = root(b)
        device = DEVICE.match(code)
        if device or name.endswith("_disconnect"):
            if km > 0.0011:
                raise ValueError(f"Switch {name} is {km} km long")
            switches.append((name, DEVICES[device[0].lower()] if device else "DS", a, b, pa, closed))
        elif not closed or name in fused or p["switch"].lower().startswith("y"):
            raise ValueError(f"Line {name}: unexpected switch, fuse or outage")
        else:
            lines.append((name, code, a, b, pa, km))

    regulated = {dict(p)["transformer"].lower(): dict(p) for p in circuit["regcontrol"].values()}
    if len(regulated) != len(circuit["regcontrol"]):
        raise ValueError("Two controls on one regulator")
    transformers, rated = [], defaultdict(list)
    for name, properties in circuit["transformer"].items():
        units, volts, ends, used = _transformer_units(properties, None)
        for bus, on in used.items():
            phases[bus].update(on)
            rated[root(bus)].append(volts[bus])
        transformers.append((name, units, ends))
    (_, source), = circuit["circuit"].items()
    source = dict(source)
    head = _terminal(source["bus1"])[0]
    phases[head].update((1, 2, 3))
    rated[root(head)].append(float(source["basekv"]))
    for group, volts in rated.items():
        if max(volts) / min(volts) > 1.001:
            raise ValueError(f"Connected buses at different voltages: {sorted(set(volts))}")
        level[group] = float(f"{volts[0]:.5g}")

    xy = {}
    for name in ("Buscoords.dss",):
        if (folder / name).exists():
            for line in (folder / name).read_text(errors="replace").splitlines():
                parts = line.replace(",", " ").split()
                if len(parts) == 3:
                    xy[parts[0].lower()] = float(parts[1]), float(parts[2])
    index = {bus: tables.bus(bus, level[root(bus)], sorted(on), xy.get(bus, (np.nan, np.nan)), neutral=0.0)
             for bus, on in phases.items()}

    for name, code, a, b, on, km in lines:
        z, y, amps = codes[code]
        tables.line(index[a], index[b], on, code, lambda: (z, y), km, amps, name)
    for name, kind, a, b, on, closed in switches:
        row = tables.next("switch")
        tables.rows["switch"] += [{"index": row, "circuit": c, "bus": index[a], "phase": p, "element": index[b], "et": "b",
                                   "type": kind, "closed": closed, "name": name, "r_ohm": 0.0} for c, p in enumerate(on)]
    for name, units, (hv, lv) in transformers:
        control = regulated.pop(name, None)
        taps = {index[lv]: dict(STANDARD_RANGE)} if control else None
        row = tables.transformer(name, [[(index[u[0]], *u[1:]) for u in unit] for unit in units], taps)
        if control:
            if control["winding"] != "2" or len(units) != 3 or {"r", "x"} & set(control):
                raise ValueError("Unsupported regulator control")
            volts = level[root(lv)] * 1e3 / SQRT3 / float(control["ptratio"])
            middle, half = float(control["vreg"]) / volts, float(control["band"]) / volts / 2
            tables.controllers.append(SimpleNamespace(
                trafo_top_level_index=row, tap_side_bus=index[lv], tap_phases=np.array([1, 2, 3]), side="lv", mode="gang",
                phasemode="gang", vm_lower_pu=np.full(3, middle - half), vm_upper_pu=np.full(3, middle + half),
                tap_side_coeff=-1, tap_sign=np.ones(3), R_comp=0.0, X_comp=0.0, control_by_tap_side_voltage=False))
    if regulated:
        raise ValueError("Regulator control without its transformer")

    for name, properties in circuit["load"].items():
        p = dict(properties)
        bus, on = _terminal(p["bus1"])
        conn, n, kv = p["conn"].lower(), int(p["phases"]), float(p["kv"])
        if p["model"] != "1" or set(on) != phases[bus] or n != len(on) or n not in (2, 3) \
                or abs(kv / level[root(bus)] - 1) > 1e-3 or (n == 2 and kv > 0.21):
            raise ValueError(f"Load {name}: unexpected model or connection")
        pairs = [(k, 0) for k in on] if conn == "wye" else [(1, 2)] if n == 2 else [(1, 2), (2, 3), (3, 1)]
        kw, kvar = float(p["kw"]) / len(pairs) / 1e3, float(p["kvar"]) / len(pairs) / 1e3
        tables.circuits("asymmetric_load", name, index[bus], [(a, b, kw, kvar, np.hypot(kw, kvar)) for a, b in pairs], conn)

    control = {dict(p)["capacitor"].lower(): dict(p) for p in circuit["capcontrol"].values()}
    for name, properties in circuit["capacitor"].items():
        p, c = dict(properties), control.pop(name, None)
        bus, on = _terminal(p["bus1"])
        if p["conn"].lower() != "wye" or p["phases"] != "3" or on or abs(float(p["kv"]) / level[root(bus)] - 1) > 1e-3 \
                or (c and c["type"].lower() != "voltage"):
            raise ValueError(f"Capacitor {name}: unexpected model")
        row, mvar = tables.next("asymmetric_shunt"), float(p["kvar"]) / 3e3
        volts = float(p["kv"]) * 1e3 / SQRT3 / float(c["ptratio"]) if c else np.nan
        tables.rows["asymmetric_shunt"] += [{
            "index": row, "circuit": k, "name": name, "bus": index[bus], "from_phase": k + 1, "to_phase": 0, "p_mw": 0.0,
            "q_mvar": mvar, "control_mode": "switched" if c else "fixed", "closed": True, "in_service": True,
            "v_threshold_on": float(c["vmin"]) / volts if c else np.nan, "v_threshold_off": float(c["vmax"]) / volts if c else np.nan,
            "max_q_mvar": mvar, "max_p_mw": 0.0} for k in range(3)]
        if c:
            tables.controllers.append(SimpleNamespace(shunt_indices=[(row, k) for k in range(3)],
                                                      bus_indices=[(index[bus], k) for k in (1, 2, 3)]))
    if control:
        raise ValueError("Capacitor control without its capacitor")
    tables.rows["ext_grid_sequence"] = [
        {"index": 0, "sequence": s, "name": "source", "bus": index[head], "from_phase": s + 1, "to_phase": 0,
         "vm_pu": float(source["pu"]) if s == 1 else 0.0, "va_degree": 0.0, "r_ohm": float(source["r0" if s == 0 else "r1"]),
         "x_ohm": float(source["x0" if s == 0 else "x1"]), "in_service": True} for s in range(3)]
    return tables.net()


# ---------------------------------------------------------------- command line

_ARCHIVES = {}
NOISE_LIMIT = 3e-9      # pu; labels accept steps up to 1e-8, so rounding noise has to stay well below


def solution_noise(feeder, start, powers, passes=10):
    """Step size (pu) the fixed point stalls at. Ungrounded delta secondaries hang on a very
    weak reference; where their noise nears the acceptance limit, solvable cases would be
    labelled as failures."""
    v, steps = np.array(start), []
    for _ in range(40 + passes):
        step = feeder.solve(feeder.residual(v, powers))
        v[feeder.free] -= step
        steps.append(np.abs(step).max())
    return float(max(steps[-passes:]))


def open_source(source):
    """Folder or zip archive as a path object; an archive is indexed once per process."""
    source = str(source)
    if source not in _ARCHIVES:
        _ARCHIVES[source] = zipfile.Path(zipfile.ZipFile(source)) if source.lower().endswith(".zip") else Path(source)
    return _ARCHIVES[source]


def list_feeders(source):
    """Folders (relative, posix) of all feeders: `.../<substation>--<feeder>/Master.dss`."""
    if str(source).lower().endswith(".zip"):
        with zipfile.ZipFile(source) as archive:
            names = archive.namelist()
    else:
        names = [p.relative_to(source).as_posix() for p in Path(source).rglob("Master.dss")]
    return sorted(n.rpartition("/")[0] for n in names if n.endswith("/Master.dss") and "--" in n.split("/")[-2])


def convert(source, folder, out_dir):
    """Import one feeder, let its controls come to rest, and write `<feeder>.pkl`."""
    name = folder.rsplit("/", 1)[-1]
    record = {"network": name, "folder": folder, "region": next((p for p in folder.split("/") if re.fullmatch(r"P\d+[RU]", p)), "")}
    try:
        net = import_feeder(open_source(source).joinpath(folder))
        feeder = load_smartds(net, name)
        noise = solution_noise(feeder, feeder.base_voltage(feeder.baseline_source), feeder.baseline_powers)
        if noise > NOISE_LIMIT and noise < 1e-5:
            raise ValueError("Voltage reference too weak (ungrounded delta secondary)")
        out = settle(feeder, feeder.baseline_powers, feeder.baseline_source)
        if not out.converged:
            raise ValueError("The published operating point does not solve")
        if out.settled:
            save_state(net, feeder, out.state)
        vm = np.abs(out.voltage[feeder.monitored])
        path = Path(out_dir) / f"{name}.pkl"
        tmp = path.with_suffix(".tmp")
        export_network(net, tmp, source_url=folder, keep=("bus_geo",))
        tmp.replace(path)
        return record | {"status": "ok", "terminals": feeder.n, "loads": len(feeder.inj_fr),
                         "load_mw": round(float(feeder.baseline_powers.real.sum() * net["sn_mva"]), 4), "banks": len(feeder.cap_state0),
                         "regulator_units": len(feeder.reg_tap0), "settled": bool(out.settled),
                         "vm_min": round(float(vm.min()), 4), "vm_max": round(float(vm.max()), 4), "error": ""}
    except Exception as exc:  # recorded, never silently dropped
        return record | {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("source", help="folder or zip archive with SMART-DS OpenDSS feeders")
    ap.add_argument("--out", required=True)
    ap.add_argument("--list", help="text file with the feeder folders to import (default: all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    folders = Path(args.list).read_text().split() if args.list else list_feeders(args.source)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(convert, [args.source] * len(folders), folders, [str(out)] * len(folders), chunksize=4))
    keys = max((list(r) for r in records), key=len)
    with (out / "index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, keys, restval="")
        writer.writeheader()
        writer.writerows(records)
    failed = [r for r in records if r["status"] != "ok"]
    print(json.dumps({"feeders": len(records) - len(failed), "failed": len(failed), "errors": Counter(r["error"] for r in failed)}, indent=1))


if __name__ == "__main__":
    main()

"""Feeder tables as the topology JSON of the web viewer (`Topology` in src/shared/types.ts)."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from threephupffm.physics import cci_solve


def build_topology(entry, network):
    feeder, branches, net = network
    split, supply = _split_services(net)
    buses = _buses(entry, feeder, net, split)
    devices = [*_transformers(net, feeder, branches), *_injections(net), *_banks(net, feeder), _source(net)]
    by_phase, kinds = _load_by_phase(net, supply), [d["kind"] for d in devices]
    lines = _lines(entry, net, branches)
    kw = feeder.baseline_powers.real * net["sn_mva"] * 1000
    return {
        "name": entry.name, "label": entry.label, "geographic": entry.geographic, "hz": float(net["f_hz"]),
        "buses": buses, "lines": lines, "devices": devices,
        "totals": {
            "buses": len(buses), "lines": len(lines), "transformers": kinds.count("transformer"),
            "loads": kinds.count("load"), "pv": kinds.count("pv"),
            "regulators": kinds.count("regulator"), "banks": kinds.count("bank"),
            "loadKw": _kw(kw[feeder.inj_is_load].sum()), "loadKwByPhase": [_kw(x) for x in by_phase],
            "pvKw": _kw(-kw[~feeder.inj_is_load].sum()),
        },
        "loadLimit": load_limit(feeder),
    }


def load_limit(feeder):
    """Largest multiple of the saved load, solar as saved, at which the exact solver converges."""
    def converges(load):
        powers = np.where(feeder.inj_is_load, load, 1.0) * feeder.baseline_powers
        with np.errstate(all="ignore"):
            return cci_solve(feeder, feeder.base_voltage(feeder.baseline_source), powers)[2]

    low, high = 0.0, 1.0
    while converges(high):
        low, high = high, 2 * high
        if high > 64:
            return low
    for _ in range(6):
        middle = (low + high) / 2
        low, high = (middle, high) if converges(middle) else (low, middle)
    return round(low, 2)


def _kw(value):
    return round(float(value), 3) + 0.0        # no -0.0


def _active(table):
    return table[table["in_service"].astype(bool)] if "in_service" in table else table


def _phases(*columns):
    return sorted({int(p) for column in columns for p in column if p > 0})


def _windings(net):
    """Per transformer index: its rows, and its buses ordered from the primary to the secondary."""
    kv = net["bus"]["vn_kv"].groupby(level=0).first()
    for index, rows in _active(net["trafo1ph"]).groupby(level=0, sort=False):
        rows = rows.reset_index()
        yield int(index), rows, sorted(rows["bus"].unique().tolist(), key=lambda b: -kv[b])


def _bus_links(net):
    """Bus pairs joined without a transformer: lines and closed bus-to-bus switches."""
    line, switch = _active(net["line"]), net["switch"]
    yield from zip(line["from_bus"], line["to_bus"])
    closed = switch[(switch["et"] == "b") & switch["closed"].astype(bool)]
    yield from zip(closed["bus"], closed["element"])


def _split_services(net):
    """Buses of split-phase services, whose phases 1 and 2 are the two legs of one winding,
    and for each the share of its load on the primary phases A, B and C."""
    neighbours = defaultdict(set)
    for a, b in _bus_links(net):
        neighbours[int(a)].add(int(b))
        neighbours[int(b)].add(int(a))
    supply = {}
    for _, rows, order in _windings(net):
        legs = rows[(rows["from_phase"] == 0) & (rows["to_phase"] == 2)]
        if legs.empty:
            continue
        feeding = rows[rows["bus"] == order[0]]
        phases = _phases(feeding["from_phase"], feeding["to_phase"])
        share = np.isin([1, 2, 3], phases) / len(phases)
        reached, queue = set(), [int(legs["bus"].iloc[0])]
        while queue:
            bus = queue.pop()
            if bus not in reached:
                reached.add(bus)
                queue.extend(neighbours[bus])
        supply.update(dict.fromkeys(reached, share))
    return set(supply), supply


def _buses(entry, feeder, net, split):
    geo = net["bus_geo"].groupby(level=0).first()
    columns, digits = (("Longitude", "Latitude"), 6) if entry.geographic else (("x", "y"), 5)
    x, y = (geo[c].to_dict() for c in columns)
    if not entry.geographic and entry.path:         # an imported network is in place already
        x, y = _connected(net, x, y)
    kv = net["bus"]["vn_kv"].groupby(level=0).first().to_dict()
    buses, row = {}, 0
    for index, phase, name in zip(feeder.buses["bus_index"], feeder.buses["bus_phase"], feeder.buses["bus_name"]):
        index = int(index)
        bus = buses.setdefault(index, {
            "id": index, "name": str(name), "kv": float(kv[index]), "x": round(float(x[index]), digits),
            "y": round(float(y[index]), digits),
            "phases": [], "row": row, "split": index in split})
        if phase > 0:
            bus["phases"].append(int(phase))
            row += 1
    return list(buses.values())


def _connected(net, x, y):
    """Positions in km with every closed switch and transformer at one place. The generator scales
    only its medium-voltage buses to km, so what they feed is moved to them, walking from
    the source; a low-voltage bus keeps its offset from its transformer."""
    kv = net["bus"]["vn_kv"].groupby(level=0).first()
    line, switch = _active(net["line"]), net["switch"]
    switch = switch[switch["closed"].astype(bool)]         # an open tie joins two places that lie apart
    neighbours = defaultdict(set)
    for joint, pairs in (
            (False, zip(line["from_bus"], line["to_bus"])),
            (True, zip(switch["bus"], switch["element"])),
            (True, ((order[0], order[-1]) for _, _, order in _windings(net)))):
        for a, b in pairs:
            neighbours[int(a)].add((int(b), joint))
            neighbours[int(b)].add((int(a), joint))
    source = int(net["ext_grid_sequence"]["bus"].iloc[0])
    placed, queue = {source: (x[source], y[source])}, [source]
    while queue:
        bus = queue.pop()
        for other, joint in neighbours[bus]:
            if other in placed:
                continue
            if joint:
                placed[other] = placed[bus]
            elif kv[other] >= 1:
                placed[other] = x[other], y[other]
            else:
                placed[other] = placed[bus][0] + x[other] - x[bus], placed[bus][1] + y[other] - y[bus]
            queue.append(other)
    return ({k: placed.get(k, (x[k], y[k]))[0] for k in x}, {k: placed.get(k, (x[k], y[k]))[1] for k in y})


def _lines(entry, net, branches):
    route = {}
    if entry.geographic and "line_geo" in net:
        for index, coords in net["line_geo"]["coords"].groupby(level=0).first().items():
            route[index] = [[round(float(x), 6), round(float(y), 6)] for x, y in coords]
    lines = [{
        "name": str(rows["name"].iloc[0]), "from": int(rows["from_bus"].iloc[0]), "to": int(rows["to_bus"].iloc[0]),
        "phases": _phases(rows["from_phase"]), "km": round(float(rows["length_km"].iloc[0]), 5),
        "path": route.get(index, []), "row": branches.first["line", index],
    } for index, rows in _active(net["line"]).groupby(level=0, sort=False)]
    switch = net["switch"]
    closed = switch[(switch["et"] == "b") & switch["closed"].astype(bool)]
    joined = {}
    for row in closed.itertuples():
        ends = sorted((int(row.bus), int(row.element)))
        item = joined.setdefault((str(row.name), *ends), {
            "name": str(row.name), "from": ends[0], "to": ends[1], "phases": set(), "km": 0.0, "path": []})
        item["phases"].add(int(row.phase))
    return lines + [{**s, "phases": _phases(s["phases"])} for s in joined.values()]


def _transformers(net, feeder, branches):
    units = [tuple(map(int, row)) for row in feeder.reg_row]
    controlled, kv = {index for index, _, _ in units}, net["bus"]["vn_kv"].groupby(level=0).first()
    ends = {}
    for index, rows, order in _windings(net):
        ends[index] = order
        if index in controlled and kv[order[0]] == kv[order[-1]]:
            continue                            # a voltage regulator: listed by unit below
        primary = rows[rows["bus"] == order[0]]
        yield {"kind": "transformer", "name": str(rows["name"].iloc[0]), "bus": int(order[0]), "to": int(order[-1]),
               "phases": _phases(primary["from_phase"], primary["to_phase"]),
               "kva": _kw(primary["sn_mva"].sum() * 1000), "row": branches.first["transformer", index]}
    for index, bus, circuit in units:
        row = net["trafo1ph"].loc[[(index, bus, circuit)]].iloc[0]
        yield {"kind": "regulator", "name": str(row["name"]), "bus": bus,
               "to": int(next((b for b in ends[index] if b != bus), bus)),
               "phases": _phases([row["from_phase"], row["to_phase"]]), "kva": _kw(row["sn_mva"] * 1000)}


def _injections(net):
    for kind, table in (("load", "asymmetric_load"), ("pv", "asymmetric_sgen")):
        rows = _active(net[table])
        scale = rows["scaling"].fillna(1)
        rows = rows.assign(kw=rows["p_mw"] * scale * 1000, kvar=rows["q_mvar"] * scale * 1000)
        for bus, group in rows.groupby("bus", sort=False):
            names = group["name"].astype(str).unique()
            yield {"kind": kind, "name": names[0] if len(names) == 1 else f"{names[0]} and {len(names) - 1} more",
                   "bus": int(bus), "phases": _phases(group["from_phase"], group["to_phase"]),
                   "kw": _kw(group["kw"].sum()), "kvar": _kw(group["kvar"].sum())}


def _banks(net, feeder):
    for index in map(int, feeder.cap_row):
        rows = net["asymmetric_shunt"].loc[index]
        yield {"kind": "bank", "name": str(rows["name"].iloc[0]), "bus": int(rows["bus"].iloc[0]),
               "phases": _phases(rows["from_phase"], rows["to_phase"]), "kvar": _kw(rows["max_q_mvar"].sum() * 1000)}


def _source(net):
    row = net["ext_grid_sequence"].iloc[0]
    return {"kind": "source", "name": "Source", "bus": int(row["bus"]), "phases": [1, 2, 3]}


def _load_by_phase(net, supply):
    total = np.zeros(3)
    rows = _active(net["asymmetric_load"])
    kw = rows["p_mw"] * rows["scaling"].fillna(1) * 1000
    for bus, a, b, value in zip(rows["bus"], rows["from_phase"], rows["to_phase"], kw):
        if bus in supply:
            total += value * supply[bus]
        else:
            phases = _phases([a, b])
            total += value * np.isin([1, 2, 3], phases) / len(phases)
    return total

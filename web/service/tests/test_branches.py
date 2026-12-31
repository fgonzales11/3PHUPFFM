from collections import Counter

import numpy as np
import pytest
from viewer_helpers import network, topology

from threephupffm.physics import cci_solve, settle

NAMES = ["p3rhs0_1247--p3rdt836", "p3rhs1_1247--p3rdt1194", "syn_60hz_12470y7200_277-480_us_commercial_000",
         "syn_50hz_20000_230-400_europe_004", "syn_60hz_6600_100-200_japan_west_008", "syn_60hz_34500y19920_120-240_us_009",
         "syn_50hz_12000y6930_120-240_caribbean_50_003"]


def solve(name, state):
    f = network(name).feeder
    powers = np.where(f.inj_is_load, 1.3, 1.0) * f.baseline_powers
    at = f.saved_state if state == "saved" else settle(f, powers, f.baseline_source).state
    v, _, converged, _ = cci_solve(f, f.base_voltage(f.baseline_source, at), powers, state=at)
    assert converged
    return v, at


@pytest.mark.parametrize("name", NAMES)
def test_rows_belong_to_their_elements(name):
    t = topology(name)
    flows = network(name).branches.flows(*solve(name, "saved"))
    elements = [*(s for s in t["lines"] if s["km"]), *(d for d in t["devices"] if d["kind"] == "transformer")]
    rows = [e["row"] + i for e in elements for i in range(len(e["phases"]))]
    assert rows == list(range(len(flows["amps"]))) and len(flows["kw"]) == len(rows)
    assert all("row" not in s for s in t["lines"] if not s["km"])


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("state", ["saved", "settled"])
def test_the_last_element_carries_the_load_behind_it(name, state):
    """At a bus with one connection, what arrives is what its loads take less what its PV gives.
    A wrong tap position or direction would be far off: impedances are small."""
    t = topology(name)
    v, at = solve(name, state)
    flows = network(name).branches.flows(v, at)
    joined = [d for d in t["devices"] if "to" in d]
    degree = Counter(end for e in t["lines"] for end in (e["from"], e["to"]))
    degree.update(end for d in joined for end in (d["bus"], d["to"]))
    shunts = {d["bus"] for d in t["devices"] if d["kind"] in ("bank", "source")}
    wanted = Counter()
    for d in t["devices"]:
        if d["kind"] in ("load", "pv"):
            wanted[d["bus"]] += 1.3 * d["kw"] if d["kind"] == "load" else -d["kw"]
    checked = 0
    for e in [*t["lines"], *joined]:
        ends = (e["from"], e["to"]) if "from" in e else (e["bus"], e["to"])
        for sign, leaf in ((-1, ends[0]), (1, ends[1])):
            if "row" not in e or degree[leaf] != 1 or leaf in shunts or wanted[leaf] < 1:
                continue
            kw = sign * sum(flows["kw"][e["row"] + i] for i in range(len(e["phases"])))
            rounding, idle = 0.005 * len(e["phases"]) + 0.001, 0.01 * e.get("kva", 0)      # no-load losses
            assert -rounding <= kw - wanted[leaf] <= 0.08 * wanted[leaf] + idle + rounding, (e["name"], kw, wanted[leaf])
            checked += 1
    assert checked >= 5


@pytest.mark.parametrize("name", NAMES)
def test_amps_and_kw_agree(name):
    t = topology(name)
    v, at = solve(name, "saved")
    f, flows = network(name).feeder, network(name).branches.flows(v, at)
    terminal = f.buses["bus_terminal"][f.buses["bus_phase"] > 0]
    buses, factors = {b["id"]: b for b in t["buses"]}, []
    for s in t["lines"]:
        for i, phase in enumerate(s["phases"] if s["km"] else []):
            bus = buses[s["from"]]
            kv = abs(v[terminal[bus["row"] + bus["phases"].index(phase)]]) * bus["kv"] / np.sqrt(3)
            amps, kw = flows["amps"][s["row"] + i], flows["kw"][s["row"] + i]
            if amps > 5:
                factors.append(abs(kw) / (kv * amps))
    assert max(factors) < 1.01 and np.median(factors) > 0.85


@pytest.mark.parametrize("name", ["p3rhs0_1247--p3rdt836", "syn_50hz_20000_230-400_europe_004"])
def test_nothing_is_predicted_where_a_tiny_voltage_error_decides(name):
    """A fuse of 1e-7 ohm turns 0.00001 pu into a million amperes."""
    v, at = solve(name, "saved")
    branches = network(name).branches
    exact, predicted = branches.flows(v, at), branches.flows(v * (1 + 1e-5j), at, predicted=True)
    hidden = [a is None for a in predicted["amps"]]
    assert hidden == [k is None for k in predicted["kw"]] and None not in exact["amps"]
    assert (0 < sum(hidden) < 0.1 * len(hidden)) if name.startswith("p3r") else not any(hidden)
    # A step of 0.00001 pu at one end of a line that is left
    rng = np.random.default_rng(1)
    moved = branches.flows(v + 1e-5 * np.exp(2j * np.pi * rng.random(len(v))), at, predicted=True)
    assert max(abs(a - b) for a, b in zip(moved["amps"], exact["amps"]) if a is not None) < 700

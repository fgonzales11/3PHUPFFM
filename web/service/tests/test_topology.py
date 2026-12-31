import json

import numpy as np
import pytest
from viewer_helpers import NAMES, feeder, network, topology

from service.registry import FEEDERS
from service.topology import build_topology
from threephupffm.physics import cci_solve

EUROPE = "syn_50hz_20000_230-400_europe_000"
US = "syn_60hz_12470y7200_277-480_us_commercial_000"


@pytest.mark.parametrize("name", NAMES)
def test_topology_is_complete(name):
    t = topology(name)
    json.dumps(t, allow_nan=False)
    ids = {b["id"] for b in t["buses"]}
    assert len(ids) == t["totals"]["buses"]
    assert all(line["from"] in ids and line["to"] in ids for line in t["lines"])
    assert all(d["bus"] in ids and d.get("to", d["bus"]) in ids for d in t["devices"])
    rows = [r for b in t["buses"] for r in range(b["row"], b["row"] + len(b["phases"]))]
    assert rows == list(range(len(rows)))


@pytest.mark.parametrize("name", NAMES)
def test_totals_match_the_network(name):
    t, f = topology(name), feeder(name)
    kw = f.baseline_powers.real * network(name).tables["sn_mva"] * 1000
    assert t["totals"]["loadKw"] == pytest.approx(kw[f.inj_is_load].sum(), abs=0.1)
    assert t["totals"]["pvKw"] == pytest.approx(-kw[~f.inj_is_load].sum(), abs=0.1)
    assert sum(t["totals"]["loadKwByPhase"]) == pytest.approx(t["totals"]["loadKw"], abs=0.1)
    kinds = [d["kind"] for d in t["devices"]]
    assert kinds.count("regulator") == t["totals"]["regulators"] == len(f.reg_row)
    assert kinds.count("bank") == t["totals"]["banks"] == len(f.cap_row)
    assert kinds.count("transformer") == t["totals"]["transformers"]
    assert kinds.count("source") == 1


def test_known_feeder():
    t = topology("p3rhs0_1247--p3rdt836")
    assert (t["totals"]["buses"], t["totals"]["regulators"], t["totals"]["banks"]) == (1449, 6, 2)
    assert t["totals"]["transformers"] == 311           # 313 less the two voltage regulators
    assert t["totals"]["loadKw"] == pytest.approx(8340, abs=10)
    assert t["loadLimit"] == pytest.approx(9.0, abs=0.1)
    assert any(b["split"] for b in t["buses"])


def test_european_services_are_not_split():
    assert not any(b["split"] for b in topology(EUROPE)["buses"])


def test_tap_changing_transformers_stay_transformers():
    assert topology(US)["totals"]["transformers"] == 87


def test_routes_follow_the_line():
    t = topology("p3rhs0_1247--p3rdt836")
    at = {b["id"]: [b["x"], b["y"]] for b in t["buses"]}
    routed = [line for line in t["lines"] if line["path"]]
    assert len(routed) > 1000
    for line in routed:
        assert line["path"][0] == pytest.approx(at[line["from"]], abs=2e-5)
        assert line["path"][-1] == pytest.approx(at[line["to"]], abs=2e-5)
    assert all(not line["path"] for line in topology(EUROPE)["lines"])


def test_load_by_phase_agrees_with_the_power_flow():
    """Every service here is split-phase: its legs say nothing about the primary phase."""
    name = "p3rhs1_1247--p3rdt1428"
    f, t = feeder(name), topology(name)
    powers = np.where(f.inj_is_load, 1.0, 0.0) * f.baseline_powers
    v, _, converged, _ = cci_solve(f, f.base_voltage(f.baseline_source), powers)
    assert converged
    supplied = (v * np.conj(f.y @ v)).real * network(name).tables["sn_mva"] * 1000
    by_phase = supplied[f.fixed[f.src_pos]]             # source terminals, phases A to C
    assert t["totals"]["loadKwByPhase"] == pytest.approx(by_phase.tolist(), rel=0.08)


@pytest.mark.parametrize("name", [name for name in NAMES if not FEEDERS[name].geographic])
def test_synthetic_feeders_are_drawn_connected(name):
    t = topology(name)
    at = {b["id"]: b for b in t["buses"]}

    def drawn(a, b):
        return np.hypot(at[a]["x"] - at[b]["x"], at[a]["y"] - at[b]["y"])

    assert max(drawn(d["bus"], d["to"]) for d in t["devices"] if "to" in d) < 1e-4
    if FEEDERS[name].subset == "IEEE test feeders":         # drawn as published
        return
    assert max((drawn(s["from"], s["to"]) for s in t["lines"] if s["km"] == 0), default=0) < 1e-4
    # Lines are stated along a street grid: 1 to 1.41 times the straight distance. The
    # generator lengthens very short ones to 20 m, hence the median.
    ratio = [drawn(s["from"], s["to"]) / s["km"] for s in t["lines"] if at[s["from"]]["kv"] >= 1 and s["km"] > 0]
    assert 0.5 < np.median(ratio) < 1.05


def test_routes_are_optional():
    name = "p3rhs1_1247--p3rdt1205"
    tables = {key: table for key, table in network(name).tables.items() if key != "line_geo"}
    lines = build_topology(FEEDERS[name], network(name)._replace(tables=tables))["lines"]
    assert [s["name"] for s in lines] == [s["name"] for s in topology(name)["lines"]]
    assert all(s["path"] == [] for s in lines)

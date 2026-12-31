import json
import subprocess
from collections import Counter

import pytest

from service.registry import FEEDERS, ROOT
from threephupffm.smartds import read_network


def test_every_network_is_listed_once():
    assert Counter(e.category for e in FEEDERS.values()) == {"Example": 13, "SMART-DS": 11, "Generated": 1010}
    paths = {e.path for e in FEEDERS.values()}
    assert len(paths) == len(FEEDERS) and all(p.is_file() for p in paths)
    assert paths >= set((ROOT / "networks" / "synthetic_v06").glob("*.pkl"))


def test_only_smartds_has_a_real_location():
    assert all(e.geographic == (e.category == "SMART-DS") for e in FEEDERS.values())


def test_names_say_what_a_network_is():
    entry = FEEDERS["syn_60hz_12470y7200_277-480_us_commercial_003"]
    assert (entry.category, entry.subset, entry.label) == ("Generated", "US commercial, 12.47 kV", entry.name)
    assert FEEDERS["p3rhs0_1247--p3rdt836"].subset == "p3rhs0_1247"
    assert FEEDERS["syn_50hz_20000_230-400_europe_000"][1:4] == ("Europe, 20 kV, 50 Hz", "Example", "50 Hz systems")


@pytest.mark.parametrize("name, buses, load_mw", [("ieee13", 25, 3.466), ("ieee123", 225, 3.49), ("ieee9500", 5302, 13.669)])
def test_the_ieee_test_feeders(name, buses, load_mw):
    entry = FEEDERS[name]
    assert (entry.category, entry.subset) == ("Example", "IEEE test feeders")
    net = read_network(entry.path)
    assert net["bus"].index.get_level_values(0).nunique() == buses
    assert net["asymmetric_load"].p_mw.sum() == pytest.approx(load_mw, abs=1e-3)
    assert set(net["bus"].index.get_level_values(0)) == set(net["bus_geo"].index)
    assert net["bus_geo"].max().max() < 20                    # km


def test_the_page_lists_the_same_networks():
    script = ("import('./web/src/shared/scenario.ts').then(({ FEEDERS }) => "
              "console.log(JSON.stringify(FEEDERS.map((f) => [f.name, f.label, f.category, f.subset]))))")
    out = subprocess.run(["node", "--input-type=module", "-e", script], cwd=ROOT, capture_output=True, text=True)
    if "ERR_IMPORT_ATTRIBUTE_MISSING" in out.stderr:
        pytest.fail("JSON imports need `with { type: \"json\" }`")
    assert json.loads(out.stdout) == [list(e[:4]) for e in FEEDERS.values()]


@pytest.mark.parametrize("entry", [e for e in FEEDERS.values() if e.geographic], ids=lambda e: e.label)
def test_smartds_coordinates(entry):
    net = read_network(entry.path)
    assert net["bus_geo"].index.equals(net["bus"].index)
    assert net["line_geo"].index.equals(net["line"].index)
    assert net["bus_geo"].Longitude.between(-123, -121).all()
    assert net["bus_geo"].Latitude.between(37, 39).all()

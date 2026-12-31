import pytest

from service.registry import FEEDERS
from threephupffm.smartds import read_network


def test_list_has_all_feeders():
    assert len(FEEDERS) == 21 and all(e.path.is_file() for e in FEEDERS.values())
    assert sum(e.geographic for e in FEEDERS.values()) == 11


@pytest.mark.parametrize("entry", [e for e in FEEDERS.values() if e.group == "SMART-DS"], ids=lambda e: e.label)
def test_smartds_coordinates(entry):
    net = read_network(entry.path)
    assert net["bus_geo"].index.equals(net["bus"].index)
    assert net["line_geo"].index.equals(net["line"].index)
    assert net["bus_geo"].Longitude.between(-123, -121).all()
    assert net["bus_geo"].Latitude.between(37, 39).all()

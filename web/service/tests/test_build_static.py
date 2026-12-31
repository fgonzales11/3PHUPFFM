import json

import pytest
from viewer_helpers import result, same, topology

from service.build_static import build

SMALL = "p3rhs1_1247--p3rdt1205"


def test_build_writes_presets(tmp_path):
    build(tmp_path, [SMALL], workers=1)
    files = {p.name: json.loads(p.read_text()) for p in (tmp_path / SMALL).iterdir()}
    totals = files["topology.json"]["totals"]
    assert json.loads((tmp_path / "index.json").read_text()) == {
        SMALL: {key: totals[key] for key in ("buses", "lines", "transformers", "loads", "pv", "loadKw")}}
    assert set(files) == {"topology.json", "base.json", "light.json", "peak.json", "solar.json"}
    assert same(files["topology.json"], topology(SMALL))
    assert same(files["peak.json"], result(SMALL, 1.3, 0.2))
    assert (files["light.json"]["load"], files["light.json"]["solar"]) == (0.4, 1.0)


def test_a_failure_names_the_network(tmp_path, monkeypatch):
    def fail(*_):
        raise ValueError("singular")

    monkeypatch.setattr("service.build_static.build_topology", fail)
    with pytest.raises(RuntimeError, match=SMALL):
        build(tmp_path, [SMALL], workers=0)
    assert not (tmp_path / "index.json").exists()

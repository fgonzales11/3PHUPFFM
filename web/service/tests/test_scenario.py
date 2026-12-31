import json

import numpy as np
import pytest
from viewer_helpers import MODEL, NAMES, feeder, network, result, same, topology

from service.scenario import run
from threephupffm.inference import predict, predict_settled
from threephupffm.physics import settle

ALARM = "p3rhs1_1247--p3rdt1194"


@pytest.mark.parametrize("name", NAMES)
def test_matches_package(name):
    r, f = result(name, 1.3, 0.2), feeder(name)
    powers = np.where(f.inj_is_load, 1.3, 0.2) * f.baseline_powers
    expected = predict(MODEL, f, powers, f.baseline_source)
    terminal = f.buses["bus_terminal"][f.buses["bus_phase"] > 0]
    for got, t in zip(r["vm"], terminal, strict=True):
        assert got is None if t < 0 else got == pytest.approx(abs(expected["V"][t]), abs=1e-5)
    assert r["pConverge"] == pytest.approx(expected["p_converge"], abs=1e-4)
    assert r["converged"] and r["errMax"] < 0.005


def test_exact_values_stand_next_to_the_prediction():
    name = "p3rhs0_1247--p3rdt836"
    r, f = result(name, 1.3, 0.2), feeder(name)
    for part in (r, r["controls"]):
        gaps = [abs(a - b) for a, b in zip(part["vm"], part["exactVm"], strict=True) if a is not None]
        assert max(gaps) == pytest.approx(part["errMax"], abs=2e-5)
        predicted, exact = part["flows"]["predicted"], part["flows"]["exact"]
        assert len(predicted["amps"]) == len(exact["amps"]) == len(exact["kw"]) > 1000
        gaps = [abs(a - b) for a, b in zip(predicted["amps"], exact["amps"]) if a is not None]
        assert 0 < np.median(gaps) < 2 and max(gaps) < 1000
    powers = np.where(f.inj_is_load, 1.3, 0.2) * f.baseline_powers
    settled = settle(f, powers, f.baseline_source)
    assert [t["exact"] for t in r["controls"]["taps"]] == settled.state.tap.tolist()
    assert [b["exact"] for b in r["controls"]["banks"]] == settled.state.cap.tolist()
    assert r["flows"]["exact"] != r["controls"]["flows"]["exact"]


def test_rows_match_topology():
    buses = topology(ALARM)["buses"]
    assert len(result(ALARM, 1.3, 0.2)["vm"]) == buses[-1]["row"] + len(buses[-1]["phases"])


def test_beyond_limit_is_valid_json():
    r = result(ALARM, 10, 1)
    json.dumps(r, allow_nan=False)
    assert not r["converged"] and r["pConverge"] < 0.5
    assert set(r["vm"]) == {None} and r["errMean"] is None and r["errMax"] is None
    assert r["controls"]["errMean"] is None and r["controls"]["errMax"] is None
    assert set(r["controls"]["vm"]) == {None} and r["controls"]["matchesExact"] is None
    assert not r["controls"]["settled"]
    assert set(r["exactVm"]) == {None} and r["flows"] is None and r["controls"]["flows"] is None
    assert all(b["exact"] is None for b in r["controls"]["banks"])
    assert all(b["after"] is None for b in r["controls"]["banks"])


def test_disagreement_keeps_voltages():
    r = result(ALARM, 0.4, 1)
    assert r["converged"] and r["pConverge"] < 0.5 and r["errMax"] is not None and r["controls"]["exactLoop"]
    assert r["controls"]["errMean"] is None and r["controls"]["errMax"] is None     # exact, not predicted
    assert r["controls"]["flows"]["predicted"] is None and r["controls"]["flows"]["exact"]


def test_controls_act():
    name = "p3rhs0_1247--p3rdt836"
    controls, f = result(name, 1, 1)["controls"], feeder(name)
    assert len(controls["taps"]) == 6 and any(t["before"] != t["after"] for t in controls["taps"])
    exact = settle(f, f.baseline_powers, f.baseline_source)
    assert controls["settled"] and controls["matchesExact"]
    assert [t["after"] for t in controls["taps"]] == exact.state.tap.tolist()
    assert [b["after"] for b in controls["banks"]] == exact.state.cap.tolist()
    predicted = predict_settled(MODEL, f, f.baseline_powers, f.baseline_source)["V"]
    live = np.unique(f.buses["bus_terminal"][f.buses["bus_phase"] > 0])
    error = np.abs(np.abs(predicted) - np.abs(exact.voltage))[live[live >= 0]]
    assert 0 < error.max() < 0.005
    assert controls["errMean"] == pytest.approx(error.mean(), abs=2e-5)
    assert controls["errMax"] == pytest.approx(error.max(), abs=2e-5)


def test_unsettled_controls_are_reported():
    r = result("syn_50hz_10000_220-380_china_cis_000", 3, 1)
    assert r["converged"] and not r["controls"]["settled"] and r["controls"]["matchesExact"] is False


@pytest.mark.parametrize("name, load", [("p3rhs0_1247--p3rdt836", 1.0), (ALARM, 1.3)])
def test_model_runs_once_per_input(name, load):
    class Counting:
        batches = []

        def eval(self):
            pass

        def __call__(self, batch):
            self.batches.append(batch)
            return MODEL(batch)

    counting, f = Counting(), feeder(name)
    assert same(run(counting, network(name), load, 1.0), result(name, load, 1.0))
    assert len(counting.batches) == 2           # at the saved and at the settled control state

    powers = np.where(f.inj_is_load, load, 1.0) * f.baseline_powers
    expected = predict_settled(MODEL, f, powers, f.baseline_source)
    assert [t["after"] for t in result(name, load, 1.0)["controls"]["taps"]] == expected["state"].tap.tolist()
    assert [b["after"] for b in result(name, load, 1.0)["controls"]["banks"]] == expected["state"].cap.tolist()

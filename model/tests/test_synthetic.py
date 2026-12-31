"""Synthetic feeders: voltage-system coverage, line constants, and networks that solve."""
import csv
import json

import numpy as np
import pytest

from threephupffm import synthetic
from threephupffm.corpus import build_feeder
from threephupffm.physics import cci_solve, settle
from threephupffm.smartds import _line_parameters, load_smartds, read_network
from threephupffm.synthetic import (ACSR, FREQUENCIES, LV_LEVELS, MV, MV_LEVELS, VOLTAGE_LIMITS, Spec, bundled, generate, overhead,
                                    plan, screened_cable, synthesize)

FT, MILE = 0.3048, 1.609344
SPECS = (Spec("12470Y/7200", "120/240", 60, "us"), Spec("20000", "230/400", 50, "europe"), Spec("6600", "100/200", 50, "japan_east"),
         Spec("22900Y/13200", "220/380", 60, "korea"), Spec("4160Y/2400", "347/600", 60, "canada_commercial"))


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic")
    return root, {spec: generate(spec, root) for spec in SPECS}


@pytest.mark.parametrize("everything", [False, True])
def test_plan_covers_every_voltage_level_and_frequency(everything):
    specs = plan(2, everything)

    assert {s.mv for s in specs} == set(MV_LEVELS) and len(MV_LEVELS) == 31
    assert {s.lv for s in specs} == set(LV_LEVELS) and len(LV_LEVELS) == 9
    assert {s.hz for s in specs} == set(FREQUENCIES)
    assert len({s.name for s in specs}) == len(specs)
    if everything:
        assert len(specs) == 2 * 31 * 9 * 2


def test_overhead_line_constants_match_ieee_13_node_configuration_601():
    # 556.5 kcmil ACSR phases, 4/0 ACSR neutral, spacing 500; published values per mile (Kersting).
    wire = {w[0]: w for w in ACSR}
    a, b, c, n = (2.5, 29), (0, 29), (7, 29), (4, 25)

    z, y = overhead(wire["acsr_556"], np.array([a, b, c, n]) * FT, 60, wire["acsr_4_0"])

    expected_z = np.array([[0.3465 + 1.0179j, 0.1560 + 0.5017j, 0.1580 + 0.4236j],
                           [0.1560 + 0.5017j, 0.3375 + 1.0478j, 0.1535 + 0.3849j],
                           [0.1580 + 0.4236j, 0.1535 + 0.3849j, 0.3414 + 1.0348j]])
    expected_b = np.array([[6.2998, -1.9958, -1.2595], [-1.9958, 5.9597, -0.7417], [-1.2595, -0.7417, 5.6386]])
    assert np.abs(z * MILE - expected_z).max() < 0.002
    assert np.abs(y * MILE - expected_b).max() < 0.02


@pytest.mark.parametrize("matrices", [
    lambda hz: overhead(ACSR[2], [(-1, 9), (0, 9.3), (1, 9)], hz), lambda hz: screened_cable(synthetic.XLPE[2], 20, hz),
    lambda hz: bundled(synthetic.BUNDLED[2], 4, hz, False)])
def test_frequency_scales_reactance_and_charging_not_conductor_resistance(matrices):
    (z50, y50), (z60, y60) = matrices(50), matrices(60)
    positive = lambda m: (m[0, 0] + m[1, 1] + m[2, 2] - m[0, 1] - m[1, 2] - m[0, 2]) / 3      # sequence value

    assert positive(z60).imag / positive(z50).imag == pytest.approx(1.2, abs=0.01)
    assert positive(z60).real == pytest.approx(positive(z50).real, rel=0.02)
    assert np.allclose(y60, 1.2 * y50)


def test_generated_feeders_solve_from_a_cold_start_within_limits(generated):
    root, records = generated
    for spec, record in records.items():
        assert record["status"] == "ok", record
        feeder = load_smartds(root / f"{spec.name}.pkl")
        v, _, converged, _ = cci_solve(feeder, feeder.base_voltage(feeder.baseline_source), feeder.baseline_powers)
        vm = np.abs(v[feeder.monitored])
        assert converged and VOLTAGE_LIMITS[0] <= vm.min() and vm.max() <= VOLTAGE_LIMITS[1]
        assert feeder.control_step(v).same(feeder.saved_state)          # saved at rest


def test_files_carry_the_requested_system(generated):
    root, _ = generated
    for spec in SPECS:
        net, system = read_network(root / f"{spec.name}.pkl"), MV(spec.mv)
        buses = net["bus"]
        primary = buses[np.isclose(buses.vn_kv, system.kv)]
        neutrals = primary[primary.index.get_level_values("phase") == 0]
        assert net["f_hz"] == spec.hz and net["synthetic"]["lv"] == spec.lv
        assert all(f"{spec.hz}hz" in name for name in net["std_types"]["matrix"])
        if system.wye:                                                  # multigrounded neutral at every bus
            assert len(neutrals) == primary.index.get_level_values("index").nunique()
            assert neutrals.grounded.all() and (neutrals.grounding_r_ohm == 0).all()
        else:                                                           # at most the substation's star point
            assert set(neutrals.name) <= {"substation"}


@pytest.mark.parametrize("spec, displacement", [(Spec("11000", "230/400", 50, "europe"), 30), (Spec("4160", "120/208", 60, "us_commercial"), -30)])
def test_delta_wye_units_shift_by_the_regional_vector_group(tmp_path, spec, displacement):
    generate(spec, tmp_path)
    net = read_network(tmp_path / f"{spec.name}.pkl")
    feeder = load_smartds(net)
    v = feeder.base_voltage(feeder.baseline_source)
    terminal = {(b, p): t for b, p, t in zip(*(feeder.buses[k] for k in ("bus_index", "bus_phase", "bus_terminal")))}
    unit = net["trafo1ph"][net["trafo1ph"].name.str.startswith("transformer_")].loc[lambda t: t.index.get_level_values(0) == t.index[0][0]]
    high, low = unit.index.get_level_values("bus").unique()
    positive = lambda bus: sum(v[terminal[(bus, p)]] * np.exp(2j * np.pi / 3 * (p - 1)) for p in (1, 2, 3))

    assert np.angle(positive(low) / positive(high), deg=True) == pytest.approx(displacement, abs=1)


@pytest.mark.parametrize("spec", SPECS[:2])
def test_relaxing_a_feeder_keeps_its_topology_and_equipment(spec):
    full, relaxed = synthesize(spec), synthesize(spec, 0, 0.6, 0.5)

    for table, columns in (("bus", ["name", "vn_kv"]), ("line", ["std_type", "from_bus", "to_bus"]), ("trafo1ph", ["vn_kv", "sn_mva"])):
        assert full[table][columns].equals(relaxed[table][columns])
    assert relaxed["asymmetric_load"].p_mw.sum() == pytest.approx(0.6 * full["asymmetric_load"].p_mw.sum())


def test_conductors_are_sized_for_their_current(generated):
    root, _ = generated
    for spec in SPECS:
        net = read_network(root / f"{spec.name}.pkl")
        feeder = load_smartds(net)
        v, *_ = cci_solve(feeder, feeder.base_voltage(feeder.baseline_source), feeder.baseline_powers)
        terminal = {(b, p): t for b, p, t in zip(*(feeder.buses[k] for k in ("bus_index", "bus_phase", "bus_terminal")))}
        for _, line in net["line"].groupby(level=0):
            kv = net["bus"].vn_kv.loc[(line.from_bus.iloc[0], line.from_phase.iloc[0])]
            ends = [np.array([v[terminal[key]] for key in zip(line[f"{end}_bus"], line[f"{end}_phase"])]) for end in ("from", "to")]
            z = _line_parameters(net, line.iloc[0])[0] * line.length_km.iloc[0]
            assert np.abs(np.linalg.solve(z, (ends[0] - ends[1]) * kv / np.sqrt(3))).max() < 1.5 * line.max_i_ka.iloc[0]


def services(net):
    """Per distribution transformer: its primary bus, its secondary bus and the lines that leave the latter."""
    kv, line = net["bus"].vn_kv.groupby(level=0).first(), net["line"].groupby(level=0).first()
    units = net["trafo1ph"][net["trafo1ph"].name.str.startswith("transformer_")]
    for _, rows in units.groupby(level=0):
        high, low = sorted(rows.index.get_level_values("bus").unique(), key=lambda b: -kv[b])
        yield high, low, line[line.from_bus == low]


@pytest.mark.parametrize("spec", SPECS)
def test_every_customer_has_its_own_service_line_from_the_transformer(spec):
    net = synthesize(spec)
    load = net["asymmetric_load"].groupby(level=0).bus.first()
    line = net["line"].groupby(level=0).first()
    ends = [bus for _, _, lines in services(net) for bus in lines.to_bus]

    assert load.is_unique and sorted(load) == sorted(ends)              # one load per bus, one line from the transformer
    assert not set(line.from_bus) & set(load)                           # nothing is fed through a customer
    assert set(net["asymmetric_sgen"].bus) <= set(load)                 # PV sits on its customer's bus
    counts = [len(lines) for _, _, lines in services(net)]
    assert min(counts) == 1 and max(counts) > 1                         # aggregated spot loads and separate customers


@pytest.mark.parametrize("spec", SPECS)
def test_large_loads_use_every_phase_of_a_three_phase_service(spec):
    net = synthesize(spec)
    phases = net["bus"].reset_index().query("phase > 0").groupby("index").phase.nunique()
    for _, load in net["asymmetric_load"].groupby(level=0):
        if phases[load.bus.iloc[0]] == 3 and load.sn_mva.sum() > synthetic.SINGLE_PHASE_MAX:
            assert load.from_phase.nunique() == 3


@pytest.mark.parametrize("spec", SPECS)
def test_customers_are_placed_around_their_transformer(spec):
    net = synthesize(spec)
    xy = net["bus_geo"].groupby(level=0).first()[["x", "y"]]
    for high, low, lines in services(net):
        assert np.allclose(xy.loc[high], xy.loc[low])
        offset = xy.loc[lines.to_bus].to_numpy() - xy.loc[low].to_numpy()
        distance = np.hypot(*offset.T)
        assert (distance > 0).all() and (distance <= lines.length_km.to_numpy() * 1.0001).all()
        angle = np.sort(np.arctan2(offset[:, 1], offset[:, 0]))
        assert len(angle) == 1 or np.diff(angle).min() > 1e-3           # no two on one ray: a star, not a chain


def test_regulated_transformers_hold_their_busbar_and_leave_the_rest_unchanged(tmp_path, monkeypatch):
    spec = next(s for s in plan(4) if synthesize(s)["synthetic"]["regulated_transformers"] > 2)
    record = generate(spec, tmp_path)
    feeder = load_smartds(tmp_path / f"{spec.name}.pkl")
    out = settle(feeder, feeder.baseline_powers, feeder.baseline_source)
    units = 3 * (record["regulated_transformers"] + record["substation_oltc"])

    assert record["status"] == "ok" and len(feeder.reg_tap0) == units and out.settled and out.passes == 0
    lifted = feeder.saved_state._replace(tap=np.minimum(feeder.reg_max, feeder.saved_state.tap + 2))
    assert (np.abs(feeder.base_voltage(feeder.baseline_source, lifted))[feeder.reg_meas]
            > np.abs(feeder.base_voltage(feeder.baseline_source))[feeder.reg_meas]).all()
    monkeypatch.setattr(synthetic, "REGULATED_MAX", 0)
    plain, regulated = synthesize(spec), read_network(tmp_path / f"{spec.name}.pkl")
    for table in ("bus", "line", "asymmetric_load"):
        assert len(plain[table]) == len(regulated[table])
    assert plain["synthetic"]["regulated_transformers"] == 0


def test_generation_is_deterministic(generated, tmp_path):
    root, records = generated
    spec = SPECS[1]

    assert generate(spec, tmp_path) == records[spec]
    a, b = (read_network(where / f"{spec.name}.pkl") for where in (root, tmp_path))
    assert all(a[table].equals(b[table]) for table in ("bus", "line", "trafo1ph", "asymmetric_load"))


def test_corpus_builder_reads_the_files(generated, tmp_path):
    root, _ = generated
    for spec in SPECS[:3]:
        record = build_feeder(str(root / f"{spec.name}.pkl"), str(tmp_path), "train", n_train=3, n_eval=2, seed=1)
        assert record["status"] == "ok", record
        assert record["valid_frac"] > 0.5 and record["stress_scenarios"] > 0


def test_command_line_writes_networks_and_index(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(synthetic, "plan", lambda *_: list(SPECS[2:4]))

    synthetic.main(["--out", str(tmp_path), "--workers", "1"])

    rows = list(csv.DictReader((tmp_path / "index.csv").open()))
    assert {r["network"] for r in rows} == {p.stem for p in tmp_path.glob("*.pkl")} == {s.name for s in SPECS[2:4]}
    assert json.loads(capsys.readouterr().out)["failed"] == []

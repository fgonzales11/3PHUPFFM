"""Regulator tap control and capacitor switching: the loader, the state-dependent admittance
and the exact settle loop, checked against an independent dense model of a small feeder.

Feeder: ideal source (bus 0) - line - bus 1 - regulator (3 single-phase wye units) - bus 2
- line - bus 3 with unbalanced wye loads and a ganged switched capacitor bank. The dense
model keeps each unit's core node as an explicit unknown instead of eliminating it."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from threephupffm.data import ControlState
from threephupffm.physics import cci_solve, settle
from threephupffm.smartds import load_smartds

SN, KV, STEP = 100.0, 12.0, 0.625               # MVA per phase, kV line-to-line, % per tap
ZB = KV**2 / (3 * SN)
Z_KM = np.full((3, 3), 0.05 + 0.2j) + np.diag([0.25 + 0.4j] * 3)     # ohm/km
L1, L2 = 2.0, 3.0
SN_T, VK, VKR, I0 = 5.0, 1.0, 0.5, 0.2
W = 100 * SN_T / (SN * complex(VKR, np.sqrt(VK**2 - VKR**2)))        # winding admittance (pu)
YM = -2j * I0 * SN_T / (100 * SN)                                    # two windings per core
QCAP = 0.6                                                           # MVAr per phase
SRC = np.exp(-2j * np.pi / 3) ** np.arange(3)
LOAD = np.array([1.2 + 0.4j, 0.6 + 0.2j, 0.9 + 0.3j])                # MW + j MVAr per phase


def frame(rows, index):
    return pd.DataFrame(rows).set_index(index)


def toy_net(tap=(0, 0, 0), closed=True, load=LOAD, gen=None, band=(0.99, 1.01), thresholds=(0.95, 1.03),
            mode="phase", limits=(-16, 16), comp=0.0, source_pu=1.0):
    bus = [{"index": b, "phase": p, "name": f"b{b}", "vn_kv": KV, "grounded": p == 0,
            "grounding_r_ohm": 0.0 if p == 0 else np.nan, "grounding_x_ohm": 0.0 if p == 0 else np.nan,
            "in_service": True} for b in range(4) for p in range(4)]
    line = [{"index": i, "circuit": c, "std_type": "z", "model_type": "matrix", "from_bus": a, "from_phase": c + 1,
             "to_bus": b, "to_phase": c + 1, "length_km": length, "in_service": True}
            for i, (a, b, length) in enumerate(((0, 1, L1), (2, 3, L2))) for c in range(3)]
    matrix = {f"{key}_{i + 1}_{unit}_per_km": list(values[i]) for key, unit, values in (
        ("r", "ohm", Z_KM.real), ("x", "ohm", Z_KM.imag), ("g", "us", np.zeros((3, 3))), ("b", "us", np.zeros((3, 3))))
        for i in range(3)}
    trafo = [{"index": 0, "bus": b, "circuit": c, "from_phase": c + 1, "to_phase": 0, "vn_kv": KV / np.sqrt(3),
              "sn_mva": SN_T, "vk_percent": VK, "vkr_percent": VKR, "pfe_kw": 0.0, "i0_percent": I0,
              "tap_step_percent": STEP, "tap_pos": tap[c] if b == 2 else 0, "tap_min": limits[0], "tap_max": limits[1],
              "in_service": True} for b in (1, 2) for c in range(3)]
    circuits = lambda s: [{"index": 0, "circuit": c, "bus": 3, "from_phase": c + 1, "to_phase": 0, "p_mw": s[c].real,
                           "q_mvar": s[c].imag, "sn_mva": 2.0, "in_service": True} for c in range(3)]
    shunt = [{"index": 0, "circuit": c, "bus": 3, "from_phase": c + 1, "to_phase": 0, "p_mw": 0.0,
              "q_mvar": QCAP * closed, "control_mode": "switched", "closed": closed, "v_threshold_on": thresholds[0],
              "v_threshold_off": thresholds[1], "max_q_mvar": QCAP, "max_p_mw": 0.0, "in_service": True}
             for c in range(3)]
    source = [{"index": 0, "bus": 0, "from_phase": c + 1, "to_phase": 0, "vm_pu": source_pu, "va_degree": -120.0 * c,
               "r_ohm": 0.0, "x_ohm": 0.0, "in_service": True} for c in range(3)]
    locked = mode.startswith("locked")
    regulator = SimpleNamespace(trafo_top_level_index=0, tap_side_bus=2, tap_phases=np.array([1, 2, 3]), side="lv",
                                mode=mode, vm_lower_pu=band[0], vm_upper_pu=band[1], tap_side_coeff=-1,
                                tap_sign=np.ones(3))
    if locked:
        regulator.__dict__.update(phasemode="phase", R_comp=comp, X_comp=comp, control_by_tap_side_voltage=False)
    bank = SimpleNamespace(shunt_indices=[(0, 0), (0, 1), (0, 2)], bus_indices=[(3, 1), (3, 2), (3, 3)])
    sgen = frame(circuits(gen), ["index", "circuit"]) if gen is not None else \
        pd.DataFrame(columns=["bus", "from_phase", "to_phase", "p_mw", "q_mvar", "sn_mva", "in_service"])
    return {
        "bus": frame(bus, ["index", "phase"]), "line": frame(line, ["index", "circuit"]),
        "trafo1ph": frame(trafo, ["index", "bus", "circuit"]),
        "asymmetric_load": frame(circuits(load), ["index", "circuit"]), "asymmetric_sgen": sgen,
        "asymmetric_shunt": frame(shunt, ["index", "circuit"]), "ext_grid": frame(source, ["index"]),
        "ext_grid_sequence": pd.DataFrame(columns=["bus", "from_phase", "vm_pu", "va_degree", "r_ohm", "x_ohm",
                                                   "in_service"]),
        "switch": pd.DataFrame(columns=["bus", "phase", "element", "et", "closed", "r_ohm"]),
        "controller": pd.DataFrame({"in_service": True, "object": [regulator, bank]}),
        "std_types": {"matrix": {"z": matrix}, "sequence": {}}, "sn_mva": SN, "f_hz": 60.0,
    }


def dense(tap, closed):
    """Bus 1, 2, 3 phases then the three core nodes: (Y over the unknowns, coupling to the source)."""
    y, ys = np.zeros((12, 12), complex), np.zeros((12, 3), complex)
    y1, y2 = np.linalg.inv(Z_KM * L1 / ZB), np.linalg.inv(Z_KM * L2 / ZB)
    y[0:3, 0:3] += y1; ys[0:3] -= y1
    y[3:6, 3:6] += y2; y[6:9, 6:9] += y2; y[3:6, 6:9] -= y2; y[6:9, 3:6] -= y2
    for p in range(3):
        core = 9 + p
        for node, ratio in ((p, 1.0), (3 + p, 1 / (1 + STEP * tap[p] / 100))):
            y[node, node] += ratio**2 * W; y[node, core] -= ratio * W
            y[core, node] -= ratio * W; y[core, core] += W
        y[core, core] += YM
    y[6:9, 6:9] += np.eye(3) * 1j * QCAP / SN * bool(closed)
    return y, ys


def dense_solve(tap, closed, s_mva, src=SRC, iters=300):
    y, ys = dense(tap, closed)
    v = np.linalg.solve(y, -ys @ src)
    for _ in range(iters):
        demand = np.zeros(12, complex)
        demand[6:9] = np.conj(s_mva / SN / v[6:9])
        v = np.linalg.solve(y, -ys @ src - demand)
    return v


def dense_settle(tap, closed, s_mva, mode="phase", band=(0.99, 1.01), thresholds=(0.95, 1.03), limits=(-16, 16)):
    """Independent control loop: one tap per pass, bank switched on its mean bus voltage."""
    tap = list(tap)
    for passes in range(61):
        v = dense_solve(tap, closed, s_mva)
        vr, vc, new = np.abs(v[3:6]), np.abs(v[6:9]).mean(), list(tap)
        for p in range(3):
            low, high = (vr[p], vr[p]) if mode == "phase" else (vr.min(), vr.max())
            if low < band[0] and tap[p] < limits[1]:
                new[p] += 1
            elif high > band[1] and tap[p] > limits[0]:
                new[p] -= 1
        switched = False if closed and vc >= thresholds[1] else True if not closed and vc <= thresholds[0] else closed
        if new == tap and switched == closed:
            return tap, closed, v, passes
        tap, closed = new, switched
    raise AssertionError("the independent loop did not settle")


def bus_voltages(feeder, v):
    """Bus 1, 2, 3 phase voltages in the dense model's order."""
    lookup = {(b, p): t for b, p, t in zip(*(feeder.buses[k] for k in ("bus_index", "bus_phase", "bus_terminal")))}
    return v[[lookup[(b, p)] for b in (1, 2, 3) for p in (1, 2, 3)]]


def state(tap, closed):
    return ControlState(np.array(tap), np.array([closed]))


def powers(feeder, s_mva=LOAD):
    return np.asarray(s_mva) / SN


@pytest.fixture(scope="module")
def feeder():
    return load_smartds(toy_net(), name="toy")


def test_loader_reads_the_saved_taps_and_bank_state():
    f = load_smartds(toy_net(tap=(2, -1, 0), closed=False), name="toy")
    assert f.saved_state.tap.tolist() == [2, -1, 0] and f.saved_state.cap.tolist() == [False]
    assert f.phase[f.reg_meas].tolist() == [1, 2, 3]          # one unit per regulated phase


def test_power_flow_at_a_state_matches_the_dense_model(feeder):
    for tap, closed in (((0, 0, 0), True), ((5, -3, 8), True), ((-4, 2, 16), False)):
        s = state(tap, closed)
        v, _, converged, _ = cci_solve(feeder, feeder.base_voltage(SRC, s), powers(feeder), state=s)
        assert converged
        np.testing.assert_allclose(bus_voltages(feeder, v), dense_solve(tap, closed, LOAD)[:9], atol=1e-9)


def test_admittance_at_a_state_equals_a_feeder_saved_in_that_state(feeder):
    other = load_smartds(toy_net(tap=(5, -3, 8), closed=False), name="toy")
    y = feeder.y_at(state((5, -3, 8), False))
    np.testing.assert_allclose(y.toarray(), other.y.toarray(), atol=1e-9 * abs(other.y).max())
    assert feeder.y_at(feeder.saved_state) is feeder.y


def test_no_load_voltage_at_a_state_needs_no_iteration(feeder):
    s = state((5, -3, 8), False)
    y, ys = dense((5, -3, 8), False)
    np.testing.assert_allclose(bus_voltages(feeder, feeder.base_voltage(SRC, s)),
                               np.linalg.solve(y, -ys @ SRC)[:9], atol=1e-10)


def test_solve_at_a_state_inverts_that_states_admittance(feeder):
    s = state((-7, 4, 1), False)
    rhs = np.random.default_rng(0).normal(size=len(feeder.free)) + 0j
    x = feeder.solve(rhs, s)
    np.testing.assert_allclose(feeder.y_at(s)[feeder.free][:, feeder.free] @ x, rhs, atol=1e-9)


def test_bank_keeps_its_start_state_inside_the_deadband():
    wide = dict(band=(0.5, 1.5))                                  # regulator never acts
    for closed in (True, False):
        f = load_smartds(toy_net(closed=closed, **wide), name="toy")
        out = settle(f, powers(f), SRC)
        assert out.settled and out.passes == 0 and out.state.cap.tolist() == [closed]


def test_bank_closes_when_the_bus_sags_below_its_on_threshold():
    heavy = 1.8 * LOAD
    f = load_smartds(toy_net(closed=False, load=heavy, band=(0.5, 1.5)), name="toy")
    assert np.abs(dense_solve((0, 0, 0), False, heavy)[6:9]).mean() < 0.95
    out = settle(f, powers(f, heavy), SRC)
    assert out.settled and out.state.cap.tolist() == [True] and out.passes == 1
    np.testing.assert_allclose(bus_voltages(f, out.voltage), dense_solve((0, 0, 0), True, heavy)[:9], atol=1e-7)


def test_bank_opens_when_the_bus_rises_above_its_off_threshold():
    light, thresholds = 0.05 * LOAD, (0.95, 1.01)
    f = load_smartds(toy_net(closed=True, load=light, band=(0.5, 1.5), thresholds=thresholds), name="toy")
    assert np.abs(dense_solve((0, 0, 0), True, light)[6:9]).mean() > 1.01
    out = settle(f, powers(f, light), SRC)
    assert out.settled and out.state.cap.tolist() == [False]


@pytest.mark.parametrize("mode", ["phase", "gang"])
def test_regulator_settles_where_the_independent_loop_does(mode):
    # Several taps above the start. A gang band must be wider than the phase spread (2%).
    band = (1.01, 1.03) if mode == "phase" else (1.01, 1.05)
    f = load_smartds(toy_net(mode=mode, band=band), name="toy")
    tap, closed, v, passes = dense_settle((0, 0, 0), True, LOAD, mode=mode, band=band)
    out = settle(f, powers(f), SRC)
    assert out.settled and out.state.tap.tolist() == tap and out.state.cap.tolist() == [closed]
    assert out.passes == passes and passes > 1
    np.testing.assert_allclose(bus_voltages(f, out.voltage), v[:9], atol=1e-7)
    if mode == "gang":
        assert len(set(tap)) == 1
    else:
        assert len(set(tap)) > 1                                   # unbalanced load, per-phase taps


def test_taps_stop_at_their_limits():
    f = load_smartds(toy_net(limits=(-1, 1), band=(1.01, 1.03)), name="toy")
    out = settle(f, powers(f), SRC)
    assert out.settled and out.state.tap.tolist() == [1, 1, 1]
    assert np.abs(bus_voltages(f, out.voltage)[3:6]).min() < 1.01   # still below the band


def test_locked_forward_regulator_holds_its_taps_under_reverse_power():
    gen = 3 * LOAD.real + 0j                                        # net export through the regulator
    forward = load_smartds(toy_net(mode="locked_forward"), name="toy")
    assert settle(forward, powers(forward), SRC).state.tap.max() > 0
    f = load_smartds(toy_net(mode="locked_forward", gen=gen, thresholds=(0.5, 1.5)), name="toy")
    out = settle(f, f.baseline_powers, SRC)
    assert np.abs(bus_voltages(f, out.voltage)[3:6]).max() > 1.01   # outside the band, yet ...
    assert out.settled and out.passes == 0 and out.state.tap.tolist() == [0, 0, 0]


def test_settle_reports_a_bank_that_keeps_switching():
    heavy, thresholds = 1.8 * LOAD, (0.93, 0.94)      # the bank moves its bus 0.921 <-> 0.948: no rest
    f = load_smartds(toy_net(closed=False, load=heavy, band=(0.5, 1.5), thresholds=thresholds), name="toy")
    out = settle(f, powers(f, heavy), SRC)
    assert not out.settled and out.converged


def test_regulator_with_line_drop_compensation_is_rejected():
    with pytest.raises(ValueError, match="compensation"):
        load_smartds(toy_net(mode="locked_forward", comp=0.3), name="toy")


def test_locked_regulator_without_power_flow_holds_its_taps():
    idle = 0 * LOAD                                                 # direction of flow is undefined
    f = load_smartds(toy_net(mode="locked_forward", load=idle, band=(1.01, 1.03), closed=False,
                             thresholds=(0.5, 1.5)), name="toy")      # bank open: nothing flows at all
    out = settle(f, powers(f, idle), SRC)
    assert np.abs(bus_voltages(f, out.voltage)[3:6]).max() < 1.01   # below the band, yet ...
    assert out.settled and out.passes == 0 and out.state.tap.tolist() == [0, 0, 0]


def test_loader_names_the_table_rows_of_each_unit_and_bank(feeder):
    assert feeder.reg_row.tolist() == [[0, 2, 0], [0, 2, 1], [0, 2, 2]]     # trafo1ph (index, bus, circuit)
    assert feeder.cap_row.tolist() == [0]                                   # asymmetric_shunt index


def test_network_with_a_solver_cache_record_reads_without_its_package(tmp_path, monkeypatch):
    import pickle
    import sys
    import types

    from threephupffm.smartds import read_network

    module = types.ModuleType("dotted_dict")

    class DottedDict(dict):                     # like the original: attribute access to its items
        __module__, __qualname__ = "dotted_dict", "DottedDict"

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.__dict__ = self

    module.DottedDict = DottedDict
    monkeypatch.setitem(sys.modules, "dotted_dict", module)
    path = tmp_path / "net.pkl"
    path.write_bytes(pickle.dumps({**toy_net(), "model": module.DottedDict(num_terminals=12)}))
    monkeypatch.delitem(sys.modules, "dotted_dict")

    net = read_network(path)

    assert net["model"] == {"num_terminals": 12}


def test_power_flow_converges_across_a_near_zero_impedance_branch():
    """A tie of ~1e9 pu admittance (a closed switch) puts the rounding of Y V above the
    tolerance; the iteration must still settle on the voltages of the merged network."""
    net = toy_net()
    tie = np.eye(3) * (0.3 + 0.6j)
    net["std_types"]["matrix"]["tie"] = {f"{key}_{i + 1}_{unit}_per_km": list(values[i]) for key, unit, values in (
        ("r", "ohm", tie.real), ("x", "ohm", tie.imag), ("g", "us", np.zeros((3, 3))), ("b", "us", np.zeros((3, 3))))
        for i in range(3)}
    net["line"].loc[1, ["std_type", "length_km"]] = ["tie", 1e-9]
    stiff = load_smartds(net, name="stiff")
    y, ys = dense((0, 0, 0), True)
    y2 = np.linalg.inv(Z_KM * L2 / ZB)                       # drop the line and merge bus 3 into bus 2
    y[3:6, 3:6] -= y2; y[6:9, 6:9] -= y2; y[3:6, 6:9] += y2; y[6:9, 3:6] += y2
    fold = np.zeros((12, 9))
    fold[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 1, 2, 3, 4, 5, 3, 4, 5, 6, 7, 8]] = 1
    ym, ysm = fold.T @ y @ fold, fold.T @ ys
    expected = np.linalg.solve(ym, -ysm @ SRC)
    for _ in range(300):
        demand = np.zeros(9, complex)
        demand[3:6] = np.conj(LOAD / SN / expected[3:6])
        expected = np.linalg.solve(ym, -ysm @ SRC - demand)

    v, _, converged, _ = cci_solve(stiff, stiff.base_voltage(SRC), powers(stiff))

    assert converged
    # float64 keeps the admittance at the tie ends to ~1e-7 pu, hence not 1e-8 against the merged model
    assert np.abs(bus_voltages(stiff, v) - expected[[0, 1, 2, 3, 4, 5, 3, 4, 5]]).max() < 1e-6


def test_settle_reports_the_power_flow_at_the_start_state(feeder):
    start = state((3, -2, 1), False)

    out = settle(feeder, powers(feeder), SRC, start)

    assert out.passes > 0
    assert np.abs(bus_voltages(feeder, out.start_voltage) - dense_solve((3, -2, 1), False, LOAD)[:9]).max() < 1e-7   # solver tolerance 1e-8


def test_exported_network_keeps_the_controls_and_needs_no_original_classes(tmp_path):
    import io
    import pickle

    from threephupffm.smartds import export_network

    class Bank:                                    # stands for the original controller class
        def __init__(self, record):
            self.__dict__.update(vars(record), logger=object(), matching_params={"x": object()})

    net = toy_net(tap=(2, -1, 0), closed=False)
    net["controller"].at[1, "object"] = Bank(net["controller"].object[1])
    net["bus_geodata"] = pd.DataFrame({"x": [0.0]})            # not an input of the loader

    export_network(net, tmp_path / "toy.pkl", source_url="https://example.org/feeder")

    data, modules = (tmp_path / "toy.pkl").read_bytes(), set()

    class Recorder(pickle.Unpickler):              # every class the file asks for
        def find_class(self, module, name):
            modules.add(module.split(".")[0])
            return super().find_class(module, name)

    Recorder(io.BytesIO(data)).load()
    assert modules <= {"numpy", "pandas", "types", "builtins", "_codecs", "copyreg", "collections", "datetime"}, modules
    saved = pickle.loads(data)
    assert saved["source_url"] == "https://example.org/feeder" and "bus_geodata" not in saved
    a, b = load_smartds(tmp_path / "toy.pkl"), load_smartds(toy_net(tap=(2, -1, 0), closed=False))
    assert a.saved_state.same(b.saved_state) and np.array_equal(a.reg_lower, b.reg_lower)
    assert np.array_equal(a.cap_von, b.cap_von) and np.array_equal(a.y.toarray(), b.y.toarray())


def test_export_keeps_extra_tables_on_request(tmp_path):
    import pickle

    from threephupffm.smartds import export_network

    net = toy_net()
    net["bus_geo"] = pd.DataFrame({"Longitude": [1.0], "Latitude": [2.0]})
    export_network(net, tmp_path / "toy.pkl", keep=("bus_geo", "line_geo"))       # a missing one is skipped
    saved = pickle.loads((tmp_path / "toy.pkl").read_bytes())
    assert saved["bus_geo"].equals(net["bus_geo"]) and "line_geo" not in saved


def test_regulators_load_from_an_unsorted_transformer_table_without_warnings():
    import warnings

    net = toy_net(tap=(2, -1, 0))
    net["trafo1ph"] = net["trafo1ph"].iloc[[3, 0, 4, 1, 5, 2]]            # tap-side rows first, interleaved
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shuffled = load_smartds(net)
    reference = load_smartds(toy_net(tap=(2, -1, 0)))
    assert sorted(shuffled.saved_state.tap) == sorted(reference.saved_state.tap) == [-1, 0, 2]
    assert np.allclose(shuffled.y.toarray(), reference.y.toarray())


def test_voltage_at_another_state_with_frozen_currents_matches_a_full_solve(feeder):
    p = powers(feeder)
    for start, new in ((feeder.saved_state, state((3, -2, 1), False)), (state((3, -2, 1), False), state((-1, 4, 0), True))):
        v, _, converged, _ = cci_solve(feeder, feeder.base_voltage(SRC, start), p, state=start)
        assert converged
        injected = feeder.currents(v, start)                     # held fixed while the state changes
        y = feeder.y_at(new)
        full = v.copy()
        full[feeder.free] = feeder.solve(injected[feeder.free] - y[feeder.free][:, feeder.fixed] @ v[feeder.fixed], new)
        shifted = feeder.shifted(v, start, new)
        watch = feeder.control_nodes
        assert len(watch) and np.abs(full - v)[watch].max() > 1e-3
        np.testing.assert_allclose(shifted[watch], full[watch], atol=1e-9)


def test_linearised_control_loop_follows_a_bank_and_a_regulator_that_act_together():
    heavy, band = 1.4 * LOAD, (1.01, 1.03)
    f = load_smartds(toy_net(closed=False, load=heavy, band=band), name="toy")
    exact = settle(f, powers(f, heavy), SRC)
    base = f.base(powers(f, heavy), SRC)[3]
    closed, jump = f.rule_on(base, f.saved_state)                # one rule application: taps for the open bank
    assert exact.state.cap.tolist() == [True] and (f.saved_state.tap + jump).tolist() != exact.state.tap.tolist()
    end, settled, voltage = f.rule_settle(base, f.saved_state)
    assert settled and end.cap.tolist() == [True]
    assert np.abs(end.tap - exact.state.tap).max() <= 1 < np.abs(f.saved_state.tap + jump - exact.state.tap).max()
    np.testing.assert_allclose(voltage, f.shifted(base, f.saved_state, end))

    light = load_smartds(toy_net(closed=True, band=band), name="toy")          # a lighter load: exact
    base = light.base(powers(light), SRC)[3]
    exact = settle(light, powers(light), SRC)
    assert (light.saved_state.tap + light.rule_on(base, light.saved_state)[1]).tolist() != exact.state.tap.tolist()
    assert light.rule_settle(base, light.saved_state)[0].same(exact.state)


def test_linearised_control_loop_reports_a_bank_that_keeps_switching():
    f = load_smartds(toy_net(closed=False, load=1.8 * LOAD, band=(0.5, 1.5), thresholds=(0.93, 0.94)), name="toy")
    p = powers(f, 1.8 * LOAD)
    assert not settle(f, p, SRC).settled
    assert not f.rule_settle(f.base(p, SRC)[3], f.saved_state)[1]


def test_winding_rated_close_to_the_bus_voltage_counts_as_a_line_to_line_rating():
    """A wye winding rated 25 kV on a 24.94 kV bus (0.24 % off) is a line-to-line rating, like its
    partner rated at the bus voltage: the unit's no-load ratio is 25 / 24.94, not sqrt(3)."""
    net = toy_net(closed=False)
    table = net["trafo1ph"]
    table.loc[[(0, 1, c) for c in range(3)], "vn_kv"] = KV
    table.loc[[(0, 2, c) for c in range(3)], "vn_kv"] = KV * 25 / 24.94
    f = load_smartds(net, name="toy")
    downstream = np.abs(bus_voltages(f, f.base_voltage(SRC))[3:])
    np.testing.assert_allclose(downstream, 25 / 24.94, atol=1e-3)

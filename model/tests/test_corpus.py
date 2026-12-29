"""Corpus v4: regulator augmentation of the source tables and control-state rows."""
import copy
import json
import pickle

import numpy as np
import pandas as pd
import pytest

from threephupffm.corpus import STRESS_MARGINS, augment_regulators, build_feeder, insert_regulator, main
from threephupffm.data import ControlState, Feeder
from threephupffm.physics import cci_solve, settle
from threephupffm.smartds import load_smartds

from .test_controls import I0, LOAD, SN, SN_T, SRC, VK, VKR, dense_solve, toy_net

UNIT = {"sn_mva": SN_T, "vk_percent": VK, "vkr_percent": VKR, "i0_percent": I0, "pfe_kw": 0.0}


def plain_net(**kwargs):
    """The toy feeder without its regulator: bus 1 feeds the second line directly."""
    net = toy_net(**kwargs)
    net["trafo1ph"] = net["trafo1ph"].iloc[:0]
    net["controller"] = net["controller"].iloc[1:].reset_index(drop=True)
    net["line"].loc[1, "from_bus"] = 1
    return net


def save(net, path):
    path.write_bytes(pickle.dumps(net))
    return str(path)


def test_rangeless_regulator_gets_the_standard_tap_range():
    net = toy_net(limits=(0, 0))
    net["trafo1ph"]["tap_step_percent"] = 0.0
    assert len(load_smartds(copy.deepcopy(net)).reg_tap0) == 0       # as saved: nothing to control

    origin = augment_regulators(net, "toy", seed=1, share=0.0)

    feeder = load_smartds(net)
    assert origin == "real_ranged"
    assert feeder.reg_min.tolist() == [-16] * 3 and feeder.reg_max.tolist() == [16] * 3
    assert feeder.reg_step.tolist() == [0.625] * 3


def test_regulator_with_a_tap_range_is_left_as_saved():
    net = toy_net(limits=(-8, 8))

    origin = augment_regulators(net, "toy", seed=1, share=1.0)

    feeder = load_smartds(net)
    assert origin == "real"
    assert feeder.reg_min.tolist() == [-8] * 3 and len(feeder.reg_tap0) == 3


def test_inserted_regulator_matches_the_dense_model():
    net, tap = plain_net(), (2, -1, 3)

    insert_regulator(net, line=1, unit=UNIT, band=(0.99, 1.01), mode="phase")
    new_bus = int(net["line"].loc[1, "from_bus"].iloc[0])
    net["trafo1ph"].loc[net["trafo1ph"].index.get_level_values("bus") == new_bus, "tap_pos"] = tap

    feeder = load_smartds(net)
    v, _, converged, _ = cci_solve(feeder, feeder.base_voltage(SRC), LOAD / SN, tol=1e-11)
    lookup = {(b, p): t for b, p, t in zip(*(feeder.buses[k] for k in ("bus_index", "bus_phase", "bus_terminal")))}
    mine = v[[lookup[(b, p)] for b in (1, new_bus, 3) for p in (1, 2, 3)]]
    assert converged and new_bus not in (0, 1, 2, 3)
    assert feeder.saved_state.tap.tolist() == list(tap)
    assert np.abs(mine - dense_solve(tap, True, LOAD)[:9]).max() < 1e-9


def test_synthetic_regulators_are_drawn_per_feeder_name():
    first, second, none = plain_net(), plain_net(), plain_net()

    origins = [augment_regulators(first, "toy", seed=5, share=1.0), augment_regulators(second, "toy", seed=5, share=1.0),
               augment_regulators(none, "toy", seed=5, share=0.0)]

    assert origins == ["synthetic", "synthetic", "none"]
    feeder = load_smartds(first)
    assert len(feeder.reg_tap0) == 3 and feeder.reg_min.tolist() == [-16] * 3
    assert first["trafo1ph"].equals(second["trafo1ph"]) and first["line"].equals(second["line"])
    assert vars(first["controller"].object.iloc[-1]).keys() == vars(second["controller"].object.iloc[-1]).keys()
    assert len(load_smartds(none).reg_tap0) == 0
    out = settle(feeder, LOAD / SN, SRC)
    vm = np.abs(out.voltage[feeder.reg_meas])
    assert out.settled and np.all((vm >= feeder.reg_lower) | (out.state.tap == feeder.reg_max))
    assert np.all((vm <= feeder.reg_upper) | (out.state.tap == feeder.reg_min))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    record = build_feeder(save(toy_net(band=(0.99, 1.01)), root / "toy.pkl"), str(root), "train", n_train=8, n_eval=3,
                          seed=7, share=0.0)
    assert record["status"] == "ok", record
    return record, Feeder(root / "toy.npz", "train")


def test_rows_hold_the_power_flow_at_their_control_state(built):
    _, feeder = built
    rows = feeder.sets["train"]
    assert len(rows["valid"]) > 8 and rows["valid"].all()            # start rows plus settled rows
    for i in range(len(rows["valid"])):
        state = ControlState(rows["state_tap"][i].astype(np.int64), rows["state_cap"][i].astype(bool))
        assert np.abs(feeder.residual(rows["voltage"][i], rows["powers"][i], state)).max() < 1e-7


def test_rows_are_labelled_with_the_state_the_controls_settle_in(built):
    _, feeder = built
    rows = feeder.sets["train"]
    moved = 0
    for i in range(len(rows["valid"])):
        state = ControlState(rows["state_tap"][i].astype(np.int64), rows["state_cap"][i].astype(bool))
        out = settle(feeder, rows["powers"][i], rows["source"][i], state)
        assert bool(rows["settled"][i]) == out.settled and rows["passes"][i] == out.passes
        if out.settled:
            assert rows["settled_tap"][i].tolist() == out.state.tap.tolist()
            assert rows["settled_cap"][i].tolist() == out.state.cap.tolist()
        moved += out.passes > 0
    assert moved and (rows["passes"] == 0).any()                     # both moving and resting rows


def test_stress_rows_bracket_the_limit_at_saved_and_random_states(built):
    _, feeder = built
    rows = feeder.sets["stress"]
    directions = np.unique(rows["source"], axis=0, return_inverse=True)[1].ravel()
    first = directions == directions[0]
    assert (rows["state_tap"][first] == feeder.saved_state.tap).all() and not rows["settled"].any()
    assert (rows["state_tap"][~first] != feeder.saved_state.tap).any()
    total = np.abs(rows["powers"][:, feeder.inj_is_load]).sum(1)
    for k in set(directions):
        load, solved = total[directions == k], rows["valid"][directions == k].astype(bool)
        if len(load) == len(STRESS_MARGINS):                         # a limit was found: four cases on each side
            assert solved.sum() == 4 and load[solved].max() < load[~solved].min() < 1.1 * load[solved].max()
    for i in np.flatnonzero(rows["valid"])[:6]:
        state = ControlState(rows["state_tap"][i].astype(np.int64), rows["state_cap"][i].astype(bool))
        assert np.abs(feeder.residual(rows["voltage"][i], rows["powers"][i], state)).max() < 1e-7


def test_feeder_record_counts_its_controls(built):
    record, _ = built
    assert record["regulator_origin"] == "real" and record["regulator_units"] == 3 and record["banks"] == 1
    assert 0 < record["moved_frac"] <= 1


def test_sources_with_the_same_feeder_share_a_split(tmp_path):
    for tag in ("a", "b"):
        (tmp_path / tag).mkdir()
        save(toy_net(), tmp_path / tag / "toy.pkl")
    args = ["--out", str(tmp_path / "out"), "--workers", "1", "--n-train", "2", "--n-eval", "2"]

    with pytest.raises(SystemExit):                                  # same name twice: ambiguous
        main(["--source", f"a={tmp_path / 'a'}", "--source", f"b={tmp_path / 'b'}", *args])
    main(["--source", f"a={tmp_path / 'a'}", "--source", f"b={tmp_path / 'b'}:tagged", *args])

    feeders = {r["network"]: r for r in json.loads((tmp_path / "out" / "manifest.json").read_text())["feeders"]}
    assert set(feeders) == {"toy", "b.toy"}
    assert feeders["toy"]["split"] == feeders["b.toy"]["split"] and feeders["b.toy"]["feeder"] == "toy"
    assert (tmp_path / "out" / "b.toy.npz").exists()


def test_a_start_from_an_earlier_operating_point_is_a_resting_state(built, monkeypatch):
    from threephupffm import corpus

    _, feeder = built
    monkeypatch.setattr(corpus, "START_SHARES", (0.0, 1.0))          # (saved, earlier operating point); rest random
    starts = [corpus._start_state(feeder, i, seed=11) for i in range(12)]

    assert len({s.key() for s in starts}) > 1                        # they differ with the operating point
    for i, start in enumerate(starts):
        powers, source = corpus._scenario(feeder, i, 11 + corpus.EARLIER_SEED)
        out = settle(feeder, powers, source, start)
        assert out.settled and out.passes == 0


def test_corpus_loads_only_the_requested_scenario_sets(tmp_path):
    from threephupffm.data import load_corpus

    save(toy_net(), tmp_path / "toy.pkl")
    main(["--source", f"a={tmp_path}", "--out", str(tmp_path / "out"), "--workers", "1", "--n-train", "2", "--n-eval", "2"])
    split = json.loads((tmp_path / "out" / "manifest.json").read_text())["feeders"][0]["split"]

    (everything,) = load_corpus(tmp_path / "out", splits=(split,))
    (some,) = load_corpus(tmp_path / "out", splits=(split,), sets=("stress",))

    assert len(everything.sets) > 1 and set(some.sets) == {"stress"}

"""Control states in the model: samples at a state, the capacitor and tap heads, loading of
pre-control checkpoints, and settled-state inference."""
import pickle
from dataclasses import replace

import numpy as np
import pytest
import torch

from threephupffm.corpus import build_feeder
from threephupffm.data import N_CONTROL, NODE_DIM, SIGNAL_DIM, Feeder, collate
from threephupffm.inference import predict, predict_settled
from threephupffm.model import ModelConfig, ThreePhaseUPFFM
from threephupffm.physics import cci_solve, kcl_residual, settle
from threephupffm.smartds import load_smartds
from threephupffm.train import TrainConfig, compute_loss, fit_feature_norm, train

from .test_controls import LOAD, SN, SRC, state, toy_net

SMALL = ModelConfig(hidden=32, edge_hidden=8, blocks=2, heads=2)


@pytest.fixture(scope="module")
def feeder():
    return load_smartds(toy_net(), name="toy")


@pytest.fixture(scope="module")
def corpus_feeder(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    (root / "toy.pkl").write_bytes(pickle.dumps(toy_net()))
    record = build_feeder(str(root / "toy.pkl"), str(root), "train", n_train=24, n_eval=4, seed=3, share=0.0)
    assert record["status"] == "ok", record
    return Feeder(root / "toy.npz", "train")


def true_error(b):
    t, s = b["target"], b["scale"]
    return s * (b["u_re"] * t[:, 0] - b["u_im"] * t[:, 1]), s * (b["u_re"] * t[:, 1] + b["u_im"] * t[:, 0])


def test_label_at_a_control_state_satisfies_the_torch_residual(feeder):
    at = state((4, -3, 2), False)
    v, _, converged, _ = cci_solve(feeder, feeder.base_voltage(SRC, at), LOAD / SN, state=at)

    b = collate([feeder.make_sample(LOAD / SN, SRC, v, state=at)])

    zero = torch.zeros(b["x"].shape[0])
    assert converged
    assert torch.hypot(*kcl_residual(*true_error(b), b)).max() < 1e-6
    assert torch.hypot(*kcl_residual(zero, zero, b)).max() > 1e-5        # the base is not the solution
    wrong = collate([feeder.make_sample(LOAD / SN, SRC, v)])              # same label read at the saved state
    assert torch.hypot(*kcl_residual(*true_error(wrong), wrong)).max() > 1e-4


def test_sample_defaults_to_the_saved_state(feeder):
    a = feeder.make_sample(LOAD / SN, SRC)
    b = feeder.make_sample(LOAD / SN, SRC, state=feeder.saved_state)
    assert np.array_equal(a["x"], b["x"]) and np.array_equal(a["vbase"], b["vbase"])


def test_control_features_sit_on_bank_and_regulator_terminals(feeder):
    x = feeder.make_sample(LOAD / SN, SRC)["x"]
    other = feeder.make_sample(LOAD / SN, SRC, state=state((5, 5, 5), False))["x"]
    marked = np.flatnonzero(np.abs(x[:, -N_CONTROL:]).sum(1))

    assert x.shape[1] == NODE_DIM
    assert set(marked) == set(feeder.cap_meas.ravel()) | set(feeder.reg_meas)
    assert not np.array_equal(x[marked, -N_CONTROL:], other[marked, -N_CONTROL:])   # they follow the state


def test_shape_padding_is_inert_with_controls(corpus_feeder):
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(SMALL).eval()
    for head in (model.volt_head, model.cap_head, model.tap_head):
        torch.nn.init.normal_(head[-1].weight, std=0.1)
    samples = [corpus_feeder.sample("train", i) for i in range(5)]
    a, b = collate(samples, pad=False), collate(samples)

    with torch.no_grad():
        oa, ob = model(a), model(b)

    banks, units = len(oa["cap_logit"]), len(oa["tap_move"])
    assert banks == 5 and units == 15 and len(ob["cap_logit"]) > banks
    assert torch.allclose(oa["cap_logit"], ob["cap_logit"][:banks], atol=1e-5)
    assert torch.allclose(oa["tap_move"], ob["tap_move"][:units], atol=1e-5)
    la, lb = compute_loss(oa, a, 0.1, 0.1), compute_loss(ob, b, 0.1, 0.1)
    assert abs(la[0] - lb[0]) < 1e-5 and la[1]["cap"] > 0 and la[1]["tap"] > 0


def test_gang_units_share_one_tap_prediction():
    ganged = load_smartds(toy_net(mode="gang", band=(1.01, 1.05)), name="gang")
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(SMALL).eval()
    torch.nn.init.normal_(model.tap_head[-1].weight, std=0.1)

    with torch.no_grad():
        out = model(collate([ganged.make_sample(LOAD / SN, SRC)], pad=False))
    move = out["tap_move"]

    assert torch.allclose(move, move[0].expand(3))
    assert torch.allclose(out["tap_logits"], out["tap_logits"][0].expand(3, -1))
    assert out["tap_logits"][0, 0] != out["tap_logits"][0, 2]          # the head is at work


def test_checkpoint_from_before_the_controls_loads_and_predicts_the_same(feeder, tmp_path):
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(replace(SMALL, conv_signal=0)).eval()
    torch.nn.init.normal_(model.volt_head[-1].weight, std=0.1)
    old = NODE_DIM - N_CONTROL
    weights = {k: v for k, v in model.state_dict().items() if not k.startswith(("cap_head", "tap_head"))}
    for key in ("node_in.0.weight", "x_mean", "x_std"):
        weights[key] = weights[key][..., :old].clone()
    torch.save({"config": {"hidden": 32, "edge_hidden": 8, "blocks": 2, "hops_per_block": 2, "heads": 2,
                           "checkpointing": True}, "state_dict": weights}, tmp_path / "old.pt")
    b = collate([feeder.make_sample(LOAD / SN, SRC, state=state((2, 0, -1), False))], pad=False)
    with torch.no_grad():
        model.node_in[0].weight[:, old:] = 0                 # what the old model computes from its inputs
        expected = model(b)

    loaded, _ = ThreePhaseUPFFM.load(tmp_path / "old.pt")
    with torch.no_grad():
        out = loaded(b)

    assert torch.allclose(out["e_re"], expected["e_re"], atol=1e-7) and torch.allclose(out["conv_logit"], expected["conv_logit"])
    assert torch.equal(out["tap_move"], b["reg_prior"])      # control heads at their start: the linearised loop


def test_contraction_signal_separates_the_two_sides_of_the_limit(feeder):
    def ratio(scale, at=None):
        return feeder.make_sample(scale * LOAD / SN, SRC, state=at)["signal"][0]

    solves = lambda scale: cci_solve(feeder, feeder.base_voltage(SRC), scale * LOAD / SN)[2]
    limit = next(k for k in np.geomspace(1, 1000, 200) if not solves(k))
    rates = [ratio(k * limit)[0] for k in (0.01, 0.1, 0.5, 0.9, 1.2)]
    assert (np.diff(rates) > 0).all() and rates[0] < -1.5 < -0.6 < rates[-1]
    boosted = ratio(0.9 * limit, state((8, 8, 8), False))
    assert boosted[0] != pytest.approx(rates[3])                     # a tap moves the limit
    assert np.isfinite(ratio(0)).all() and np.isfinite(ratio(1e6)).all()


def test_weights_without_the_contraction_inputs_load_unchanged_and_can_be_widened(feeder, tmp_path):
    torch.manual_seed(0)
    old = ThreePhaseUPFFM(replace(SMALL, conv_signal=0)).eval()
    config = {k: v for k, v in vars(old.cfg).items() if k != "conv_signal"}
    torch.save({"config": config, "state_dict": old.state_dict()}, tmp_path / "old.pt")
    b = collate([feeder.make_sample(LOAD / SN, SRC)])

    plain, wide = (ThreePhaseUPFFM.load(tmp_path / "old.pt", conv_signal=k)[0].eval() for k in (None, SIGNAL_DIM))
    with torch.no_grad():
        expected, same, widened = old(b), plain(b), wide(b)

    assert plain.cfg.conv_signal == 0 and wide.cfg.conv_signal == SIGNAL_DIM
    assert torch.equal(same["conv_logit"], expected["conv_logit"]) and torch.equal(widened["e_re"], expected["e_re"])
    assert torch.allclose(widened["conv_logit"], expected["conv_logit"], atol=1e-6)
    wide.save(tmp_path / "wide.pt")
    assert ThreePhaseUPFFM.load(tmp_path / "wide.pt")[0].cfg.conv_signal == SIGNAL_DIM


def test_heads_learn_where_the_controls_settle(corpus_feeder):
    feeders = [corpus_feeder]
    pairs = [(0, "train", i) for i in range(corpus_feeder.count("train"))]
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(SMALL)
    fit_feature_norm(model, feeders, pairs, np.random.default_rng(0))
    b = collate([corpus_feeder.sample("train", i) for i in range(corpus_feeder.count("train"))])
    before = compute_loss(model(b), b, 0.1, 0.1)[1]
    cfg = TrainConfig(epochs=80, lr=3e-3, warmup_steps=5, patience=10**6, max_nodes=10**6, device="cpu")

    _, best = train(model, feeders, pairs, [], [], cfg, torch.device("cpu"), log=lambda *_: None)

    model.load_state_dict(best)
    after = compute_loss(model(b), b, 0.1, 0.1)[1]
    assert before["tap"] > 0.02                              # zero head = the linearised control loop
    assert after["tap"] < 0.5 * before["tap"] and after["cap"] < before["cap"] and after["sup"] < before["sup"]


def test_predict_reports_the_state_and_whether_the_controls_hold(feeder):
    model = ThreePhaseUPFFM(SMALL)
    moving, resting = state((6, 6, 6), True), settle(feeder, LOAD / SN, SRC).state

    a = predict(model, feeder, LOAD / SN, SRC, state=moving)
    b = predict(model, feeder, LOAD / SN, SRC, state=resting)

    exact, _, _, _ = cci_solve(feeder, feeder.base_voltage(SRC, moving), LOAD / SN, state=moving)
    assert np.abs(a["V"] - exact).max() < 1e-3               # zero head: two solves at that state
    assert a["state"].same(moving) and not a["holds"] and b["holds"]
    assert a["tap_move"].shape == (3,) and a["cap_closed_prob"].shape == (1,)


def test_predict_settled_ends_in_a_state_the_exact_rules_hold(feeder):
    model = ThreePhaseUPFFM(SMALL)                           # untrained: falls back on single rule steps
    start = state((6, -4, 2), False)

    out = predict_settled(model, feeder, LOAD / SN, SRC, state=start, min_converge=0.0)

    reference = settle(feeder, LOAD / SN, SRC, start)
    assert out["settled"] and out["state"].same(reference.state) and out["passes"] > 0 and not out["exact"]
    check = settle(feeder, LOAD / SN, SRC, out["state"])
    assert check.settled and check.passes == 0
    assert np.abs(np.abs(out["V"]) - np.abs(reference.voltage)).max() < 1e-3


def test_predict_settled_jumps_to_a_trusted_prediction(feeder):
    start = state((6, -4, 2), False)
    reference = settle(feeder, LOAD / SN, SRC, start)

    class Oracle(ThreePhaseUPFFM):                           # a model whose heads know the answer
        def forward(self, b):
            out = super().forward(b)
            tap = torch.as_tensor(b["reg_tap"], dtype=out["tap_move"].dtype)
            out["tap_move"] = torch.as_tensor(reference.state.tap, dtype=tap.dtype) - tap
            out["cap_logit"] = torch.where(torch.as_tensor(reference.state.cap), 9.0, -9.0)
            out["conv_logit"] = torch.full_like(out["conv_logit"], 6.0)
            return out

    out = predict_settled(Oracle(SMALL), feeder, LOAD / SN, SRC, state=start)

    assert out["settled"] and out["state"].same(reference.state) and not out["exact"]
    assert out["passes"] == 1 < reference.passes             # one jump instead of one tap per pass


class Lost(ThreePhaseUPFFM):
    """A model far outside its training range: its voltages are wrong, and its convergence
    head says so."""
    def forward(self, b):
        out = super().forward(b)
        out["e_re"] = out["e_re"] + 0.05
        out["conv_logit"] = torch.full_like(out["conv_logit"], -6.0)
        return out


def test_predict_settled_hands_a_low_convergence_probability_to_the_exact_loop(feeder):
    start = state((6, -4, 2), False)
    reference = settle(feeder, LOAD / SN, SRC, start)

    out = predict_settled(Lost(SMALL), feeder, LOAD / SN, SRC, state=start)

    assert out["p_converge"] < 0.5 and out["exact"]
    assert out["settled"] and out["holds"] and out["state"].same(reference.state)
    assert out["passes"] == reference.passes and np.array_equal(out["V"], reference.voltage)


def test_predict_settled_follows_the_model_when_the_guard_is_off(feeder):
    start = state((6, -4, 2), False)
    reference = settle(feeder, LOAD / SN, SRC, start)

    out = predict_settled(Lost(SMALL), feeder, LOAD / SN, SRC, state=start, min_converge=0.0)

    assert not out["exact"]
    assert not (out["settled"] and out["state"].same(reference.state))    # what the guard is for


def test_predict_settled_reports_an_exact_power_flow_that_does_not_converge(feeder):
    out = predict_settled(Lost(SMALL), feeder, 400 * LOAD / SN, SRC)

    assert out["exact"] and not out["settled"] and not out["holds"]


def test_settling_evaluation_counts_the_cases_handed_to_the_exact_loop(corpus_feeder):
    from threephupffm.evaluate import EvalConfig, evaluate_settling

    run = lambda **cfg: evaluate_settling(Lost(SMALL), [corpus_feeder], "train", EvalConfig(boot=50, **cfg), "cpu",
                                          np.random.default_rng(0))
    guarded, model_only = run(), run(settle_min_converge=0.0)

    assert guarded["cases"] == model_only["cases"] > 0
    assert guarded["handed_to_exact"]["mean"] == 1 and guarded["reference_state"]["mean"] == 1
    assert guarded["mean_solves"] == guarded["mean_exact_solves"] + 2     # one prediction, then the exact loop
    assert model_only["handed_to_exact"]["mean"] == 0 and model_only["reference_state"]["mean"] < 1


def test_state_metrics_compare_the_heads_with_no_action_and_the_rule_on_the_base(corpus_feeder):
    from threephupffm.train import state_metrics

    b = collate([corpus_feeder.sample("train", i) for i in range(corpus_feeder.count("train"))], pad=False)
    with torch.no_grad():
        out = ThreePhaseUPFFM(SMALL).eval()(b)              # zero heads: the linearised control loop
    m = state_metrics(out, b)

    moves = b["reg_label"][b["reg_mask"]]
    assert m["units"] == len(moves) and m["banks"] == int(b["cap_mask"].sum())
    assert m["tap_exact_hold"] == pytest.approx(float((moves == 0).float().mean()))
    assert m["tap_exact_rule"] > m["tap_exact_hold"]                      # the jump to the band beats "hold"
    assert m["tap_exact"] == m["tap_exact_loop"] and m["cap_acc"] == m["cap_acc_loop"]
    assert m["case_exact"] == m["case_exact_loop"] > m["case_exact_rule"]  # following the passes beats one jump
    assert m["tap_mae"] == pytest.approx(float((b["reg_prior"] - b["reg_label"]).abs()[b["reg_mask"]].mean()))
    out["tap_move"], out["cap_logit"] = b["reg_label"].clone(), torch.where(b["cap_label"], 5.0, -5.0)
    perfect = state_metrics(out, b)
    assert perfect["tap_exact"] == perfect["cap_acc"] == perfect["case_exact"] == 1.0


def test_untrained_heads_predict_where_the_linearised_control_loop_rests(feeder):
    from threephupffm.inference import predicted_state

    at = state((6, -4, 2), True)
    out = predict(ThreePhaseUPFFM(SMALL), feeder, LOAD / SN, SRC, state=at)   # zero heads

    sample = feeder.make_sample(LOAD / SN, SRC, state=at)
    rest, settled, voltage = feeder.rule_settle(sample["vbase"], at)
    guess = predicted_state(feeder, at, out)
    assert settled and guess.same(rest)
    assert np.abs(rest.tap - at.tap).max() > 1               # more than the single step of one pass
    vm = np.abs(voltage[feeder.reg_meas])
    assert np.all(vm >= feeder.reg_lower) and np.all(vm <= feeder.reg_upper)   # at rest inside the band


def test_tap_head_moves_the_loop_result_by_at_most_one_step(feeder):
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(SMALL).eval()
    torch.nn.init.normal_(model.tap_head[-1].weight, std=5.0)
    b = collate([feeder.make_sample(LOAD / SN, SRC, state=state((6, -4, 2), True))], pad=False)

    with torch.no_grad():
        out = model(b)

    offset = out["tap_move"] - b["reg_prior"]
    assert out["tap_logits"].shape == (3, 3) and set(offset.tolist()) <= {-1.0, 0.0, 1.0} and offset.abs().sum() > 0


def test_control_features_tell_how_far_the_loop_rests_from_the_band_edges(feeder):
    at = state((6, -4, 2), True)
    sample = feeder.make_sample(LOAD / SN, SRC, state=at)
    rest, _, voltage = feeder.rule_settle(sample["vbase"], at)

    x = sample["x"][feeder.reg_meas, -3:]                    # loop move / 8, margins (tap steps) to both edges
    vm = np.abs(voltage[feeder.reg_meas])
    worth = feeder.reg_step / 100 * vm
    np.testing.assert_allclose(x[:, 0], (rest.tap - at.tap) / 8, atol=1e-6)
    np.testing.assert_allclose(x[:, 1], np.clip((vm - feeder.reg_lower) / worth, -4, 4), atol=1e-5)
    np.testing.assert_allclose(x[:, 2], np.clip((feeder.reg_upper - vm) / worth, -4, 4), atol=1e-5)

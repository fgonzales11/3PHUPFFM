"""3PHUPFFM tests: a synthetic unbalanced 3-phase feeder with a volt-var inverter and an
independent dense solver, plus consistency checks against the labeled power-flow corpus
when it is present."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from threephupffm.data import collate, load_corpus
from threephupffm.model import ModelConfig, PaddedLinearSelfAttention, ThreePhaseUPFFM
from threephupffm.physics import applied_pq, cci_solve, kcl_residual
from threephupffm.train import TrainConfig, compute_loss, fit_feature_norm, train

CORPUS = Path(__file__).resolve().parents[1] / "corpus"

# Toy feeder: source (3 fixed terminals) -> bus1 (A,B,C) -> bus2 (A,B,C), grounded neutral at 0 V.
# Coupled 3x3 line impedances, unbalanced wye loads at bus2, a volt-var inverter on bus1 phase A.
N = 10
_Z = np.array([[0.02 + 0.06j, 0.005 + 0.02j, 0.005 + 0.02j],
               [0.005 + 0.02j, 0.02 + 0.06j, 0.005 + 0.02j],
               [0.005 + 0.02j, 0.005 + 0.02j, 0.02 + 0.06j]])
Y = np.zeros((N, N), complex)
for _a, _b in ((slice(0, 3), slice(3, 6)), (slice(3, 6), slice(6, 9))):
    _Yp = np.linalg.inv(_Z)
    Y[_a, _a] += _Yp; Y[_b, _b] += _Yp; Y[_a, _b] -= _Yp; Y[_b, _a] -= _Yp
FIXED, FREE, SRC_POS = np.array([0, 1, 2, 9]), np.arange(3, 9), np.arange(3)
FR, TO = np.array([6, 7, 8, 3]), np.array([9, 9, 9, 9])
BASE_S = np.array([0.30 + 0.10j, 0.18 + 0.05j, 0.36 + 0.12j, -0.10 + 0j])   # inverter: available P only
XS, YS, SN = np.array([.92, .97, 1.03, 1.07]), np.array([.03, 0., 0., -.03]), 0.12
REF = np.exp(-2j * np.pi / 3) ** np.arange(3)


def toy_applied(v, s):
    """Independent volt-var law (np.interp, scalar saturation) for the inverter on circuit 3."""
    q, p = np.interp(abs(v[3]), XS, YS), -s[3].real / SN
    if p * p + q * q > 1:
        q = np.clip(q, -1, 1); p = np.sqrt(max(1 - q * q, 0))
    out = np.array(s, complex); out[3] = -(p + 1j * q) * SN
    return out


def toy_demand(v, s):
    c = np.conj(toy_applied(v, s) / (v[FR] - v[TO])); out = np.zeros(N, complex)
    np.add.at(out, FR, c); np.add.at(out, TO, -c)
    return out


def toy_base(src):
    v = np.zeros(N, complex); v[FIXED[SRC_POS]] = src
    v[FREE] = -np.linalg.solve(Y[np.ix_(FREE, FREE)], Y[np.ix_(FREE, FIXED[SRC_POS])]) @ src
    return v


def toy_step(v, s):
    v = v.copy(); v[FREE] -= np.linalg.solve(Y[np.ix_(FREE, FREE)], (Y @ v + toy_demand(v, s))[FREE])
    return v


def toy_solve(s, src, iters=200):
    v = toy_base(src)
    for _ in range(iters):
        v = toy_step(v, s)
        if not np.isfinite(v).all():
            return None
    return v if np.abs((Y @ v + toy_demand(v, s))[FREE]).max() < 1e-10 else None


@pytest.fixture(scope="module")
def synthetic_corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("corpus")
    rng = np.random.default_rng(0)
    sets = {}
    for name, count in (("train", 12), ("id_test", 4), ("stress", 4)):
        P = BASE_S * rng.uniform(0.5, 1.6, (count, 4))          # inverter P up to 1.33x its rating
        if name == "stress":
            P[:, :3] *= np.array([2, 4, 60, 90])[:, None]         # far past loadability -> fails
        S = REF * rng.uniform(1.0, 1.07, (count, 1))             # bus voltages on the Q(V) slope
        V = [toy_solve(p, s) for p, s in zip(P, S)]
        sets.update({f"{name}/powers": P, f"{name}/source": S,
                     f"{name}/voltage": np.array([np.zeros(N) if v is None else v for v in V]),
                     f"{name}/valid": np.array([v is not None for v in V], np.int8),
                     f"{name}/iters": np.zeros(count, np.int32), f"{name}/seconds": np.zeros(count, np.float32)})
    assert sets["train/valid"].all() and not sets["stress/valid"].all() and sets["stress/valid"].any()
    from scipy import sparse
    y = sparse.csr_matrix(Y)
    R = -np.linalg.solve(Y[np.ix_(FREE, FREE)], Y[np.ix_(FREE, FIXED[SRC_POS])])
    np.savez(root / "toy.npz", y_data=y.data, y_indices=y.indices, y_indptr=y.indptr, free=FREE, fixed=FIXED,
             src_pos=SRC_POS, no_load_response=R, phase=np.array([-1, -1, -1, 1, 2, 3, 1, 2, 3, 0], np.int8),
             vn_kv=np.full(N, 12.0), inj_fr=FR, inj_to=TO, inj_is_load=np.array([True, True, True, False]),
             sn_mva=1.0, ctl_meas_a=np.array([[3, 4, 5]]), ctl_meas_b=np.full((1, 3), -1),
             ctl_meas_scale=np.ones((1, 3)), ctl_meas_mode=np.array([[0, 2, 2]]), ctl_xs=XS[None], ctl_ys=YS[None],
             ctl_element=np.array([3]), ctl_owner=np.array([0]), ctl_sn=np.array([SN]), ctl_sat=np.array([1.0]),
             **sets)
    (root / "manifest.json").write_text(json.dumps({"feeders": [{"network": "toy", "status": "ok", "split": "train"}]}))
    return root


def _true_e(b):
    t, s = b["target"], b["scale"]
    return s * (b["u_re"] * t[:, 0] - b["u_im"] * t[:, 1]), s * (b["u_re"] * t[:, 1] + b["u_im"] * t[:, 0])


def test_physics_and_prior(synthetic_corpus):
    (f,) = load_corpus(synthetic_corpus)
    s = f.sets["train"]
    for i in range(len(s["valid"])):           # numpy control port == independent np.interp law
        assert np.allclose(f.applied(s["voltage"][i], s["powers"][i]), toy_applied(s["voltage"][i], s["powers"][i]))
    sat = [abs(toy_applied(v, p)[3]) > SN * (1 - 1e-9) for v, p in zip(s["voltage"], s["powers"])]
    assert any(sat) and not all(sat)            # saturation branch exercised
    assert np.allclose(f.linearized(s["powers"][0], s["source"][0]), toy_step(toy_base(s["source"][0]), s["powers"][0]))
    v, iters, ok, _ = cci_solve(f, f.base_voltage(s["source"][0]), s["powers"][0])
    assert ok and np.abs(v - s["voltage"][0]).max() < 1e-7
    smp, V = f.sample("train", 0), s["voltage"][0]
    assert np.allclose(smp["cci2"], toy_step(toy_step(toy_base(s["source"][0]), s["powers"][0]), s["powers"][0]))
    assert np.abs(smp["vbase"] - V).max() < np.abs(smp["cci2"] - V).max()   # Aitken step helps
    r_va = np.abs(f.residual(smp["vbase"], s["powers"][0]) / f.adiag[f.free]).max()
    assert np.isclose(smp["scale"][0], r_va)          # scale = KCL residual at the base itself
    b = collate([smp])
    zero = torch.zeros(b["x"].shape[0])
    r_base = torch.hypot(*kcl_residual(zero, zero, b)).max()
    r_true = torch.hypot(*kcl_residual(*_true_e(b), b)).max()
    assert r_base > 10 * r_true and r_true < 1e-6        # the label satisfies KCL with control, the base does not


def test_torch_control_matches_numpy(synthetic_corpus):
    (f,) = load_corpus(synthetic_corpus)
    samples = [f.sample("train", i) for i in range(6)]
    b = collate(samples)
    rng = np.random.default_rng(1)
    v = np.concatenate([s["vbase"] * (1 + rng.normal(0, 0.02, f.n)) for s in samples])
    v = np.concatenate([v, np.zeros(b["x"].shape[0] - len(v))])
    p, q = applied_pq(torch.tensor(v.real, dtype=torch.float32), torch.tensor(v.imag, dtype=torch.float32), b)
    for j, smp in enumerate(samples):
        ref = f.applied(v[j * f.n:(j + 1) * f.n], smp["powers"])
        assert np.allclose(p[4 * j:4 * j + 4].numpy(), ref.real, atol=1e-6)
        assert np.allclose(q[4 * j:4 * j + 4].numpy(), ref.imag, atol=1e-6)


def test_padded_attention_matches_per_graph_reference():
    torch.manual_seed(0)
    pad = PaddedLinearSelfAttention(64, 4)
    batch = torch.tensor([0] * 5 + [1] * 9 + [2] * 3)
    counts = torch.bincount(batch)
    g = {"batch": batch, "n_graphs": 3, "pos": torch.arange(17) - (counts.cumsum(0) - counts)[batch], "nmax": 9}
    h = torch.randn(17, 64)
    with torch.no_grad():
        expected = []
        for features in h.split(counts.tolist()):
            q = torch.nn.functional.elu(pad.W_q(features).reshape(-1, 4, 16).transpose(0, 1)) + 1
            k = torch.nn.functional.elu(pad.W_k(features).reshape(-1, 4, 16).transpose(0, 1)) + 1
            v = pad.W_v(features).reshape(-1, 4, 16).transpose(0, 1)
            weights = q @ k.transpose(-1, -2)
            attention = (weights @ v) / weights.sum(-1, keepdim=True)
            expected.append(pad.W_o(attention.transpose(0, 1).reshape(-1, 64)))
        assert torch.allclose(torch.cat(expected), pad(h, g), atol=1e-6)


def test_shape_padding_is_inert(synthetic_corpus):
    from threephupffm.data import GRAPH_Q, NODE_Q
    (f,) = load_corpus(synthetic_corpus)
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(ModelConfig(hidden=32, edge_hidden=8, blocks=2, heads=2)).eval()
    torch.nn.init.normal_(model.volt_head[-1].weight, std=0.1)       # non-trivial output
    samples = [f.sample("train", i) for i in range(3)]
    a, b = collate(samples, pad=False), collate(samples)
    assert b["x"].shape[0] % NODE_Q == 0 and b["n_graphs"] % GRAPH_Q == 0
    with torch.no_grad():
        oa, ob = model(a), model(b)
        n = a["x"].shape[0]
        assert torch.allclose(oa["e_re"], ob["e_re"][:n], atol=1e-6)
        assert torch.allclose(oa["conv_logit"], ob["conv_logit"][:3], atol=1e-5)
        assert abs(compute_loss(oa, a, 0.1, 0.1)[0] - compute_loss(ob, b, 0.1, 0.1)[0]) < 1e-5
    st = [f.sample("stress", i) for i in range(4)]
    with torch.no_grad():                         # stress graphs only feed the convergence term
        ls = compute_loss(model(collate(st)), collate(st), 0.1, 0.1)[1]
    assert ls["sup"] == 0 and ls["phys"] == 0 and ls["conv"] > 0


def test_model_starts_at_prior_and_learns(synthetic_corpus, tmp_path):
    feeders = load_corpus(synthetic_corpus)
    pairs = [(0, "train", i) for i in range(12)] + [(0, "stress", i) for i in range(4)]
    torch.manual_seed(0)
    model = ThreePhaseUPFFM(ModelConfig(hidden=32, edge_hidden=8, blocks=2, heads=2))
    fit_feature_norm(model, feeders, pairs, np.random.default_rng(0))
    b = collate([feeders[0].sample("train", i) for i in range(4)])
    out = model(b)
    assert torch.all(out["e_re"] == 0) and torch.all(out["e_im"] == 0)   # zero-init head == base (cci2)
    loss0, _ = compute_loss(out, b, 0.1, 0.1)
    cfg = TrainConfig(epochs=60, lr=3e-3, warmup_steps=5, patience=10**6, max_nodes=10**6, device="cpu")
    _, best = train(model, feeders, pairs, [], [], cfg, torch.device("cpu"), log=lambda *_: None)
    model.load_state_dict(best)
    loss1, parts = compute_loss(model(b), b, 0.1, 0.1)
    assert torch.isfinite(loss1) and parts["sup"] < 0.1 * compute_loss(out, b, 0.1, 0.1)[1]["sup"]
    model.save(tmp_path / "m.pt")
    loaded, _ = ThreePhaseUPFFM.load(tmp_path / "m.pt")
    with torch.no_grad():
        model.eval()
        assert torch.allclose(loaded(b)["e_re"], model(b)["e_re"])


@pytest.mark.skipif(not (CORPUS / "manifest.json").exists(), reason="corpus not built")
def test_corpus_matches_physics_conventions():
    manifest = json.loads((CORPUS / "manifest.json").read_text())
    names = [r["network"] for r in manifest["feeders"] if r["status"] == "ok" and r.get("controllers")][:3]
    for f in load_corpus(CORPUS, names=set(names)):
        assert len(f.ctl_element)
        if f.buses is not None:   # every energised phase terminal belongs to some bus phase
            assert set(np.flatnonzero(f.monitored)) <= set(f.buses["bus_terminal"].tolist())
        for set_name in ("train" if "train" in f.sets else "eval", "stress"):
            s = f.sets[set_name]
            i = int(np.flatnonzero(s["valid"])[0])
            v = s["voltage"][i]
            # mlpf's volt-var labels satisfy our numpy (control-aware) KCL ...
            assert np.abs((f.y @ v + f.demand(v, s["powers"][i]))[f.free]).max() < 1e-7
            b = collate([f.sample(set_name, i)])
            assert torch.hypot(*kcl_residual(*_true_e(b), b)).max() < 1e-6   # ... and the torch one


RELEASES = ("3phupffm.pt", "3phupffm-v0.4.0rc2.pt")


@pytest.mark.parametrize("name", RELEASES)
def test_bundled_smartds_pickle_with_release_checkpoint(name):
    from threephupffm.inference import predict
    from threephupffm.smartds import load_smartds

    repo = Path(__file__).resolve().parents[2]
    feeder = load_smartds(repo / "networks/examples/p3rhs1_1247--p3rdt1205.pkl")
    model, _ = ThreePhaseUPFFM.load(repo / "model/checkpoints" / name)
    result = predict(model, feeder, feeder.baseline_powers, feeder.baseline_source)

    v = result["V"]
    assert np.isfinite(v).all()
    assert 0 <= result["p_converge"] <= 1
    np.testing.assert_allclose(v[feeder.fixed[feeder.src_pos]], feeder.baseline_source)
    reference, _, converged, _ = cci_solve(feeder, v, feeder.baseline_powers)
    assert converged
    np.testing.assert_allclose(np.abs(v[feeder.monitored]), np.abs(reference[feeder.monitored]), atol=3e-5)


def _release_checkpoint(name):
    path = Path(__file__).resolve().parents[2] / "model/checkpoints" / name
    return torch.load(path, map_location="cpu", weights_only=True)


@pytest.mark.parametrize("name", RELEASES)
def test_release_checkpoint_is_trained_on_the_control_inputs(name):
    from threephupffm.data import N_CONTROL, NODE_DIM

    weights = _release_checkpoint(name)["state_dict"]

    assert weights["x_mean"].numel() == NODE_DIM
    assert weights["node_in.0.weight"][:, -N_CONTROL:].abs().max() > 0


@pytest.mark.parametrize("name", RELEASES)
def test_release_checkpoint_leaves_the_control_state_to_the_linearised_loop(name):
    """Its trained control heads did not beat the loop on unseen feeders and were worse on the
    held-out ones, so they are released at zero."""
    weights = _release_checkpoint(name)["state_dict"]

    for head in ("cap_head", "tap_head"):
        assert not weights[f"{head}.2.weight"].any() and not weights[f"{head}.2.bias"].any()


@pytest.mark.parametrize("name", RELEASES)
def test_release_checkpoint_holds_no_training_record(name):
    """The training record names the training feeders, which are not public."""
    assert set(_release_checkpoint(name)) == {"config", "state_dict"}

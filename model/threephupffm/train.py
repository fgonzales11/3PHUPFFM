"""Experiment: pretrain 3PHUPFFM across distribution feeders.

Goal / success criterion: one set of weights that, on *unseen* feeders (val/test
split by feeder), predicts volt-var-controlled unbalanced three-phase terminal voltages
with lower error than two current-injection iterations, with or without Aitken
extrapolation (its own base; equal solve count),
and flags non-convergent scenarios (natural and synthetic load-stress failures).

    python -m threephupffm.train --corpus corpus --out runs/3phupffm_base
"""
from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import collate, index, load_corpus, node_budget_batches, to_device
from .model import ModelConfig, ThreePhaseUPFFM
from .physics import kcl_residual


@dataclass
class TrainConfig:
    corpus: str = "corpus"
    out: str = "runs/3phupffm_base"
    seed: int = 42
    epochs: int = 12
    steps_per_epoch: int = 0        # 0 = full pass over the training scenarios
    max_nodes: int = 40000          # terminals per batch
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 200
    clip: float = 1.0
    w_phys: float = 0.1             # self-supervised KCL weight (mlpf default)
    w_conv: float = 0.1             # convergence-head BCE weight
    sup_floor: float = 0.05         # normalised-MSE floor (~5x the median per-scenario |delta|^2)
    patience: int = 3               # early stopping on val supervised loss
    max_feeders: int = 0            # 0 = all training feeders (smoke runs use a few)
    max_scenarios: int = 0          # per feeder; 0 = all
    device: str = "auto"
    init: str = ""                  # checkpoint to start from (fine-tuning)
    head_steps: int = 300           # balanced convergence-head calibration after pretraining


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def release_cache(device, k, every=10):
    # MPS's caching allocator fragments across varying batch shapes (~70 MB/step measured).
    if device.type == "mps" and k % every == 0:
        torch.mps.empty_cache()


def graph_mean(values, b, mask):
    G = b["n_graphs"]
    num = torch.zeros(G, device=values.device).index_add_(0, b["batch"], values * mask)
    den = torch.zeros(G, device=values.device).index_add_(0, b["batch"], mask)
    return num / den.clamp_min(1)


def compute_loss(out, b, w_phys, w_conv, conv_weights=(1.0, 1.0), sup_floor=0.05):
    """Per-graph means so big feeders don't dominate; failures only train the conv head.

    The supervised term is normalised per scenario by its own target energy (+ floor):
    EDA showed 1% of scenarios (deep feeders, |delta|^2 ~ 40 vs median 0.01) carried 74%
    of a plain MSE, i.e. a few feeders set the gradient."""
    # Stress scenarios (far outside the operating domain) train only the convergence head.
    gv = (b["valid"] & ~b["stress"]).float()
    mask = b["free"].float() * gv[b["batch"]]
    n_valid = gv.sum().clamp_min(1)
    energy = graph_mean(b["target"].square().sum(-1), b, mask)
    err = graph_mean((out["delta"] - b["target"]).square().sum(-1), b, mask)
    sup = (err / (energy + sup_floor) * gv).sum() / n_valid
    r_re, r_im = kcl_residual(out["e_re"], out["e_im"], b)
    phys_node = (r_re.square() + r_im.square()) / b["scale"].square()
    phys = (graph_mean(phys_node, b, mask) * gv).sum() / n_valid
    # Class-balanced BCE: failures are a minority (~1% natural, ~half of stress scenarios).
    weight = torch.where(b["valid"], conv_weights[1], conv_weights[0]).to(gv.dtype) * b["graph_real"].to(gv.dtype)
    conv = F.binary_cross_entropy_with_logits(out["conv_logit"], b["valid"].to(gv.dtype), weight=weight, reduction="sum") \
        / b["graph_real"].sum().clamp_min(1)
    total = sup + w_phys * phys + w_conv * conv
    return total, {"loss": total.item(), "sup": sup.item(), "phys": phys.item(), "conv": conv.item()}


@torch.no_grad()
def fit_feature_norm(model, feeders, pairs, rng, n=256):
    # Leakage audit: statistics come from training-feeder scenarios only (operating domain).
    pairs = [p for p in pairs if p[1] != "stress"]
    pick = rng.choice(len(pairs), min(n, len(pairs)), replace=False)
    b = collate([feeders[pairs[j][0]].sample(*pairs[j][1:]) for j in pick])
    for key, src in (("x", b["x"][: b["n_real"]]), ("e", b["edge_attr"][: b["e_real"]])):
        getattr(model, f"{key}_mean").copy_(src.mean(0))
        getattr(model, f"{key}_std").copy_(src.std(0).clamp_min(1e-3))


def voltage_errors(out, b):
    """|V| absolute error (pu) of model and its base (cci2 + Aitken) on monitored, free, solved terminals."""
    m = b["monitored"] & b["free"] & (b["valid"] & ~b["stress"])[b["batch"]]
    s, t = b["scale"], b["target"]
    tre = s * (b["u_re"] * t[:, 0] - b["u_im"] * t[:, 1])
    tim = s * (b["u_re"] * t[:, 1] + b["u_im"] * t[:, 0])
    vr, vi = b["vbase_re"], b["vbase_im"]

    def dmag(ar, ai, br, bi):   # |V+a| - |V+b| without float32 cancellation (errors ~1e-7 pu near |V| ~ 1)
        num = 2 * (vr * (ar - br) + vi * (ai - bi)) + ar.square() + ai.square() - br.square() - bi.square()
        return num / (torch.hypot(vr + ar, vi + ai) + torch.hypot(vr + br, vi + bi)).clamp_min(1e-6)

    zero = torch.zeros_like(vr)
    return dmag(out["e_re"], out["e_im"], tre, tim).abs()[m], dmag(zero, zero, tre, tim).abs()[m]


@torch.no_grad()
def evaluate_loss(model, feeders, pairs, cfg, device, conv_weights):
    model.eval()
    agg, n, err_m, err_p = {}, 0, [], []
    for k, batch in enumerate(node_budget_batches(feeders, pairs, cfg.max_nodes)):
        release_cache(device, k)
        b = to_device(collate([feeders[f].sample(s, i) for f, s, i in batch]), device)
        out = model(b)
        _, parts = compute_loss(out, b, cfg.w_phys, cfg.w_conv, conv_weights, cfg.sup_floor)
        for k, v in parts.items():
            agg[k] = agg.get(k, 0) + v * len(batch)
        n += len(batch)
        em, ep = voltage_errors(out, b)
        err_m.append(em.cpu()); err_p.append(ep.cpu())
    em, ep = torch.cat(err_m), torch.cat(err_p)
    return {**{k: v / n for k, v in agg.items()}, "vm_mae": em.mean().item(), "vm_mae_base": ep.mean().item(),
            "vm_p99": em.quantile(0.99).item() if em.numel() < 2**24 else float("nan")}


def train(model, feeders, pairs, val_feeders, val_pairs, cfg, device, log=print, ckpt=None):
    """Shared by pretraining and fine-tuning. Returns (history, best_state)."""
    rng = np.random.default_rng(cfg.seed)
    valid_frac = float(np.mean([feeders[f].sets[s]["valid"][i] for f, s, i in pairs]))
    conv_weights = (0.5 / max(1 - valid_frac, 1e-3), 0.5 / max(valid_frac, 1e-3))
    steps = cfg.steps_per_epoch or len(node_budget_batches(feeders, pairs, cfg.max_nodes))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = steps * cfg.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1, (k + 1) / cfg.warmup_steps)
                                              * 0.5 * (1 + np.cos(np.pi * min(k, total) / total)))
    history, best, best_state, stale = [], float("inf"), None, 0
    for epoch in range(cfg.epochs):
        model.train()
        t0, run, win = time.time(), {}, {}
        batches = node_budget_batches(feeders, pairs, cfg.max_nodes, rng)[:steps]
        for k, batch in enumerate(batches):
            release_cache(device, k)
            b = to_device(collate([feeders[f].sample(s, i) for f, s, i in batch]), device)
            loss, parts = compute_loss(model(b), b, cfg.w_phys, cfg.w_conv, conv_weights, cfg.sup_floor)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step(); sched.step()
            for key, v in parts.items():
                run[key] = run.get(key, 0) + v
                win[key] = win.get(key, 0) + v
            if (k + 1) % 100 == 0:   # mean of the last 100 steps, so spikes are not averaged away
                log(f"  epoch {epoch} step {k + 1}/{len(batches)} " +
                    " ".join(f"{key}={v / 100:.4f}" for key, v in win.items()) + f" {time.time() - t0:.0f}s")
                win = {}
        rec = {"epoch": epoch, "seconds": time.time() - t0, **{f"train_{k}": v / len(batches) for k, v in run.items()}}
        if val_pairs:
            rec.update({f"val_{k}": v for k, v in evaluate_loss(model, val_feeders, val_pairs, cfg, device,
                                                                 conv_weights).items()})
        history.append(rec)
        log(json.dumps(rec))
        score = rec.get("val_sup", rec["train_sup"])
        if score < best:
            best, stale = score, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if ckpt:   # survive a crash or kill mid-run
                torch.save({"config": asdict(model.cfg), "state_dict": best_state, "epoch": epoch}, ckpt)
        else:
            stale += 1
            if stale >= cfg.patience:
                log(f"early stop at epoch {epoch}")
                break
    return history, best_state


def calibrate_conv_head(model, feeders, pairs, cfg, device, log=print):
    """Train only the convergence head, backbone frozen, on 50/50 converged/non-converged
    batches drawn from the operating-domain and synthetic load-stress scenarios."""
    rng = np.random.default_rng(cfg.seed + 1)
    fail = [p for p in pairs if not feeders[p[0]].sets[p[1]]["valid"][p[2]]]
    ok = [p for p in pairs if feeders[p[0]].sets[p[1]]["valid"][p[2]]]
    if not fail:
        log("no non-convergent training scenarios; skipping head calibration")
        return
    for name, prm in model.named_parameters():
        prm.requires_grad_(name.startswith("conv_head"))
    opt = torch.optim.AdamW(model.conv_head.parameters(), lr=1e-3)
    model.train()
    for k in range(cfg.head_steps):
        release_cache(device, k)
        if k % 50 == 0:   # fresh balanced pool: every failure + an equal random draw of successes
            pool = fail + [ok[j] for j in rng.choice(len(ok), len(fail), replace=False)]
            batches = node_budget_batches(feeders, pool, cfg.max_nodes, rng)
        b = to_device(collate([feeders[f].sample(s, i) for f, s, i in batches[k % len(batches)]]), device)
        logit = model(b)["conv_logit"]
        real = b["graph_real"]
        loss = F.binary_cross_entropy_with_logits(logit[real], b["valid"][real].float())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if (k + 1) % 50 == 0:
            log(f"  head step {k + 1}/{cfg.head_steps} bce={loss.item():.4f}")
    for prm in model.parameters():
        prm.requires_grad_(True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f in fields(TrainConfig) + fields(ModelConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = vars(ap.parse_args(argv))
    cfg = TrainConfig(**{f.name: args[f.name] for f in fields(TrainConfig)})
    mcfg = ModelConfig(**{f.name: args[f.name] for f in fields(ModelConfig)})
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    out = Path(cfg.out); out.mkdir(parents=True, exist_ok=True)
    logf = (out / "train.log").open("a")
    log = lambda m: (print(m, flush=True), logf.write(m + "\n"), logf.flush())

    feeders = load_corpus(cfg.corpus, splits=("train", "val"))
    rng = np.random.default_rng(cfg.seed)
    train_f = [f for f in feeders if f.split == "train"]
    val_f = [f for f in feeders if f.split == "val"]
    if cfg.max_feeders:
        train_f = [train_f[i] for i in sorted(rng.choice(len(train_f), cfg.max_feeders, replace=False))]
        val_f = val_f[: max(4, cfg.max_feeders // 8)]
    pairs = [p for p in index(train_f, "train") + index(train_f, "stress")
             if not cfg.max_scenarios or p[2] < cfg.max_scenarios]
    val_pairs = index(val_f, "eval")
    log(f"device={device} train feeders={len(train_f)} scenarios={len(pairs)} val feeders={len(val_f)} "
        f"scenarios={len(val_pairs)}")

    model = ThreePhaseUPFFM(mcfg).to(device)
    if cfg.init:
        model.load_state_dict(ThreePhaseUPFFM.load(cfg.init, device)[0].state_dict())
    else:
        fit_feature_norm(model, train_f, pairs, rng)
    log(f"parameters={sum(p.numel() for p in model.parameters()):,}")
    history = []
    if cfg.epochs:   # --epochs 0 with --init: head calibration only
        history, best_state = train(model, train_f, pairs, val_f, val_pairs, cfg, device, log, out / "best_epoch.pt")
        model.load_state_dict(best_state)
    if cfg.head_steps:
        calibrate_conv_head(model, train_f, pairs, cfg, device, log)
    meta = {"train_config": asdict(cfg), "model_config": asdict(mcfg), "history": history,
            "train_feeders": [f.name for f in train_f], "val_feeders": [f.name for f in val_f],
            "torch": torch.__version__, "device": str(device)}
    model.save(out / "3phupffm.pt", meta=json.loads(json.dumps(meta)))
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    log(f"saved {out / '3phupffm.pt'}")


if __name__ == "__main__":
    main()

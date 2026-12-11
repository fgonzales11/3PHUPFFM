"""Evaluate a 3PHUPFFM checkpoint, mirroring the GridSFM white paper's protocol:

  * accuracy on in-distribution scenarios (train feeders, new scenarios), unseen
    feeders (test split, never used for selection) and an out-of-distribution source
    (SmartDS feeders), against classical baselines: no-load voltage, one CCI step (the
    linearised prior), two CCI steps, two CCI steps + Aitken extrapolation (the model's
    base; both have the model's sparse-solve count) and three CCI steps (one solve more);
  * the convergence head on natural failures and on synthetic load-stress scenarios of
    unseen feeders (ROC-AUC vs a one-feature baseline, balanced accuracy, F1);
  * warm-starting the exact CCI solver from the prediction (paper section 6.3);
  * few-shot fine-tuning on each OOD feeder (paper sections 8-9).

Every point estimate is a mean over feeders with a 95% bootstrap CI over feeders.

    python -m threephupffm.evaluate --ckpt runs/3phupffm/3phupffm.pt --corpus corpus
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch

from .data import load_corpus
from .inference import predict_samples
from .model import ThreePhaseUPFFM
from .physics import cci_solve
from .train import TrainConfig, pick_device, release_cache, set_seed, train

METHODS = ("noload", "prior", "cci2", "aitken", "cci3", "model")
METRICS = ("vm_mae", "vm_max", "va_mae_deg", "kcl_max")


@dataclass
class EvalConfig:
    ckpt: str = "runs/3phupffm/3phupffm.pt"
    corpus: str = "corpus"
    out: str = ""                   # default: next to the checkpoint
    device: str = "auto"
    seed: int = 0
    max_nodes: int = 32000
    boot: int = 2000
    warm_per_feeder: int = 4
    ft_shots: str = "0,8,96"
    ft_steps: int = 60
    ft_lr: float = 1e-4
    max_feeders: int = 0            # per group; 0 = all (smoke runs use a few)


def scenario_metrics(f, v, v_true, powers):
    m = f.monitored & f.free_mask
    dvm = np.abs(np.abs(v[m]) - np.abs(v_true[m]))
    dva = np.degrees(np.abs(np.angle(v[m] * np.conj(v_true[m]))))
    r = (f.y @ v + f.demand(v, powers))[f.free] / f.adiag[f.free]
    return {"vm_mae": dvm.mean(), "vm_max": dvm.max(), "va_mae_deg": dva.mean(), "kcl_max": np.abs(r).max()}


def bootstrap(per_feeder, boot, rng):
    x = np.asarray(per_feeder, float)
    idx = rng.integers(0, len(x), (boot, len(x)))
    lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
    return {"mean": float(x.mean()), "ci95": [float(lo), float(hi)], "median": float(np.median(x)), "n": len(x)}


def auc(y, score):
    """ROC-AUC of `score` for the positive class y (Mann-Whitney, ties averaged)."""
    y, score = np.asarray(y, bool), np.asarray(score, float)
    if y.all() or not y.any():
        return float("nan")
    order = np.argsort(score, kind="stable")
    ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    for v in np.unique(score):          # average tied ranks
        tie = score == v
        ranks[tie] = ranks[tie].mean()
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def convergence_metrics(y, prob, scale):
    y, prob = np.asarray(y, bool), np.asarray(prob)
    pred = prob > 0.5
    tpr = (pred & y).sum() / max(y.sum(), 1)
    tnr = (~pred & ~y).sum() / max((~y).sum(), 1)
    tp_fail = (~pred & ~y).sum()
    f1_fail = 2 * tp_fail / max(2 * tp_fail + (~pred & y).sum() + (pred & ~y).sum(), 1)
    return {"scenarios": int(len(y)), "non_convergent": int((~y).sum()),
            "balanced_accuracy": float((tpr + tnr) / 2) if (~y).any() else float(tpr),
            "recall_converged": float(tpr), "recall_non_convergent": float(tnr), "f1_non_convergent": float(f1_fail),
            # Baseline: one hand feature, the base's KCL residual scale (smaller -> converges).
            "auc": auc(y, prob), "auc_baseline_residual": auc(y, -np.log10(scale))}


def evaluate_set(model, feeders, set_name, cfg, device, rng):
    rows, conv = {}, []
    for fi, f in enumerate(feeders):
        release_cache(device, fi)
        s = f.sets[set_name]
        samples = [(f, f.sample(set_name, i)) for i in range(len(s["valid"]))]
        acc = {(mth, k): [] for mth in METHODS for k in METRICS}
        for i, v, p in predict_samples(model, samples, device, cfg.max_nodes):
            conv.append((bool(s["valid"][i]), p, samples[i][1]["scale"][0]))
            if not s["valid"][i]:
                continue
            smp, powers, v_true = samples[i][1], s["powers"][i], s["voltage"][i]
            prior = f.linearized(powers, s["source"][i])
            for mth, vm in (("noload", f.base_voltage(s["source"][i])), ("prior", prior), ("cci2", smp["cci2"]),
                            ("aitken", smp["vbase"]), ("cci3", f.step(smp["cci2"], powers)), ("model", v)):
                for k, val in scenario_metrics(f, vm, v_true, powers).items():
                    acc[(mth, k)].append(val)
        if acc[("model", "vm_mae")]:
            rows[f.name] = {f"{m}/{k}": float(np.mean(v)) for (m, k), v in acc.items()}
    summary = {key: bootstrap([r[key] for r in rows.values()], cfg.boot, rng) for key in next(iter(rows.values()))}
    summary["convergence"] = convergence_metrics(*zip(*conv))
    return summary, rows


def warm_start(model, feeders, set_name, cfg, device):
    """CCI solves to 1e-8 from no-load (the native start), one step, two steps, two steps +
    Aitken (the model's base) and the model. Solve counts include the steps spent reaching
    each start."""
    recs = []
    for f in feeders:
        s = f.sets[set_name]
        ids = [i for i in range(len(s["valid"])) if s["valid"][i]][: cfg.warm_per_feeder]
        if not ids:
            continue
        samples = [(f, f.sample(set_name, i)) for i in ids]
        t0 = time.perf_counter()
        preds = {k: v for k, v, _ in predict_samples(model, samples, device, cfg.max_nodes)}
        infer = (time.perf_counter() - t0) / len(ids)
        for k, i in enumerate(ids):
            powers, cci2, aitken = s["powers"][i], samples[k][1]["cci2"], samples[k][1]["vbase"]
            t = time.perf_counter(); prior = f.linearized(powers, s["source"][i]); t_lin = time.perf_counter() - t
            rec = {"feeder": f.name, "infer_s": infer, "linear_s": t_lin}
            for name, v0 in (("cold", f.base_voltage(s["source"][i])), ("prior", prior), ("cci2", cci2),
                             ("aitken", aitken), ("model", preds[k])):
                _, it, ok, sec = cci_solve(f, v0, powers)
                rec[f"{name}_iters"], rec[f"{name}_ok"], rec[f"{name}_s"] = it, ok, sec
            recs.append(rec)
    starts = {"cold": 0, "prior": 1, "cci2": 2, "aitken": 2, "model": 2}   # solves spent reaching the start
    ok = [r for r in recs if all(r[f"{k}_ok"] for k in starts)]
    return {"scenarios": len(recs), "all_converged": len(ok),
            "mean_iters": {k: float(np.mean([r[f"{k}_iters"] for r in ok])) for k in starts},
            "mean_solves_incl_start": {k: float(np.mean([r[f"{k}_iters"] + c for r in ok])) for k, c in starts.items()},
            "mean_seconds": {k: float(np.mean([r[f"{k}_s"] for r in ok])) for k in starts},
            "mean_model_inference_s_per_scenario_batched": float(np.mean([r["infer_s"] for r in ok])),
            "mean_prior_s": float(np.mean([r["linear_s"] for r in ok]))}


def throughput(model, feeders, set_name, cfg, device):
    """Batched model time per scenario (prep = the two base CCI solves and features, on CPU)
    vs the reference volt-var CCI solve time recorded at corpus build (1 CPU core)."""
    samples, t0 = [], time.perf_counter()
    for f in feeders:
        s = f.sets[set_name]
        samples += [(f, f.make_sample(s["powers"][i], s["source"][i])) for i in range(len(s["valid"]))]
    t_prep = time.perf_counter() - t0
    list(predict_samples(model, samples[:64], device, cfg.max_nodes))      # warm-up
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    list(predict_samples(model, samples, device, cfg.max_nodes))
    t_model = time.perf_counter() - t0
    ref = np.concatenate([f.sets[set_name]["seconds"][f.sets[set_name]["valid"] == 1] for f in feeders])
    n = len(samples)
    return {"scenarios": n, "device": str(device), "prep_s_per_scenario": t_prep / n,
            "model_s_per_scenario_batched": t_model / n, "reference_cci_s_per_scenario": float(ref.mean())}


def few_shot(model, ood, cfg, device, rng):
    """Per OOD feeder: fine-tune a fresh copy of the release weights on n of its scenarios."""
    out = {}
    for n in [int(x) for x in cfg.ft_shots.split(",")]:
        rows = {}
        for f in ood:
            m = model
            if n:
                m = copy.deepcopy(model)
                pairs = [(0, "train", i) for i in range(min(n, f.count("train"))) if f.sets["train"]["valid"][i]]
                per_epoch = max(1, math.ceil(sum(f.n for _ in pairs) / cfg.max_nodes))
                tc = TrainConfig(lr=cfg.ft_lr, epochs=max(1, math.ceil(cfg.ft_steps / per_epoch)), warmup_steps=5,
                                 patience=10**6, max_nodes=cfg.max_nodes, seed=cfg.seed)
                _, best = train(m, [f], pairs, [], [], tc, device, log=lambda *_: None)
                m.load_state_dict(best)
            summary, frows = evaluate_set(m, [f], "eval", cfg, device, rng)
            rows.update(frows)
        out[n] = {k: bootstrap([r[k] for r in rows.values()], cfg.boot, rng)
                  for k in ("model/vm_mae", "model/vm_max", "model/va_mae_deg", "cci2/vm_mae", "aitken/vm_mae")}
    return out


def _fmt(s, scale=1.0, digits=3):
    return f"{s['mean'] * scale:.{digits}g} [{s['ci95'][0] * scale:.{digits}g}, {s['ci95'][1] * scale:.{digits}g}]"


def report(res):
    lines = ["# 3PHUPFFM evaluation", "",
             "Mean over feeders, 95% bootstrap CI over feeders. Vm = voltage magnitude error in pu on energized phase "
             "terminals; angle in degrees; KCL = max |I mismatch| / |Y_ii| (pu).", ""]
    for name, sec in res["sets"].items():
        lines += [f"## {name} ({sec['convergence']['scenarios']} scenarios, {sec['vm_mae_n']} feeders)", "",
                  "| method | Vm MAE | Vm max | angle MAE (deg) | KCL max |", "|---|---|---|---|---|"]
        for m in METHODS:
            lines.append(f"| {m} | " + " | ".join(_fmt(sec[f'{m}/{k}']) for k in METRICS) + " |")
        c = sec["convergence"]
        lines += ["", f"Convergence head: {c['non_convergent']} non-convergent scenarios; ROC-AUC {c['auc']:.3f} "
                  f"(baseline, base KCL residual: {c['auc_baseline_residual']:.3f}); balanced accuracy "
                  f"{c['balanced_accuracy']:.3f}, F1(non-convergent) {c['f1_non_convergent']:.3f}, "
                  f"recall conv/non-conv {c['recall_converged']:.3f}/{c['recall_non_convergent']:.3f}.", ""]
    lines += ["## Throughput (unseen feeders)", "", "```", json.dumps(res["throughput"], indent=2), "```", ""]
    for name, w in res["warm_start"].items():
        lines += [f"## Warm start: {name}", "", "```", json.dumps(w, indent=2), "```", ""]
    lines += ["## Few-shot fine-tuning on OOD feeders", "", "| shots | Vm MAE model | Vm max model | angle MAE model | Vm MAE cci2 | Vm MAE aitken |",
              "|---|---|---|---|---|---|"]
    for n, r in res["few_shot"].items():
        lines.append(f"| {n} | {_fmt(r['model/vm_mae'])} | {_fmt(r['model/vm_max'])} | {_fmt(r['model/va_mae_deg'])} | "
                     f"{_fmt(r['cci2/vm_mae'])} | {_fmt(r['aitken/vm_mae'])} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f in fields(EvalConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    cfg = EvalConfig(**vars(ap.parse_args(argv)))
    set_seed(cfg.seed)
    device, rng = pick_device(cfg.device), np.random.default_rng(cfg.seed)
    model, _ = ThreePhaseUPFFM.load(cfg.ckpt, device)
    out = Path(cfg.out or Path(cfg.ckpt).parent)
    feeders = load_corpus(cfg.corpus, splits=("train", "test", "ood"))
    groups = {"in-distribution (train feeders, new scenarios)": ([f for f in feeders if f.split == "train"], "id_test"),
              "unseen feeders (test split)": ([f for f in feeders if f.split == "test"], "eval"),
              "OOD SmartDS feeders (zero-shot)": ([f for f in feeders if f.split == "ood"], "eval"),
              "load stress, unseen feeders": ([f for f in feeders if f.split == "test"], "stress"),
              "load stress, OOD SmartDS feeders": ([f for f in feeders if f.split == "ood"], "stress")}
    if cfg.max_feeders:
        groups = {k: (fs[: cfg.max_feeders], s) for k, (fs, s) in groups.items()}
    res = {"config": asdict(cfg), "sets": {}, "per_feeder": {}, "warm_start": {}}
    for name, (fs, set_name) in groups.items():
        t = time.time()
        summary, rows = evaluate_set(model, fs, set_name, cfg, device, rng)
        summary["vm_mae_n"] = summary["model/vm_mae"]["n"]
        res["sets"][name], res["per_feeder"][name] = summary, rows
        print(f"{name}: model Vm MAE {_fmt(summary['model/vm_mae'])} vs cci2 {_fmt(summary['cci2/vm_mae'])}, "
              f"aitken {_fmt(summary['aitken/vm_mae'])}; "
              f"convergence {summary['convergence']} ({time.time() - t:.0f}s)", flush=True)
    res["throughput"] = throughput(model, *groups["unseen feeders (test split)"], cfg, device)
    print("throughput", res["throughput"], flush=True)
    for name in ("unseen feeders (test split)", "OOD SmartDS feeders (zero-shot)"):
        res["warm_start"][name] = warm_start(model, *groups[name], cfg, device)
        print(name, "warm start", res["warm_start"][name]["mean_iters"], flush=True)
    res["few_shot"] = few_shot(model, groups["OOD SmartDS feeders (zero-shot)"][0], cfg, device, rng)
    (out / "eval.json").write_text(json.dumps(res, indent=2))
    (out / "eval.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()

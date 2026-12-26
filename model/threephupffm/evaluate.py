"""Evaluate a 3PHUPFFM checkpoint, mirroring the GridSFM white paper's protocol:

  * accuracy on in-distribution scenarios (train feeders, new scenarios), unseen
    feeders (test split, never used for selection) and an out-of-distribution source
    (SmartDS feeders), against classical baselines: no-load voltage, one CCI step (the
    linearised prior), two CCI steps, two CCI steps + Aitken extrapolation (the model's
    base; both have the model's sparse-solve count) and three CCI steps (one solve more);
  * the convergence head on natural failures and on synthetic load-stress scenarios of
    unseen feeders (ROC-AUC vs a one-feature baseline, balanced accuracy, F1);
  * warm-starting the exact CCI solver from the prediction (paper section 6.3);
  * few-shot fine-tuning on each OOD feeder (paper sections 8-9);
  * regulator and capacitor control: voltages at the saved control state and away from
    it, the settled state predicted by the control heads against "no control acts" and
    "the exact rules applied once to the two-solve base", and `predict_settled` end to
    end against the exact control loop.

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

from .data import ControlState, load_corpus
from .inference import predict_samples, predict_settled, predict_states, predicted_state
from .model import ThreePhaseUPFFM
from .physics import cci_solve, settle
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
    id_feeders: int = 300           # training feeders sampled for the in-distribution group
    settle_per_feeder: int = 6      # start cases per feeder for the end-to-end settling test
    settle_min_converge: float = 0.5    # predict_settled's guard in that test; 0 = always follow the model


def scenario_metrics(f, v, v_true, powers, state=None):
    m = f.monitored & f.free_mask
    dvm = np.abs(np.abs(v[m]) - np.abs(v_true[m]))
    dva = np.degrees(np.abs(np.angle(v[m] * np.conj(v_true[m]))))
    r = f.residual(v, powers, state) / f.adiag[f.free]
    return {"vm_mae": dvm.mean(), "vm_max": dvm.max(), "va_mae_deg": dva.mean(), "kcl_max": np.abs(r).max()}


def case_state(f, s, i):
    """(control state of case i, whether it is the saved state, label or None)."""
    if "state_tap" not in s:                       # corpus from before the controls
        return f.saved_state, True, None
    state = ControlState(s["state_tap"][i].astype(np.int64), s["state_cap"][i].astype(bool))
    label = ControlState(s["settled_tap"][i].astype(np.int64), s["settled_cap"][i].astype(bool)) if s["settled"][i] else None
    return state, state.same(f.saved_state), label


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
    """Voltage accuracy of the model and the classical baselines at each case's control
    state. Returns the summary over all cases, per-feeder rows, and summaries restricted to
    cases at the saved state (`saved`) and away from it (`moved`)."""
    rows, conv, parts = {}, [], {"saved": {}, "moved": {}}
    for fi, f in enumerate(feeders):
        release_cache(device, fi)
        s = f.sets[set_name]
        samples = [(f, f.sample(set_name, i)) for i in range(len(s["valid"]))]
        acc = {(part, mth, k): [] for part in ("all", "saved", "moved") for mth in METHODS for k in METRICS}
        for i, v, p in predict_samples(model, samples, device, cfg.max_nodes):
            conv.append((bool(s["valid"][i]), p, samples[i][1]["scale"][0]))
            if not s["valid"][i]:
                continue
            smp, powers, v_true = samples[i][1], s["powers"][i], s["voltage"][i]
            state, at_saved, _ = case_state(f, s, i)
            prior = f.linearized(powers, s["source"][i], state)
            for mth, vm in (("noload", f.base_voltage(s["source"][i], state)), ("prior", prior), ("cci2", smp["cci2"]),
                            ("aitken", smp["vbase"]), ("cci3", f.step(smp["cci2"], powers, state=state)), ("model", v)):
                for k, val in scenario_metrics(f, vm, v_true, powers, state).items():
                    acc[("all", mth, k)].append(val)
                    acc[("saved" if at_saved else "moved", mth, k)].append(val)
        if acc[("all", "model", "vm_mae")]:
            rows[f.name] = {f"{m}/{k}": float(np.mean(v)) for (part, m, k), v in acc.items() if part == "all"}
        for part in parts:
            if acc[(part, "model", "vm_mae")]:
                parts[part][f.name] = {f"{m}/{k}": float(np.mean(v)) for (pt, m, k), v in acc.items() if pt == part}
    summarise = lambda table: {key: bootstrap([r[key] for r in table.values()], cfg.boot, rng)
                               for key in next(iter(table.values()))}
    summary = summarise(rows)
    summary["convergence"] = convergence_metrics(*zip(*conv))
    for part, table in parts.items():
        if table:
            summary[part] = summarise(table)
            # paired: share of feeders on which the model beats the Aitken base / three CCI steps
            for other in ("aitken", "cci3"):
                summary[part][f"model_beats_{other}"] = float(np.mean(
                    [r["model/vm_mae"] < r[f"{other}/vm_mae"] for r in table.values()]))
    return summary, rows


STATE_KEYS = ("cap_acc", "switch_f1", "tap_exact", "tap_within1", "tap_mae", "case_exact")
STATE_METHODS = ("model", "hold", "rule", "loop")


def evaluate_states(model, feeders, set_name, cfg, device, rng, origins):
    """Settled-state prediction on the labelled cases of feeders that have discrete controls:
    the control heads (`model`), no control acts (`hold`), the exact rules applied once to
    the model's two-solve base with the tap jump that reaches the band (`rule`), and the
    control loop on the linear network that the heads correct (`loop`).
    Per feeder: bank accuracy, F1 of "this bank switches", exact tap match, within one
    step, tap MAE (steps), and the share of cases whose whole state is right. Reported over
    all such feeders and by where their regulators come from."""
    rows = {}
    for fi, f in enumerate(feeders):
        s = f.sets[set_name]
        if "state_tap" not in s or not (len(f.saved_state.tap) or len(f.saved_state.cap)):
            continue
        release_cache(device, fi)
        ids = [i for i in range(len(s["valid"])) if s["valid"][i] and s["settled"][i]]
        if not ids:
            continue
        samples = [(f, f.sample(set_name, i)) for i in ids]
        tally = {m: {"bank": [], "switch": [], "tap": [], "case": [], "moving": []} for m in STATE_METHODS}
        for k, out in predict_states(model, samples, device, cfg.max_nodes):
            smp = samples[k][1]
            state, _, label = case_state(f, s, ids[k])
            guesses = {"model": predicted_state(f, state, out), "hold": state,
                       "rule": ControlState(state.tap + smp["reg_jump"].astype(np.int64), smp["cap_rule"]),
                       "loop": ControlState(state.tap + smp["reg_prior"].astype(np.int64), smp["cap_prior"])}
            for m, guess in guesses.items():
                t = tally[m]
                t["bank"].append(guess.cap == label.cap)
                t["switch"].append(np.stack([guess.cap != state.cap, label.cap != state.cap]))
                t["tap"].append(guess.tap - label.tap)
                t["case"].append(guess.same(label))
                t["moving"].append(not label.same(state))
        row = {"cases": len(ids), "moving_cases": int(np.sum(tally["model"]["moving"]))}
        for m, t in tally.items():
            bank, tap = np.concatenate(t["bank"]), np.concatenate(t["tap"])
            said, true = np.concatenate(t["switch"], 1) if len(bank) else np.zeros((2, 0), bool)
            both = (said & true).sum()
            row.update({f"{m}/cap_acc": bank.mean() if len(bank) else np.nan,
                        f"{m}/switch_f1": 2 * both / (said.sum() + true.sum()) if true.sum() else np.nan,
                        f"{m}/tap_exact": (tap == 0).mean() if len(tap) else np.nan,
                        f"{m}/tap_within1": (np.abs(tap) <= 1).mean() if len(tap) else np.nan,
                        f"{m}/tap_mae": np.abs(tap).mean() if len(tap) else np.nan,
                        f"{m}/case_exact": float(np.mean(t["case"])),
                        f"{m}/moving_case_exact": float(np.mean([c for c, mv in zip(t["case"], t["moving"]) if mv]))
                        if row["moving_cases"] else np.nan})
        rows[f.name] = {k: float(v) for k, v in row.items()}

    def summarise(names):
        out = {"feeders": len(names)}
        for m in STATE_METHODS:
            for key in STATE_KEYS + ("moving_case_exact",):
                values = [rows[n][f"{m}/{key}"] for n in names if np.isfinite(rows[n][f"{m}/{key}"])]
                if values:
                    out[f"{m}/{key}"] = bootstrap(values, cfg.boot, rng)
        return out

    groups = {"all feeders with controls": list(rows)}
    for origin in ("real", "real_ranged", "synthetic", "none"):
        names = [n for n in rows if origins.get(n, "none") == origin]
        if names:
            groups["capacitor banks only" if origin == "none" else f"regulators: {origin}"] = names
    return {name: summarise(names) for name, names in groups.items()}, rows


def evaluate_settling(model, feeders, set_name, cfg, device, rng):
    """`predict_settled` end to end from the start state of labelled cases whose controls
    move. Each end state is checked with the exact control loop: `reference` (the state the
    exact loop reaches from the same start), `other_fixed_point` (a different state the exact
    rules also hold in; possible inside a hysteresis band), `not_fixed` (the rules held on
    the predicted voltages but not on the exact ones) or `unsettled`. `handed_to_exact`: the
    cases `predict_settled` gave to the exact loop for a low convergence probability; they
    count as `reference`. Sparse solves: two per model pass (for a case handed over: one
    pass plus the exact loop's), against the exact loop's CCI iterations."""
    recs = []
    for f in feeders:
        s = f.sets[set_name]
        if "state_tap" not in s or not (len(f.saved_state.tap) or len(f.saved_state.cap)):
            continue
        ids = [i for i in range(len(s["valid"])) if s["valid"][i] and s["settled"][i] and s["passes"][i] > 0]
        for i in ids[: cfg.settle_per_feeder]:
            state, _, label = case_state(f, s, i)
            powers, source = s["powers"][i], s["source"][i]
            t = time.perf_counter(); exact = settle(f, powers, source, state); t_exact = time.perf_counter() - t
            t = time.perf_counter()
            out = predict_settled(model, f, powers, source, device, state, min_converge=cfg.settle_min_converge)
            t_model = time.perf_counter() - t
            check = settle(f, powers, source, out["state"])
            fixed = check.settled and check.passes == 0
            kind = "unsettled" if not out["settled"] else "reference" if out["state"].same(exact.state) else \
                "other_fixed_point" if fixed else "not_fixed"
            m = f.monitored & f.free_mask
            recs.append({"feeder": f.name, "kind": kind, "passes": out["passes"], "exact_passes": exact.passes,
                         "handed": out["exact"], "solves": 2 + exact.iters if out["exact"] else 2 * (out["passes"] + 1),
                         "exact_solves": exact.iters, "seconds": t_model,
                         "exact_seconds": t_exact,
                         "vm_mae": float(np.abs(np.abs(out["V"][m]) - np.abs(check.start_voltage[m])).mean())})
    if not recs:
        return {"cases": 0}
    per_feeder = {}
    for r in recs:
        per_feeder.setdefault(r["feeder"], []).append(r)
    share = lambda kinds: bootstrap([np.mean([r["kind"] in kinds for r in rs]) for rs in per_feeder.values()], cfg.boot, rng)
    mean = lambda key: float(np.mean([r[key] for r in recs]))
    return {"cases": len(recs), "feeders": len(per_feeder),
            "valid_fixed_point": share(("reference", "other_fixed_point")), "reference_state": share(("reference",)),
            "other_fixed_point": share(("other_fixed_point",)), "not_fixed": share(("not_fixed",)),
            "unsettled": share(("unsettled",)),
            "handed_to_exact": bootstrap([np.mean([r["handed"] for r in rs]) for rs in per_feeder.values()], cfg.boot, rng),
            "vm_mae_at_end_state": bootstrap([np.mean([r["vm_mae"] for r in rs]) for rs in per_feeder.values()], cfg.boot, rng),
            "mean_passes": mean("passes"), "mean_exact_passes": mean("exact_passes"),
            "mean_solves": mean("solves"), "mean_exact_solves": mean("exact_solves"),
            "mean_seconds": mean("seconds"), "mean_exact_seconds": mean("exact_seconds")}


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
            state = case_state(f, s, i)[0]
            t = time.perf_counter(); prior = f.linearized(powers, s["source"][i], state); t_lin = time.perf_counter() - t
            rec = {"feeder": f.name, "infer_s": infer, "linear_s": t_lin}
            for name, v0 in (("cold", f.base_voltage(s["source"][i], state)), ("prior", prior), ("cci2", cci2),
                             ("aitken", aitken), ("model", preds[k])):
                _, it, ok, sec = cci_solve(f, v0, powers, state=state)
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
        samples += [(f, f.make_sample(s["powers"][i], s["source"][i], state=case_state(f, s, i)[0]))
                    for i in range(len(s["valid"]))]
    t_prep = time.perf_counter() - t0
    list(predict_samples(model, samples[:64], device, cfg.max_nodes))      # warm-up
    if device.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    list(predict_samples(model, samples, device, cfg.max_nodes))
    t_model = time.perf_counter() - t0
    ref = np.concatenate([f.sets[set_name]["seconds"][f.sets[set_name]["valid"] == 1] for f in feeders])
    ref = ref[np.isfinite(ref)]                    # resting cases carry no cold-start solve time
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
        for part, title in (("saved", "cases at the saved control state"), ("moved", "cases at another control state")):
            if part in sec:
                p = sec[part]
                lines += ["", f"{title.capitalize()} ({p['model/vm_mae']['n']} feeders): Vm MAE model {_fmt(p['model/vm_mae'])}, "
                          f"cci2 {_fmt(p['cci2/vm_mae'])}, aitken {_fmt(p['aitken/vm_mae'])}, cci3 {_fmt(p['cci3/vm_mae'])}; "
                          f"model beats aitken on {p['model_beats_aitken']:.1%} of feeders, cci3 on {p['model_beats_cci3']:.1%}."]
        c = sec["convergence"]
        lines += ["", f"Convergence head: {c['non_convergent']} non-convergent scenarios; ROC-AUC {c['auc']:.3f} "
                  f"(baseline, base KCL residual: {c['auc_baseline_residual']:.3f}); balanced accuracy "
                  f"{c['balanced_accuracy']:.3f}, F1(non-convergent) {c['f1_non_convergent']:.3f}, "
                  f"recall conv/non-conv {c['recall_converged']:.3f}/{c['recall_non_convergent']:.3f}.", ""]
    for name, groups in res.get("states", {}).items():
        lines += [f"## Settled control state: {name}", "",
                  "Labelled cases of feeders with regulators or switched banks. hold = no control acts; rule = the exact "
                  "rules applied once to the two-solve base, taps jumping to the band; loop = the control loop on the "
                  "linear network (injected currents held), which the model's heads correct.", ""]
        for group, g in groups.items():
            lines += [f"### {group} ({g['feeders']} feeders)", "",
                      "| method | bank accuracy | switch F1 | tap exact | tap within 1 | tap MAE (steps) | case exact | case exact, controls move |",
                      "|---|---|---|---|---|---|---|---|"]
            for m in ("model", "loop", "rule", "hold"):
                cell = lambda key: _fmt(g[f"{m}/{key}"]) if f"{m}/{key}" in g else "n/a"
                lines.append(f"| {m} | " + " | ".join(cell(k) for k in STATE_KEYS + ("moving_case_exact",)) + " |")
            lines.append("")
    for name, w in res.get("settling", {}).items():
        lines += [f"## predict_settled end to end: {name}", "", "```", json.dumps(w, indent=2), "```", ""]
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
    out.mkdir(parents=True, exist_ok=True)
    manifest = {r["network"]: r for r in json.loads((Path(cfg.corpus) / "manifest.json").read_text())["feeders"]}
    origins = {name: r.get("regulator_origin", "none") for name, r in manifest.items()}
    feeders = load_corpus(cfg.corpus, splits=("train", "test", "ood"), sets=("id_test", "eval", "stress", "train"))
    # Feeders from a tagged source (stored as <tag>.<name>) are reported apart from the
    # original training source, whose test split is the one earlier versions were scored on.
    tagged = lambda f: manifest[f.name].get("feeder", f.name) != f.name
    train = [f for f in feeders if f.split == "train"]
    if cfg.id_feeders and len(train) > cfg.id_feeders:
        train = [train[i] for i in sorted(rng.choice(len(train), cfg.id_feeders, replace=False))]
    test = [f for f in feeders if f.split == "test" and not tagged(f)]
    more = [f for f in feeders if f.split == "test" and tagged(f)]
    ood = [f for f in feeders if f.split == "ood"]
    groups = {"in-distribution (train feeders, new scenarios)": (train, "id_test"),
              "unseen feeders (test split)": (test, "eval"),
              "unseen feeders of the added source (test split)": (more, "eval"),
              "OOD SmartDS feeders (zero-shot)": (ood, "eval"),
              "load stress, unseen feeders": (test, "stress"),
              "load stress, OOD SmartDS feeders": (ood, "stress")}
    groups = {k: v for k, v in groups.items() if v[0]}
    if cfg.max_feeders:
        groups = {k: (fs[: cfg.max_feeders], s) for k, (fs, s) in groups.items()}
    res = {"config": asdict(cfg), "sets": {}, "per_feeder": {}, "warm_start": {}, "states": {}, "settling": {}}
    for name, (fs, set_name) in groups.items():
        t = time.time()
        summary, rows = evaluate_set(model, fs, set_name, cfg, device, rng)
        summary["vm_mae_n"] = summary["model/vm_mae"]["n"]
        res["sets"][name], res["per_feeder"][name] = summary, rows
        print(f"{name}: model Vm MAE {_fmt(summary['model/vm_mae'])} vs cci2 {_fmt(summary['cci2/vm_mae'])}, "
              f"aitken {_fmt(summary['aitken/vm_mae'])}; "
              f"convergence {summary['convergence']} ({time.time() - t:.0f}s)", flush=True)
    for name, (fs, set_name) in groups.items():
        if set_name != "eval":
            continue
        res["states"][name], res["per_feeder"][f"states: {name}"] = evaluate_states(model, fs, set_name, cfg, device, rng, origins)
        res["settling"][name] = evaluate_settling(model, fs, set_name, cfg, device, rng)
        print(name, "settled state", {k: (round(v["mean"], 3) if isinstance(v, dict) else v)
                                      for k, v in res["states"][name].get("all feeders with controls", {}).items()
                                      if k.endswith(("case_exact", "feeders"))}, "| end to end",
              {k: (round(v["mean"], 3) if isinstance(v, dict) else round(v, 3)) for k, v in res["settling"][name].items()},
              flush=True)
    unseen = next(name for name in groups if name.startswith("unseen feeders"))
    res["throughput"] = throughput(model, *groups[unseen], cfg, device)
    print("throughput", res["throughput"], flush=True)
    for name in ("unseen feeders (test split)", "OOD SmartDS feeders (zero-shot)"):
        if name not in groups:
            continue
        res["warm_start"][name] = warm_start(model, *groups[name], cfg, device)
        print(name, "warm start", res["warm_start"][name]["mean_iters"], flush=True)
    res["few_shot"] = few_shot(model, groups["OOD SmartDS feeders (zero-shot)"][0], cfg, device, rng) \
        if "OOD SmartDS feeders (zero-shot)" in groups else {}
    (out / "eval.json").write_text(json.dumps(res, indent=2))
    (out / "eval.md").write_text(report(res))
    print(report(res))


if __name__ == "__main__":
    main()

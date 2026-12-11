"""Build a labeled power-flow corpus from trusted SMART-DS feeder pickles.

Each output archive contains the terminal graph, volt-var controls, operating
point, and seeded training, evaluation, or load-stress cases.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .data import Feeder
from .physics import cci_solve
from .smartds import _network_arrays

CORPUS_VERSION = 3
STRESS_DIRECTIONS = 3     # random scenario directions per feeder
STRESS_STEPS = 6          # log-space bisection steps on [1, STRESS_MAX]: last bracket ~6%
STRESS_MAX = 64.0


def split_of(name: str, val_frac: float = 0.1, test_frac: float = 0.1) -> str:
    # Keep every operating point of a feeder in the same split.
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 2**32
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def _record(feeder, powers, source):
    voltage, iters, converged, seconds = cci_solve(feeder, feeder.base_voltage(source), powers)
    if not converged:
        voltage, iters = np.zeros(feeder.n, complex), 0
    return {"powers": powers, "source": source, "voltage": voltage, "valid": int(converged),
            "iters": iters, "seconds": seconds}


_DTYPES = {"valid": np.int8, "iters": np.int32, "seconds": np.float32, "lam": np.float32}


def _stack(rows):
    return {k: np.array([r[k] for r in rows], _DTYPES.get(k, np.complex128)) for k in rows[0]}


def _scenario(feeder, index, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))

    def draw(low, high, size=None):
        if index % 5 == 0:
            return rng.choice([low, high], size=size)
        return rng.uniform(low, high, size=size)

    load, der = draw(.35, 1.65), draw(0., 1.8)
    phase, reactive = draw(.75, 1.25, 4), draw(.8, 1.2, 4)
    local = draw(.9, 1.1, len(feeder.inj_fr))
    phases = feeder.phase[feeder.inj_fr]
    pscale = np.where(feeder.inj_is_load, load, der) * phase[phases] * local
    qscale = pscale * reactive[phases]
    powers = feeder.baseline_powers.real * pscale + 1j * feeder.baseline_powers.imag * qscale
    return powers, feeder.baseline_source * draw(.98, 1.02)


def _scenarios(feeder, count, seed):
    return _stack([_record(feeder, *_scenario(feeder, i, seed)) for i in range(count)])


def _stress(feeder, seed):
    """Keep cases visited while bisecting each sampled direction's loadability boundary."""
    rows = []
    for direction in range(STRESS_DIRECTIONS):
        powers, source = _scenario(feeder, direction, seed)

        def solves(scale):
            scaled = powers.copy()
            scaled[feeder.inj_is_load] *= scale
            rows.append({**_record(feeder, scaled, source), "lam": scale})
            return rows[-1]["valid"]

        lo, hi = 1.0, STRESS_MAX
        if not solves(lo) or solves(hi):
            continue
        for _ in range(STRESS_STEPS):
            mid = float(np.sqrt(lo * hi))
            lo, hi = (mid, hi) if solves(mid) else (lo, mid)
    return _stack(rows)


STATIC_KEYS = ("bus_terminal", "baseline_powers")   # added after the first v2 build


def add_static(path: str, out_dir: str) -> dict:
    """Add the bus map and baseline operating point to an existing feeder file without
    relabelling (atomic rewrite)."""

    name = Path(path).stem
    target = Path(out_dir) / f"{name}.npz"
    if not target.exists():
        return {"network": name, "status": "absent"}
    with np.load(target) as z:
        if all(k in z.files for k in STATIC_KEYS):
            return {"network": name, "status": "cached"}
        arrays = {k: z[k] for k in z.files if k not in ("bus_index", "bus_phase", "bus_terminal", "bus_name")}
    try:
        prepared, _ = _network_arrays(path)
        static_keys = ("bus_index", "bus_phase", "bus_terminal", "bus_name", "baseline_powers", "baseline_source")
        if not all(np.array_equal(prepared[k], arrays[k]) for k in ("phase", "inj_fr", "inj_to", "fixed", "src_pos")):
            raise ValueError("Terminal or injection ordering differs from the stored labels")
        static = {k: prepared[k] for k in static_keys}
    except Exception as exc:
        return {"network": name, "status": "skipped", "error": f"{type(exc).__name__}: {exc}"}
    tmp = target.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **(arrays | static))
    tmp.replace(target)
    return {"network": name, "status": "ok"}


def build_feeder(path: str, out_dir: str, split: str, n_train: int, n_eval: int, seed: int) -> dict:

    name = Path(path).stem
    target = Path(out_dir) / f"{name}.npz"
    if target.exists():
        return {"network": name, "status": "cached", "split": split}
    try:
        arrays, lu = _network_arrays(path)
        feeder = Feeder.from_arrays(name, arrays, lu)
        # Train feeders: a training set plus an independent in-distribution test set
        # (different seed). Val/test feeders: evaluation scenarios only. OOD feeders also
        # get a train set, used only by few-shot fine-tuning (never by pretraining).
        sets = {"train": (n_train, seed), "id_test": (n_eval, seed + 1)} if split == "train" \
            else {"train": (n_train, seed), "eval": (4 * n_eval, seed + 2)} if split == "ood" \
            else {"eval": (n_eval, seed + 2)}
        for set_name, (count, set_seed) in sets.items():
            for key, value in _scenarios(feeder, count, set_seed).items():
                arrays[f"{set_name}/{key}"] = value
        for key, value in _stress(feeder, seed + 3).items():
            arrays[f"stress/{key}"] = value
        tmp = target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(target)
        valid = np.concatenate([arrays[k] for k in arrays if k.endswith("/valid") and not k.startswith("stress")])
        return {"network": name, "status": "ok", "split": split, "terminals": feeder.n,
                "injections": len(feeder.inj_fr), "edges": len(feeder.src), "controllers": len(feeder.ctl_a),
                "valid_frac": float(valid.mean()), "stress_scenarios": len(arrays["stress/valid"]),
                "stress_valid_frac": float(arrays["stress/valid"].mean())}
    except Exception as exc:  # unsupported equipment etc.: recorded, never silently dropped
        return {"network": name, "status": "skipped", "split": split,
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", required=True,
                    help="tag=dir[:ood]  (ood: every feeder in dir goes to the OOD split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--n-train", type=int, default=96)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--limit", type=int, default=0, help="first N feeders per source (smoke runs)")
    ap.add_argument("--add-static", action="store_true",
                    help="only add the bus map and baseline operating point to existing feeder files")
    args = ap.parse_args(argv)

    if min(args.n_train, args.n_eval, args.workers) < 1:
        ap.error("workers and scenario counts must be positive")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for spec in args.source:
        tag, rest = spec.split("=", 1)
        directory, _, flag = rest.partition(":")
        paths = sorted(Path(directory).glob("*.pkl"))
        paths = paths[: args.limit] if args.limit else paths
        jobs += [(str(p), "ood" if flag == "ood" else split_of(p.stem), tag) for p in paths]

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.add_static:
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(add_static, [p for p, _, _ in jobs], [str(out)] * len(jobs), chunksize=4))
        from collections import Counter
        print(Counter(r["status"] for r in done), [r for r in done if r["status"] == "skipped"][:5])
        return
    records, start = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build_feeder, p, str(out), split, args.n_train, args.n_eval, args.seed): tag
                   for p, split, tag in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            rec = {**fut.result(), "source": futures[fut]}
            records.append(rec)
            if i % 50 == 0 or i == len(futures):
                ok = sum(r["status"] != "skipped" for r in records)
                print(f"[{time.time() - start:6.0f}s] {i}/{len(futures)} feeders, {ok} usable", flush=True)

    manifest_path = out / "manifest.json"
    previous = json.loads(manifest_path.read_text())["feeders"] if manifest_path.exists() else []
    merged = {r["network"]: r for r in previous}
    merged.update({r["network"]: r for r in records if r["status"] != "cached"})
    manifest = {"version": CORPUS_VERSION, "seed": args.seed, "n_train": args.n_train,
                "n_eval": args.n_eval, "sources": args.source,
                "feeders": sorted(merged.values(), key=lambda r: r["network"])}
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

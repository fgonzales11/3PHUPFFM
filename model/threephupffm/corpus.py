"""Build a labeled power-flow corpus from trusted SMART-DS feeder pickles.

Each output archive contains the terminal graph, volt-var controls, regulators and
switched capacitor banks, the operating point, and seeded training, evaluation, or
load-stress cases. A case is a power flow at a control state (tap positions and bank
states), labelled with the state the controls settle in from there (`physics.settle`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .data import ControlState, Feeder
from .physics import cci_solve, settle
from .smartds import _active, _network_arrays, read_network

CORPUS_VERSION = 5        # 5: stress cases at set distances from the loadability limit, at varied control states
STRESS_DIRECTIONS = 3     # random scenario directions per feeder
STRESS_STEPS = 10         # log-space bisection steps on [1, STRESS_MAX]: last bracket 0.4%
STRESS_MAX = 64.0
# Load over the limit found, one case drawn from each range. Cases further out than these are
# decided by the size of the first iterations alone and teach the convergence head nothing.
STRESS_MARGINS = ((0.4, 0.7), (0.7, 0.85), (0.85, 0.95), (0.95, 0.99), (1.01, 1.05), (1.05, 1.15), (1.15, 1.4), (1.4, 3.0))
# Control state a scenario starts from: the saved one, the one another operating point of
# the feeder settles in (the previous time step of a study), else a random one.
START_SHARES = (0.5, 0.25)   # (saved, earlier operating point); the rest is random
EARLIER_SEED = 1_000_003
# Regulator augmentation. The source feeders record where regulators are, but nearly all
# with a tap range of 0..0; those get the standard 32-step range. A share of the feeders
# without a regulator gets one inserted on a trunk section.
STANDARD_RANGE = {"tap_min": -16, "tap_max": 16, "tap_step_percent": 0.625}
REGULATOR_UNIT = {"sn_mva": 1.1, "vk_percent": 0.5, "vkr_percent": 0.353554, "pfe_kw": 0.0, "i0_percent": 1e-6}
SYNTHETIC_MODES = (("locked_forward", 0.5), ("bidirectional", 0.25), ("gang", 0.25))
SYNTHETIC_CENTRES = (1.0, 1.0, 1.01, 1.02, 1.03)             # pu
SYNTHETIC_HALF_BANDS = (0.0083, 0.0125, 0.0167, 0.025)       # pu (1, 1.5, 2 and 3 V on a 120 V base)
SYNTHETIC_DEPTH = (0.2, 0.6)                                 # share of the feeder's hop depth


def split_of(name: str, val_frac: float = 0.1, test_frac: float = 0.1) -> str:
    # Keep every operating point of a feeder in the same split.
    h = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16) / 2**32
    return "test" if h < test_frac else "val" if h < test_frac + val_frac else "train"


def _row(feeder, powers, source, state, voltage, valid, iters, seconds, settled_state=None, passes=0, loop=0.0):
    """One case: the power flow at `state` (`seconds`: its solve time), and the state the
    controls settle in from it (`settled` = 0: no label, because the loop cycled, a power
    flow failed, or it was not run; `settle_seconds`: time of the exact control loop)."""
    label = state if settled_state is None else settled_state
    return {"powers": powers, "source": source, "voltage": voltage if valid else np.zeros(feeder.n, complex),
            "valid": int(valid), "iters": iters if valid else 0, "seconds": seconds,
            "state_tap": state.tap, "state_cap": state.cap, "settled_tap": label.tap, "settled_cap": label.cap,
            "settled": int(settled_state is not None), "passes": passes, "settle_seconds": loop}


def _record(feeder, powers, source, state):
    """Power flow at a control state, without running the controls (stress cases)."""
    voltage, iters, converged, seconds = cci_solve(feeder, feeder.base_voltage(source, state), powers, state=state)
    return _row(feeder, powers, source, state, voltage, converged, iters, seconds)


def _settled_rows(feeder, powers, source, start):
    """The case at the start state, plus the case at the settled state when the controls moved
    (there the label is the state itself: nothing left to do)."""
    clock = time.perf_counter()
    out = settle(feeder, powers, source, start)
    loop = time.perf_counter() - clock
    solved = out.converged or out.passes > 0                  # the power flow at the start state
    final = out.state if out.settled else None
    rows = [_row(feeder, powers, source, start, out.start_voltage, solved, out.start_iters, out.start_seconds,
                 final, out.passes, loop)]
    if out.settled and out.passes:                            # resting case; solve time not measured from no-load
        rows.append(_row(feeder, powers, source, out.state, out.voltage, True, 0, np.nan, out.state))
    return rows


def _start_state(feeder, index, seed):
    """Control state a scenario starts from (see START_SHARES). Random: each bank flipped
    with probability 0.5, taps uniform over their range, equal within a gang."""
    saved = feeder.saved_state
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, 1]))   # apart from the power draws
    kind = rng.random()
    if not (len(saved.tap) or len(saved.cap)) or kind < START_SHARES[0]:
        return saved
    if kind < sum(START_SHARES):
        return settle(feeder, *_scenario(feeder, index, seed + EARLIER_SEED)).state
    return _random_state(feeder, rng)


def _random_state(feeder, rng):
    saved = feeder.saved_state
    cap = saved.cap ^ (rng.random(len(saved.cap)) < 0.5)
    own = feeder.reg_owner
    draw = np.where(feeder.reg_gang[own], rng.random(len(feeder.reg_gang))[own], rng.random(len(saved.tap)))
    tap = np.minimum(feeder.reg_min + np.floor(draw * (feeder.reg_max - feeder.reg_min + 1)), feeder.reg_max)
    return ControlState(tap.astype(np.int64), cap)


_DTYPES = {"valid": np.int8, "iters": np.int32, "seconds": np.float32, "lam": np.float32, "state_tap": np.int8,
           "settled_tap": np.int8, "state_cap": bool, "settled_cap": bool, "settled": np.int8, "passes": np.int16,
           "settle_seconds": np.float32}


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
    return _stack([row for i in range(count)
                   for row in _settled_rows(feeder, *_scenario(feeder, i, seed), _start_state(feeder, i, seed))])


def _stress(feeder, seed):
    """Cases around the loadability limit of a few scenario directions, half on each side. The
    first direction is held at the saved control state, the others at random ones: a tap
    moves the limit. A direction without a limit in [1, STRESS_MAX] gives its one known case."""
    rows = []
    for direction in range(STRESS_DIRECTIONS):
        powers, source = _scenario(feeder, direction, seed)
        rng = np.random.default_rng(np.random.SeedSequence([seed, direction, 2]))
        state = _random_state(feeder, rng) if direction else feeder.saved_state

        def case(scale):
            scaled = powers.copy()
            scaled[feeder.inj_is_load] *= scale
            return {**_record(feeder, scaled, source, state), "lam": scale}

        lo, hi = 1.0, STRESS_MAX
        ends = case(lo), case(hi)
        if not ends[0]["valid"] or ends[1]["valid"]:
            rows.append(ends[1] if ends[1]["valid"] else ends[0])
            continue
        for _ in range(STRESS_STEPS):
            mid = float(np.sqrt(lo * hi))
            lo, hi = (mid, hi) if case(mid)["valid"] else (lo, mid)
        limit = float(np.sqrt(lo * hi))
        rows += [case(limit * float(np.exp(rng.uniform(*np.log(span))))) for span in STRESS_MARGINS]
    return _stack(rows)


def _regulator_controllers(net):
    return [row.object for row in _active(net["controller"]).itertuples() if hasattr(row.object, "trafo_top_level_index")]


def insert_regulator(net, line, unit, band, mode, end="from"):
    """Put a three-phase regulator (three single-phase wye units, taps on the load side,
    +-16 steps of 0.625 %) at one end of a line: the line moves to a new bus and the units
    join the old bus (supply side) to it. `mode`: locked_forward, bidirectional or gang."""
    lines, buses, table = net["line"], net["bus"], net["trafo1ph"]
    old = int(np.atleast_1d(lines.loc[line, f"{end}_bus"])[0])
    new = int(buses.index.get_level_values(0).max()) + 1
    added = buses.loc[[old]].copy()
    added.index = pd.MultiIndex.from_arrays([np.full(len(added), new), added.index.get_level_values(1)],
                                            names=buses.index.names)
    net["bus"] = buses = pd.concat([buses, added])
    grounded = buses.loc[buses.grounded.astype(bool), "grounding_r_ohm"]
    for bus in (old, new):                      # like the recorded regulators: both neutrals grounded
        if not buses.at[(bus, 0), "grounded"]:
            buses.loc[(bus, 0), ["grounded", "grounding_r_ohm", "grounding_x_ohm"]] = \
                [True, float(grounded.median()) if len(grounded) else 1e-6, 0.0]
    lines.loc[line, f"{end}_bus"] = new
    index = int(table.index.get_level_values(0).max()) + 1 if len(table) else 0
    rows = [{"index": index, "bus": bus, "circuit": c, "name": f"regulator_{index}", "from_phase": c + 1, "to_phase": 0,
             "vn_kv": buses.at[(old, c + 1), "vn_kv"] / np.sqrt(3), **unit, "tap_neutral": 0, "tap_pos": 0,
             "tap_step_degree": 0.0, "in_service": True, "tap_side": "lv",
             **(STANDARD_RANGE if bus == new else {key: 0 for key in STANDARD_RANGE})}
            for bus in (old, new) for c in range(3)]
    rows = pd.DataFrame(rows).set_index(["index", "bus", "circuit"])
    rows = rows.reindex(columns=table.columns.union(rows.columns, sort=False)).astype(
        {k: v for k, v in table.dtypes.items() if k in rows and v != object and rows[k].notna().all()})
    net["trafo1ph"] = pd.concat([table.reindex(columns=rows.columns), rows]) if len(table) else rows
    controller = SimpleNamespace(
        trafo_top_level_index=index, tap_side_bus=new, tap_phases=np.array([1, 2, 3]), side="lv", mode=mode,
        phasemode="gang" if mode == "gang" else "phase", vm_lower_pu=np.full(3, band[0]), vm_upper_pu=np.full(3, band[1]),
        tap_side_coeff=-1, tap_sign=np.ones(3), R_comp=0.0, X_comp=0.0, control_by_tap_side_voltage=False, synthetic=True)
    net["controller"] = pd.concat([net["controller"], pd.DataFrame({"object": [controller], "in_service": [True]})],
                                  ignore_index=True)


def _trunk_line(net, rng):
    """(line, end) of a three-phase line that carries a large part of the feeder at 20-60 %
    of its hop depth and is the only path to what lies behind it; None if there is none."""
    lines, buses = _active(net["line"]), net["bus"]
    ids = np.unique(buses.index.get_level_values(0))
    position = {bus: i for i, bus in enumerate(ids)}
    spans = lines.groupby(level=0).agg(a=("from_bus", "first"), b=("to_bus", "first"),
                                       phases=("from_phase", lambda x: frozenset(x)),
                                       straight=("to_phase", lambda x: True))
    straight = (lines.from_phase == lines.to_phase).groupby(level=0).all()
    edges = [(position[a], position[b]) for a, b in zip(spans.a, spans.b)]
    switches = _active(net["switch"]) if "in_service" in net["switch"] else net["switch"]
    for row in switches.itertuples():
        if row.et == "b" and row.closed and row.bus in position and row.element in position:
            edges.append((position[row.bus], position[row.element]))
    for _, group in _active(net["trafo1ph"]).groupby(level=0):
        members = [position[b] for b in group.index.get_level_values(1).unique() if b in position]
        edges += [(members[0], other) for other in members[1:]]
    sources = [bus for name in ("ext_grid", "ext_grid_sequence") for bus in _active(net[name]).bus]
    if not edges or not sources or sources[0] not in position:
        return None
    r, c = np.array(edges).T
    graph = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(ids))).tocsr()
    order, parent = breadth_first_order(graph, position[sources[0]], directed=False)
    depth, size = np.zeros(len(ids), int), np.zeros(len(ids), int)
    size[order] = 1
    for node in order[1:]:
        depth[node] = depth[parent[node]] + 1
    for node in order[:0:-1]:
        size[parent[node]] += size[node]
    low, high = (share * depth.max() for share in SYNTHETIC_DEPTH)
    found = []
    for line, a, b, phases in zip(spans.index, spans.a, spans.b, spans.phases):
        i, j = position[a], position[b]
        child, end = (j, "from") if parent[j] == i else (i, "to") if parent[i] == j else (None, None)
        upstream = a if end == "from" else b
        if child is None or not {1, 2, 3} <= phases or not straight[line] or not low <= depth[child] <= high:
            continue
        if any((upstream, phase) not in buses.index for phase in range(4)):
            continue
        found.append((size[child], line, end, i, j))
    found.sort(key=lambda item: (-item[0], item[1]))
    for pick in rng.permutation(min(len(found), 5)):
        _, line, end, i, j = found[pick]
        cut = graph.tolil()
        cut[i, j] = cut[j, i] = 0
        _, component = connected_components(cut.tocsr(), directed=False)
        if component[i] != component[j]:
            return line, end
    return None


def augment_regulators(net, name, seed, share):
    """Give the feeder's tables movable regulators (see STANDARD_RANGE) and say where they
    come from: `real` (recorded with a tap range), `real_ranged` (recorded without one),
    `synthetic` (inserted here, on `share` of the feeders without a regulator) or `none`.
    Deterministic in (name, seed)."""
    table = net["trafo1ph"]
    recorded = ranged = 0
    for controller in _regulator_controllers(net):
        level = table.index.get_level_values
        rows = table.index[(level(0) == int(controller.trafo_top_level_index)) & (level(1) == int(controller.tap_side_bus))]
        if not len(rows):
            continue
        recorded += 1
        for key in STANDARD_RANGE:
            if key not in table:
                table[key] = 0
        fixed = rows[~((table.loc[rows, "tap_max"] > table.loc[rows, "tap_min"]) & (table.loc[rows, "tap_step_percent"] > 0))]
        if len(fixed):
            table[list(STANDARD_RANGE)] = table[list(STANDARD_RANGE)].astype(float)
            table.loc[fixed, list(STANDARD_RANGE)] = list(STANDARD_RANGE.values())
            ranged += 1
    if recorded:
        return "real_ranged" if ranged else "real"
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)]))
    if rng.random() >= share:
        return "none"
    place = _trunk_line(net, rng)
    if place is None:
        return "none"
    modes, weights = zip(*SYNTHETIC_MODES)
    mode = str(rng.choice(modes, p=weights))
    centre = float(rng.choice(SYNTHETIC_CENTRES))
    half = float(rng.choice(SYNTHETIC_HALF_BANDS[2:] if mode == "gang" else SYNTHETIC_HALF_BANDS))  # a gang spans the phase spread
    demand = max((np.hypot(t.p_mw, t.q_mvar).sum() for t in (_active(net[k]) for k in ("asymmetric_load", "asymmetric_sgen"))
                  if len(t)), default=0.0)
    unit = {**REGULATOR_UNIT, "sn_mva": max(REGULATOR_UNIT["sn_mva"], 2 * demand / 3)}
    insert_regulator(net, place[0], unit, (centre - half, centre + half), mode, place[1])
    return "synthetic"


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


def _load(path, name, split, seed, share):
    """(arrays, lu, regulator origin). Held-out (ood) feeders are read as saved. A feeder
    whose inserted regulator cannot be loaded is read again without it."""
    net = read_network(path)
    origin = "none" if split == "ood" else augment_regulators(net, Path(path).stem, seed, share)
    try:
        arrays, lu = _network_arrays(net)
    except Exception:
        if origin != "synthetic":
            raise
        arrays, lu = _network_arrays(read_network(path))
    if not len(arrays["reg_tap0"]):
        origin = "none"
    elif split == "ood":
        origin = "real"
    return arrays, lu, origin


def build_feeder(path: str, out_dir: str, split: str, n_train: int, n_eval: int, seed: int, share: float = 0.3,
                 name: str | None = None) -> dict:
    """Label one feeder and write `<name>.npz` (name: the file stem unless given)."""
    stem = Path(path).stem
    name = name or stem
    target = Path(out_dir) / f"{name}.npz"
    if target.exists():
        return {"network": name, "feeder": stem, "status": "cached", "split": split}
    try:
        arrays, lu, origin = _load(path, name, split, seed, share)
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
        cases = [k[:-6] for k in arrays if k.endswith("/valid") and not k.startswith("stress")]
        cat = lambda key: np.concatenate([arrays[f"{k}/{key}"] for k in cases])
        valid, settled, passes = cat("valid"), cat("settled"), cat("passes")
        start = ~((passes == 0) & (cat("settle_seconds") == 0))          # the cases the control loop started from
        return {"network": name, "feeder": stem, "status": "ok", "split": split, "terminals": feeder.n,
                "injections": len(feeder.inj_fr), "edges": len(feeder.src), "controllers": len(feeder.ctl_a),
                "banks": len(feeder.cap_state0), "regulator_units": len(feeder.reg_tap0), "regulator_origin": origin,
                "cases": int(len(valid)), "valid_frac": float(valid.mean()),
                "moved_frac": float((passes[start] > 0).mean()), "unsettled_frac": float(1 - settled[start].mean()),
                "stress_scenarios": len(arrays["stress/valid"]),
                "stress_valid_frac": float(arrays["stress/valid"].mean())}
    except Exception as exc:  # unsupported equipment etc.: recorded, never silently dropped
        return {"network": name, "feeder": stem, "status": "skipped", "split": split,
                "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=3)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", required=True,
                    help="tag=dir[:ood][:tagged][:n=N]  (ood: every feeder in dir goes to the OOD split; tagged: "
                         "feeders are stored as <tag>.<name>, for a directory that repeats names of another; "
                         "n=N: training scenarios per feeder for this directory)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--n-train", type=int, default=96)
    ap.add_argument("--n-eval", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261108)
    ap.add_argument("--limit", type=int, default=0, help="first N feeders per source (smoke runs)")
    ap.add_argument("--synthetic-regulators", type=float, default=0.3,
                    help="share of the feeders without a regulator that get one inserted")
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
        directory, *flags = re.split(r":(?![\\/])", rest)       # not the colon of a Windows drive
        counts = [int(flag[2:]) for flag in flags if flag.startswith("n=")]
        if set(flags) - {"ood", "tagged"} - {f"n={c}" for c in counts}:
            ap.error(f"unknown flag in --source {spec}")
        paths = sorted(Path(directory).glob("*.pkl"))
        paths = paths[: args.limit] if args.limit else paths
        # Leakage: the split follows the feeder's name, so every operating point and every
        # copy of a feeder (the same name in another directory) stays on one side.
        jobs += [(str(p), "ood" if "ood" in flags else split_of(p.stem), tag,
                  f"{tag}.{p.stem}" if "tagged" in flags else p.stem, counts[0] if counts else args.n_train)
                 for p in paths]
    names = [job[3] for job in jobs]
    if len(set(names)) < len(names):
        twice = sorted({n for n in names if names.count(n) > 1})[:3]
        ap.error(f"feeders named in two sources ({', '.join(twice)}): mark one source :tagged")

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if args.add_static:
        with ProcessPoolExecutor(args.workers) as pool:
            done = list(pool.map(add_static, [job[0] for job in jobs], [str(out)] * len(jobs), chunksize=4))
        from collections import Counter
        print(Counter(r["status"] for r in done), [r for r in done if r["status"] == "skipped"][:5])
        return
    records, start = [], time.time()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build_feeder, p, str(out), split, n_train, args.n_eval, args.seed,
                               args.synthetic_regulators, name): tag
                   for p, split, tag, name, n_train in jobs}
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
                "n_eval": args.n_eval, "sources": args.source, "synthetic_regulators": args.synthetic_regulators,
                "feeders": sorted(merged.values(), key=lambda r: r["network"])}
    manifest_path.write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

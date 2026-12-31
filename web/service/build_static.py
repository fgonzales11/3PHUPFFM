"""Write the files the page loads without the model service: for every network its topology
and the result of each preset, and an index with the numbers of the network list. Run
from the repository root:

    PYTHONPATH=model:web model/.venv/bin/python -m service.build_static
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import torch

from threephupffm.model import ThreePhaseUPFFM

from .branches import load_network
from .registry import CHECKPOINT, FEEDERS, PRESETS, ROOT
from .scenario import run
from .topology import build_topology

LISTED = ("buses", "lines", "transformers", "loads", "pv", "loadKw")


def build(out, names, workers=8):
    """The index comes last, so that it never lists a network without files. `workers=0`
    stays in this process."""
    if workers:
        with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            totals = _collect(names, pool.map(_write, [out] * len(names), names, chunksize=4))
    else:
        totals = _collect(names, map(_write, [out] * len(names), names))
    _save(Path(out) / "index.json", totals)


def _collect(names, results):
    totals = {}
    for number, (name, row) in enumerate(zip(names, results), 1):
        totals[name] = row
        if number % 100 == 0 or number == len(names):
            print(f"{number} of {len(names)} networks")
    return totals


def _write(out, name):
    entry, folder = FEEDERS[name], Path(out) / name
    try:
        network = load_network(entry.path)
        topology = build_topology(entry, network)
        files = {key: run(_model(), network, p["load"], p["solar"]) for key, p in PRESETS.items()}
    except Exception as error:
        raise RuntimeError(f"{name}: {error}") from error
    folder.mkdir(parents=True, exist_ok=True)
    for key, content in {"topology": topology, **files}.items():
        _save(folder / f"{key}.json", content)
    return {key: topology["totals"][key] for key in LISTED}


@lru_cache(1)
def _model():
    return ThreePhaseUPFFM.load(CHECKPOINT)[0]


def _save(path, content):
    path.write_text(json.dumps(content, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    build(ROOT / "web" / "public" / "feeders", list(FEEDERS))

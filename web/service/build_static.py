"""Write the files the page loads without the model service: for every feeder its topology
and the result of each preset. Run from the repository root:

    PYTHONPATH=model:web model/.venv/bin/python -m service.build_static
"""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from threephupffm.model import ThreePhaseUPFFM
from threephupffm.smartds import load_smartds, read_network

from .registry import CHECKPOINT, FEEDERS, PRESETS, ROOT
from .scenario import run
from .topology import build_topology


def build(out, names, workers=4):
    with ProcessPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        for name in pool.map(_write, [out] * len(names), names):
            print(name)


def _write(out, name):
    entry, folder = FEEDERS[name], Path(out) / name
    model, feeder = ThreePhaseUPFFM.load(CHECKPOINT)[0], load_smartds(entry.path)
    files = {"topology": build_topology(entry, feeder, read_network(entry.path))}
    files |= {key: run(model, feeder, p["load"], p["solar"]) for key, p in PRESETS.items()}
    folder.mkdir(parents=True, exist_ok=True)
    for key, content in files.items():
        (folder / f"{key}.json").write_text(json.dumps(content, allow_nan=False, separators=(",", ":")))
    return name


if __name__ == "__main__":
    build(ROOT / "web" / "public" / "feeders", list(FEEDERS))

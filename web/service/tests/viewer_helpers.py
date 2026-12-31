"""Cached model, feeders and results shared by the tests."""
from functools import lru_cache

import pytest

from service.branches import load_network
from service.registry import CHECKPOINT, FEEDERS
from service.scenario import run
from service.topology import build_topology
from threephupffm.model import ThreePhaseUPFFM

# The listed networks and some generated ones. `npm run data` runs all 1,034.
_GENERATED = [name for name, entry in FEEDERS.items() if entry.category == "Generated"]
NAMES = [name for name in FEEDERS if name not in _GENERATED] + _GENERATED[::85]
MODEL = ThreePhaseUPFFM.load(CHECKPOINT)[0]


@lru_cache(None)
def network(name):
    return load_network(FEEDERS[name].path)


def feeder(name):
    return network(name).feeder


@lru_cache(None)
def topology(name):
    return build_topology(FEEDERS[name], network(name))


@lru_cache(None)
def result(name, load, solar):
    return run(MODEL, network(name), load, solar)


def same(a, b, tolerance=2e-5):
    """Equal structure, and numbers equal within 2e-5: PyTorch rounds differently with
    the number of threads. Short lines turn that into up to an ampere."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k], 1 if k == "flows" else tolerance) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same(x, y, tolerance) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, abs=tolerance)
    return a == b

"""Cached model, feeders and results shared by the tests."""
from functools import lru_cache

import pytest

from service.registry import CHECKPOINT, FEEDERS
from service.scenario import run
from service.topology import build_topology
from threephupffm.model import ThreePhaseUPFFM
from threephupffm.smartds import load_smartds, read_network

MODEL = ThreePhaseUPFFM.load(CHECKPOINT)[0]


@lru_cache(None)
def feeder(name):
    return load_smartds(FEEDERS[name].path)


@lru_cache(None)
def network(name):
    return read_network(FEEDERS[name].path)


@lru_cache(None)
def topology(name):
    return build_topology(FEEDERS[name], feeder(name), network(name))


@lru_cache(None)
def result(name, load, solar):
    return run(MODEL, feeder(name), load, solar)


def same(a, b):
    """Equal structure, and numbers equal within 2e-5: PyTorch rounds differently with
    the number of threads."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, abs=2e-5)
    return a == b

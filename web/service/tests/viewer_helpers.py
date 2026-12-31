"""Cached model, feeders and results shared by the tests."""
from functools import lru_cache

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

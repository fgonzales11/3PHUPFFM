"""Networks are solved here as 3PHUPFFM does it: with its loader and its exact solver."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from networks.converter import cci_solve, load_smartds
from threephupffm.physics import settle


def solve(net, exponent=0, control=False):
    """Voltage phasors in pu by (bus name, phase).

    ``exponent`` makes the loads depend on their voltage (1: constant current, 2: constant
    impedance), which the converted tables cannot express; ``control`` lets regulators act.
    """
    feeder = load_smartds(net)
    source, powers = feeder.baseline_source, feeder.baseline_powers
    if control:
        result = settle(feeder, powers, source)
        assert result.settled
        voltage = result.voltage
    else:
        voltage, _, solved, _ = cci_solve(feeder, feeder.base_voltage(source), powers)
        assert solved
    if exponent:
        nominal = np.where(net["asymmetric_load"].to_phase > 0, np.sqrt(3), 1)
        assert len(nominal) == len(powers)
        for _ in range(60):
            across = abs(voltage[feeder.inj_fr] - voltage[feeder.inj_to])
            voltage, _, solved, _ = cci_solve(feeder, voltage, powers * (across / nominal) ** exponent)
            assert solved
    buses = feeder.buses
    live = (buses["bus_terminal"] >= 0) & (buses["bus_phase"] > 0)
    return pd.Series(voltage[buses["bus_terminal"][live]], index=pd.MultiIndex.from_arrays(
        [buses["bus_name"][live], buses["bus_phase"][live]]))


@pytest.fixture
def phasors():
    return solve


@pytest.fixture
def sibling():
    """Find a file of another checkout beside this one, also from a worktree, or skip the test."""
    def find(path):
        for folder in Path(__file__).resolve().parents:
            if (folder / path).is_file():
                return folder / path
        pytest.skip(f"{path} not found beside this checkout")
    return find

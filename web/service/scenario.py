"""One load and solar setting as the result JSON of the web viewer (`ScenarioResult` in
src/shared/types.ts): the model's prediction next to the exact solver."""
from __future__ import annotations

import numpy as np
import torch

from threephupffm.inference import predict, predict_settled
from threephupffm.physics import cci_solve, settle


class _Reuse:
    """The model, answering a repeated input from its last run: `predict_settled` starts
    with the input that `predict` has just used."""

    def __init__(self, model):
        self.model, self.batch, self.out = model, None, None

    def eval(self):
        self.model.eval()

    def __call__(self, batch):
        if self.batch is None or not _equal(batch, self.batch):
            self.batch, self.out = batch, self.model(batch)
        return self.out


def _equal(a, b):
    return a.keys() == b.keys() and all(
        torch.equal(a[k], b[k]) if torch.is_tensor(a[k]) else a[k] == b[k] for k in a)


def run(model, network, load, solar):
    feeder, branches, _ = network
    model = _Reuse(model)
    powers = np.where(feeder.inj_is_load, load, solar) * feeder.baseline_powers
    source, terminal = feeder.baseline_source, feeder.buses["bus_terminal"][feeder.buses["bus_phase"] > 0]
    with np.errstate(all="ignore"):             # voltages overflow beyond the load limit
        out = predict(model, feeder, powers, source)
        exact, _, converged, _ = cci_solve(feeder, out["V"], powers)
        if not converged:
            exact, _, converged, _ = cci_solve(feeder, feeder.base_voltage(source), powers)
        controls = _controls(model, feeder, branches, powers, source, terminal, converged)
    result = {"feeder": feeder.name, "load": load, "solar": solar, "pConverge": round(out["p_converge"], 5),
              "converged": bool(converged), "vm": [None] * len(terminal), "exactVm": [None] * len(terminal), "flows": None, **_errors()}
    if converged:
        result.update(vm=_magnitudes(out["V"], terminal), exactVm=_magnitudes(exact, terminal), **_errors(out["V"], exact, terminal),
                      flows={"predicted": branches.flows(out["V"], feeder.saved_state, predicted=True),
                             "exact": branches.flows(exact, feeder.saved_state)})
    return {**result, "controls": controls}


def _controls(model, feeder, branches, powers, source, terminal, converged):
    """Where the regulators and capacitor banks end up. Without a converged exact control
    loop there is nothing to compare with, and nothing is reported."""
    saved = feeder.saved_state
    exact = settle(feeder, powers, source) if converged else None
    if exact is None or not exact.converged:
        return {"taps": [{"before": int(t), "after": None, "exact": None} for t in saved.tap],
                "banks": [{"before": bool(c), "after": None, "exact": None} for c in saved.cap],
                "vm": [None] * len(terminal), "exactVm": [None] * len(terminal), "flows": None, "settled": False, "exactLoop": False, "matchesExact": None, **_errors()}
    out = predict_settled(model, feeder, powers, source)
    settled = bool(out["settled"])
    agrees = settled == exact.settled and bool(out["state"].same(exact.state))
    comparable = settled or exact.settled
    errors = _errors(out["V"], exact.voltage, terminal) if comparable and not out["exact"] else _errors()
    flows = {"predicted": None if out["exact"] else branches.flows(out["V"], out["state"], predicted=True),
             "exact": branches.flows(exact.voltage, exact.state)}
    return {"taps": [{"before": int(a), "after": int(b), "exact": int(c)}
                     for a, b, c in zip(saved.tap, out["state"].tap, exact.state.tap)],
            "banks": [{"before": bool(a), "after": bool(b), "exact": bool(c)}
                      for a, b, c in zip(saved.cap, out["state"].cap, exact.state.cap)],
            "vm": _magnitudes(out["V"], terminal), "exactVm": _magnitudes(exact.voltage, terminal), "flows": flows,
            "settled": settled, "exactLoop": bool(out["exact"]),
            "matchesExact": agrees if comparable else None, **errors}


def _errors(predicted=None, exact=None, terminal=None):
    """Mean and largest error of the voltage magnitude in pu; without voltages, None."""
    if predicted is None:
        return {"errMean": None, "errMax": None}
    live = terminal[terminal >= 0]
    error = np.abs(np.abs(predicted[live]) - np.abs(exact[live]))
    return {"errMean": _number(error.mean(), 8), "errMax": _number(error.max(), 8)}


def _number(value, digits):
    return round(float(value), digits) if np.isfinite(value) else None


def _magnitudes(v, terminal):
    return [None if t < 0 else _number(abs(v[t]), 5) for t in terminal]

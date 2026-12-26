"""3PHUPFFM inference: complex terminal voltages, convergence probability and the state
the discrete controls (regulator taps, switched capacitor banks) settle in."""
from __future__ import annotations

import numpy as np
import torch

from .data import ControlState, collate, node_budget_batches, to_device
from .physics import settle


@torch.no_grad()
def predict_states(model, feeder_samples, device, max_nodes=32000):
    """feeder_samples: list of (Feeder, sample dict). Yields (k, result) with `V` (complex
    terminal voltages at the sample's control state), `p_converge`, `cap_closed_prob` (per
    switched bank: closed once the controls settle) and `tap_move` (per regulator unit:
    tap steps from the sample's state to the settled position)."""
    model.eval()
    pairs = [(k, 0) for k in range(len(feeder_samples))]
    for batch in node_budget_batches([f for f, _ in feeder_samples], pairs, max_nodes):
        samples = [feeder_samples[k][1] for k, _ in batch]
        b = to_device(collate(samples, pad=torch.device(device).type == "mps"), device)
        out = model(b)
        e = torch.complex(out["e_re"], out["e_im"]).cpu().numpy().astype(complex)
        prob = torch.sigmoid(out["conv_logit"]).cpu().numpy()
        closed, move = torch.sigmoid(out["cap_logit"]).cpu().numpy(), out["tap_move"].cpu().numpy()
        node = bank = unit = 0
        for j, (k, _) in enumerate(batch):
            n, banks, units = samples[j]["n"], len(samples[j]["cap_closed"]), len(samples[j]["reg_tap"])
            yield k, {"V": samples[j]["vbase"] + e[node:node + n], "p_converge": float(prob[j]),
                      "cap_closed_prob": closed[bank:bank + banks].astype(float),
                      "tap_move": move[unit:unit + units].astype(float)}
            node, bank, unit = node + n, bank + banks, unit + units


def predict_samples(model, feeder_samples, device, max_nodes=32000):
    """feeder_samples: list of (Feeder, sample dict). Yields (k, V complex[n], p_converge)."""
    for k, out in predict_states(model, feeder_samples, device, max_nodes):
        yield k, out["V"], out["p_converge"]


def predicted_state(feeder, state, out):
    """Control state the model expects the controls to settle in, from `state`."""
    tap = np.clip(state.tap + np.rint(out["tap_move"]).astype(np.int64), feeder.reg_min, feeder.reg_max)
    return ControlState(tap, out["cap_closed_prob"] > 0.5)


def predict(model, feeder, powers, source, device="cpu", state=None):
    """Single scenario on a prepared feeder. powers: per injection circuit, pu of sn_mva,
    positive = demand (volt-var inverters: available P, their Q
    follows the control curve); source: source terminal voltages (pu); state: regulator
    taps and capacitor bank states (`ControlState`; default: as saved in the network).
    Returns `V` (complex terminal voltages with the controls held at `state`), `p_converge`,
    `state`, `cap_closed_prob` and `tap_move` (the settled state the model expects, see
    `predict_states`), and `holds`: True when no regulator or bank would act at `V`
    (the exact control rules), i.e. `state` is where the controls rest."""
    state = feeder.saved_state if state is None else state
    sample = feeder.make_sample(powers, source, state=state)
    _, out = next(predict_states(model, [(feeder, sample)], device))
    return {**out, "state": state, "holds": feeder.control_step(out["V"], state).same(state)}


def predict_settled(model, feeder, powers, source, device="cpu", state=None, max_passes=60, min_converge=0.5):
    """Voltages after the regulators and capacitor banks have acted, from start `state`
    (default: as saved). The controls' exact rules are checked on the predicted voltages:
    if they do not hold, the state jumps once to the settled state the model predicts, and
    from then on moves as the rules say (one step per pass) until they hold.
    Returns the last `predict` result plus `passes` (state changes), `settled` (the
    rules hold at the returned state; False on a cycle or after `max_passes`) and `exact`.

    A prediction with `p_converge` below `min_converge` is not acted on: the voltage error
    there can exceed a tap step. The exact control loop (`physics.settle`) then runs from
    the start state, and `V`, `state`, `holds`, `passes` and `settled` are its result
    (`exact` is True; `settled` is False when its power flow does not converge).
    `min_converge=0` always follows the model."""
    start = state = feeder.saved_state if state is None else state
    seen, jumped = {state.key()}, False
    for passes in range(max_passes + 1):
        out = predict(model, feeder, powers, source, device, state)
        if out["p_converge"] < min_converge:
            exact = settle(feeder, powers, source, start, max_passes)
            return {**out, "V": exact.voltage, "state": exact.state, "holds": exact.settled,
                    "passes": exact.passes, "settled": exact.settled, "exact": True}
        out.update(passes=passes, settled=out["holds"], exact=False)
        if out["holds"] or passes == max_passes:
            return out
        following = feeder.control_step(out["V"], state)
        if not jumped:
            jumped, guess = True, predicted_state(feeder, state, out)
            if guess.key() not in seen:
                following = guess
        if following.key() in seen:
            return out
        seen.add(following.key())
        state = following

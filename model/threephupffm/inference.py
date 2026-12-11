"""3PHUPFFM inference: complex terminal voltages + convergence probability."""
from __future__ import annotations

import numpy as np
import torch

from .data import collate, node_budget_batches, to_device


@torch.no_grad()
def predict_samples(model, feeder_samples, device, max_nodes=32000):
    """feeder_samples: list of (Feeder, sample dict). Yields (k, V complex[n], p_converge)."""
    model.eval()
    pairs = [(k, 0) for k in range(len(feeder_samples))]
    for batch in node_budget_batches([f for f, _ in feeder_samples], pairs, max_nodes):
        samples = [feeder_samples[k][1] for k, _ in batch]
        b = to_device(collate(samples, pad=torch.device(device).type == "mps"), device)
        out = model(b)
        e = torch.complex(out["e_re"], out["e_im"]).cpu().numpy().astype(complex)
        prob = torch.sigmoid(out["conv_logit"]).cpu().numpy()
        offset = 0
        for j, (k, _) in enumerate(batch):
            n = samples[j]["n"]
            yield k, samples[j]["vbase"] + e[offset:offset + n], float(prob[j])
            offset += n


def predict(model, feeder, powers, source, device="cpu"):
    """Single scenario on a prepared feeder. powers: per injection circuit, pu of sn_mva,
    positive = demand (volt-var inverters: available P, their Q
    follows the control curve); source: source terminal voltages (pu).
    Returns {"V": complex terminal voltages, "p_converge": float}."""
    sample = feeder.make_sample(powers, source)
    _, v, p = next(predict_samples(model, [(feeder, sample)], device))
    return {"V": v, "p_converge": p}

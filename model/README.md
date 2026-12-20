# 3PHUPFFM — a foundation model for unbalanced three-phase power flow

3PHUPFFM applies the GridSFM recipe (white paper, May 2026) to **distribution feeders**:
one set of weights, pretrained across ~1,000+ feeders, that predicts the
unbalanced AC power-flow solution (complex voltage on every phase,
neutral and internal terminal) of a compatible feeder with its volt-var inverters on their Q(V)
curves, and flags scenarios on which the power flow does not converge.

## 3PHUPFFM

| GridSFM (transmission AC-OPF) | 3PHUPFFM (distribution AC power flow) |
|---|---|
| Hetero graph: bus / branch / cycle nodes | Terminal graph: one node per energized conductor terminal (A, B, C, N, internal); edges = off-diagonal entries of the phase-terminal admittance matrix (mutual coupling, transformer windings and switches included) |
| DC-OPF prior + learned correction | Two current-injection (CCI) iterations from no-load (two sparse solves with the cached LU), Aitken-extrapolated along the second step with the contraction rate from the two KCL residuals (no extra solve), + learned correction in each terminal's local phasor frame, scaled per scenario by the base's KCL residual. Same solve count as two CCI iterations |
| Hodge / Laplacian positional encoding | Hop depth from source + random-walk return probabilities (sign-free) |
| `LinearSelfAttention` + signed-incidence conv + MLP blocks | Same block recipe: GridSFM's linear attention (evaluated per graph on a padded layout, same weights and math, 3.8× faster on feeder batches) + edge-conditioned message passing + MLP |
| π-model flows from predicted bus state; physics losses | KCL residual of the predicted voltages through the exact admittance matrix, constant-PQ circuits and a differentiable volt-var law (gang-worst voltage → Q(V) curve → apparent-power saturation, mlpf's `VoltVarSparsePhysics`) as a self-supervised loss |
| Feasibility head; synthetic infeasible cases | Convergence head (does the exact controlled CCI power flow converge?), trained on natural failures plus synthetic load-stress scenarios bracketing each feeder's loadability limit |
| IPOPT warm start | Exact CCI solver warm-started from the prediction |
| Fine-tune to new grids | Few-shot fine-tuning on out-of-distribution feeders |

## Inference

Follow the [notebook setup](../README.md#run-the-notebook) or install the
package with `python -m pip install .` from the repository root.

```python
from threephupffm.inference import predict
from threephupffm.model import ThreePhaseUPFFM
from threephupffm.smartds import load_smartds

feeder = load_smartds("networks/examples/p3rhs1_1247--p3rdt1205.pkl")
model, _ = ThreePhaseUPFFM.load("model/checkpoints/3phupffm.pt")
out = predict(model, feeder, feeder.baseline_powers, feeder.baseline_source)

voltage = out["V"]                    # complex terminal voltage in pu
probability = out["p_converge"]        # estimated solver convergence probability
bus_terminals = feeder.buses["bus_terminal"]  # -1 marks de-energized bus phases
```

The same checkpoint is published on Hugging Face at
[thtank/3PHUPFFM](https://huggingface.co/thtank/3PHUPFFM). To load it from the
Hub instead of the local file, install `huggingface_hub` and run:

```python
from huggingface_hub import hf_hub_download

model, _ = ThreePhaseUPFFM.load(hf_hub_download("thtank/3PHUPFFM", "3phupffm.pt"))
```

Injection powers are per circuit in pu with positive values for demand. For
controlled inverters the active-power input is available generation and the
reactive power follows the saved Q(V) curve.

The corpus builder can generate new labels from a directory of compatible
pickles. Use a separate output directory for each new corpus.

```bash
python -m threephupffm.corpus --source smartds=networks/examples:ood --out corpus
```

## Original evaluation (v0.2, 2.35M parameters)

**Training run:** 20 epochs × 1,000 steps of ≤32k terminals each, on an Apple M5 Pro
(MPS), in 5.0 h. Peak LR was 3e-4 on a cosine schedule. Validation (unseen feeders) kept
improving until epoch 17 and was flat for the last two epochs, so the release uses the
epoch-17 weights. A balanced convergence-head calibration follows (300 steps, backbone
frozen). The figures below describe the original labeled evaluation corpus.

**Accuracy at equal solve count.** Vm MAE in pu on energized phase terminals. Each
entry is the mean over feeders with a 95% bootstrap CI over feeders. cci2 and cci2+Aitken
cost two sparse solves, the same as the model's input. cci3 costs one solve more.

| set | cci2 | cci2 + Aitken | cci3 (+1 solve) | **3PHUPFFM** |
|---|---|---|---|---|
| In-distribution, 972 train feeders, new scenarios | 2.4e-5 | 7.4e-6 | 8.8e-6 | **3.2e-6** [8e-7, 7e-6] |
| Unseen feeders, 121 test feeders | 2.2e-5 | 5.0e-6 | 6.3e-6 | **2.9e-6** [1.0e-6, 5.4e-6] |
| OOD SmartDS, 11 feeders, zero-shot | **1.1e-4** | 1.8e-4 | 3.0e-5 | 1.9e-4 [2e-5, 4.2e-4] |
| OOD SmartDS, 96-shot fine-tuning | 1.1e-4 | 1.8e-4 | — | 1.1e-4 [1.3e-5, 2.7e-4] |

Paired per-feeder comparison of Vm MAE (geometric mean of the ratio, bootstrap CI):

| set | model beats cci2 on | model beats cci2+Aitken on | model / cci2 | model / cci2+Aitken | model beats cci3 on |
|---|---|---|---|---|---|
| In-distribution | 97% of feeders | 96% | 0.09 | 0.13 [0.12, 0.14] | 10% |
| Unseen feeders | 96% | 93% | 0.12 | 0.17 [0.14, 0.20] | 12% |
| OOD SmartDS (zero-shot) | 55% | 91% | 0.70 | 0.71 [0.59, 0.84] | 0% |

* **Beats two CCI iterations at the same cost on unseen feeders.** Its error is 8×
  smaller than cci2 per feeder (geometric mean) and 6× smaller than cci2 with the free
  Aitken step. It is better on 96% and 93% of feeders. Worst-case error and KCL mismatch
  are also lower: Vm max 7.3e-5 vs 1.5e-4 for Aitken, KCL max 5.2e-5 vs 2.6e-4.
* **Not a substitute for a third iteration on typical feeders.** cci3 is more accurate on
  88% of unseen feeders. The model's mean, Vm max and KCL max still beat cci3, because it
  is much better on the hard (slowly contracting) feeders that dominate those numbers.
* **OOD (SmartDS).** Per feeder, the model improves on its base on 10 of 11 feeders. But
  on two feeders (p3rdt999, p3rdt1194) the Aitken extrapolation overshoots to about 2×
  cci2's error, and the model inherits it. So the zero-shot mean is worse than plain cci2.
  96-shot fine-tuning brings it level with cci2 (1.13e-4 vs 1.07e-4). A residual guard
  (keep the extrapolation only if it lowers the KCL residual, no extra solve) fixes the
  base: on SmartDS it lowers the Aitken base's mean error from 1.4e-4 to 9.5e-5, beating
  cci2 on 82% of feeders. The model has to be retrained on that base (next steps).
* **Heavy loading (stress scenarios, never used for voltage training).** On unseen
  feeders the model is better than cci2 on 83% of feeders: Vm MAE 1.2e-3 vs 2.1e-3, and
  Vm max 6.5e-3 vs 3.7e-2.
* **Warm start.** Exact CCI to 1e-8, counting the solves spent reaching each start, takes
  5.72 solves cold and 5.73 via cci2 on unseen feeders. Via the model it takes 4.65, one
  solve fewer. On SmartDS: 11.4 → 11.05.
* **Throughput.** Building the base (two solves plus features) takes 0.7 ms per scenario on
  the CPU. The model takes 5.8 ms per scenario batched on MPS. The exact volt-var CCI solve
  takes 1.3 ms. As in v1, the model does not out-run a cached-LU solver on feeders this
  size. Its value is accuracy at a fixed solve budget, one model for every feeder, and a
  differentiable surrogate.

**Convergence head.** It is evaluated on natural failures and on synthetic load-stress
scenarios of unseen feeders. The baseline is one hand feature, the KCL residual left after
two CCI steps.

| set | non-convergent | ROC-AUC head | ROC-AUC baseline | balanced accuracy | recall non-conv / conv |
|---|---|---|---|---|---|
| Natural, train feeders (new scenarios) | 54 / 15,552 | 0.987 | 0.525 | 0.88 | 0.76 / 0.999 |
| Natural, unseen feeders | 20 / 1,936 | **0.932** | 0.837 | 0.90 | 0.80 / 0.997 |
| Natural, SmartDS | 0 / 704 | — | — | 1.00 (no false alarms) | — / 1.000 |
| Load stress, unseen feeders | 1,263 / 2,705 | 0.997 | 0.992 | 0.98 | 0.997 / 0.970 |
| Load stress, SmartDS | 139 / 264 | **0.963** | 0.911 | 0.88 | 0.78 / 0.976 |

The synthetic stress set covers 940 training feeders, where natural failures occur in only
18. With it, the head now generalizes to unseen feeders. v1 had AUC 0.76 against a 0.78
baseline, recall 50% and 35% false alarms on SmartDS. v0.2 has AUC 0.93 against 0.84,
recall 80% and no false alarms. On stress scenarios the residual baseline is already
near-perfect, so the head's advantage shows on natural failures and on the new network
source.

### Experiment summary
- **Data:** 1,209 distribution feeders, volt-var-controlled labels, 93k operating-domain plus 22k
  stress training scenarios. Split by feeder: 972 train / 116 val / 121 test. SmartDS is a
  held-out source.
- **Baselines:** no-load; one CCI step; two CCI steps (cci2); cci2 + Aitken (the model's
  base); three CCI steps; for convergence, the base's KCL residual.
- **Leakage audit:**
  - Splits are by feeder.
  - Feature normalization is fit on training-feeder operating-domain scenarios only.
  - In-distribution test scenarios use an independent seed.
  - Val feeders were used for early stopping only.
  - The Aitken estimator (max-norm residual ratio) was chosen on training feeders.
  - Test and SmartDS feeders were used only in the final evaluation.
  - The residual-guard numbers above are a post-hoc analysis, not part of the release.


## Limitations

* **Volt-var only.** Regulator taps, LDC and capacitor switching are held at their saved
  states. The loader supports Q(V)-curve controllers on `asymmetric_sgen`.
* **Constant-PQ only.** ZIP loads and PV generators are rejected at corpus build time.
* **Fixed topology per feeder.** No switching or reconfiguration perturbations yet. The
  topology axis comes only from feeder diversity.
* **Needs the feeder's sparse LU.** The base costs two sparse solves per scenario, the same
  as two CCI iterations. GridSFM's DC prior has the same structure.
* **"Non-convergent" means the solver failed.** It is not a proof that no power-flow
  solution exists.

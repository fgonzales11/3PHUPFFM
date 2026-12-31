# 3PHUPFFM — a foundation model for unbalanced three-phase power flow

3PHUPFFM applies the GridSFM recipe (white paper, May 2026) to **distribution feeders**:
one set of weights, pretrained across ~1,000+ feeders, that predicts the
unbalanced AC power-flow solution (complex voltage on every phase,
neutral and internal terminal) of a compatible feeder with its volt-var inverters on their Q(V)
curves, and flags scenarios on which the power flow does not converge. From v0.3 it also
predicts where voltage regulators and switched capacitor banks settle.

## 3PHUPFFM

| GridSFM (transmission AC-OPF) | 3PHUPFFM (distribution AC power flow) |
|---|---|
| Hetero graph: bus / branch / cycle nodes | Terminal graph: one node per energized conductor terminal (A, B, C, N, internal); edges = off-diagonal entries of the phase-terminal admittance matrix (mutual coupling, transformer windings and switches included) |
| DC-OPF prior + learned correction | Two current-injection (CCI) iterations from no-load (two sparse solves with the cached LU), Aitken-extrapolated along the second step with the contraction rate from the two KCL residuals (no extra solve), + learned correction in each terminal's local phasor frame, scaled per scenario by the base's KCL residual. Same solve count as two CCI iterations |
| Hodge / Laplacian positional encoding | Hop depth from source + random-walk return probabilities (sign-free) |
| `LinearSelfAttention` + signed-incidence conv + MLP blocks | Same block recipe: GridSFM's linear attention (evaluated per graph on a padded layout, same weights and math, 3.8× faster on feeder batches) + edge-conditioned message passing + MLP |
| π-model flows from predicted bus state; physics losses | KCL residual of the predicted voltages through the exact admittance matrix, constant-PQ circuits and a differentiable volt-var law (gang-worst voltage → Q(V) curve → apparent-power saturation, mlpf's `VoltVarSparsePhysics`) as a self-supervised loss |
| Feasibility head; synthetic infeasible cases | Convergence head (does the exact controlled CCI power flow converge?), trained on natural failures plus synthetic load-stress scenarios bracketing each feeder's loadability limit. From v0.4 it also sees how fast the iteration contracts |
| Discrete controls relaxed or fixed | Tap positions and capacitor states are inputs. A state changes the admittance matrix only at the controlled terminals, so the saved-state LU is reused with an exact low-rank correction. The settled state starts from the control loop run on the linear network: every controller applies its rule once per pass and the voltages follow with the injected currents held, which needs no power-flow solve. Two heads can correct where that loop rests (a closed/open logit per switched bank; one step down, none or one step up per regulator unit). They are released at zero, because training them did not improve on the loop |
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

The [v0.4.0rc2 release candidate](#evaluation-v040rc2-239m-parameters) is loaded the same way from
`model/checkpoints/3phupffm-v0.4.0rc2.pt`.

The v0.3 checkpoint is published on Hugging Face at
[thtank/3PHUPFFM](https://huggingface.co/thtank/3PHUPFFM). To load it from the
Hub instead of the local file, install `huggingface_hub` and run:

```python
from huggingface_hub import hf_hub_download

model, _ = ThreePhaseUPFFM.load(hf_hub_download("thtank/3PHUPFFM", "3phupffm.pt"))
```

Injection powers are per circuit in pu with positive values for demand. For
controlled inverters the active-power input is available generation and the
reactive power follows the saved Q(V) curve.

### Regulators and capacitor banks

`predict` holds regulator taps and capacitor banks at a given control state, by
default the saved one. `predict_settled` lets them act:

```python
from threephupffm.data import ControlState
from threephupffm.inference import predict_settled

out = predict(model, feeder, powers, source)           # at feeder.saved_state
out["holds"]             # True if every regulator and bank rule is satisfied at out["V"]
out["cap_closed_prob"]   # per switched bank: probability that it settles closed
out["tap_move"]          # per regulator unit: predicted tap move to its settled position

start = ControlState(tap=feeder.reg_tap0 + 2, cap=~feeder.cap_state0)   # any other state
settled = predict_settled(model, feeder, powers, source, state=start)
settled["V"], settled["state"]        # voltages and control state after the controls acted
settled["passes"], settled["settled"]  # state changes made; whether the rules hold at the end
settled["exact"]                       # True if the exact loop took over (low p_converge)
```

The rules are those of the reference controllers, without time delays:

* A switched bank measures the mean voltage magnitude on its bus phases. It closes at or
  below `v_threshold_on` and opens at or above `v_threshold_off`.
* A regulator unit steps one tap up when its tap-side voltage is below the band and one
  tap down when it is above, within its tap limits. In gang mode the lowest and highest
  phase voltages decide and all phases move together. A locked regulator holds while
  active power flows the locked-out way.

`predict_settled` checks these rules on the predicted voltages. If they do not hold, it
jumps once to the predicted state and then moves as the rules say, one step per
pass, until they hold. `threephupffm.physics.settle` is the exact loop: a converged power
flow between single control steps.

A prediction whose convergence probability is below `min_converge` (default 0.5) is not
acted on, because the voltage error at such an operating point can exceed a tap step.
`predict_settled` then returns the exact loop's result from the start state and sets
`exact`. With `min_converge=0` it always follows the model.

The predicted state comes from `Feeder.rule_settle`, which runs the same control loop on
the linear network: the base voltage gives the injected currents, these are held, and the
voltage at any other control state then follows from the cached factorization with a small
dense correction (0.1 ms per case, no sparse solve). The model has two heads that can
correct the state where that loop rests. In the released weights both are zero, so the
predicted state is the loop's: the trained heads did not beat the loop on unseen feeders
and were worse on the held-out ones ([evaluation](#evaluation-v03-239m-parameters)).
Checkpoints from before v0.3 load as well and return the loop's state in the same way.

The corpus builder can generate new labels from a directory of compatible
pickles. Use a separate output directory for each new corpus.

```bash
python -m threephupffm.corpus --source smartds=networks/examples:ood --out corpus
```

Each `--source` is `tag=directory` with optional flags: `:ood` marks a held-out source,
`:tagged` stores its feeders as `<tag>.<name>` so that a second source can repeat feeder
names (a name is always in one split), and `:n=N` sets its training scenarios per feeder.
`--synthetic-regulators` is the share of regulator-free feeders that get a regulator on a
trunk section (default 0.3).

## Synthetic feeders for other voltage systems

The SMART-DS feeders are 12.47 kV, 60 Hz and four-wire. `threephupffm.synthetic` generates
training feeders for 31 primary systems (2.4 to 34.5 kV; three-wire such as `11000`, four-wire
such as `12470Y/7200`), 9 service systems (100/200 to 347/600 V) and 50 and 60 Hz:

```bash
python -m threephupffm.synthetic --out networks/synthetic
python -m threephupffm.corpus --source smartds=networks/smartds --source synthetic=networks/synthetic --out corpus
```

By default it writes 10 feeders for each of 102 combinations that occur together in some
region (`REGIONS` in the module; general knowledge of regional practice, not a survey).
`--per-combination` sets the number, and `--all-combinations` crosses every primary, service
and frequency instead (558 combinations). A feeder is determined by its name, which also
sets its split. `index.csv` lists the system, size and voltage range of every feeder; join
it with the corpus manifest on `network` to report results by voltage or frequency.

Two sets are included, 1,020 feeders each and with the same names:

* [networks/synthetic_v06](../networks/synthetic_v06) is what the generator writes now. Every
  customer has a service line of its own from the transformer. The feeder viewer shows this set.
* [networks/synthetic_v05](../networks/synthetic_v05) is the set used to train and test
  v0.4.0rc2. Behind most transformers its customers are chained: 52% of the loads are fed through
  the bus of another customer, and some loads of several hundred kVA are on a single phase. The
  results below are for this set. Its first training round used an earlier version of these
  feeders without regulated distribution transformers.

* **Staging, after GridSFM's data pipeline.** A raw grid, then the smallest step on a fixed
  relaxation ladder (less load, shorter lines) with which a strict cold solve succeeds, then
  scenarios. GridSFM starts from OpenStreetMap transmission grids; here the feeder itself is
  synthesised, the check is the exact unbalanced power flow with controls at rest and all
  phase voltages within 0.90 to 1.10 pu, and the scenarios come from the corpus builder.
  The step used is recorded as `relaxation`. No GridSFM code is included.
* **Frequency.** Line matrices follow from conductor geometry (Carson, Kron, Maxwell) at the
  feeder's frequency. Setting `f_hz` on an existing network with matrix line types does not
  change its impedances.
* **Structure.** Split-phase services: small single-phase transformers on one- or two-phase
  laterals. Four-wire primaries with other services: a mix of single- and three-phase units.
  Three-wire primaries: three-phase stations (Dyn11 at 50 Hz, Dyn1 at 60 Hz) with long
  low-voltage lines, partly with an explicit neutral conductor (TN-C-S or TT).
* **Customers.** Each has a bus of its own at the end of its own service line from the
  transformer, with its load and any PV. No customer is fed through another. Some transformers
  serve a single aggregated load. On a three-phase service, loads above 20 kVA use all three
  phases.
* **Regulated distribution transformers.** Half of the feeders with three-phase stations have
  some with an on-load tap changer on the low-voltage side (±4 × 2.5%, at most 12 per feeder).
* **Substation.** Half of the feeders have an HV/MV transformer with an on-load tap changer.
  Three-wire primaries are earthed solidly, through a resistance, through a coil, or not.
* **Not covered.** Meshed operation, single-wire earth return, line-drop compensation, delta
  services, and calibration against measured networks: sizes, loadings and conductor data
  are typical values.

## Import SMART-DS feeders from OpenDSS

`threephupffm.opendss` converts [SMART-DS](https://www.nrel.gov/grid/smart-ds) distribution
feeders from their OpenDSS files. It reads a folder or a zip archive directly and does not
need OpenDSS:

```bash
python -m threephupffm.opendss SFO.zip --out networks/sfo
```

`--list` names a text file with the feeder folders to convert. `index.csv` lists the size,
voltage range and, for a feeder that was rejected, the reason. Equipment the reader does not
know is an error, never left out.

* **Checked against OpenDSS.** 119 of 120 sampled feeders were compared (five of them are
  now rejected, see below) with OpenDSS solving the original files at the same tap and capacitor states: the largest
  difference in voltage magnitude is 1.3e-4 pu over 512,693 terminals. In both, three-phase
  switches use their line code (OpenDSS otherwise gives a `switch=y` line 1 mΩ).
* **Two-wire delta service loads** are connected between the two 120 V legs. OpenDSS reads
  the notation in these files as an open delta to ground. The comparison uses the first
  reading on both sides.
* **Rejected.** Feeders with ungrounded delta secondaries: their voltage reference is so weak
  that rounding noise reaches the solver's tolerance, and solvable cases would be labelled as
  failures. Single-phase two-winding transformers are not supported.

## Evaluation (v0.4.0rc2, 2.39M parameters)

A release candidate: `model/checkpoints/3phupffm-v0.4.0rc2.pt`. The v0.3 weights remain in
`3phupffm.pt`.

**What changed.** The architecture of the voltage part is that of v0.3. The training data now
include 1,020 [synthetic feeders](#synthetic-feeders-for-other-voltage-systems) for other
voltage systems, and the convergence head receives a new input, the contraction signal: how
fast the steps of the current-injection iteration shrink. It costs one sparse solve more per
case. Checkpoints without it load and behave as before.

**Training.** Continued from the v0.3 weights in two rounds on the training feeders of the
added set (3,031) and of the synthetic set. The second had 4,000 steps of ≤20k terminals
(peak LR 1e-4, averaged weights, best validation at step 2,400) for the voltages only, on a
Radeon 890M. The convergence head was then trained alone on normal and load-stress cases of
700 added and 828 synthetic feeders. Of three variants, the one that uses only the
contraction signal transferred best from one source to the other and was kept. SMART-DS
feeders were not used for training or selection.

**Voltages.** Vm MAE in pu, mean over feeders with a 95% bootstrap CI over feeders.

| set | feeders | cci2 | cci2 + Aitken | cci3 (+1 solve) | v0.3 | **v0.4.0rc2** |
|---|---|---|---|---|---|---|
| Unseen feeders, added set | 404 | 2.2e-5 | 1.3e-5 | 2.1e-6 | 8.8e-7 | **8.0e-7** [6.4e-7, 1.0e-6] |
| Unseen synthetic feeders | 100 | 2.3e-4 | 3.4e-4 | **5.4e-5** | 5.6e-4 | 7.0e-5 [4.9e-5, 9.4e-5] |
| SMART-DS, bundled feeders | 11 | 1.1e-4 | 1.7e-4 | **3.1e-5** | 4.0e-4 | 1.3e-4 [1.8e-5, 2.9e-4] |
| SMART-DS SFO, five regions | 119 | 2.0e-4 | 1.3e-4 | 7.3e-5 | 1.5e-4 | **3.4e-5** [1.0e-5, 7.8e-5] |
| SMART-DS SFO, other regions | 50 | 2.5e-4 | 1.4e-4 | 9.3e-5 | 1.8e-4 | **6.2e-5** [2.1e-5, 1.3e-4] |

* **Lower error than v0.3 on every set.** On the added set the mean is 9% lower (paired
  bootstrap: 4% to 14%), and the error is lower on 66% of the feeders. On the other sets it is
  3 to 8 times lower.
* **The bundled SMART-DS feeders stay hard.** Plain cci2 has a slightly lower mean there.
  Most of the error comes from two large feeders, p3rdt1194 and p3rdt999.
* **SFO feeders** are converted from the original files as described above. The bundled ones
  carry a much higher load than their originals.

**Convergence under load stress.** The stress cases are new: along each direction, loads are
scaled to 0.4 to 3 times the feeder's limit, half of them beyond it, also at other control
states.

| set | non-convergent | ROC-AUC, KCL residual | ROC-AUC, v0.3 → rc2 | balanced accuracy, v0.3 → rc2 | recall non-conv, v0.3 → rc2 | recall conv, v0.3 → rc2 |
|---|---|---|---|---|---|---|
| Unseen feeders, added set | 4,708 / 9,451 | 0.915 | 0.999 → 1.000 | 0.955 → **0.982** | 0.999 → 0.997 | 0.911 → 0.966 |
| Unseen synthetic feeders | 1,200 / 2,400 | 0.883 | 0.936 → 0.996 | 0.770 → **0.978** | 0.953 → 0.962 | 0.588 → 0.995 |
| SMART-DS, bundled feeders | 132 / 264 | 0.842 | 0.972 → 0.998 | 0.837 → **0.981** | 0.992 → 0.985 | 0.682 → 0.977 |
| SMART-DS SFO, five regions | 1,425 / 2,849 | 0.874 | 0.954 → 0.995 | 0.864 → **0.967** | 0.904 → 0.940 | 0.824 → 0.994 |
| SMART-DS SFO, other regions | 597 / 1,193 | 0.873 | 0.940 → 0.991 | 0.849 → **0.952** | 0.856 → 0.908 | 0.842 → 0.997 |

* **Far fewer false alarms.** On SMART-DS feeders 0.3% to 2.3% of the solvable stress cases
  are flagged, against 16% to 32% with v0.3.
* **Missed failures remain**, 6% and 9% on the SFO feeders. On the added set and the bundled
  SMART-DS feeders slightly more are missed than with v0.3.

**How independent these sets are.**
* Splits are by feeder name, as in v0.3. The results of the first training round on the added,
  synthetic and bundled SMART-DS test feeders were known when the second was designed. It was
  tuned on validation feeders only.
* The SFO feeders played no part in building this version.
* A variant that also trained on SFO feeders was lower on SFO (3.1e-5 on the five regions) but
  worse on the added set, and was not chosen.
* Not evaluated again: the v0.2 corpus, the IEEE feeders, few-shot fine-tuning and the
  settled control state. The control heads are zero, as in v0.3.

## Evaluation (v0.3, 2.39M parameters)

**Corpus.** 5,057 feeders with voltage labels at given control states and with the state
in which the exact control loop settles:

* the 1,209 feeders of the v0.2 corpus in the same split (972 train / 116 val / 121 test);
* an added set of 3,835 feeders (3,031 / 400 / 404), of which 562 have regulators at
  their real positions;
* 13 held-out SMART-DS and IEEE feeders (v0.2: 11), among them two variants of the
  IEEE 9500-node feeder.

A feeder name is in one split only. Regulators are reported by origin: real, real with a
standard tap range added (the saved range was 0), or inserted on a trunk section of 30% of
the regulator-free feeders.

**Training run.** Initialised from the v0.2 weights, with the new inputs and heads at
zero. 20 epochs × 1,000 steps of ≤32k terminals each on an Apple M5 Pro (MPS), in 4.6 h,
with peak LR 3e-4 on a cosine schedule. Validation Vm MAE (516 unseen feeders) fell from
2.4e-6 after the first epoch to 1.1e-6 in the last, whose weights are released. The
convergence head was calibrated as in v0.2. The control heads were trained and then set to
zero for the release (see "Settled control state").

**Targets.** They were fixed before training.

| target | result | met |
|---|---|---|
| Unseen feeders, saved state: Vm MAE no worse than v0.2 (overlapping CIs) | 2.14e-6 [8.3e-7, 3.7e-6] against 2.25e-6 [7.7e-7, 4.2e-6] | yes |
| Unseen feeders, other control states: better than cci2 + Aitken on at least 90% of feeders | 91.5% (original set), 99.2% (added set); 76.9% on the held-out feeders | yes on the test splits |
| Settled state: whole state right more often than the rules applied once to the base, CIs apart, on real and inserted regulators | test splits: yes, by the linearised loop and not by the trained heads; the 4 held-out feeders with real regulators: 0.76 [0.67, 0.87] against 0.57 [0.47, 0.67], too few feeders to call | on the test splits |
| `predict_settled` ends in a state where the exact rules hold in at least 95% of cases | 100%, 99.9%, 100% | yes |

**Voltages at a given control state.** Vm MAE in pu on energized phase terminals, mean
over feeders, with a 95% bootstrap CI over feeders for v0.3. "v0.2 weights" is the v0.2
checkpoint on the same feeders, scenarios and control states. The methods cost two sparse
solves, except cci3 (three).

| set | feeders | cci2 | cci2 + Aitken | cci3 (+1 solve) | v0.2 weights | **v0.3** |
|---|---|---|---|---|---|---|
| Train feeders, new scenarios | 300 | 2.8e-5 | 1.5e-5 | 3.6e-6 | 3.1e-6 | **1.3e-6** [8.3e-7, 1.8e-6] |
| Unseen feeders, original set | 121 | 2.3e-5 | 5.2e-6 | 6.1e-6 | **2.7e-6** | **2.7e-6** [9.9e-7, 4.9e-6] |
| Unseen feeders, added set | 404 | 2.2e-5 | 1.3e-5 | 2.1e-6 | 3.0e-6 | **8.8e-7** [6.8e-7, 1.2e-6] |
| Held-out SMART-DS and IEEE, zero-shot | 13 | 1.6e-4 | 2.8e-4 | **4.7e-5** | 3.1e-4 | 4.9e-4 [9.2e-5, 1.1e-3] |
| Load stress, unseen feeders (original set) | 121 | 2.3e-3 | 1.8e-3 | 1.1e-3 | 1.3e-3 | **1.1e-3** [7.7e-4, 1.4e-3] |
| Load stress, held-out | 13 | 9.5e-3 | 6.6e-3 | **5.4e-3** | 1.3e-2 | 2.7e-2 [1.1e-2, 5.0e-2] |

Paired per-feeder comparison (difference of Vm MAE with a bootstrap CI; share of feeders
on which v0.3 has the lower error):

| set | v0.3 − v0.2 | v0.3 beats v0.2 on | beats cci2 on | beats cci2 + Aitken on | beats cci3 on |
|---|---|---|---|---|---|
| Train feeders, new scenarios | −1.9e-6 [−2.4e-6, −1.4e-6] | 86% | 99% | 99% | 64% |
| Unseen feeders, original set | +2.3e-9 [−1.1e-6, +8.6e-7] | 33% | 95% | 89% | 9% |
| Unseen feeders, added set | −2.1e-6 [−2.7e-6, −1.5e-6] | 98% | 99% | 98% | 63% |
| Held-out SMART-DS and IEEE, zero-shot | +1.9e-4 [−3.2e-6, +5.3e-4] | 46% | 46% | 77% | 0% |
| Load stress, unseen feeders (original set) | −2.9e-4 [−4.6e-4, −1.4e-4] | 54% | 93% | 89% | 41% |
| Load stress, held-out | +1.4e-2 [+6.0e-3, +2.4e-2] | 15% | 38% | 15% | 15% |

* **Better where the training data grew.** On train feeders and on unseen feeders of the
  added set the error is 2.5 to 3.4 times lower than with the v0.2 weights, and lower than
  a third CCI iteration on 63% to 64% of feeders. The added set's training feeders are new in
  v0.3, so this is the effect of more feeders of that kind.
* **No clear difference on unseen feeders of the original set.** The means are equal. The
  v0.2 weights are lower on two thirds of these feeders, by a small margin.
* **Other control states cost no accuracy.** Unseen feeders, original set: 2.1e-6 at the
  saved state and 3.1e-6 at other states (cci2 + Aitken: 4.8e-6 and 6.5e-6).
* **Worse on the held-out feeders.** Both versions are less accurate there than plain
  cci2. The zero-shot difference between them is not clear (the CI includes zero) and
  comes from two feeders: p3rdt1194 (3.5e-3 against 1.5e-3) and IEEE 9500 (1.3e-3 against
  8.4e-4). Under load stress v0.3 is clearly worse than v0.2 and than its own base.
* **Few-shot fine-tuning** on the held-out feeders: 4.9e-4 at 0 shots, 1.7e-4 at 8 and
  1.5e-4 [3.4e-5, 2.9e-4] at 96, level with cci2 (1.6e-4).
* **Warm start.** Exact CCI to 1e-8 on unseen feeders, counting the solves spent on the
  start: 4.95 cold, 4.66 from cci2 + Aitken, 4.01 from the model. Held-out feeders: 9.98,
  10.06 and 9.85.
* **Throughput.** The base takes 0.6 ms per scenario on the CPU, the model 5.1 ms per
  scenario batched on MPS, and the exact volt-var CCI solve 0.8 ms.

**Settled control state.** Share of labelled cases in which every bank and every tap is
at the state where the exact control loop settles; mean over feeders with a 95% bootstrap
CI. "No action" keeps the start state. "Rules applied once" applies the exact rules to the
two-solve base, with taps jumping to the band. The linearised loop is what the released
weights return. "Trained heads" are the same weights before the control heads were zeroed.

| feeders | n | no action | rules applied once | **linearised loop (release)** | trained heads |
|---|---|---|---|---|---|
| Unseen, original set: all with controls | 107 | 0.790 | 0.967 [0.953, 0.978] | **0.999** [0.997, 1.000] | 0.999 [0.997, 1.000] |
| Unseen, original set: real regulators, tap range added | 6 | 0.778 | 0.922 [0.829, 0.984] | **1.000** [1.000, 1.000] | 1.000 [1.000, 1.000] |
| Unseen, original set: inserted regulators | 34 | 0.652 | 0.909 [0.883, 0.931] | **0.997** [0.991, 1.000] | 0.997 [0.991, 1.000] |
| Unseen, original set: capacitor banks only | 67 | 0.861 | 1.000 | 1.000 | 1.000 |
| Unseen, added set: all with controls | 383 | 0.745 | 0.934 [0.925, 0.944] | **0.993** [0.991, 0.995] | 0.993 [0.990, 0.995] |
| Unseen, added set: real regulators, tap range added | 58 | 0.639 | 0.857 [0.835, 0.877] | **0.988** [0.983, 0.993] | 0.988 [0.982, 0.992] |
| Unseen, added set: inserted regulators | 99 | 0.599 | 0.833 [0.816, 0.849] | **0.980** [0.973, 0.986] | 0.980 [0.973, 0.986] |
| Unseen, added set: capacitor banks only | 226 | 0.837 | 0.999 [0.997, 1.000] | 1.000 [0.999, 1.000] | 1.000 [0.999, 1.000] |
| Held-out: all with controls | 13 | 0.749 | 0.868 [0.756, 0.974] | **0.926** [0.851, 0.990] | 0.891 [0.798, 0.967] |
| Held-out: real regulators | 4 | 0.510 | 0.570 [0.470, 0.671] | **0.760** [0.673, 0.874] | 0.698 [0.578, 0.829] |
| Held-out: capacitor banks only | 9 | 0.855 | 1.000 | 1.000 | 0.977 [0.950, 0.995] |

* **The gain over the rules comes from the linearised loop.** It follows the passes of the
  control loop, so it gets right the cases in which one controller's action changes what
  another one does. On the test splits its CI lies above that of the rules applied once,
  for regulators with an added range and for inserted ones.
* **The trained heads added nothing.** On 516 validation feeders their share of right
  cases stayed between 0.989 and 0.992 through training, against 0.992 for the loop. They
  equal the loop on the test splits and are worse on the held-out feeders. So the
  release sets them to zero.
* **Held-out feeders with real regulators** (IEEE 9500 in two variants, p3rdt836,
  p3rdt999): the loop is right in 0.65 to 0.93 of the cases per feeder, and 99.6% of
  its taps are within one step. With 4 feeders the CI is wide and touches that of the
  rules, so the advantage is not established there.

**`predict_settled` end to end.** From a start state to a state where the rules hold,
against the exact loop (`physics.settle`) from the same start, with the default guard
(`min_converge=0.5`). The model ran on MPS one case at a time, the exact loop on the CPU.

| set | cases (feeders) | ends where the exact rules hold | at the exact loop's state | handed to the exact loop | passes, model / exact | sparse solves, model / exact | seconds, model / exact |
|---|---|---|---|---|---|---|---|
| Unseen feeders, original set | 378 (99) | 1.000 | 0.978 [0.949, 1.000] | 0 | 1.16 / 3.46 | 4.3 / 15.7 | 0.096 / 0.0023 |
| Unseen feeders, added set | 1,601 (359) | 0.999 [0.996, 1.000] | 0.907 [0.881, 0.932] | 0 | 1.57 / 3.12 | 5.1 / 16.3 | 0.120 / 0.0028 |
| Held-out SMART-DS and IEEE | 73 (13) | 1.000 | 0.910 [0.808, 1.000] | 0.077 [0.000, 0.192] | 1.96 / 4.26 | 13.0 / 42.6 | 0.145 / 0.0227 |

* **It needs about a third of the sparse solves, and more time.** One model call costs
  more than the solves it saves on feeders of this size, so the exact loop is 6 to 43
  times faster in wall time.
* **Other end states.** In 2% to 9% of the cases it ends in a valid state other than the
  exact loop's (several states can satisfy the rules).
* **The guard.** No case of the two test splits had a convergence probability below 0.5.
  On the held-out feeders 6 of the 73 cases, on 3 feeders, went to the exact loop; a case
  handed over counts the exact loop's passes, and its solves plus one model call. With the guard off
  (`--settle-min-converge 0`) the held-out row reads 0.885 [0.769, 1.000] at the exact
  loop's state with 4.1 solves, so the guard makes no clear difference on these cases.
  It is there for operating points far outside the training range.

**Convergence head.** Same sets and baseline as in v0.2 (the KCL residual after two CCI
steps).

| set | non-convergent | ROC-AUC head | ROC-AUC baseline | balanced accuracy | recall non-conv / conv |
|---|---|---|---|---|---|
| Natural, train feeders (new scenarios) | 2 / 6,568 | 1.000 | 1.000 | 1.00 | 1.000 / 1.000 |
| Natural, unseen feeders (original set) | 16 / 2,468 | 1.000 | 1.000 | 1.00 | 1.000 / 0.998 |
| Natural, unseen feeders (added set) | 0 / 8,897 | — | — | 1.00 (no false alarms) | — / 1.000 |
| Natural, held-out | 38 / 1,111 | 1.000 | 1.000 | 0.95 | 1.000 / 0.896 |
| Load stress, unseen feeders (original set) | 1,278 / 2,705 | 0.999 | 0.993 | 0.97 | 0.998 / 0.947 |
| Load stress, held-out | 155 / 291 | 0.966 | 0.892 | 0.83 | 0.981 / 0.684 |

On the held-out feeders the head ranks scenarios well, but its threshold gives more false
alarms than with the v0.2 weights: recall of converged scenarios is 0.896 against 0.987
(natural) and 0.684 against 0.926 (load stress). Under load stress it finds more of the
non-convergent scenarios in return (0.981 against 0.787); balanced accuracy is 0.83
against 0.86.

### Experiment summary (v0.3)
- **Data:** 5,057 feeders, 344k training cases (operating scenarios at a start state and
  at the settled state) plus 94k stress scenarios. Split by feeder name: 4,003 train /
  516 val / 525 test, and 13 held-out feeders.
- **Baselines:** cci2, cci2 + Aitken (the model's base) and cci3 for voltages; the v0.2
  weights on the same cases; for the settled state "no action", the rules applied once to
  the base, and the linearised control loop; for `predict_settled` the exact control loop.
- **Leakage audit:**
  - Splits are by feeder name. A name that occurs in both feeder sets is in one split.
  - Feature normalization is fit on training feeders only.
  - Inserted regulators and added tap ranges are drawn per feeder name, so a feeder is
    the same in every build.
  - Val feeders were used for early stopping and to compare the heads with the loop.
  - Test and held-out feeders were used only in the final evaluation. The decision to
    zero the control heads was taken after it and is supported by the validation feeders
    alone (0.989 to 0.992 against 0.992). The held-out result agrees with it.
  - The v0.2 weights were trained on the original set's training feeders only, so the
    added set's test feeders are a new source for v0.2 and a seen source for v0.3.
- **Next step:** the held-out regression. The model is trained on its base's error, and
  on the two worst held-out feeders that base (Aitken) overshoots.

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

* **Controls.** Q(V)-curve inverters on `asymmetric_sgen`, voltage-band regulators and
  switched capacitor banks. Regulators with line-drop compensation are rejected. Control
  rules have no time delays, so the settled state is that of simultaneous controller steps.
* **A settled state is not unique.** Inside a regulator band or between a bank's thresholds
  several states satisfy the rules. `predict_settled` can end in a valid state other than
  the one the exact loop reaches, and its check uses predicted voltages.
* **Feeders unlike the training sets.** On the held-out SMART-DS and IEEE feeders the
  zero-shot voltage error of v0.3 is above that of plain cci2, and under heavy loading above
  that of the v0.2 weights. v0.4.0rc2 is better, but not on the largest and most heavily
  loaded feeders. Fine-tune on a few solved scenarios of such a feeder, or use the
  prediction as a warm start for the exact solver.
* **`predict_settled` saves solves, not time.** On feeders of this size the exact control
  loop (`physics.settle`) is faster.
* **The guard in `predict_settled` relies on the convergence head.** A case with a
  convergence probability below 0.5 goes to the exact loop. A wrong voltage prediction
  with a higher probability is still acted on, and on feeders unlike the training sets
  the head also flags cases that solve without difficulty.
* **Constant-PQ only.** ZIP loads and PV generators are rejected at corpus build time.
* **Fixed topology per feeder.** No switching or reconfiguration perturbations yet. The
  topology axis comes only from feeder diversity.
* **Needs the feeder's sparse LU.** The base costs two sparse solves per scenario, the same
  as two CCI iterations. GridSFM's DC prior has the same structure.
* **"Non-convergent" means the solver failed.** It is not a proof that no power-flow
  solution exists.

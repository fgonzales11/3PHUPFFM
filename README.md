# 3PHUPFFM

3PHUPFFM is a pretrained foundation model for unbalanced three-phase AC power
flow on distribution feeders. Given a SMART-DS phase-terminal network pickle,
it predicts complex terminal voltages and estimates the probability that the
current-injection power flow converges.

The pretrained weights are also published on Hugging Face at
[thtank/3PHUPFFM](https://huggingface.co/thtank/3PHUPFFM).

## Use the model from Hugging Face

Install the package from this repository together with `huggingface_hub`, then
load the checkpoint from the Hub:

```sh
python -m pip install "3PHUPFFM @ git+https://github.com/fgonzales11/3PHUPFFM" huggingface_hub
```

```python
from huggingface_hub import hf_hub_download
from threephupffm.model import ThreePhaseUPFFM

model, _ = ThreePhaseUPFFM.load(hf_hub_download("thtank/3PHUPFFM", "3phupffm.pt"))
```

See the [model documentation](model/README.md#inference) for running
inference on a feeder.

## Run the notebooks

From a fresh clone, use Python 3.11, 3.12, or 3.13. On macOS or Linux, run the
following from the repository root.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[notebook]'
python -m ipykernel install --sys-prefix --name 3phupffm --display-name 'Python (3PHUPFFM)'
python -m notebook notebook/getting_started.ipynb
```

Run all cells with the **Python (3PHUPFFM)** kernel. Both notebooks use the
[bundled checkpoint](model/checkpoints/3phupffm.pt).

### Getting started

[getting_started.ipynb](notebook/getting_started.ipynb) builds a small
unbalanced feeder from scratch: a 12.47 kV trunk, single-phase laterals with
split-phase service transformers, rooftop PV under volt-var control, and a
480 V commercial load. It saves the feeder in the loader's table format, runs
the model, checks the prediction against the exact power-flow solver, and
sweeps the loading to show the convergence head. Use it as a template for
converting your own network.

### SMART-DS feeders

[smartds.ipynb](notebook/smartds.ipynb) runs the model on a bundled
[SMART-DS feeder](networks/examples/p3rhs0_1247--p3rdt999.pkl). Set
`NETWORK_PKL` in the configuration cell to another bundled feeder or an
absolute path to your own compatible pickle. Only open pickle files you trust.

The snapshot returns voltage magnitude and angle by bus phase. Set
`LOAD_SCALE` and `GENERATION_SCALE` to change the saved operating point.
Set `RUN_YEARLY` to `True` for the optional hourly simulation on a synthetic
load and generation profile.

## Input format

The loader expects a converted SMART-DS network with phase-indexed bus tables,
line impedance matrices or sequence standard types, winding-level
`trafo1ph` rows, source setpoints, and constant-PQ load and generation
circuits. The examples in [networks/examples](networks/examples) are
inference-ready table exports from the SMART-DS 2018 SFO P3R feeders supplied
with this project. Each retains its source model URL. Regulator taps and
capacitor states are held at their saved values. In-service Q(V) rules for
supported inverters are applied during inference.

## Citation

```bibtex
@unpublished{yang2026gridsfm,
  author   = {Yang, Weiwei and Britto Mattos Lima, Andrea and Spina, Thiago V. and Fowers, Spencer and Zhang, Baosen and White, Chris},
  title    = {GridSFM: A Foundation Model for AC Optimal Power Flow},
  year     = {2026},
  month    = {May},
  url      = {https://www.microsoft.com/en-us/research/publication/gridsfm-a-foundation-model-for-ac-optimal-power-flow/}
}
```

See the [model documentation](model/README.md) for the Python API, model
architecture, and evaluation results.

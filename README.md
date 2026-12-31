# 3PHUPFFM

3PHUPFFM is a pretrained foundation model for unbalanced three-phase AC power
flow on distribution feeders. Given a SMART-DS phase-terminal network pickle,
it predicts complex terminal voltages and estimates the probability that the
current-injection power flow converges. It also predicts where voltage
regulators and switched capacitor banks settle, and returns the operating
point after these controls have acted.

The pretrained weights are also published on Hugging Face at
[thtank/3PHUPFFM](https://huggingface.co/thtank/3PHUPFFM).

A release candidate, [v0.4.0rc2](model/checkpoints/3phupffm-v0.4.0rc2.pt), is
bundled next to the v0.3 weights. It is more accurate on SMART-DS feeders and
on other voltage systems, and raises far fewer false alarms under heavy load
([evaluation](model/README.md#evaluation-v040rc2-239m-parameters)). The
notebooks use v0.3. The 1,020 synthetic feeders used to train and
test it are in
[networks/synthetic_v05](networks/synthetic_v05).

The [feeder viewer](web/README.md) is a web page that shows bundled feeders on
a map and runs the model for any load and solar setting. It runs locally with
Docker, or on Cloudflare.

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
python -m pip install '.[notebook,opendss]'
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
sweeps the loading to show the convergence head. It then adds a voltage
regulator and a switched capacitor bank and predicts their settled states. The
last section converts an unbalanced OpenDSS feeder and compares the prediction
with OpenDSS. Use that section for your own network. It is the only part that
needs the `opendss` extra.

### SMART-DS feeders

[smartds.ipynb](notebook/smartds.ipynb) runs the model on a bundled
[SMART-DS feeder](networks/examples/p3rhs0_1247--p3rdt999.pkl). Set
`NETWORK_PKL` in the configuration cell to another bundled feeder or an
absolute path to your own compatible pickle. Only open pickle files you trust.

The snapshot returns voltage magnitude and angle by bus phase. Set
`LOAD_SCALE` and `GENERATION_SCALE` to change the saved operating point.
The next section lets the feeder's regulators and capacitor banks act and
compares the predicted settled state with the exact control loop.
Set `RUN_YEARLY` to `True` for the optional hourly simulation on a synthetic
load and generation profile.

## Convert your own network

From the root of the repository, with the package installed:

```sh
python -m networks.converter Master.dss feeder.pkl
```

or in Python:

```python
from networks.converter import convert
from threephupffm.smartds import load_smartds

feeder = load_smartds(convert("Master.dss"))
```

The file suffix selects the format:

| Source | Files | Phases |
| --- | --- | --- |
| OpenDSS script (the main file, usually `Master.dss`) | `.dss` | unbalanced |
| CIM (IEC 61970/61968) feeder in one file, as OpenDSS and GridAPPS-D export it | `.xml`, `.rdf` | unbalanced |
| CIM exchange model (CGMES) in several files | folder or `.zip` | balanced: loads are split equally |
| CYME database: Access or SQLite | `.mdb`, `.db`, `.sqlite`, `.sqlite3` | unbalanced |
| CYME self-contained study | `.sxst` | unbalanced |
| CYME text export (network, equipment and load file) | folder or any of its `.txt` files | unbalanced |
| PowerFactory DGS export (text) | `.dgs` | unbalanced |
| multiconductor or SMART-DS network | `.pkl`, `.pickle` | unbalanced |
| MATPOWER case | `.m`, `.mat` | balanced: loads are split equally |
| PSS/E RAW, versions 30 to 35 | `.raw` | balanced: loads are split equally |

Unbalanced formats keep the load, impedance and wiring of every phase,
including buses with one or two phases. The command solves the converted
network with the exact power-flow solver before writing it, and prints the
voltage range and unbalance. If the power flow fails it writes nothing, unless
you pass `--no-check`. `python -m networks.converter --help` lists the options.

Every assumption is printed as a warning, and equipment that cannot be
represented stops the conversion. In particular:

* Voltage-dependent loads are held at their nominal power, because the model
  has constant-power loads only.
* Phase shifts must be multiples of 30 degrees.
* Voltage-controlled generators are fixed at the power that a balanced power
  flow gives them. Transmission cases with many of them can fail the check.
  The model is trained on distribution feeders.

### CYME

All three kinds of file give the same network. A text export must be in SI units
and in a folder of its own; its files are recognised by their content, not their
names. `--network` chooses the feeder when a study holds several. Regulators on a
fixed tap or with line-drop compensation keep their saved taps. Loads on a phase
that their section does not have are left out, with their power in the warning.
Access files must be in the 2000-2003 format (`.mdb`, not `.accdb`).

### CIM

A CIM feeder (CIM100) is read with every phase: line matrices or wire and cable
data, split-phase services, regulators, delta loads, single-phase capacitors
and inverters. A balanced CGMES model does not say how its loads are connected
to earth, so behind an ungrounded winding they are connected between phases.

* A CGMES model needs all of its files (EQ, SSH and TP, with SV if there is
  one, and the boundary set if it refers to it) in one folder or `.zip`. Its
  machines get the power of the solved state (SV), or else their set point.
* Regulators hold their target voltage unless they use line-drop compensation
  or a remote measurement; then they keep the tap stored in the file.
* Volt-var curves of inverters are not in these files and are left out.
* Converter stations, nonlinear shunts, phase shifters away from their neutral
  position and tape-shielded cables stop the conversion.

### OpenDSS

OpenDSS scripts are read by OpenDSS itself, which is a separate package:

```sh
python -m pip install '.[opendss]'
```

The converter solves the circuit in OpenDSS with constant-power loads and
compares every phase of the converted network with that solution. Taps,
capacitor states and the power of generators, PV and storage are taken from it.

These controls stay active, so `predict_settled` can move them:

* Regulators with taps on the second winding, without line-drop compensation or
  a remote bus.
* Capacitor controls by voltage.
* Volt-var inverter controls. The model follows the highest phase voltage at a
  three-phase inverter, not the average.

Other controls keep the state that OpenDSS found. Node 4 of a bus is read as its
neutral. The conversion stops at a second source, a transformer with more than
three windings and any equipment that the model has no equivalent for.

Only convert pickle files and OpenDSS scripts you trust: opening either one runs
what is in it.

## Input format

The loader expects a converted SMART-DS network with phase-indexed bus tables,
line impedance matrices or sequence standard types, winding-level
`trafo1ph` rows, source setpoints, and constant-PQ load and generation
circuits. The examples in [networks/examples](networks/examples) are
inference-ready table exports from the SMART-DS 2018 SFO P3R feeders supplied
with this project. Each retains its source model URL. In-service Q(V) rules
for supported inverters are applied during inference.

Regulators and switched capacitor banks are read from the same tables:

* A regulator is a `trafo1ph` transformer of two-winding single-phase units
  with `tap_pos`, `tap_min`, `tap_max` and `tap_step_percent` on its tap-side
  rows, and a `controller` record with the tap-side bus and phases, the voltage
  band (`vm_lower_pu`, `vm_upper_pu`) and the mode (`phase`, `gang`,
  `locked_forward` or `locked_reverse`). Regulators with line-drop
  compensation are rejected.
* A switched bank is a set of `asymmetric_shunt` rows with
  `control_mode = "switched"`, `closed`, `max_q_mvar`, `v_threshold_on` and
  `v_threshold_off`, and a `controller` record with the bank's rows and the bus
  phases it measures.

`predict` takes tap positions and bank states as an input and holds them, at
their saved values by default. `predict_settled` lets the controls act. To
save tables that you built yourself in this format, use
`threephupffm.smartds.export_network`.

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

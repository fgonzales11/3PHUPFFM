# 3PHUPFFM Feeder Viewer: design

Status: approved in conversation on 2026-12-30. Points marked *(call)* were
settled while writing this document and can be changed.

## Intent

A web application on Cloudflare that shows what 3PHUPFFM does on real-looking
distribution feeders. The layout follows the GridSFM Topology Data Viewer: a dark
sidebar with numbered steps, dataset and scenario selectors at the top, a row of stat
tiles, and a large map. The assumed audience is people meeting the model for the first
time.

## Goals

- Explore a feeder on a map: buses, lines, transformers, loads, PV, regulators, banks.
- Change load and solar, run the model live, and see voltages on the map.
- Show where regulators and capacitor banks settle.
- Be honest about accuracy: every prediction is shown with its error against the exact
  power-flow solver in this repository.

## Non-goals

- OPF, economic dispatch and generator cost. The model does not predict them, so steps 2
  and 3 of the GridSFM viewer are replaced, not imitated.
- Uploading networks. Feeders are pickle files, and opening an untrusted pickle can run
  code.
- Accounts, saved scenarios, editing the network.

## Anti-goals

- Presenting model output as measured or exact.
- Claiming that the model is faster than the exact solver. On a CPU, for one scenario, it
  is not: about 0.1 s against a few milliseconds on these feeders.
- A page that stays blank while the model server starts.
- An open endpoint that can run up a bill.

## Approaches

1. **Live model in a Cloudflare Container (chosen).** A Worker serves the page and
   forwards scenario requests to a container running the existing Python package. Any
   load and solar setting works. Needs the Workers Paid plan. The first request after
   idle waits for the container to start.
2. **Precomputed results only.** Static files for fixed scenarios. Cheapest and always
   fast, but the model never runs for the visitor.

Running the model inside a Worker or the browser was dropped: the input preparation needs
SciPy's sparse factorisation and the exact solver, which would have to be ported and
validated again.

## What the user sees

    3PHUPFFM | Feeder Viewer          DATASET [p3rdt999 v]   SCENARIO [Base v]
    1 Network Model  | tiles: Buses Lines Transformers Loads PV Regulators Cap banks Load
    2 Power Flow     | Load [--o--]   Solar [--o--]
    3 Controls       | [ map, coloured by the selected step ]

**1 Network Model.** Lines by number of phases, markers by equipment type. Under the
tiles, a line with load by phase and solar as a share of load, where the GridSFM viewer
has its fuel mix.

**2 Power Flow.** Buses coloured by predicted voltage, for phase A, B, C or the worst
phase. Tiles: lowest and highest voltage, number of buses outside 0.95 to 1.05 pu,
convergence probability, and mean and largest voltage error against the exact solver. If
the exact solver does not converge, the page says so and shows no error figures.

**3 Controls.** Tap position of each regulator and state of each capacitor bank before
and after they act, with the affected equipment highlighted. Feeders without controls say
so. If the convergence probability is too low and the exact loop took over, the page says
that too.

**Scenarios.** Base (load 1.0, solar 1.0), Light load (0.4, 1.0), Peak (1.3, 0.2) and
High solar (0.6, 1.5) *(call: the values)*. They set two sliders, load 0 to 10 and solar 0
to 2, in steps of 0.05 *(call)*. The load slider marks the load at which the exact solver
stops converging. Measured on 2026-12-30 with solar at 1.0, this limit lies between 3.2 and
9.9 times the saved load on the 21 chosen feeders.

**When model and solver disagree.** Both answers are shown. This happens in a preset:
`p3rhs1_1247--p3rdt1194` at Light load gets a convergence probability of 0.09, and the
exact solver converges. When the solver does not converge, no voltages are drawn.

Clicking a bus, line or device shows its name, phases, rating and, in steps 2 and 3, its
voltages *(call)*.

## Data

- The 11 SMART-DS feeders in `networks/examples` and about 10 feeders from
  `networks/synthetic_v05`, chosen to cover different regions, voltages and 50 and 60 Hz.
- Ten of the 11 SMART-DS files lack coordinates. `bus_geo` and `line_geo` are added to
  them in the form that `p3rhs0_1247--p3rdt999.pkl` already uses. Checked on 2026-12-30:
  the bus and line indices match and every other table is identical. Only these two tables
  are added.
- SMART-DS feeders are drawn on a light basemap. Synthetic feeders have local x/y
  positions and are drawn on a plain background, with a note that they have no location.
- SMART-DS is a synthetic dataset placed on real geography. The page says so, so that
  nobody reads it as a utility's real network.

## How it is built

- Everything lives in `web/`. The Python package is used as it is.
- **Page:** TypeScript with Vite and MapLibre GL *(call)*, served by Workers Static Assets.
  Basemap tiles come from OpenFreeMap, which needs no key *(call)*. Visitors' browsers
  therefore contact that service.
- **Static feeder files:** a build script writes one JSON file per feeder (topology,
  equipment, coordinates) plus the four preset results. The page opens and the presets
  work without the container.
- **Worker:** checks the feeder name and slider values against fixed lists, caches
  results, and forwards the rest to the container.
- **Container:** a small Python HTTP service with CPU-only PyTorch, the v0.4.0rc2
  checkpoint and the chosen feeders built into the image. It is not reachable except
  through the Worker.
- **Cost limits:** one container instance at most, sleep after a few idle minutes, cached
  results, and a rate limit per visitor *(call)*. The instance size is
  `standard-2` (1 vCPU): a new scenario on the largest feeders took 1.3 to 2.0 s on one CPU
  of a development Mac, and twice that on half a CPU.
- **CLI:** Cloudflare's `cf` 1.0 with `cloudflare.config.ts`, its default for new projects.

## Errors

- Container starting: keep the last result on the map and show "Starting the model".
- Container unavailable: presets keep working and the sliders explain why they do not.
- Basemap unavailable: the feeder is still drawn on a plain background.

## Checks before it counts as done

- The service returns the same voltages as calling the package directly, on every bundled
  feeder.
- The Worker rejects unknown feeders and out-of-range values.
- Every feeder and step is opened in a browser, with no console errors.
- The complete application runs locally, container included, and is tried by the owner.
  Deployment is a separate step that needs their go-ahead.

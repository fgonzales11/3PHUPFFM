# Web Feeder Viewer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A Cloudflare web application that shows 21 distribution feeders on a map and runs 3PHUPFFM live for any load and solar setting.

**Architecture:** A Worker serves a static page and checks, rate-limits and caches scenario requests. It forwards them to one Cloudflare Container that runs the existing Python package. Topology and the four preset results are static files, so the page works before the container is awake.

**Tech Stack:** Python 3.12, PyTorch (CPU), standard-library HTTP server; TypeScript, Vite 8, MapLibre GL 6, Vitest 5; `cf` 1.4 with `@cloudflare/vite-plugin` 2.

**Spec:** `docs/superpowers/specs/2026-12-30-web-feeder-viewer-design.md`

## Global Constraints

- New code lives in `web/`. `model/threephupffm` is not changed.
- Checkpoint: `model/checkpoints/3phupffm-v0.4.0rc2.pt`.
- Python runs from the repository root as `PYTHONPATH=model:web model/.venv/bin/python`. Without `PYTHONPATH` the environment imports another checkout.
- Load 0 to 10, solar 0 to 2, both in steps of 0.05. Voltage limits 0.95 and 1.05 pu.
- Presets (load, solar): `base` 1.0, 1.0; `light` 0.4, 1.0; `peak` 1.3, 0.2; `solar` 0.6, 1.5.
- No uploads, and no pickle is ever read from a request.
- Use `cf` and `cloudflare.config.ts`. No Wrangler configuration file.
- Container: `standard-1`, `maxInstances: 1`, no internet access, 5 minute inactivity timeout.
- The page never says the model is faster than the solver, and always calls model output "predicted".
- Nothing is deployed in this plan.
- Independent checks (Python tests, TypeScript tests, type check) run in parallel.

## Review Focus

1. **Load beyond the limit.** The solver does not converge and arrays hold NaN or infinity. The response must stay valid JSON and the page must say what happened. (Tasks 2, 5)
2. **Fast slider changes.** An older, slower answer must not replace a newer one. (Task 5)
3. **Model and solver disagree on convergence** (`p3rdt1194`, Light load). Both answers show, with voltages and error. (Tasks 2, 5)
4. **Several buses at one position.** Synthetic feeders have them. A click lists all of them, not only the top one. (Tasks 2, 6)
5. **Container asleep, slow or gone.** The last result stays on the map, presets keep working, and the sliders explain the problem. (Tasks 4, 5)

## File Structure

    web/feeders.json                feeder list shared by Python, Worker and page
    web/service/registry.py         reads feeders.json
    web/service/topology.py         feeder tables -> topology JSON
    web/service/scenario.py         one scenario -> result JSON
    web/service/server.py           HTTP service in the container
    web/service/build_static.py     writes web/public/feeders/ (git-ignored)
    web/service/Dockerfile, Dockerfile.dockerignore, requirements.txt
    web/service/tests/
    web/src/shared/types.ts         Topology, ScenarioResult
    web/src/shared/scenario.ts      ranges, presets, parsing
    web/src/worker/api.ts           request handling, no Cloudflare imports
    web/src/worker/index.ts         entrypoints and container control
    web/src/app/                    store.ts, format.ts, layers.ts, map.ts, main.ts, styles.css
    web/tests/                      Vitest

---

### Task 1: Coordinates and feeder list

**Files:**
- Modify: ten files in `networks/examples/` (all but `p3rhs0_1247--p3rdt999.pkl`), `pyproject.toml` (add `web/service/tests` to `testpaths`, `web` to `pythonpath`)
- Create: `web/feeders.json`, `web/service/__init__.py`, `web/service/registry.py`
- Test: `web/service/tests/test_registry.py`

**Interfaces:**
- Produces: `registry.FEEDERS: dict[str, Entry]` with `Entry(name: str, label: str, group: str, path: Path, geographic: bool)`. `web/feeders.json` is a list of `{name, label, group, path, geographic}` with `path` relative to the repository root.

The list holds the 11 files of `networks/examples` (group `SMART-DS`, label such as `p3rdt999`) and these 10 of `networks/synthetic_v05` (group `Synthetic`, label such as `Europe, 20 kV, 50 Hz`):

    syn_60hz_12470y7200_277-480_us_commercial_000
    syn_60hz_24940y14400_120-240_canada_000
    syn_60hz_13200y7620_127-220_latin_america_60_000
    syn_60hz_22900y13200_220-380_korea_000
    syn_60hz_6600_100-200_japan_west_000
    syn_50hz_11000_240-415_commonwealth_000
    syn_50hz_20000_230-400_europe_000
    syn_50hz_10000_220-380_china_cis_000
    syn_50hz_22000_230-400_southeast_asia_000
    syn_50hz_34500_230-400_turkey_000

- [ ] **Step 1: Write the failing tests**

```python
def test_list_has_all_feeders():
    assert len(FEEDERS) == 21 and all(e.path.is_file() for e in FEEDERS.values())
    assert sum(e.geographic for e in FEEDERS.values()) == 11

@pytest.mark.parametrize("entry", [e for e in FEEDERS.values() if e.geographic], ids=lambda e: e.label)
def test_smartds_coordinates(entry):
    net = read_network(entry.path)
    assert net["bus_geo"].index.equals(net["bus"].index)
    assert net["line_geo"].index.equals(net["line"].index)
    assert net["bus_geo"].Longitude.between(-123, -121).all() and net["bus_geo"].Latitude.between(37, 39).all()
```

- [ ] **Step 2: Run them.** `PYTHONPATH=model:web model/.venv/bin/python -m pytest web/service/tests/test_registry.py -q`. Expected: import error.
- [ ] **Step 3: Write `feeders.json` and `registry.py`.** Expected: `test_list_has_all_feeders` passes, 10 coordinate tests fail.
- [ ] **Step 4: Add the coordinates** with a one-off script in the scratchpad. For each of the ten files: read the tracked file and its git-ignored namesake in `networks/`, stop unless bus and line indices are equal, copy only `bus_geo` and `line_geo` (coordinates as plain floats), write with pickle protocol 4 to a temporary file, then replace the original.
- [ ] **Step 5: Prove nothing else changed.** Compare each file with its version from `git show HEAD:<path>`: the keys differ by exactly `{"bus_geo", "line_geo"}`, every other table is equal, and `load_smartds` gives equal `y`, `baseline_powers` and `baseline_source`. Expected: ten files, no differences.
- [ ] **Step 6: Run the tests** of Step 2 and `model/tests` in parallel. Expected: pass.
- [ ] **Step 7: Commit** "Add coordinates to the bundled SMART-DS feeders".

### Task 2: Topology and scenario results

**Files:**
- Create: `web/service/topology.py`, `web/service/scenario.py`, `web/src/shared/types.ts`
- Test: `web/service/tests/test_topology.py`, `web/service/tests/test_scenario.py`

**Interfaces:**
- Consumes: `registry.FEEDERS`.
- Produces: `topology.build_topology(entry: Entry, feeder: Feeder, net: dict) -> dict`; `topology.load_limit(feeder: Feeder) -> float`; `scenario.run(model, feeder: Feeder, load: float, solar: float) -> dict`. Their JSON shapes are:

```ts
export interface Bus { id: number; name: string; kv: number; x: number; y: number; phases: number[]; row: number; split: boolean }
export interface Line { name: string; from: number; to: number; phases: number[]; km: number; amps: number | null; path: [number, number][] }
export interface Device { kind: "load" | "pv" | "transformer" | "regulator" | "bank" | "source"; name: string; bus: number; to?: number; phases: number[]; kw?: number; kvar?: number; kva?: number }
export interface Topology {
  name: string; label: string; geographic: boolean; hz: number;
  buses: Bus[]; lines: Line[]; devices: Device[];
  totals: { buses: number; lines: number; transformers: number; loads: number; pv: number; regulators: number; banks: number;
            loadKw: number; loadKwByPhase: [number, number, number]; pvKw: number };
  loadLimit: number;
}
export interface ScenarioResult {
  feeder: string; load: number; solar: number;
  pConverge: number; converged: boolean;            // model estimate; exact solver
  vm: (number | null)[]; errMean: number | null; errMax: number | null;
  controls: {
    taps: { before: number; after: number | null }[]; banks: { before: boolean; after: boolean | null }[];
    vm: (number | null)[]; settled: boolean; exactLoop: boolean; matchesExact: boolean | null;
  };
}
```

Decisions the code must follow:
- `vm` has one entry per bus phase 1 to 3, in the order of `Topology.buses`. Bus `b` owns entries `b.row` to `b.row + b.phases.length - 1`. De-energised phases are `null`. Values are rounded to 5 decimals.
- `powers = where(inj_is_load, load, solar) * baseline_powers`. Every generator in these feeders is PV.
- `vm` is `predict(...)` at the saved control state. The reference is `cci_solve` started from the prediction and, if that fails, from `base_voltage`. Errors are of voltage magnitude over energised phases.
- `controls` comes from `predict_settled`, and `matchesExact` compares its state with `settle`. `taps` follow `feeder.reg_row`, `banks` follow `feeder.cap_row`, and the `regulator` and `bank` devices use the same order, one device per unit or bank.
- If the solver does not converge: both `vm` arrays are all `null`, errors, `after` and `matchesExact` are `null`, `settled` is false.
- `loadLimit` is the largest converging load at solar 1.0: double from 1 until failure, then bisect 6 times.
- `split` marks split-phase service buses: a transformer winding with `from_phase` 0 and `to_phase` 2, and every bus reached from it by lines or switches. Their phases 1 and 2 are service legs, not A and B.
- Lines are grouped by line index. Closed bus-to-bus switches are lines named after the switch, with `km` 0. Loads and PV are grouped by bus. Transformers that are regulators are counted only as regulators. `totals.regulators` counts single-phase units.
- Synthetic `x` and `y` are kilometres. SMART-DS use longitude and latitude, rounded to 6 decimals.

- [ ] **Step 1: Write the failing topology tests**

```python
@pytest.mark.parametrize("name", FEEDERS)
def test_topology_is_complete(name):
    t = topology(name)                       # cached fixture helper
    json.dumps(t, allow_nan=False)
    ids = {b["id"] for b in t["buses"]}
    assert len(ids) == t["totals"]["buses"]
    assert all(l["from"] in ids and l["to"] in ids for l in t["lines"])
    assert all(d["bus"] in ids for d in t["devices"])
    rows = [r for b in t["buses"] for r in range(b["row"], b["row"] + len(b["phases"]))]
    assert rows == list(range(len(rows)))

def test_known_feeder():
    t = topology("p3rhs0_1247--p3rdt836")
    assert (t["totals"]["buses"], t["totals"]["regulators"], t["totals"]["banks"]) == (1449, 6, 2)
    assert t["totals"]["loadKw"] == pytest.approx(8340, abs=10)
    assert t["loadLimit"] == pytest.approx(9.0, abs=0.1)
    assert any(b["split"] for b in t["buses"])

def test_european_services_are_not_split():
    assert not any(b["split"] for b in topology("syn_50hz_20000_230-400_europe_000")["buses"])
```

- [ ] **Step 2: Write the failing scenario tests**

```python
@pytest.mark.parametrize("name", FEEDERS)
def test_matches_package(name):
    r, f = result(name, 1.3, 0.2), feeder(name)
    powers = np.where(f.inj_is_load, 1.3, 0.2) * f.baseline_powers
    expected = predict(MODEL, f, powers, f.baseline_source)
    keep = f.buses["bus_phase"] > 0
    terminal = f.buses["bus_terminal"][keep]
    for got, t in zip(r["vm"], terminal, strict=True):
        assert got is None if t < 0 else got == pytest.approx(abs(expected["V"][t]), abs=1e-5)
    assert r["converged"] and r["errMax"] < 0.005

def test_beyond_limit_is_valid_json():
    r = result("p3rhs1_1247--p3rdt1194", 10, 1)
    json.dumps(r, allow_nan=False)
    assert not r["converged"] and r["pConverge"] < 0.5
    assert set(r["vm"]) == {None} and r["errMean"] is None and r["controls"]["matchesExact"] is None

def test_disagreement_keeps_voltages():
    r = result("p3rhs1_1247--p3rdt1194", 0.4, 1)
    assert r["converged"] and r["pConverge"] < 0.5 and r["errMax"] is not None and r["controls"]["exactLoop"]

def test_controls_act():
    taps = result("p3rhs0_1247--p3rdt836", 1, 1)["controls"]["taps"]
    assert len(taps) == 6 and any(t["before"] != t["after"] for t in taps)
```

- [ ] **Step 3: Run both files in parallel.** Expected: import errors.
- [ ] **Step 4: Implement `topology.py`, `scenario.py` and `types.ts`.** If the bus order of `feeder.buses` differs from the `bus` table, `Topology.buses` follows `feeder.buses`.
- [ ] **Step 5: Run both files in parallel.** Expected: pass.
- [ ] **Step 6: Commit** "Add feeder topology and scenario results for the web viewer".

### Task 3: Static files and the container service

**Files:**
- Create: `web/service/build_static.py`, `web/service/server.py`, `web/service/Dockerfile`, `web/service/Dockerfile.dockerignore`, `web/service/requirements.txt`, `web/.gitignore`
- Test: `web/service/tests/test_server.py`, `web/service/tests/test_build_static.py`

**Interfaces:**
- Consumes: `build_topology`, `load_limit`, `run`.
- Produces: files `web/public/feeders/<name>/topology.json` and `web/public/feeders/<name>/<preset>.json`; `build_static.build(out: Path, names: list[str], workers: int = 4) -> None`; `server.make_server(port: int) -> ThreadingHTTPServer` on port 8080 with `GET /health` (200 once the model is loaded) and `GET /scenario/<feeder>/<load>/<solar>` (two decimals each) returning `ScenarioResult`.

- [ ] **Step 1: Write the failing tests**

```python
def test_scenario_over_http(base_url):
    body = get(f"{base_url}/scenario/p3rhs1_1247--p3rdt1205/1.30/0.20")
    assert body == run(MODEL, feeder("p3rhs1_1247--p3rdt1205"), 1.3, 0.2)

@pytest.mark.parametrize("path, status", [
    ("/scenario/unknown/1.00/1.00", 404), ("/scenario/..%2F..%2F.env/1.00/1.00", 404),
    ("/scenario/p3rhs1_1247--p3rdt1205/nan/1.00", 400), ("/scenario/p3rhs1_1247--p3rdt1205/10.05/1.00", 400),
    ("/other", 404)])
def test_bad_requests(base_url, path, status): ...      # assert the status code

def test_concurrent_requests_agree(base_url):
    # 4 threads, 4 different loads: each answer carries its own load and equals run(...)

def test_build_writes_presets(tmp_path):
    build(tmp_path, ["p3rhs1_1247--p3rdt1205"], workers=1)
    assert {p.name for p in (tmp_path / "p3rhs1_1247--p3rdt1205").iterdir()} == {
        "topology.json", "base.json", "light.json", "peak.json", "solar.json"}
```

- [ ] **Step 2: Run them.** Expected: import errors.
- [ ] **Step 3: Implement.** The server loads the model at start and each feeder at its first request. One lock covers loading and inference. `build` uses a process pool with one PyTorch thread per worker.
- [ ] **Step 4: Run the tests, then `python -m service.build_static`.** Expected: pass; 21 folders with 5 files each.
- [ ] **Step 5: Write the image.** `python:3.12-slim`, `linux/amd64`, build context at the repository root, PyTorch from `https://download.pytorch.org/whl/cpu`, versions pinned in `requirements.txt` to those of `model/.venv`, a non-root user. `Dockerfile.dockerignore` starts with `*` and re-includes only `model/threephupffm`, the checkpoint, `web/service`, `web/feeders.json`, `networks/examples` and the ten synthetic files. The root holds a `.env` and large training data that must not enter the image.
- [ ] **Step 6: Build and check it.** Run with `--cpus 0.5 --memory 4g`. Check that `/health` answers, that a scenario equals the local result to 1e-4 pu, and that no `.env` or `corpus*` exists in the image. Record start time, memory and the time of a scenario on `p3rhs1_1247--p3rdt1194`. If a scenario takes more than 5 s, use `standard-2` and update the spec.
- [ ] **Step 7: Commit** "Add the model service and static feeder files".

### Task 4: Worker

**Files:**
- Create: `web/package.json`, `web/tsconfig.json`, `web/vite.config.ts`, `web/vitest.config.ts`, `web/cloudflare.config.ts`, `web/index.html` (title only), `web/src/shared/scenario.ts`, `web/src/worker/api.ts`, `web/src/worker/index.ts`
- Test: `web/tests/scenario.test.ts`, `web/tests/api.test.ts`

**Interfaces:**
- Consumes: the container routes of Task 3.
- Produces:
  - `PRESETS: Record<"base" | "light" | "peak" | "solar", { label: string; load: number; solar: number }>`
  - `parseScenario(params: URLSearchParams): Scenario | { status: 400 | 404; error: string }` with `Scenario = { feeder: string; load: number; solar: number }`
  - `presetOf(s: Scenario): keyof typeof PRESETS | null`
  - `handleApi(request: Request, deps: { allow(key: string): Promise<boolean>; compute(path: string): Promise<Response> }): Promise<Response>`
  - Public route `GET /api/scenario?feeder=&load=&solar=`. Errors are `{ error: string }` with status 400, 404, 405, 429 or 503.

- [ ] **Step 1: Write the failing tests** for these cases:

```ts
expect(parseScenario(q("feeder=p3rhs1_1247--p3rdt1205&load=1.3&solar=0.2"))).toEqual({ feeder: "p3rhs1_1247--p3rdt1205", load: 1.3, solar: 0.2 });
// 404: unknown feeder. 400: load missing, "", "abc", "NaN", "Infinity", "-0.05", "10.05", "1.33"; solar "2.05"
// handleApi: load=1.3 and load=1.30 call compute with the same path "/scenario/p3rhs1_1247--p3rdt1205/1.30/0.20"
// POST -> 405; allow() false -> 429 and compute not called; invalid input -> compute not called
// compute rejects or returns 500 -> 503 with Cache-Control "no-store"; success -> body passed through
```

- [ ] **Step 2: Run `npx vitest run`.** Expected: missing modules.
- [ ] **Step 3: Implement `scenario.ts` and `api.ts`.** Compare in integer steps (`Math.round(value * 20)`) to avoid floating-point error. The rate limit key is the `CF-Connecting-IP` header.
- [ ] **Step 4: Implement `index.ts` and `cloudflare.config.ts`.**
  - The default entrypoint handles `/api/*` with `handleApi` and is not cached. Named entrypoint `Scenarios` is cached and sets `Cache-Control: public, max-age=86400` on successful answers only. The cache is separate for each Worker version, so a new model never serves old results.
  - `Scenarios` calls the Durable Object `ModelServer`, always `getByName("model")`. It starts the container with `enableInternet: false`, polls `/health` for up to 60 s, shares one start among concurrent requests, and sets the 5 minute inactivity timeout after `start()` and in its constructor.
  - Configuration: `defineContainer({ name: "threephupffm-model", schedulingPolicy: "default", image: { dockerfile: "./service/Dockerfile", buildContext: ".." }, instanceType: "standard-1", maxInstances: 1 })`; `assets.runWorkerFirst: ["/api/*"]`; `bindings.rateLimit({ namespace: "1001", simple: { limit: 60, period: 60 } })`; Worker name `threephupffm-viewer`; `observability: { enabled: true }`.
- [ ] **Step 5: Run Vitest, `tsc --noEmit` and `cf build` in parallel.** Expected: pass.
- [ ] **Step 6: Run `cf dev` with Docker** and request one scenario twice, one unknown feeder and `load=11`. Expected: 200 twice with equal bodies, 404, 400.
- [ ] **Step 7: Commit** "Add the Worker for the web viewer".

### Task 5: Page state and texts

**Files:**
- Create: `web/src/app/store.ts`, `web/src/app/format.ts`
- Test: `web/tests/store.test.ts`, `web/tests/format.test.ts`

**Interfaces:**
- Consumes: `Topology`, `ScenarioResult`, `PRESETS`, `presetOf`.
- Produces:
  - `createStore(fetcher: typeof fetch): Store` with `state`, `subscribe(fn)`, `selectFeeder(name)`, `setScenario(load, solar)`, `setStep(1 | 2 | 3)`, `setPhase("worst" | 1 | 2 | 3)`
  - `state: { feeder: string; topology: Topology | null; result: ScenarioResult | null; load: number; solar: number; step: 1 | 2 | 3; phase: "worst" | 1 | 2 | 3; status: "ready" | "loading" | "starting" | "unavailable" | "limited" }`
  - `tiles(state): { label: string; value: string; warn?: boolean }[]`, `notices(state): string[]`
  - `busVoltage(bus: Bus, vm: (number | null)[], phase): number | null`. "Worst" is the phase farthest from 1.0. For `split` buses a single phase gives `null`.

- [ ] **Step 1: Write the failing store tests:** a preset loads `/feeders/<name>/<preset>.json` and never calls `/api`; other values wait 250 ms after the last change and send one request; an older answer that arrives late is dropped; so is an answer for a feeder that is no longer selected; `starting` appears after 2 s without an answer; on 503 or a network error the last result stays and the status is `unavailable`; 429 gives `limited`; a preset works after either.
- [ ] **Step 2: Write the failing format tests** with these exact texts:

```ts
// converged false:                "The exact solver does not converge at this load, so no voltages are shown."
// converged true, pConverge 0.09: "The model estimates a 9% chance of convergence, but the exact solver converges."
// converged false, pConverge 0.8: also "The model missed this: it estimated an 80% chance of convergence."
// exactLoop true:                 "The model's estimate was too low to act on, so the exact control loop was used."
// controls settled false, converged true: "The controls keep switching and do not settle."
// matchesExact false, converged true:     "The predicted control positions differ from the exact control loop."
// step 3, no regulators or banks:         "This feeder has no regulators or switched capacitor banks."
// geographic false:               "Synthetic feeder: positions are schematic, without a real location."
// geographic true:                "SMART-DS is a synthetic dataset placed on real streets. It is not a utility's network."
// status starting:                "Starting the model. This can take a minute after a quiet period."
// status unavailable:             "The live model is not available. The four scenarios still work."
// status limited:                 "Too many requests. Wait a minute and try again."
```

  Tiles: step 1 Buses, Lines, Transformers, Loads, PV, Regulators, Cap banks, Total load; step 2 Lowest voltage, Highest voltage, Buses outside limits (`warn` when above 0), Convergence (model), Convergence (solver), Mean error, Largest error; step 3 Regulator units moved, Banks switched, Settled, Matches exact loop, Lowest voltage, Highest voltage.
- [ ] **Step 3: Run Vitest.** Expected: fail. **Step 4: Implement.** **Step 5: Run Vitest and `tsc --noEmit` in parallel.** Expected: pass.
- [ ] **Step 6: Commit** "Add page state for the web viewer".

### Task 6: Map and page

**Files:**
- Create: `web/src/app/layers.ts`, `web/src/app/map.ts`, `web/src/app/main.ts`, `web/src/app/styles.css`
- Modify: `web/index.html`
- Test: `web/tests/layers.test.ts`

**Interfaces:**
- Consumes: `Store`, `tiles`, `notices`, `busVoltage`.
- Produces: `toFeatures(topology, result, step, phase): { lines: FeatureCollection; buses: FeatureCollection; devices: FeatureCollection }`, `itemsAt(topology, x, y): (Bus | Device)[]`, `createMap(el, store)`.

Layout, following the reference screenshot: title `3PHUPFFM | Feeder Viewer`; top right DATASET (grouped SMART-DS and Synthetic) and SCENARIO (the presets, or "Custom"); left sidebar with steps 1 Network Model "Topology, equipment & loads", 2 Power Flow "Predicted voltages & accuracy", 3 Controls "Regulators & capacitor banks"; then tiles, one summary line (load by phase, solar as a share of load), sliders and phase choice, and the map in the remaining space. The interface is dark, the map light. The load slider has a mark at `loadLimit` labelled "solver limit".

Colours: loads `#D55E00`, PV `#E69F00`, transformers `#56B4E9`, regulators `#CC79A7`, banks `#009E73`, source `#000000`, plain buses `#7A7A7A`. Voltage from 0.90 to 1.10: `#2166AC`, `#67A9CF`, `#BDBDBD` at 1.00, `#EF8A62`, `#B2182B`; buses outside 0.95 to 1.05 also get a dark ring, so colour is not the only sign. No data is hollow. Lines get wider with the number of phases. Each step shows a legend.

Map: MapLibre with `https://tiles.openfreemap.org/styles/positron` for SMART-DS. Synthetic kilometres are divided by 111.32 and drawn on an empty style. If the basemap fails, use the empty style.

- [ ] **Step 1: Write the failing tests:** three buses at one position are all returned by `itemsAt`; a line without a path is drawn between its buses; a bus without voltage has no colour value; in step 3 a regulator whose tap moved is marked `changed`.
- [ ] **Step 2: Run Vitest.** Expected: fail. **Step 3: Implement.** Names from the data are inserted with `textContent`, never as HTML.
- [ ] **Step 4: Check in a browser** with `cf dev`: every feeder in every step, no console errors; compare with the reference screenshot; drag the load slider past the limit on `p3rdt1194`; block the tile server; stop the container during a request; widths 1440 and 390 px; keyboard only.
- [ ] **Step 5: Run Vitest, `tsc --noEmit` and `cf build` in parallel.** Expected: pass.
- [ ] **Step 6: Commit** "Add the feeder map and page".

### Task 7: Instructions and hand-over

**Files:**
- Create: `web/README.md`
- Modify: `README.md` (three lines that point to `web/`)

- [ ] **Step 1: Write `web/README.md`:** what it shows, how to run it locally (Docker, Node 22.19 or later, `npm install`, `npm run data`, `npm run dev`), how to add a feeder, what deployment needs (Workers Paid plan, `cf auth login`, `cf deploy`), what limits the cost, and that visitors' browsers load tiles from OpenFreeMap.
- [ ] **Step 2: Follow it from a clean clone in the scratchpad.** Expected: the page opens and a live scenario works.
- [ ] **Step 3: Run all Python tests, Vitest, `tsc --noEmit` and `cf build` in parallel.** Expected: pass.
- [ ] **Step 4: Commit** "Document the web viewer". Give the owner the local address and ask before any deployment.

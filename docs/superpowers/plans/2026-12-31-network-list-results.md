# Network List and Results Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans. Steps use checkbox syntax.

**Goal:** A filterable list of 1,031 networks and a results page that compares
prediction and exact calculation for every element.

**Architecture:** `web/generated.json` describes the generated sets; Python and
TypeScript expand it to the same names. `service/branches.py` turns voltages
into line and transformer currents; `scenario.run` adds them, and the exact
voltages, to its result. The page gets named steps, a table component shared by
the list and the results, and a combobox.

**Tech Stack:** as before, no new dependency.

**Spec:** docs/superpowers/specs/2026-12-31-network-list-results-design.md

## Global Constraints

- `model/threephupffm` does not change.
- Python runs from the repository root with `PYTHONPATH=model:web`.
- Text from data reaches the page through `textContent` only.
- Commits end with the Co-Authored-By line; nothing is pushed.

## Review Focus

- Currents are wrong for regulated or split-phase transformers: Kirchhoff's law at every bus (Task 2).
- A row of `flows` belongs to another element than the page thinks: rows come from one place (Task 2).
- A network fails to build among 1,031: the build stops with its name (Task 3).
- The map was created while hidden, so the network is not in view (Task 4, browser).
- Typing in the Dataset box and leaving without a choice restores the name (Task 4).

### Task 1: Catalogue of 1,031 networks

**Files:** `web/feeders.json` (`group` becomes `category`, `subset` added), create
`web/generated.json`, `web/service/registry.py`, `web/src/shared/scenario.ts`,
`.dockerignore`; tests `web/service/tests/test_registry.py`, `web/tests/scenario.test.ts`.

**Produces:** Python `Entry(name, label, category, subset, path, geographic)`,
`FEEDERS: dict[str, Entry]`; TypeScript `FEEDERS: Feeder[]` with the same fields
except `path` and `geographic`, in the same order.

- [ ] Tests: 10 / 11 / 1,010 by category; every pickle in `synthetic_v05` listed once; both languages agree on the names
- [ ] RED, implement, GREEN, commit

### Task 2: Currents, powers and exact values

**Files:** create `web/service/branches.py`; modify `scenario.py`, `topology.py`,
`server.py`, `src/shared/types.ts`; tests `test_branches.py`, `test_scenario.py`, `test_server.py`.

**Produces:** `Branches(net, feeder)` with `first: dict[(kind, index), row]`,
`flows(v, state) -> {"amps": [...], "kw": [...]}`;
`Network(feeder, branches, tables)` from `load_network(path)`;
`run(model, network, load, solar)`. Result gains `exactVm`, `flows: {predicted, exact} | null`,
and in `controls` the same plus `exact` per tap and bank. `Line.row` and `Device.row` point into `amps` and `kw`.

- [ ] Tests: Kirchhoff's current law with exact voltages at saved and settled state; power balance; no predicted flows where the exact loop ran; null without convergence; the server keeps at most 40 networks
- [ ] RED, implement, GREEN, commit

### Task 3: Static files for all networks

**Files:** `build_static.py`, `test_build_static.py`.

**Produces:** `public/feeders/index.json`: `{name: {buses, lines, transformers, loads, pv, loadKw}}`.

- [ ] Test: index holds the totals of the topology; a failure names the network
- [ ] RED, implement, GREEN, build all, record time and size, commit

### Task 4: List page, Dataset box, named steps

**Files:** `store.ts` (`Step = "list" | "model" | "flow" | "controls" | "results"`), create
`table.ts`, `list.ts`, `combobox.ts`; modify `main.ts`, `map.ts`, `layers.ts`, `format.ts`, `styles.css`, `index.html`.

**Produces:** `filterNetworks(rows, filter)`, `sortRows(rows, column, descending)`, `searchFeeders(query)`.

- [ ] Tests for the three functions; RED, implement, GREEN; browser check; commit

### Task 5: Results page

**Files:** create `results.ts`; modify `store.ts` (`settled: boolean`), `main.ts`, `format.ts`, `index.html`, `styles.css`; `tests/results.test.ts`.

**Produces:** `resultTable(topology, result, tab, settled) -> {columns, rows}`.

- [ ] Tests per tab, for divergence and for the exact loop; RED, implement, GREEN; browser check; commit

### Task 6: Documentation and whole-branch checks

- [ ] README; all suites, type check, `cf build`; final review; one fix pass

import type { Bus, ScenarioResult, Topology } from "../src/shared/types.ts";

export const FEEDER = "p3rhs1_1247--p3rdt1205";
export const OTHER = "p3rhs1_1247--p3rdt1584";

export function bus(id: number, change: Partial<Bus> = {}): Bus {
  return { id, name: `bus ${id}`, kv: 12.47, x: id, y: 0, phases: [1, 2, 3], row: 3 * id, split: false, ...change };
}

export function topology(change: Partial<Topology> = {}): Topology {
  return {
    name: FEEDER, label: "p3rdt1205", geographic: true, hz: 60,
    buses: [bus(0), bus(1)],
    lines: [{ name: "l1", from: 0, to: 1, phases: [1, 2, 3], km: 0.5, path: [], row: 0 }],
    devices: [
      { kind: "source", name: "Source", bus: 0, phases: [1, 2, 3] },
      { kind: "regulator", name: "r", bus: 1, to: 0, phases: [1] },
      { kind: "regulator", name: "r", bus: 1, to: 0, phases: [2] },
      { kind: "bank", name: "c", bus: 1, phases: [1, 2, 3], kvar: 300 },
      { kind: "load", name: "d", bus: 1, phases: [1], kw: 12, kvar: 4 },
    ],
    totals: { buses: 2, lines: 1, transformers: 0, loads: 1, pv: 0, regulators: 2, banks: 1,
      loadKw: 8342.8, loadKwByPhase: [2098.2, 4177.8, 2066.8], pvKw: 607 },
    loadLimit: 3.16,
    ...change,
  };
}

export function result(change: Partial<ScenarioResult> = {}, controls: Partial<ScenarioResult["controls"]> = {}): ScenarioResult {
  return {
    feeder: FEEDER, load: 1, solar: 1, pConverge: 0.999, converged: true,
    vm: [1.0, 0.94, 1.01, 0.99, 1.06, null], errMean: 0.0000012, errMax: 0.00034,
    exactVm: [1.0, 0.9402, 1.01, 0.99, 1.06, null], flows: flows(100),
    ...change,
    controls: {
      taps: [{ before: 0, after: 3, exact: 2 }, { before: 0, after: 0, exact: 0 }], banks: [{ before: false, after: true, exact: true }],
      exactVm: [1.0, 0.9805, 1.01, 0.99, 1.02, null], flows: flows(200),
      vm: [1.0, 0.98, 1.01, 0.99, 1.02, null], settled: true, exactLoop: false, matchesExact: true,
      errMean: 0.000002, errMax: 0.0005, ...controls,
    },
  };
}

/** Of the one line, by phase. */
const flows = (amps: number) => ({
  predicted: { amps: [amps + 1, amps, amps], kw: [700.5, 690, 710] }, exact: { amps: [amps, amps, amps + 2], kw: [700, 690, 712] } });

/** A solver that does not converge leaves no voltages. */
export const diverged = (change: Partial<ScenarioResult> = {}) =>
  result({ converged: false, pConverge: 0.01, vm: Array(6).fill(null), errMean: null, errMax: null,
    exactVm: Array(6).fill(null), flows: null, ...change }, {
    taps: [{ before: 0, after: null, exact: null }, { before: 0, after: null, exact: null }], banks: [{ before: false, after: null, exact: null }],
    exactVm: Array(6).fill(null), flows: null,
    vm: Array(6).fill(null), settled: false, matchesExact: null, errMean: null, errMax: null,
  });

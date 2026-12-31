import type { Bus, ScenarioResult, Topology } from "../shared/types.ts";
import type { Phase, State } from "./store.ts";

export const LOW = 0.95;
export const HIGH = 1.05;

export interface Tile {
  label: string;
  value: string;
  warn?: boolean;
}

type Voltages = readonly (number | null)[];
type Shown = Pick<State, "step" | "phase"> & { topology: Topology; result: ScenarioResult };

const NONE = "–";

export const isOutside = (value: number | null) => value !== null && (value < LOW || value > HIGH);

/** The bus's voltages on the chosen phase; a split-phase service has legs, not phases. */
function phaseVoltages(bus: Bus, vm: Voltages, phase: Phase): number[] {
  if (phase !== "worst" && bus.split) return [];
  return bus.phases
    .map((p, i) => (phase === "worst" || p === phase ? (vm[bus.row + i] ?? null) : null))
    .filter((value) => value !== null);
}

/** Voltage that colours a bus. "worst" is the phase farthest from 1.0 pu. */
export function busVoltage(bus: Bus, vm: Voltages, phase: Phase): number | null {
  const found = phaseVoltages(bus, vm, phase);
  return found.length ? found.reduce((a, b) => (Math.abs(b - 1) > Math.abs(a - 1) ? b : a)) : null;
}

/** The voltages that a step shows. */
export const voltages = (result: ScenarioResult, step: State["step"]): Voltages =>
  step === 3 ? result.controls.vm : result.vm;

export function tiles({ step, phase, topology, result }: State): Tile[] {
  if (!topology || !result) return [];
  const shown = { step, phase, topology, result };
  return step === 1 ? networkTiles(topology) : step === 2 ? flowTiles(shown) : controlTiles(shown);
}

function networkTiles({ totals }: Topology): Tile[] {
  const count = (label: string, value: number) => ({ label, value: value.toLocaleString("en-US") });
  return [
    count("Buses", totals.buses),
    count("Lines", totals.lines),
    count("Transformers", totals.transformers),
    count("Loads", totals.loads),
    count("PV", totals.pv),
    count("Regulator units", totals.regulators),
    count("Cap banks", totals.banks),
    { label: "Total load", value: power(totals.loadKw) },
  ];
}

function extremes({ topology, result, step, phase }: Shown): Tile[] {
  const vm = voltages(result, step);
  const all = topology.buses.flatMap((bus) => phaseVoltages(bus, vm, phase));
  const text = (value: number) => (all.length ? `${value.toFixed(3)} pu` : NONE);
  return [
    { label: "Lowest voltage", value: text(all.reduce((a, b) => Math.min(a, b), Infinity)) },
    { label: "Highest voltage", value: text(all.reduce((a, b) => Math.max(a, b), -Infinity)) },
  ];
}

function flowTiles(shown: Shown): Tile[] {
  const { topology, result, phase } = shown;
  const outside = topology.buses.filter((bus) => isOutside(busVoltage(bus, result.vm, phase))).length;
  return [
    ...extremes(shown),
    { label: "Buses outside limits", value: result.converged ? outside.toLocaleString("en-US") : NONE, warn: outside > 0 },
    { label: "Convergence (model)", value: estimate(result.pConverge) },
    { label: "Convergence (solver)", value: yesNo(result.converged), warn: !result.converged },
    { label: "Mean error", value: error(result.errMean) },
    { label: "Largest error", value: error(result.errMax) },
  ];
}

function controlTiles(shown: Shown): Tile[] {
  const { taps, banks, settled, exactLoop, matchesExact } = shown.result.controls;
  const known = hasControlResult(shown.result);
  const moved = (list: { before: unknown; after: unknown }[]) =>
    known ? `${list.filter(({ before, after }) => before !== after).length} of ${list.length}` : NONE;
  const match = matchesExact === null ? NONE : yesNo(matchesExact);
  return [
    { label: "Regulator units moved", value: moved(taps) },
    { label: "Banks switched", value: moved(banks) },
    { label: "Settled", value: known ? yesNo(settled) : NONE, warn: known && !settled },
    { label: "Matches exact loop", value: known && exactLoop ? "Exact loop used" : match, warn: matchesExact === false },
    ...extremes(shown),
  ];
}

const hasControlResult = ({ controls }: ScenarioResult) => controls.vm.some((value) => value !== null);

/** One line under the tiles: how the load divides over the phases, and the solar power. */
export function summary({ topology, load, solar }: State): string {
  if (!topology) return "";
  const { loadKw, loadKwByPhase, pvKw } = topology.totals;
  const total = loadKw * load;
  const sun = power(pvKw * solar);
  if (total === 0) return `No load | Solar ${sun}`;
  const phases = loadKwByPhase.map((kw, i) => `${"ABC"[i]} ${percent((kw * load) / total)} (${power(kw * load)})`);
  return `Load by phase: ${phases.join(" | ")} | Solar ${percent((pvKw * solar) / total)} of load (${sun})`;
}

/** What a reader has to know about the picture, most urgent first. */
export function notices(state: State): string[] {
  const { status, topology, result, step } = state;
  if (status === "missing") return ["This feeder could not be loaded. Select it again to retry."];
  const live = {
    starting: "Starting the model. This can take a minute after a quiet period.",
    unavailable: "The live model is not available. The four scenarios still work.",
    limited: "Too many requests. Wait a minute and try again.",
    ready: null,
    loading: null,
  }[status];
  const list = live ? [live] : [];
  if (!topology || !result) return list;
  if (step === 1) {
    list.push(topology.geographic
      ? "SMART-DS is a synthetic dataset placed on real streets. It is not a utility's network."
      : "Synthetic feeder: positions are schematic, without a real location.");
    return list;
  }
  if (live && (result.load !== state.load || result.solar !== state.solar))
    list.push(`Still showing load ${result.load.toFixed(2)} and solar ${result.solar.toFixed(2)}.`);
  return [...list, ...(step === 2 ? flowNotices(result) : controlNotices(topology, result))];
}

const DIVERGED = "The exact solver does not converge at this load, so no voltages are shown.";

function flowNotices({ converged, pConverge }: ScenarioResult): string[] {
  if (converged) {
    return pConverge < 0.5
      ? [`The model estimates ${chance(pConverge)} chance of convergence, but the exact solver converges.`]
      : [];
  }
  return pConverge < 0.5
    ? [DIVERGED]
    : [DIVERGED, `The model missed this: it estimated ${chance(pConverge)} chance of convergence.`];
}

function controlNotices({ totals }: Topology, result: ScenarioResult): string[] {
  const { settled, exactLoop, matchesExact } = result.controls;
  if (!result.converged) return [DIVERGED];
  if (totals.regulators + totals.banks === 0) return ["This feeder has no regulators or switched capacitor banks."];
  if (!hasControlResult(result)) return ["The power flow stops converging while the controls act, so no result is shown."];
  const list: string[] = [];
  if (exactLoop) list.push("The model's estimate was too low to act on, so the exact control loop was used.");
  if (!settled && matchesExact === false) list.push("The predicted controls keep switching, but the exact control loop settles.");
  else if (!settled) list.push("The controls keep switching and do not settle.");
  else if (matchesExact === false) list.push("The predicted control positions differ from the exact control loop.");
  return list;
}

const yesNo = (value: boolean) => (value ? "Yes" : "No");
const percent = (share: number) => `${Math.round(share * 100)}%`;

export const power = (kw: number) => (kw >= 1000 ? `${(kw / 1000).toFixed(2)} MW` : `${kw >= 10 ? Math.round(kw) : Number(kw.toFixed(2))} kW`);

function error(value: number | null) {
  if (value === null) return NONE;
  return value < 0.00001 ? "< 0.00001 pu" : `${value.toFixed(5)} pu`;
}

function estimate(p: number) {
  if (p > 0.999) return "> 99.9%";
  return p < 0.001 ? "< 0.1%" : `${(p * 100).toFixed(1)}%`;
}

/** "a 9%", "an 80%". */
function chance(p: number) {
  const value = Math.round(p * 100);
  if (value < 1) return "less than a 1%";
  if (value > 99) return "more than a 99%";
  return `${/^(8|11$|18$)/.test(String(value)) ? "an" : "a"} ${value}%`;
}

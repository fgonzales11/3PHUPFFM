import { FEEDERS, isImport } from "../shared/scenario.ts";
import type { Bus, Device, Line, ScenarioResult, Topology } from "../shared/types.ts";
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
  step === "controls" ? result.controls.vm : result.vm;

/** In step 3 the exact loop's voltages stand in when the model's estimate was too low to act on. */
const isExact = (result: ScenarioResult, step: State["step"]) => step === "controls" && result.controls.exactLoop;

export const voltageTitle = (result: ScenarioResult, step: State["step"]) =>
  `Voltage in pu, ${isExact(result, step) ? "exact" : "predicted"}${step === "controls" ? ", after the controls have acted" : ""}`;

/** The results page lists the values of one of the two pages before it. */
const stepShown = ({ step, settled }: State): State["step"] => (step !== "results" ? step : settled ? "controls" : "flow");

export function tiles(state: State): Tile[] {
  const { topology, result, load } = state;
  const step = stepShown(state);
  if (!topology || !result || step === "overview" || step === "list") return [];
  if (step === "model") return networkTiles(topology, load);
  const shown = { step, phase: state.step === "results" ? "worst" : state.phase, topology, result } as const;
  return step === "flow" ? flowTiles(shown) : controlTiles(shown);
}

function networkTiles({ totals }: Topology, load: number): Tile[] {
  const count = (label: string, value: number) => ({ label, value: value.toLocaleString("en-US") });
  return [
    count("Buses", totals.buses),
    count("Lines", totals.lines),
    count("Transformers", totals.transformers),
    count("Loads", totals.loads),
    count("PV", totals.pv),
    count("Regulator units", totals.regulators),
    count("Cap banks", totals.banks),
    { label: "Total load", value: power(totals.loadKw * load) },
  ];
}

function extremes({ topology, result, step, phase }: Shown): Tile[] {
  const vm = voltages(result, step);
  const all = topology.buses.flatMap((bus) => phaseVoltages(bus, vm, phase));
  const kind = isExact(result, step) ? "exact" : "predicted";
  const text = (value: number) => (all.length ? `${value.toFixed(3)} pu` : NONE);
  return [
    { label: `Lowest ${kind}`, value: text(all.reduce((a, b) => Math.min(a, b), Infinity)) },
    { label: `Highest ${kind}`, value: text(all.reduce((a, b) => Math.max(a, b), -Infinity)) },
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
  const { taps, banks, settled, exactLoop, matchesExact, errMean, errMax } = shown.result.controls;
  const known = hasControlResult(shown.result);
  const moved = (list: { before: unknown; after: unknown }[]) =>
    known ? `${list.filter(({ before, after }) => before !== after).length} of ${list.length}` : NONE;
  const match = matchesExact === null || exactLoop ? NONE : yesNo(matchesExact);
  return [
    { label: "Regulator units moved", value: moved(taps) },
    { label: "Banks switched", value: moved(banks) },
    { label: "Settled", value: known ? yesNo(settled) : NONE, warn: known && !settled },
    { label: "Matches exact loop", value: match, warn: matchesExact === false },
    ...extremes(shown),
    { label: "Mean error", value: error(errMean) },
    { label: "Largest error", value: error(errMax) },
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
  const { status, topology, result } = state;
  const step = stepShown(state);
  if (status === "missing") return ["This feeder could not be loaded. Reload the page or select another feeder."];
  const live = {
    slow: "Waiting for the model. After a quiet period it can take a minute to start.",
    unavailable: `The live model is not available. ${isImport(state.feeder) ? "Try again in a minute." : "The four scenarios still work."}`,
    limited: "Too many requests. Wait a minute and try again.",
    ready: null,
    loading: null,
  }[status];
  const list = live ? [live] : [];
  if (state.basemapProblem) list.push(state.basemapProblem);
  if (!topology || !result) return list;
  if (step === "overview" || step === "list") return list;
  if (step === "model") {
    if (state.basemap === "3d") list.push(IN_THE_CITY);
    if (isImport(state.feeder)) return [...list, ...importNotices(topology, state.basemap)];
    if (IEEE.has(state.feeder)) return [...list, ...ieeeNotices(topology, state.basemap)];
    if (state.basemap === "2d") list.push(topology.geographic
      ? "SMART-DS is a synthetic dataset placed on real streets. It is not a utility's network."
      : "Synthetic feeder without a real location. The streets and buildings are invented, for context only.");
    return list;
  }
  if (live && (result.load !== state.load || result.solar !== state.solar))
    list.push(`Still showing load ${result.load.toFixed(2)} and solar ${result.solar.toFixed(2)}.`);
  return [...list, ...(step === "flow" ? flowNotices(result) : controlNotices(topology, result))];
}

const IEEE = new Set(FEEDERS.filter((feeder) => feeder.subset === "IEEE test feeders").map((feeder) => feeder.name));
const ALL_PV = "Every generator is listed as PV and follows the solar slider.";

/** On the 3D map every network stands in the same place. */
const IN_THE_CITY =
  "Drawn along the streets of Noe Valley, San Francisco, for illustration. The network is not there, and distances are not to scale.";

function ieeeNotices({ totals }: Topology, basemap: State["basemap"]): string[] {
  return [
    basemap === "3d" ? "Published IEEE test feeder." : "Published IEEE test feeder without a real location. The streets and buildings are invented, for context only.",
    ...(totals.pv ? [ALL_PV] : []),
  ];
}

function importNotices({ geographic, totals }: Topology, basemap: State["basemap"]): string[] {
  return [
    "3PHUPFFM can be less accurate on networks unlike those it was trained on. The Results page shows the difference from the exact solver.",
    ...(geographic || basemap === "3d" ? [] : ["The file gives no longitude and latitude, so the map is not to scale."]),
    ...(totals.pv ? [ALL_PV] : []),
  ];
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

const KINDS: Record<Device["kind"], string> = {
  load: "Load", pv: "PV", transformer: "Transformer", regulator: "Regulator unit", bank: "Capacitor bank", source: "Source",
};

export type Item = Bus | Device | Line;

/** Anything on the map in words, with its voltages or control positions where the step shows them. */
export function describeItem(topology: Topology, item: Item, result: ScenarioResult | null, step: State["step"]) {
  const detail = "kind" in item ? describeDevice(topology, item, result, step)
    : "km" in item ? describeLine(topology, item) : describeBus(item, result, step);
  return { title: item.name, detail };
}

function describeLine({ buses }: Topology, { from, phases, km }: Line): string {
  const split = buses.find((bus) => bus.id === from)?.split ?? false;
  return [km ? `Line, ${Number(km.toFixed(3))} km` : "Closed switch", terminals(phases, split)].join(", ");
}

function describeBus(bus: Bus, result: ScenarioResult | null, step: State["step"]): string {
  const leg = Math.round((bus.kv * 1000) / Math.sqrt(3));
  const parts = ["Bus", bus.split ? `${leg}/${2 * leg} V service` : `${Number(bus.kv.toFixed(3))} kV`];
  if (step === "model" || !result) return [...parts, terminals(bus.phases, bus.split)].join(", ");
  const vm = voltages(result, step);
  const measured = bus.phases.map((phase, i) => {
    const value = vm[bus.row + i] ?? null;
    return `${bus.split ? `leg ${phase}` : "ABC"[phase - 1]} ${value === null ? "no voltage" : `${value.toFixed(4)} pu`}`;
  });
  return `${parts.join(", ")}. ${isExact(result, step) ? "Exact" : "Predicted"}: ${measured.join(", ")}`;
}

function describeDevice(topology: Topology, device: Device, result: ScenarioResult | null, step: State["step"]): string {
  const scale = { load: result?.load, pv: result?.solar }[device.kind as string] ?? 1;
  const parts = [KINDS[device.kind]];
  if (device.kva !== undefined && device.kind === "transformer") parts.push(`${Number(device.kva.toFixed(1))} kVA`);
  if (device.kw !== undefined) parts.push(power(device.kw * scale));
  if (device.kvar) parts.push(`${Number((device.kvar * scale).toFixed(1))} kvar`);
  const split = topology.buses.find((bus) => bus.id === device.bus)?.split ?? false;
  parts.push(terminals(device.phases, split && device.kind !== "transformer"));
  if (step !== "controls" || !result) return parts.join(", ");
  const index = topology.devices.filter((other) => other.kind === device.kind).indexOf(device);
  if (device.kind === "regulator") {
    const { before, after } = result.controls.taps[index]!;
    parts.push(after === null ? `tap ${before} at the start` : after === before ? `tap stays at ${before}` : `tap ${before} to ${after}`);
  } else if (device.kind === "bank") {
    const { before, after } = result.controls.banks[index]!;
    const word = (closed: boolean) => (closed ? "closed" : "open");
    parts.push(after === null ? `${word(before)} at the start` : after === before ? `stays ${word(before)}` : `${word(before)} to ${word(after)}`);
  }
  return parts.join(", ");
}

function terminals(phases: number[], split: boolean) {
  const names = phases.map((phase) => (split ? phase : "ABC"[phase - 1])).join(", ");
  return `${split ? "leg" : "phase"}${phases.length > 1 ? "s" : ""} ${names}`;
}

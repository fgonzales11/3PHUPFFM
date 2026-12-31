import type { Device, Flows, ScenarioResult, Topology } from "../shared/types.ts";
import type { Cell, Column, Row } from "./table.ts";

export const TABS = [
  ["buses", "Buses"], ["lines", "Lines"], ["transformers", "Transformers"], ["regulators", "Regulators"],
  ["banks", "Capacitor banks"], ["loads", "Loads"], ["pv", "PV"],
] as const;
export type Tab = (typeof TABS)[number][0];

export interface ResultTable {
  columns: Column[];
  rows: Row[];
  /** Shown in place of a table without rows. */
  empty: string;
  /** How to read the table. */
  note: string;
}

const fixed = (digits: number) => (value: number) => value.toFixed(digits);
/** A difference with its sign; one that rounds to zero has none. */
const signed = (digits: number) => (value: number) => {
  const text = Math.abs(value).toFixed(digits);
  return Number(text) === 0 ? text : `${value < 0 ? "−" : "+"}${text}`;
};
const plain = (value: number) => value.toLocaleString("en-US", { maximumFractionDigits: 3 });

const PU: Column[] = [
  { label: "Predicted (pu)", format: fixed(5) }, { label: "Calculated (pu)", format: fixed(5) }, { label: "Difference (pu)", format: signed(5) }];
const FLOW: Column[] = [
  { label: "Predicted current (A)", format: fixed(2) }, { label: "Calculated current (A)", format: fixed(2) },
  { label: "Difference (A)", format: signed(2) },
  { label: "Predicted power (kW)", format: fixed(2) }, { label: "Calculated power (kW)", format: fixed(2) },
  { label: "Difference (kW)", format: signed(2) }];

const AS_SAVED = "The controls are held as saved, so there is nothing to compare. Choose “After they act” to see where they move.";
const FROM_VOLTAGES = "Predicted currents and powers are worked out from the predicted voltages.";
const NO_IMPEDANCE = "Fuses and other lines with almost no impedance have a calculated value only, because there the smallest voltage error would decide the current. Closed switches are left out.";

/** Predicted against calculated values, one row per element and phase. */
export function resultTable(topology: Topology, result: ScenarioResult, tab: Tab, settled: boolean): ResultTable {
  const state = settled ? result.controls : result;
  const replaced = settled && result.controls.exactLoop;
  // Loops that never settle stop at any point of their cycle: their difference means nothing.
  const comparable = !replaced && state.errMean !== null;
  const compare = (predicted: number | null, exact: number | null): Cell[] => {
    const shown = replaced ? null : predicted;
    return [shown, exact, comparable && shown !== null && exact !== null ? shown - exact : null];
  };
  const buses = new Map(topology.buses.map((bus) => [bus.id, bus]));
  const phaseName = (phase: number, split: boolean) => (split ? `Leg ${phase}` : "ABC"[phase - 1]!);
  const row = (...cells: Cell[]): Row => ({ id: "", cells });
  const devices = (kind: Device["kind"]) => topology.devices.filter((device) => device.kind === kind);

  const voltage = (bus: number, phase: number) => {
    const { phases, row } = buses.get(bus)!;
    const at = phases.indexOf(phase);
    return at < 0 ? compare(null, null) : compare(state.vm[row + at] ?? null, state.exactVm[row + at] ?? null);
  };
  const flow = (at: number) => {
    const value = (flows: Flows | null | undefined, quantity: keyof Flows) => flows?.[quantity][at] ?? null;
    return (["amps", "kw"] as const).flatMap((quantity) =>
      compare(value(state.flows?.predicted, quantity), value(state.flows?.exact, quantity)));
  };

  switch (tab) {
    case "buses":
      return {
        columns: [{ label: "Bus" }, { label: "Phase" }, { label: "Nominal (kV)", format: plain }, ...PU],
        rows: topology.buses.flatMap((bus) => bus.phases.map((phase) => row(
          bus.name, phaseName(phase, bus.split), bus.split ? bus.kv / Math.sqrt(3) : bus.kv, ...voltage(bus.id, phase)))),
        empty: "This network has no buses.",
        note: "Voltage magnitude. A split-phase service has two legs instead of phases.",
      };
    case "lines":
      return {
        columns: [{ label: "Line" }, { label: "Phase" }, ...FLOW],
        rows: topology.lines.flatMap((line) => line.row === undefined ? [] : line.phases.map((phase, i) => row(
          line.name, phaseName(phase, buses.get(line.from)!.split), ...flow(line.row! + i)))),
        empty: "This network has no lines.",
        note: `At the start of each line; negative power flows towards the start. ${FROM_VOLTAGES} ${NO_IMPEDANCE}`,
      };
    case "transformers":
      return {
        columns: [{ label: "Transformer" }, { label: "Phase" }, { label: "Rating (kVA)", format: plain }, ...FLOW],
        rows: devices("transformer").flatMap((device) => device.phases.map((phase, i) => row(
          device.name, phaseName(phase, false), device.kva ?? null, ...flow(device.row! + i)))),
        empty: "This network has no transformers.",
        note: `At the primary side; negative power flows back to the primary side. ${FROM_VOLTAGES} The rating is that of all phases together.`,
      };
    case "regulators":
      return {
        columns: [{ label: "Regulator" }, { label: "Phase" }, { label: "Tap at start", format: plain }, { label: "Predicted tap", format: plain },
          { label: "Calculated tap", format: plain }, { label: "Difference", format: signed(0) }],
        rows: devices("regulator").map((device, i) => {
          const { before, after, exact } = result.controls.taps[i]!;
          return row(device.name, phasesOf(device, buses.get(device.bus)!.split), before, ...(settled ? compare(after, exact) : [null, null, null]));
        }),
        empty: "This network has no regulators.",
        note: settled ? "One row for each single-phase unit, in tap steps." : AS_SAVED,
      };
    case "banks": {
      const word = (closed: boolean | null) => (closed === null ? null : closed ? "Closed" : "Open");
      return {
        columns: [{ label: "Capacitor bank" }, { label: "Phases" }, { label: "Rating (kvar)", format: plain }, { label: "At start" },
          { label: "Predicted" }, { label: "Calculated" }, { label: "Difference" }],
        rows: devices("bank").map((device, i) => {
          const { before, after, exact } = result.controls.banks[i]!;
          const agree = comparable && after !== null && exact !== null ? (after === exact ? "Same" : "Different") : null;
          return row(device.name, phasesOf(device, false), device.kvar ?? null, word(before),
            ...(settled ? [replaced ? null : word(after), word(exact), agree] : [null, null, null]));
        }),
        empty: "This network has no switched capacitor banks.",
        note: settled ? "Position of each bank's switch." : AS_SAVED,
      };
    }
    case "loads":
    case "pv": {
      const [kind, name, total, scale] = tab === "loads"
        ? (["load", "Load", "Total load (kW)", result.load] as const) : (["pv", "PV", "Total PV (kW)", result.solar] as const);
      return {
        columns: [{ label: name }, { label: "Phase" }, { label: total, format: plain }, ...PU],
        rows: devices(kind).flatMap((device) => device.phases.map((phase) => row(
          device.name, phaseName(phase, buses.get(device.bus)!.split), device.kw === undefined ? null : device.kw * scale,
          ...voltage(device.bus, phase)))),
        empty: tab === "loads" ? "This network has no loads." : "This network has no PV.",
        note: "Voltage where it is connected. The power is an input, given for all its phases together.",
      };
    }
  }
}

const phasesOf = (device: Device, split: boolean) => device.phases.map((phase) => (split ? `Leg ${phase}` : "ABC"[phase - 1])).join(", ");

import { describe, expect, test } from "vitest";
import { resultTable, TABS } from "../src/app/results.ts";
import { bus, diverged, result, topology } from "./fixtures.ts";

const labels = (table: ReturnType<typeof resultTable>) => table.columns.map((column) => column.label);
const cells = (table: ReturnType<typeof resultTable>) => table.rows.map((row) => row.cells);

test("one tab for every kind of element", () => {
  expect(TABS.map(([, label]) => label)).toEqual(["Buses", "Lines", "Transformers", "Regulators", "Capacitor banks", "Loads", "PV"]);
});

describe("with the controls as saved", () => {
  const show = (tab: Parameters<typeof resultTable>[2], r = result(), t = topology()) => resultTable(t, r, tab, false);

  test("buses by phase", () => {
    expect(labels(show("buses"))).toEqual(["Bus", "Phase", "Nominal (kV)", "Predicted (pu)", "Calculated (pu)", "Difference (pu)"]);
    const rows = cells(show("buses"));
    expect(rows).toHaveLength(6);
    expect(rows[1]!.slice(0, 5)).toEqual(["bus 0", "B", 12.47, 0.94, 0.9402]);
    expect(rows[1]![5]).toBeCloseTo(-0.0002, 9);
    expect(rows[5]).toEqual(["bus 1", "C", 12.47, null, null, null]);
  });
  test("a split-phase service has legs and the voltage of one leg", () => {
    const rows = cells(show("buses", result(), topology({ buses: [bus(0, { kv: 0.2078, phases: [1, 2], split: true })] })));
    expect(rows.map((row) => row[1])).toEqual(["Leg 1", "Leg 2"]);
    expect(rows[0]![2]).toBeCloseTo(0.12, 4);
  });
  test("lines, without switches", () => {
    const t = topology();
    t.lines.push({ name: "switch", from: 0, to: 1, phases: [1, 2, 3], km: 0, path: [] });
    expect(labels(show("lines"))).toEqual(["Line", "Phase", "Predicted current (A)", "Calculated current (A)", "Difference (A)",
      "Predicted power (kW)", "Calculated power (kW)", "Difference (kW)"]);
    expect(cells(show("lines", result(), t))).toEqual([
      ["l1", "A", 101, 100, 1, 700.5, 700, 0.5], ["l1", "B", 100, 100, 0, 690, 690, 0], ["l1", "C", 100, 102, -2, 710, 712, -2]]);
  });
  test("transformers with their rating", () => {
    const t = topology({ lines: [], devices: [{ kind: "transformer", name: "t", bus: 0, to: 1, phases: [2], kva: 500, row: 1 }] });
    expect(labels(show("transformers", result(), t)).slice(0, 4)).toEqual(["Transformer", "Phase", "Rating (kVA)", "Predicted current (A)"]);
    expect(cells(show("transformers", result(), t))).toEqual([["t", "B", 500, 100, 100, 0, 690, 690, 0]]);
  });
  test("loads at the power of the scenario, with the voltage of their phases", () => {
    const table = show("loads", result({ load: 1.5 }));
    expect(labels(table)).toEqual(["Load", "Phase", "Total load (kW)", "Predicted (pu)", "Calculated (pu)", "Difference (pu)"]);
    expect(cells(table)).toEqual([["d", "A", 18, 0.99, 0.99, 0]]);
  });
  test("controls stand still, so nothing is compared", () => {
    expect(cells(show("regulators"))).toEqual([["r", "A", 0, null, null, null], ["r", "B", 0, null, null, null]]);
    expect(cells(show("banks"))).toEqual([["c", "A, B, C", 300, "Open", null, null, null]]);
  });
  test("no element, no row, and a sentence instead", () => {
    expect(show("pv").rows).toEqual([]);
    expect(show("pv").empty).toBe("This network has no PV.");
  });
});

describe("after the controls have acted", () => {
  const show = (tab: Parameters<typeof resultTable>[2], r = result()) => resultTable(topology(), r, tab, true);

  test("positions of regulators and banks", () => {
    expect(labels(show("regulators"))).toEqual(["Regulator", "Phase", "Tap at start", "Predicted tap", "Calculated tap", "Difference"]);
    expect(cells(show("regulators"))).toEqual([["r", "A", 0, 3, 2, 1], ["r", "B", 0, 0, 0, 0]]);
    expect(cells(show("banks"))).toEqual([["c", "A, B, C", 300, "Open", "Closed", "Closed", "Same"]]);
  });
  test("voltages and currents of that state", () => {
    expect(cells(show("buses"))[1]!.slice(3, 5)).toEqual([0.98, 0.9805]);
    expect(cells(show("lines"))[0]!.slice(2, 5)).toEqual([201, 200, 1]);
  });
  test("where the exact loop ran there is no prediction", () => {
    const base = result();
    const r = result({}, { exactLoop: true, errMean: null, errMax: null, flows: { ...base.controls.flows!, predicted: null } });
    expect(cells(show("buses", r))[1]!.slice(3)).toEqual([null, 0.9805, null]);
    expect(cells(show("lines", r))[0]!.slice(2, 5)).toEqual([null, 200, null]);
    expect(cells(show("regulators", r))[0]!.slice(2)).toEqual([0, null, 2, null]);
    expect(cells(show("banks", r))[0]!.slice(3)).toEqual(["Open", null, "Closed", null]);
  });
  test("two loops that never settle are not compared", () => {
    const r = result({}, { settled: false, matchesExact: null, errMean: null, errMax: null });
    expect(cells(show("buses", r))[1]!.slice(3)).toEqual([0.98, 0.9805, null]);
    expect(cells(show("regulators", r))[0]!.slice(2)).toEqual([0, 3, 2, null]);
  });
});

test.each([false, true])("no values without convergence (settled %s)", (settled) => {
  for (const tab of ["buses", "lines", "loads"] as const) {
    const table = resultTable(topology(), diverged(), tab, settled);
    expect(table.rows.length).toBeGreaterThan(0);
    for (const row of table.rows) expect(row.cells.slice(tab === "lines" ? 2 : 3).every((cell) => cell === null)).toBe(true);
  }
});

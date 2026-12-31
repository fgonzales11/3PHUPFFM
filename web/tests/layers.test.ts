import { describe, expect, test } from "vitest";
import { describeItem } from "../src/app/format.ts";
import { bounds, itemsAt, toFeatures } from "../src/app/layers.ts";
import { bus, diverged, result, topology } from "./fixtures.ts";

const properties = (collection: { features: { properties: unknown }[] }) =>
  collection.features.map((feature) => feature.properties as Record<string, unknown>);

describe("toFeatures", () => {
  test("a line without a route is drawn between its buses", () => {
    expect(toFeatures(topology(), null, 1, "worst").lines.features[0]!.geometry).toEqual({
      type: "LineString", coordinates: [[0, 0], [1, 0]] });
  });

  test("a line follows its route", () => {
    const t = topology();
    t.lines[0]!.path = [[0, 0], [0.5, 1], [1, 0]];
    expect(toFeatures(t, null, 1, "worst").lines.features[0]!.geometry).toMatchObject({
      coordinates: [[0, 0], [0.5, 1], [1, 0]] });
  });

  test("synthetic kilometres become degrees", () => {
    const { buses, lines } = toFeatures(topology({ geographic: false }), null, 1, "worst");
    expect(buses.features[1]!.geometry).toEqual({ type: "Point", coordinates: [1 / 111.32, 0] });
    expect(lines.features[0]!.geometry).toMatchObject({ coordinates: [[0, 0], [1 / 111.32, 0]] });
  });

  test("buses carry their voltage and a mark outside the limits", () => {
    expect(properties(toFeatures(topology(), result(), 2, 1).buses)).toEqual([
      { id: 0, value: 1, outside: false }, { id: 1, value: 0.99, outside: false }]);
    expect(properties(toFeatures(topology(), result(), 2, "worst").buses)).toEqual([
      { id: 0, value: 0.94, outside: true }, { id: 1, value: 1.06, outside: true }]);
  });

  test("step 3 shows the voltages after the controls have acted", () => {
    expect(properties(toFeatures(topology(), result(), 3, "worst").buses)[0]).toMatchObject({ value: 0.98 });
  });

  test("a bus is marked empty only where a voltage is missing", () => {
    expect(properties(toFeatures(topology(), diverged(), 2, "worst").buses)[0]).toEqual({ id: 0, empty: true });
    expect(properties(toFeatures(topology(), result(), 2, 3).buses)[1]).toEqual({ id: 1, empty: true });
    expect(properties(toFeatures(topology(), result(), 1, "worst").buses)[0]).toEqual({ id: 0 });
  });

  test("a bus without voltage has no value", () => {
    for (const buses of [toFeatures(topology(), diverged(), 2, "worst").buses, toFeatures(topology(), result(), 1, "worst").buses])
      for (const p of properties(buses)) expect(p).not.toHaveProperty("value");
  });

  test("step 1 shows all equipment, step 2 only the source", () => {
    const kinds = (step: 1 | 2) => properties(toFeatures(topology(), result(), step, "worst").devices).map((p) => p.kind);
    expect(kinds(1)).toEqual(["source", "regulator", "regulator", "bank", "load"]);
    expect(kinds(2)).toEqual(["source"]);
  });

  test("step 3 marks the controls that moved", () => {
    expect(properties(toFeatures(topology(), result(), 3, "worst").devices)).toEqual([
      { kind: "source", changed: false }, { kind: "regulator", changed: true },
      { kind: "regulator", changed: false }, { kind: "bank", changed: true }]);
    expect(properties(toFeatures(topology(), diverged(), 3, "worst").devices).some((p) => p.changed)).toBe(false);
  });
});

test("a drawn line leads back to its data", () => {
  const t = topology();
  t.lines.push({ ...t.lines[0]!, name: "l2" });
  expect(properties(toFeatures(t, null, 1, "worst").lines).map((p) => p.index)).toEqual([0, 1]);
});

test("itemsAt returns everything at one position", () => {
  const t = topology({ buses: [bus(0), bus(1, { x: 0 }), bus(2, { x: 0 }), bus(3)] });
  const found = itemsAt(t, 0, 0);
  expect(found.buses.map((b) => b.id)).toEqual([0, 1, 2]);
  expect(found.devices.map((d) => d.kind)).toEqual(["source", "regulator", "regulator", "bank", "load"]);
  expect(itemsAt(t, 3, 0)).toMatchObject({ buses: [{ id: 3 }], devices: [] });
});

test("bounds include routes", () => {
  const t = topology();
  t.lines[0]!.path = [[0, 0], [0.5, 2], [1, 0]];
  expect(bounds(t)).toEqual([[0, 0], [1, 2]]);
});

describe("describeItem", () => {
  const t = topology();
  const say = (index: number, step: 1 | 2 | 3, r = result()) => describeItem(t, t.devices[index]!, r, step);

  test("buses", () => {
    expect(describeItem(t, t.buses[0]!, result(), 1)).toEqual({ title: "bus 0", detail: "Bus, 12.47 kV, phases A, B, C" });
    expect(describeItem(t, t.buses[1]!, result(), 2).detail).toBe("Bus, 12.47 kV. Predicted: A 0.9900 pu, B 1.0600 pu, C no voltage");
  });
  test("a split-phase service names its legs", () => {
    const service = bus(0, { kv: 0.208, phases: [1, 2], split: true });
    expect(describeItem(t, service, result(), 1).detail).toBe("Bus, 120/240 V service, legs 1, 2");
    expect(describeItem(t, service, result(), 2).detail).toBe("Bus, 120/240 V service. Predicted: leg 1 1.0000 pu, leg 2 0.9400 pu");
  });
  test("voltages of the exact loop", () => {
    expect(describeItem(t, t.buses[0]!, result({}, { exactLoop: true }), 3).detail).toBe(
      "Bus, 12.47 kV. Exact: A 1.0000 pu, B 0.9800 pu, C 1.0100 pu");
  });
  test("lines and switches", () => {
    const [line] = t.lines;
    expect(describeItem(t, line!, result(), 2)).toEqual({ title: "l1", detail: "Line, 0.5 km, phases A, B, C" });
    expect(describeItem(t, { ...line!, km: 0, phases: [2] }, null, 1).detail).toBe("Closed switch, phase B");
  });
  test("power follows the scenario", () => {
    const scaled = result({ load: 1.3, solar: 0.2 });
    expect(say(4, 2, scaled).detail).toBe("Load, 16 kW, 5.2 kvar, phase A");
    expect(say(3, 1, scaled).detail).toBe("Capacitor bank, 300 kvar, phases A, B, C");
    const pv = { kind: "pv", name: "s", bus: 1, phases: [1], kw: 5 } as const;
    expect(describeItem(t, { ...pv, phases: [1] }, scaled, 1).detail).toBe("PV, 1 kW, phase A");
  });
  test("equipment", () => {
    expect(say(4, 1)).toEqual({ title: "d", detail: "Load, 12 kW, 4 kvar, phase A" });
    expect(say(3, 1).detail).toBe("Capacitor bank, 300 kvar, phases A, B, C");
    expect(say(1, 1).detail).toBe("Regulator unit, phase A");
  });
  test("controls before and after", () => {
    expect(say(1, 3).detail).toBe("Regulator unit, phase A, tap 0 to 3");
    expect(say(2, 3).detail).toBe("Regulator unit, phase B, tap stays at 0");
    expect(say(3, 3).detail).toBe("Capacitor bank, 300 kvar, phases A, B, C, open to closed");
    expect(say(1, 3, diverged()).detail).toBe("Regulator unit, phase A, tap 0 at the start");
  });
});

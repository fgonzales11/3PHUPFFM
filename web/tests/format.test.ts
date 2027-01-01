import { describe, expect, test } from "vitest";
import { busVoltage, notices, summary, tiles, voltageTitle } from "../src/app/format.ts";
import type { State } from "../src/app/store.ts";
import { bus, diverged, FEEDER, result, topology } from "./fixtures.ts";

const state = (change: Partial<State> = {}): State => ({
  feeder: FEEDER, topology: topology(), result: result(), load: 1, solar: 1, step: "model", phase: "worst", settled: false, status: "ready",
  basemap: "2d", basemapProblem: "", ...change,
});
const values = (s: State) => Object.fromEntries(tiles(s).map((tile) => [tile.label, tile.value]));
const SMARTDS = "SMART-DS is a synthetic dataset placed on real streets. It is not a utility's network.";

describe("busVoltage", () => {
  const vm = [1.0, 0.94, 1.01, 0.99, 1.06, null];
  test("worst is the phase farthest from 1.0", () => {
    expect(busVoltage(bus(0), vm, "worst")).toBe(0.94);
    expect(busVoltage(bus(1), vm, "worst")).toBe(1.06);
  });
  test("one phase", () => {
    expect(busVoltage(bus(0), vm, 2)).toBe(0.94);
    expect(busVoltage(bus(1), vm, 3)).toBeNull();
    expect(busVoltage(bus(0, { phases: [3], row: 2 }), vm, 3)).toBe(1.01);
    expect(busVoltage(bus(0, { phases: [3], row: 2 }), vm, 1)).toBeNull();
  });
  test("the legs of a split-phase service are not phases A and B", () => {
    const service = bus(0, { phases: [1, 2], split: true });
    expect(busVoltage(service, vm, 1)).toBeNull();
    expect(busVoltage(service, vm, "worst")).toBe(0.94);
  });
  test("nothing without voltages", () => expect(busVoltage(bus(0), Array(6).fill(null), "worst")).toBeNull());
});

describe("tiles", () => {
  test("network model", () => {
    expect(values(state())).toEqual({
      Buses: "2", Lines: "1", Transformers: "0", Loads: "1", PV: "0", "Regulator units": "2", "Cap banks": "1", "Total load": "8.34 MW",
    });
    expect(values(state({ load: 1.3 }))["Total load"]).toBe("10.85 MW");
  });
  test("power flow", () => {
    expect(values(state({ step: "flow" }))).toEqual({
      "Lowest predicted": "0.940 pu", "Highest predicted": "1.060 pu", "Buses outside limits": "2",
      "Convergence (model)": "99.9%", "Convergence (solver)": "Yes", "Mean error": "< 0.00001 pu", "Largest error": "0.00034 pu",
    });
    expect(tiles(state({ step: "flow" })).filter((tile) => tile.warn).map((tile) => tile.label)).toEqual(["Buses outside limits"]);
  });
  test("power flow of one phase", () => {
    expect(values(state({ step: "flow", phase: 1 }))).toMatchObject({
      "Lowest predicted": "0.990 pu", "Highest predicted": "1.000 pu", "Buses outside limits": "0",
    });
  });
  test("the limits belong to the allowed range", () => {
    const edge = result({ vm: [0.95, 1.05, 1.0, 1.0, 1.0, 1.0] });
    expect(values(state({ step: "flow", result: edge }))).toMatchObject({ "Buses outside limits": "0" });
  });
  test("an estimate is never rounded to certainty", () => {
    expect(values(state({ step: "flow", result: result({ pConverge: 0.99999 }) }))["Convergence (model)"]).toBe("> 99.9%");
    expect(values(state({ step: "flow", result: result({ pConverge: 0.0001 }) }))["Convergence (model)"]).toBe("< 0.1%");
  });
  test("controls", () => {
    expect(values(state({ step: "controls" }))).toEqual({
      "Regulator units moved": "1 of 2", "Banks switched": "1 of 1", Settled: "Yes", "Matches exact loop": "Yes",
      "Lowest predicted": "0.980 pu", "Highest predicted": "1.020 pu", "Mean error": "< 0.00001 pu", "Largest error": "0.00050 pu",
    });
  });
  test("voltages of the exact loop are not called predicted", () => {
    const exact = result({}, { exactLoop: true, errMean: null, errMax: null });
    expect(values(state({ step: "controls", result: exact }))).toMatchObject({
      "Matches exact loop": "–", "Lowest exact": "0.980 pu", "Highest exact": "1.020 pu", "Mean error": "–", "Largest error": "–" });
    expect(values(state({ step: "flow", result: exact }))).toHaveProperty("Lowest predicted");
    expect(voltageTitle(exact, "controls")).toBe("Voltage in pu, exact, after the controls have acted");
    expect(voltageTitle(result(), "controls")).toBe("Voltage in pu, predicted, after the controls have acted");
    expect(voltageTitle(exact, "flow")).toBe("Voltage in pu, predicted");
  });
  test("nothing to report without convergence", () => {
    expect(values(state({ step: "flow", result: diverged() }))).toEqual({
      "Lowest predicted": "–", "Highest predicted": "–", "Buses outside limits": "–",
      "Convergence (model)": "1.0%", "Convergence (solver)": "No", "Mean error": "–", "Largest error": "–",
    });
    expect(values(state({ step: "controls", result: diverged() }))).toMatchObject({ Settled: "–", "Matches exact loop": "–", "Regulator units moved": "–" });
  });
  test("the results page repeats the tiles of the state it shows, for all phases", () => {
    expect(tiles(state({ step: "results", phase: 1 }))).toEqual(tiles(state({ step: "flow" })));
    expect(tiles(state({ step: "results", settled: true }))).toEqual(tiles(state({ step: "controls" })));
    expect(notices(state({ step: "results", result: diverged() }))).toEqual(notices(state({ step: "flow", result: diverged() })));
    expect(tiles(state({ step: "list" }))).toEqual([]);
  });
  test("no tiles before a feeder is loaded", () => expect(tiles(state({ topology: null, result: null }))).toEqual([]));
});

test("summary of load by phase and solar", () => {
  expect(summary(state())).toBe("Load by phase: A 25% (2.10 MW) | B 50% (4.18 MW) | C 25% (2.07 MW) | Solar 7% of load (607 kW)");
  expect(summary(state({ load: 2, solar: 0.5 }))).toBe(
    "Load by phase: A 25% (4.20 MW) | B 50% (8.36 MW) | C 25% (4.13 MW) | Solar 2% of load (304 kW)");
  expect(summary(state({ load: 0 }))).toBe("No load | Solar 607 kW");
});

describe("notices", () => {
  const power = (r: State["result"]) => notices(state({ step: "flow", result: r }));
  const controls = (r: State["result"]) => notices(state({ step: "controls", result: r }));

  test("where the data comes from", () => {
    expect(notices(state())).toEqual([SMARTDS]);
    expect(notices(state({ topology: topology({ geographic: false }) }))).toEqual([
      "Synthetic feeder without a real location. The streets and buildings are invented, for context only."]);
  });
  test("the 3D map is an illustration, and a reason for going back to 2D comes first", () => {
    const streets = expect.stringContaining("Noe Valley, San Francisco");
    expect(notices(state({ basemap: "3d" }))).toEqual([streets]);
    expect(notices(state({ basemap: "3d", step: "flow", result: result({ vm: [1, 1, 1, 1, 1, 1] }) }))).not.toContainEqual(streets);
    expect(notices(state({ basemap: "3d", feeder: "ieee9500", topology: topology({ geographic: false }) }))).toEqual([streets, "Published IEEE test feeder."]);
    expect(notices(state({ basemapProblem: "No 3D here." }))).toEqual(["No 3D here.", SMARTDS]);
  });
  test("an IEEE test feeder", () => {
    const ieee = (pv: number) => notices(state({ feeder: "ieee9500", topology: topology({ geographic: false, totals: { ...topology().totals, pv } }) }));
    const place = "Published IEEE test feeder without a real location. The streets and buildings are invented, for context only.";
    expect(ieee(0)).toEqual([place]);
    expect(ieee(186)).toEqual([place, "Every generator is listed as PV and follows the solar slider."]);
  });
  test("nothing to add to a normal result", () => {
    expect(power(result())).toEqual([]);
    expect(controls(result())).toEqual([]);
  });
  test("no convergence", () => {
    expect(power(diverged())).toEqual(["The exact solver does not converge at this load, so no voltages are shown."]);
    expect(controls(diverged())).toEqual(["The exact solver does not converge at this load, so no voltages are shown."]);
  });
  test("a false alarm of the model", () => {
    expect(power(result({ pConverge: 0.09 }))).toEqual([
      "The model estimates a 9% chance of convergence, but the exact solver converges."]);
  });
  test("a miss of the model", () => {
    expect(power(diverged({ pConverge: 0.8 }))).toEqual([
      "The exact solver does not converge at this load, so no voltages are shown.",
      "The model missed this: it estimated an 80% chance of convergence."]);
    expect(power(diverged({ pConverge: 0.7 }))[1]).toBe("The model missed this: it estimated a 70% chance of convergence.");
  });
  test("controls", () => {
    expect(controls(result({ pConverge: 0.09 }, { exactLoop: true }))).toEqual([
      "The model's estimate was too low to act on, so the exact control loop was used."]);
    expect(controls(result({}, { settled: false, matchesExact: null }))).toEqual(["The controls keep switching and do not settle."]);
    expect(controls(result({}, { matchesExact: false }))).toEqual([
      "The predicted control positions differ from the exact control loop."]);
    expect(controls(result({}, { settled: false, matchesExact: false }))).toEqual([
      "The predicted controls keep switching, but the exact control loop settles."]);
    expect(controls(result({}, { ...diverged().controls }))).toEqual([
      "The power flow stops converging while the controls act, so no result is shown."]);
  });
  test("a feeder without controls", () => {
    const plain = topology();
    plain.totals = { ...plain.totals, regulators: 0, banks: 0 };
    expect(notices(state({ step: "controls", topology: plain, result: result({}, { taps: [], banks: [] }) }))).toEqual([
      "This feeder has no regulators or switched capacitor banks."]);
  });
  test("state of the live model comes first, with the result still shown", () => {
    expect(notices(state({ step: "flow", status: "slow", load: 2 }))).toEqual([
      "Waiting for the model. After a quiet period it can take a minute to start.",
      "Still showing load 1.00 and solar 1.00."]);
    expect(notices(state({ step: "flow", status: "unavailable", load: 2 }))[0]).toBe("The live model is not available. The four scenarios still work.");
    expect(notices(state({ step: "flow", status: "limited", load: 2 }))[0]).toBe("Too many requests. Wait a minute and try again.");
    expect(notices(state({ status: "missing", topology: null, result: null }))).toEqual(["This feeder could not be loaded. Reload the page or select another feeder."]);
  });
});

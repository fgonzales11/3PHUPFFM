import { describe, expect, test } from "vitest";
import { PRESETS, parseScenario, presetOf } from "../src/shared/scenario.ts";

const feeder = "p3rhs1_1247--p3rdt1205";
const parse = (load: string, solar = "1") => parseScenario(new URLSearchParams({ feeder, load, solar }));

describe("parseScenario", () => {
  test("reads a scenario", () => {
    expect(parse("1.3", "0.2")).toEqual({ feeder, load: 1.3, solar: 0.2 });
    expect(parse("10", "2")).toEqual({ feeder, load: 10, solar: 2 });
    expect(parse("0", "0.00")).toEqual({ feeder, load: 0, solar: 0 });
  });

  test("knows the generated networks", () => {
    const name = "syn_50hz_20000_230-400_europe_009";
    expect(parseScenario(new URLSearchParams({ feeder: name, load: "1", solar: "1" }))).toMatchObject({ feeder: name });
    expect(parseScenario(new URLSearchParams({ feeder: name.replace("009", "010"), load: "1", solar: "1" }))).toMatchObject({ status: 404 });
  });

  test("accepts every slider step", () => {
    for (let i = 0; i <= 200; i++) expect(parse(String(i * 0.05))).toMatchObject({ load: i / 20 });
  });

  test("rejects an unknown feeder", () => {
    for (const name of ["", "unknown", "../../.env", "toString", "__proto__"])
      expect(parseScenario(new URLSearchParams({ feeder: name, load: "1", solar: "1" }))).toMatchObject({ status: 404 });
  });

  test.each(["", "abc", "NaN", "Infinity", "-0.05", "10.05", "1.33", "1e1", " 1", "0x1"])("rejects load %j", (load) => {
    expect(parse(load)).toMatchObject({ status: 400 });
  });

  test("rejects solar out of range and missing values", () => {
    expect(parse("1", "2.05")).toMatchObject({ status: 400 });
    expect(parseScenario(new URLSearchParams({ feeder, solar: "1" }))).toMatchObject({ status: 400 });
    expect(parseScenario(new URLSearchParams({ feeder, load: "1" }))).toMatchObject({ status: 400 });
  });
});

test("presetOf finds the four presets", () => {
  expect(PRESETS.peak).toEqual({ label: "Peak load", load: 1.3, solar: 0.2 });
  expect(presetOf({ load: 0.6, solar: 1.5 })).toBe("solar");
  expect(presetOf({ load: 0.6, solar: 1.45 })).toBeNull();
});

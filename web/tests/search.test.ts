import { describe, expect, test } from "vitest";
import { ANY, filterNetworks, searchFeeders, type NetworkRow } from "../src/app/search.ts";
import { FEEDERS } from "../src/shared/scenario.ts";

const names = (rows: { name: string }[]) => rows.map((row) => row.name);

describe("searchFeeders", () => {
  test("nothing typed lists all", () => expect(searchFeeders("  ")).toHaveLength(1031));
  test("every word has to occur, in any field and case", () => {
    expect(names(searchFeeders("SMART rdt836"))).toEqual(["p3rhs0_1247--p3rdt836"]);
    const europe = searchFeeders("europe 20 kv");
    expect(europe.length).toBeGreaterThan(5);
    expect(europe.every((feeder) => feeder.name.includes("20000") && feeder.name.includes("europe"))).toBe(true);
    expect(names(searchFeeders("SMART (rdt [836"))).toEqual([]);
    expect(searchFeeders("no such network")).toEqual([]);
  });
});

describe("filterNetworks", () => {
  const row = (name: string, category: string, subset: string, buses: number, pv: number): NetworkRow => ({
    name, label: name, category, subset, totals: { buses, lines: 1, transformers: 1, loads: 1, pv, loadKw: 1 } });
  const rows = [row("a", "SMART-DS", "s1", 100, 0), row("b", "Generated", "Europe, 20 kV", 200, 3), row("c", "Generated", "Korea, 22.9 kV", 300, 0)];
  const found = (filter: Partial<typeof ANY>) => names(filterNetworks(rows, { ...ANY, ...filter }));

  test("each filter, and all together", () => {
    expect(found({})).toEqual(["a", "b", "c"]);
    expect(found({ category: "Generated" })).toEqual(["b", "c"]);
    expect(found({ subset: "Korea, 22.9 kV" })).toEqual(["c"]);
    expect(found({ text: "generated korea" })).toEqual(["c"]);
    expect(found({ minBuses: 200 })).toEqual(["b", "c"]);
    expect(found({ minBuses: 100, maxBuses: 200 })).toEqual(["a", "b"]);
    expect(found({ pv: "with" })).toEqual(["b"]);
    expect(found({ pv: "without" })).toEqual(["a", "c"]);
    expect(found({ category: "Generated", pv: "without", maxBuses: 250 })).toEqual([]);
  });
  test("a network without numbers is listed until a filter needs them", () => {
    const unknown = [{ ...rows[0]!, totals: null }];
    expect(filterNetworks(unknown, ANY)).toHaveLength(1);
    expect(filterNetworks(unknown, { ...ANY, minBuses: 1 })).toEqual([]);
    expect(filterNetworks(unknown, { ...ANY, pv: "without" })).toEqual([]);
  });
});

test("every category and sub-set of the catalogue is found by its own words", () => {
  for (const subset of new Set(FEEDERS.map((feeder) => feeder.subset))) expect(searchFeeders(subset).length).toBeGreaterThan(0);
});

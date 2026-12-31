import { describe, expect, test } from "vitest";
import { KM } from "../src/app/layers.ts";
import { surroundings } from "../src/app/surroundings.ts";
import { bus, topology } from "./fixtures.ts";

const NAME = "syn_50hz_20000_230-400_europe_008";
const feeder = (name = NAME) => topology({
  name, geographic: false,
  buses: [bus(0, { x: 0, y: 0 }), bus(1, { x: 1.2, y: 0.4 }), bus(2, { x: 1.25, y: 0.45, kv: 0.4 })],
  lines: [
    { name: "primary", from: 0, to: 1, phases: [1, 2, 3], km: 1.6, path: [], row: 0 },
    { name: "service", from: 1, to: 2, phases: [1, 2, 3], km: 0.1, path: [], row: 3 }],
  devices: [{ kind: "source", name: "Source", bus: 0, phases: [1, 2, 3] }, { kind: "load", name: "d", bus: 2, phases: [1], kw: 12, kvar: 4 }],
});
const kinds = (t = feeder()) => new Set(surroundings(t).features.map((f) => f.properties!.kind as string));
const of = (kind: string, t = feeder()) => surroundings(t).features.filter((f) => f.properties!.kind === kind);

describe("surroundings", () => {
  test("a generated network gets blocks, streets and roads", () => {
    for (const kind of ["block", "street", "road", "building"]) expect(kinds()).toContain(kind);
  });

  test("a real place and an imported network get none", () => {
    expect(surroundings(topology()).features).toEqual([]);
    expect(surroundings(feeder("import-AAAAAAAAAAAAAAAAAAAAAA")).features).toEqual([]);
  });

  test("they stay the same for a network and differ between networks", () => {
    expect(surroundings(feeder())).toEqual(surroundings(feeder()));
    expect(surroundings(feeder())).not.toEqual(surroundings(feeder("syn_50hz_20000_230-400_europe_009")));
  });

  test("a building stands at each load", () => {
    const [building, ...others] = of("building");
    expect(others).toEqual([]);
    const ring = (building!.geometry as { coordinates: number[][][] }).coordinates[0]!;
    const [xs, ys] = [0, 1].map((axis) => ring.map((point) => point[axis]! * KM)) as [number[], number[]];
    expect(Math.min(...xs)).toBeLessThan(1.25);
    expect(Math.max(...xs)).toBeGreaterThan(1.25);
    expect(Math.min(...ys)).toBeLessThan(0.45);
    expect(Math.max(...ys)).toBeGreaterThan(0.45);
  });

  test("a street follows each primary line, but no service line", () => {
    const ends = of("street").map((f) => JSON.stringify((f.geometry as { coordinates: number[][] }).coordinates));
    expect(ends).toContain(JSON.stringify([[0, 0], [1.2 / KM, 0.4 / KM]]));
    expect(ends).not.toContain(JSON.stringify([[1.2 / KM, 0.4 / KM], [1.25 / KM, 0.45 / KM]]));
  });

  test("polygons are closed and every position is a number", () => {
    for (const { geometry } of surroundings(feeder()).features) {
      const points = geometry.type === "Polygon" ? geometry.coordinates[0]! : geometry.coordinates;
      expect(points.flat().every(Number.isFinite)).toBe(true);
      if (geometry.type === "Polygon") expect(points.at(-1)).toEqual(points[0]);
    }
  });

  test("they reach past the network on every side", () => {
    const xs = surroundings(feeder()).features.flatMap((f) =>
      (f.geometry.type === "Polygon" ? f.geometry.coordinates[0]! : f.geometry.coordinates).map((p) => p[0]! * KM));
    expect(Math.min(...xs)).toBeLessThan(-0.5);
    expect(Math.max(...xs)).toBeGreaterThan(1.75);
  });

  test("a network at a single point still gets surroundings", () => {
    const t = topology({ name: NAME, geographic: false, buses: [bus(0, { x: 0 }), bus(1, { x: 0 })] });
    expect(kinds(t)).toContain("block");
  });
});

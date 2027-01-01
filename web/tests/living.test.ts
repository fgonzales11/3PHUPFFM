import { beforeAll, describe, expect, test } from "vitest";
import { COLOURS, CONTROL_COLOURS, rgb, voltageColour } from "../src/app/colours.ts";
import { BUILDING, createGround, type Ground, ROAD } from "../src/app/living/ground.ts";
import { group, layOut, reachOf } from "../src/app/living/layout.ts";
import { build, paint, SILVER } from "../src/app/living/model.ts";
import { findSpots, type Spot } from "../src/app/living/streets.ts";
import type { Device, Topology } from "../src/shared/types.ts";
import { bus, diverged, result, topology } from "./fixtures.ts";

const BLOCK = 100, WIDTH = 10, SET_BACK = 6, HEIGHT = 9, CENTRE: [number, number] = [500, -500];
const STREETS = [-400, -300, -200, -100, 0, 100, 200, 300, 400];

/** Tiles of square blocks, with one building in each, in the basemap's own format. */
function town(...tiles: [number, number][]): Ground {
  const ground = createGround();
  for (const [tx, ty] of tiles) addTile(ground, tx, ty);
  return ground;
}

function addTile(ground: Ground, tx: number, ty: number) {
  const unit = (metres: number) => Math.round(metres * 16);
  const op: number[] = [], oa: number[] = [], oi: number[] = [];
  for (const across of [false, true]) for (const middle of STREETS)
    for (let along = -500; along <= 500; along += 10) {
      const n = op.length / 4;
      for (const side of [-1, 1]) {
        const off = middle + (side * WIDTH) / 2;
        op.push(unit(across ? off : along), 0, unit(across ? along : off), (along + 500) * 4);
        oa.push(30, side < 0 ? 0 : 255, 50, 0);
      }
      if (along < 500) oi.push(n, n + 1, n + 2, n + 1, n + 3, n + 2);
    }
  ground.addGround(tx, ty, { op: new Int16Array(op), oa: new Uint8Array(oa), oi: new Uint16Array(oi) });
  const p: number[] = [], i: number[] = [];
  for (const x of STREETS.slice(0, -1)) for (const z of STREETS.slice(0, -1)) {
    const inset = WIDTH / 2 + SET_BACK, n = p.length / 4, [x0, x1, z0, z1] = [x + inset, x + BLOCK - inset, z + inset, z + BLOCK - inset];
    for (const y of [0, HEIGHT]) for (const [cx, cz] of [[x0, z0], [x1, z0], [x1, z1], [x0, z1]] as const) p.push(unit(cx), unit(y), unit(cz), 0);
    for (let k = 0; k < 4; k++) i.push(n + k, n + ((k + 1) % 4), n + k + 4, n + ((k + 1) % 4), n + ((k + 1) % 4) + 4, n + k + 4);
    i.push(n + 4, n + 5, n + 6, n + 4, n + 6, n + 7);
  }
  ground.addBuildings(tx, ty, { p: new Int16Array(p), i: new Uint16Array(i) });
}

/** A source and a street of poles, each with a transformer's low side that supplies two customers of their own. */
function feeder(poles: number): Topology {
  const buses = [], lines = [], devices: Device[] = [{ kind: "source", name: "Source", bus: 0, phases: [1, 2, 3] }];
  for (let n = 0; n < poles; n++) {
    const id = n * 3;
    buses.push(bus(id, { x: n, y: n % 5 }), bus(id + 1, { kv: 0.24, x: n + 0.1, y: n % 5 }), bus(id + 2, { kv: 0.24, x: n + 0.2, y: n % 5 }));
    if (n) lines.push({ name: `l${n}`, from: Math.floor((n - 1) / 2) * 3, to: id, phases: [1, 2, 3], km: 0.1, path: [], row: 0 });
    lines.push({ name: `s${n}`, from: id, to: id + 1, phases: [1], km: 0.02, path: [], row: 0 },
      { name: `t${n}`, from: id, to: id + 2, phases: [1], km: 0.02, path: [], row: 0 });
    devices.push({ kind: "load", name: `d${n}`, bus: id + 1, phases: [1], kw: 5, kvar: 1 }, { kind: "load", name: `e${n}`, bus: id + 2, phases: [1], kw: 5, kvar: 1 });
  }
  return topology({ buses, lines, devices });
}

let ground: Ground, spots: Spot[];
beforeAll(() => {
  ground = town([0, 0]);
  spots = findSpots(ground, ...CENTRE, 400);
});

test("low voltages are yellow, good ones green and high ones red", () => {
  const hue = (value: number) => {
    const [r, g, b] = voltageColour(value);
    return b < 110 && r > 200 && g > 170 ? "yellow" : g > r && g > b ? "green" : r > 2 * g && r > 2 * b ? "red" : "other";
  };
  expect([0.8, 0.9, 0.93, 0.95].map(hue)).toEqual(Array(4).fill("yellow"));
  expect([0.97, 0.98, 1.0, 1.02, 1.045].map(hue)).toEqual(Array(5).fill("green"));
  expect([1.05, 1.07, 1.1, 1.2].map(hue)).toEqual(Array(4).fill("red"));
});

test("the ground tells streets from buildings", () => {
  expect(ground.at(500, -500) & ROAD).toBe(ROAD);
  expect(ground.at(550, -450)).toBe(BUILDING);
  expect(ground.at(550, -492)).toBe(0);
  expect(ground.roads).toHaveLength(18);
  const hit = ground.firstWall(550, -500, 550, -450)!;
  expect(hit).toMatchObject({ x: 550, normalZ: -1, foot: 0, top: HEIGHT });
  expect(hit.distance).toBeCloseTo(WIDTH / 2 + SET_BACK);
  expect(ground.firstWall(500, -500, 600, -500)).toBeNull();
});

describe("poles and loads", () => {
  test("a pole stands at the kerb, and its wires pass no building", () => {
    expect(spots.length).toBeGreaterThan(200);
    for (const spot of spots) {
      expect(ground.at(spot.x, spot.z)).toBe(0);
      const toStreet = Math.min(...[spot.x - 500, spot.z + 500].map((v) => Math.abs(v - Math.round(v / BLOCK) * BLOCK)));
      expect(toStreet).toBeGreaterThan(WIDTH / 2);
      expect(toStreet).toBeLessThan(WIDTH / 2 + 4);
      for (const { to } of spot.links) expect(ground.firstWall(spot.x, spot.z, spots[to]!.x, spots[to]!.z)).toBeNull();
    }
  });

  test("the order in which tiles arrive changes nothing", () => {
    const place = (...tiles: [number, number][]) => {
      const ground = town(...tiles), spots = findSpots(ground, 1000, -1000, 700);
      return { spots, layout: layOut(group(feeder(40)), spots, ground, 1000, -1000) };
    };
    const wanted = place([0, 0], [0, 1], [1, 0], [1, 1]);
    expect(wanted.layout).not.toBeNull();
    expect(place([1, 1], [0, 1], [1, 0], [0, 0])).toEqual(wanted);
    expect(place([1, 0], [1, 1], [0, 0], [0, 1])).toEqual(wanted);
  });

  test("a network follows the streets, each load on the side of a building", () => {
    const network = group(feeder(40)), layout = layOut(network, spots, ground, ...CENTRE)!;
    expect(network.sites).toHaveLength(40);
    expect(new Set(layout.sites.map((site) => site.spot)).size).toBe(40);
    for (const { from, to, spots: way } of layout.routes) {
      expect([way[0], way.at(-1)]).toEqual([layout.sites[from]!.spot, layout.sites[to]!.spot]);
      for (let n = 1; n < way.length; n++) expect(spots[way[n - 1]!]!.links.map((link) => link.to)).toContain(way[n]);
    }
    expect(layout.services).toHaveLength(80);
    expect(layout.services.filter((service) => service.wall).length).toBeGreaterThan(70);
    for (const { x, z, normalX, normalZ, wall } of layout.services) {
      if (!wall) continue;
      expect(ground.at(x + normalX, z + normalZ)).toBe(0);                 // in front of the wall, not on the roof
      expect(ground.at(x - normalX, z - normalZ)).toBe(BUILDING);
      expect(wall.top).toBe(HEIGHT);
    }
  });

  test("too few streets for a network", () => {
    expect(layOut(group(feeder(40)), spots.slice(0, 10), ground, ...CENTRE)).toBeNull();
    expect(reachOf(1)).toBe(200);
    expect(reachOf(1e6)).toBe(2400);
  });
});

describe("the drawing", () => {
  const colours = (bytes: number[]) => new Set(Array.from({ length: bytes.length / 4 }, (_, n) => bytes.slice(n * 4, n * 4 + 4).join()));
  const draw = (net: Topology) => build(net, layOut(group(net), spots, ground, ...CENTRE)!, spots, () => 20);

  test("everything stands on the ground, and can be clicked", () => {
    const net = feeder(20), model = draw(net);
    for (const numbers of [model.solids.position, model.wires.from, model.wires.to, model.halos.from]) {
      expect(numbers.length).toBeGreaterThan(0);
      expect(numbers.every(Number.isFinite)).toBe(true);
    }
    const heights = model.wires.from.filter((_, n) => n % 3 === 1);
    expect(Math.min(...heights)).toBeGreaterThan(20 + 2);
    const items = new Set(model.marks.flatMap((mark) => mark.items));
    for (const item of [...net.buses, ...net.devices]) expect(items.has(item)).toBe(true);
  });

  test("the primary lines are silver on every page, the buses and the way to the loads have the voltage's colour", () => {
    const net = feeder(20), vm = net.buses.flatMap((bus) => (bus.kv < 1 ? [0.94, 0.94, 0.94] : [1, 1, 1])), model = draw(net);
    const low = `${voltageColour(0.94).join()},255`, good = `${voltageColour(1).join()},255`, silver = `${SILVER.join()},0`;
    for (const step of ["flow", "controls"] as const) {
      const { wires, halos, fills, glows } = paint(model, net, result({ vm }, { vm }), step, "worst");
      const ofWire = Array.from({ length: wires.length / 8 }, (_, n) => [wires.slice(n * 8, n * 8 + 4).join(), wires.slice(n * 8 + 4, n * 8 + 8).join()]);
      model.wires.secondary.forEach((secondary, n) => {
        if (!secondary) expect(ofWire[n]).toEqual([silver, silver]);
        else for (const end of ofWire[n]!) expect(end).not.toBe(silver);
      });
      expect(new Set(model.wires.secondary)).toEqual(new Set([true, false]));
      expect(model.halos.secondary.every(Boolean)).toBe(true);
      expect(colours(halos)).toContain(low);
      for (const marks of [fills, glows]) for (const colour of [low, good]) expect(colours(marks)).toContain(colour);
    }
    expect(colours(paint(model, net, result({ vm }), "model", "worst").glows)).toEqual(new Set(["0,0,0,0"]));
  });

  test("silver without a glow in the network model, the voltage's colour in the other steps", () => {
    const net = topology({ devices: topology().devices.filter((device) => device.to === undefined) }), model = draw(net);
    const modelStep = paint(model, net, result(), "model", "worst");
    expect(colours(modelStep.wires)).toEqual(new Set([`${SILVER.join()},0`]));
    expect(colours(modelStep.halos)).toEqual(new Set([`${SILVER.join()},0`]));
    const first = (step: "flow" | "controls") => paint(model, net, result(), step, "worst");
    expect(colours(first("flow").glows)).toContain(`${voltageColour(0.94).join()},255`);
    expect(colours(first("controls").glows)).toContain(`${voltageColour(0.98).join()},255`);
    const bank = (step: "model" | "controls") => colours(paint(model, net, result(), step, "worst").fills);
    expect(bank("model")).toContain(`${rgb(COLOURS.bank).join()},255`);
    expect(bank("controls")).toContain(`${rgb(CONTROL_COLOURS.bank).join()},255`);       // green there is a good voltage
    expect(colours(paint(model, net, result(), "flow", 2).glows)).toContain(`${voltageColour(0.94).join()},255`);
  });

  test("no glow without voltages", () => {
    const net = feeder(1), model = draw(net);
    const { halos } = paint(model, topology(), diverged(), "flow", "worst");
    expect(halos.filter((_, n) => n % 4 === 3).every((alpha) => alpha === 0)).toBe(true);
  });
});

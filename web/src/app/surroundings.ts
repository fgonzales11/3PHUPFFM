import type { Feature, FeatureCollection, LineString, Polygon, Position } from "geojson";
import { isImport } from "../shared/scenario.ts";
import type { Topology } from "../shared/types.ts";
import { KM } from "./layers.ts";

type Kind = "wood" | "field" | "water" | "block" | "park" | "building" | "street" | "road";
type XY = readonly [number, number];

/** Side of a street block, km. */
const BLOCK = 0.12;

/** An invented townscape behind a generated network, which has no real place. It depends only
 * on the network, so it is the same on every visit. Empty where it would mislead: for a
 * network with coordinates and for an imported one. */
export function surroundings(topology: Topology): FeatureCollection<Polygon | LineString> {
  const features: Feature<Polygon | LineString>[] = [];
  const collection = { type: "FeatureCollection" as const, features };
  if (topology.geographic || isImport(topology.name)) return collection;

  const chance = seeded(topology.name);
  const xs = topology.buses.map((bus) => bus.x), ys = topology.buses.map((bus) => bus.y);
  const [west, east, south, north] = [least(xs), -least(xs.map((x) => -x)), least(ys), -least(ys.map((y) => -y))];
  const middle: XY = [(west + east) / 2, (south + north) / 2];
  const span = Math.max(east - west, north - south);
  const reach = 1.5 * span + 0.3;                       // from the middle; wide screens show more than the network

  // Streets follow a turned grid that bends slightly. (u, v): km along the grid.
  const turn = (chance(0, 0, 1) - 0.5) * 0.8, bend = chance(0, 0, 2) * 6;
  const [cos, sin] = [Math.cos(turn), Math.sin(turn)];
  const place = (u: number, v: number): XY => {
    const [a, b] = [u + 0.035 * Math.sin(5 * v + bend), v + 0.035 * Math.sin(4 * u + 2 * bend)];
    return [middle[0] + a * cos - b * sin, middle[1] + a * sin + b * cos];
  };
  const cell = ({ x, y }: { x: number; y: number }, size: number): XY => {
    const [dx, dy] = [x - middle[0], y - middle[1]];
    return [Math.floor((dx * cos + dy * sin) / size), Math.floor((dy * cos - dx * sin) / size)];
  };

  const area = (kind: Kind, ring: XY[]) => features.push({
    type: "Feature", properties: { kind }, geometry: { type: "Polygon", coordinates: [[...ring, ring[0]!].map(degrees)] } });
  const way = (kind: Kind, path: XY[]) => features.push({
    type: "Feature", properties: { kind }, geometry: { type: "LineString", coordinates: path.map(degrees) } });
  /** Points from (u, v) to (u2, v2), close enough together to follow the bends. */
  const along = (u: number, v: number, u2: number, v2: number, step: number): XY[] => {
    const n = Math.max(1, Math.ceil(Math.hypot(u2 - u, v2 - v) / step));
    return Array.from({ length: n + 1 }, (_, k) => place(u + ((u2 - u) * k) / n, v + ((v2 - v) * k) / n));
  };

  // Countryside: large plots between main roads.
  const plot = 4 * BLOCK * Math.max(1, Math.round(span / (32 * BLOCK)));
  const plots = Math.ceil(reach / plot), step = Math.max(BLOCK, plot / 8);
  const settled = new Set(topology.buses.map((bus) => cell(bus, plot).join()));
  for (let i = -plots; i < plots; i++)
    for (let j = -plots; j < plots; j++) {
      const [u, v, luck] = [i * plot, j * plot, chance(i, j, 3)];
      if (!settled.has(`${i},${j}`) && luck < 0.06) {
        const centre = [u + plot / 2, v + plot / 2] as const;
        area("water", Array.from({ length: 24 }, (_, k) => {
          const angle = (k * Math.PI) / 12;
          const radius = plot * (0.3 + 0.06 * Math.sin(2 * angle + 6 * luck / 0.06) + 0.04 * Math.sin(3 * angle));
          return place(centre[0] + 1.3 * radius * Math.cos(angle), centre[1] + radius * Math.sin(angle));
        }));
      } else if (luck < 0.5) {
        area(luck < 0.24 ? "wood" : "field", [
          ...along(u, v, u + plot, v, step), ...along(u + plot, v, u + plot, v + plot, step),
          ...along(u + plot, v + plot, u, v + plot, step), ...along(u, v + plot, u, v, step)]);
      }
    }

  // Town: street blocks around the buses. Four neighbours share their use, and some streets are left out.
  const loads = topology.devices.filter((device) => device.kind === "load");
  const at = new Map(topology.buses.map((bus) => [bus.id, bus]));
  const built = new Set(loads.map((load) => cell(at.get(load.bus)!, BLOCK).join()));
  const town = new Map<string, XY>();
  for (const bus of topology.buses) {
    const [i, j] = cell(bus, BLOCK);
    for (const a of [i - 1, i, i + 1]) for (const b of [j - 1, j, j + 1]) town.set(`${a},${b}`, [a, b]);
  }
  for (const [key, [i, j]] of town) {
    const [u, v] = [i * BLOCK, j * BLOCK];
    const park = !built.has(key) && chance(Math.floor(i / 2), Math.floor(j / 2), 4) < 0.22;
    area(park ? "park" : "block", [place(u, v), place(u + BLOCK, v), place(u + BLOCK, v + BLOCK), place(u, v + BLOCK)]);
  }
  for (const [i, j] of town.values()) {
    const [u, v] = [i * BLOCK, j * BLOCK];
    if (chance(i, j, 5) < 0.8) way("street", [place(u, v), place(u + BLOCK, v)]);
    if (chance(i, j, 6) < 0.8) way("street", [place(u, v), place(u, v + BLOCK)]);
  }

  // Primary lines run along streets, as they mostly do.
  for (const line of topology.lines) {
    const [from, to] = [at.get(line.from)!, at.get(line.to)!];
    if (Math.min(from.kv, to.kv) >= 1 && line.km > 0) way("street", [[from.x, from.y], [to.x, to.y]]);
  }
  for (let i = -plots; i <= plots; i++) {
    if (chance(i, 0, 7) < 0.6) way("road", along(i * plot, -plots * plot, i * plot, plots * plot, step));
    if (chance(i, 0, 8) < 0.6) way("road", along(-plots * plot, i * plot, plots * plot, i * plot, step));
  }

  // A building at each load, larger for a larger load.
  const demand = new Map<number, number>();
  for (const load of loads) demand.set(load.bus, (demand.get(load.bus) ?? 0) + (load.kw ?? 0));
  for (const [id, kw] of demand) {
    const { x, y } = at.get(id)!;
    const long = Math.min(0.03, 0.007 + 0.0012 * Math.sqrt(Math.max(kw, 0))) / 2, wide = long * (0.6 + 0.3 * chance(id, 0, 9));
    area("building", ([[-long, -wide], [long, -wide], [long, wide], [-long, wide]] as const).map(([a, b]) =>
      [x + a * cos - b * sin, y + a * sin + b * cos]));
  }
  return collection;
}

const degrees = ([x, y]: XY): Position => [x / KM, y / KM];

const least = (values: number[]) => values.reduce((a, b) => Math.min(a, b), Infinity);

/** Repeatable numbers from 0 to 1, one for each place (i, j) and purpose. */
function seeded(name: string) {
  let seed = 2166136261;
  for (const letter of name) seed = Math.imul(seed ^ letter.charCodeAt(0), 16777619);
  return (i: number, j: number, purpose: number) => {
    let h = seed ^ Math.imul(i, 374761393) ^ Math.imul(j, 668265263) ^ Math.imul(purpose, 1274126177);
    h = Math.imul(h ^ (h >>> 15), 2246822519);
    h = Math.imul(h ^ (h >>> 13), 3266489917);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
}

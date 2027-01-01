import type { Bus, Device, ScenarioResult, Topology } from "../../shared/types.ts";
import { COLOURS, CONTROL_COLOURS, type Rgb, rgb, voltageColour } from "../colours.ts";
import { busVoltage, isOutside, type Item, voltages } from "../format.ts";
import { movedControls } from "../layers.ts";
import type { Phase, Step } from "../store.ts";
import type { Layout, Service, Site } from "./layout.ts";
import type { Spot } from "./streets.ts";

/** A network as the 3D basemap draws it: numbers for its buffers, without anything of WebGL. */
export interface Model {
  /** Poles, crossarms and equipment: triangles in metres, and a colour with the object's width (a quarter metre a step). */
  solids: { position: number[]; colour: number[] };
  /** Conductors, one for every phase. */
  wires: Strand;
  /** One line along each secondary run and drop to a load, for the glow. */
  halos: Strand;
  marks: Mark[];
  /** What a click can find, besides the marks. */
  routes: { points: Vector[]; items: Item[] }[];
}
type Vector = [number, number, number];
/** Straight pieces of line. Each has two ends, and each end lies at a share `t` of the way between two buses. */
export interface Strand { from: number[]; to: number[]; busA: number[]; busB: number[]; t0: number[]; t1: number[];
  /** Whether a piece takes the colour of its voltage: a secondary run or a drop to a load. Other lines stay silver. */
  secondary: boolean[] }
/** A round symbol that faces the reader. */
export interface Mark {
  at: Vector;
  /** In metres, and at least so many pixels. */
  radius: number;
  pixels: number;
  show: { bus: Bus } | { devices: Device[] };
  items: Item[];
}

export const SILVER = rgb("#C9D0D6");
const DARK = rgb("#6B7A80"), WOOD = rgb("#7A6350"), ARM = rgb("#6B5D50"), STEEL = rgb("#9AA3A8"), METER = rgb("#AEB6BA"), PANEL = rgb("#1E3A66");
const POLE = 10.7, TIER = 1.9, LOW = 7.4, LOW_TIER = 0.5, DROP_FROM = 6.9;
const PIECES = 6;                            // straight pieces of a sagging wire
const RADII = { load: 0.85, pv: 1, transformer: 1, regulator: 1.5, bank: 1.5, source: 2 };
const PIXELS = { load: 3.5, pv: 4.5, transformer: 4, regulator: 7, bank: 7, source: 8 };
const ORDER: Device["kind"][] = ["source", "regulator", "bank", "transformer"];

const heightOf = (low: boolean, tier: number) => (low ? LOW - LOW_TIER * Math.min(tier, 3) : POLE + TIER * Math.min(tier, 4));
/** Places of the conductors on a crossarm, to one side and up. */
const arrange = (phases: number, low: boolean): [number, number][] =>
  low ? Array.from({ length: phases }, (_, i) => [0.24, -0.14 * i])
    : phases === 1 ? [[0.45, 0.12]] : phases === 2 ? [[-0.8, 0.12], [0.8, 0.12]] : [[-1.1, 0.12], [0.4, 0.12], [1.1, 0.12]];

export function build(topology: Topology, { sites, routes, services }: Layout, spots: Spot[], height: (x: number, z: number) => number): Model {
  const index = new Map(topology.buses.map((bus, i) => [bus.id, i]));
  const solids = createSolids(), wires = strand(), halos = strand(), marks: Mark[] = [];
  const poles = new Map<number, Pole>();
  const poleAt = (n: number): Pole => {
    if (!poles.has(n)) poles.set(n, { ground: height(spots[n]!.x, spots[n]!.z), axisX: 0, axisZ: 0, arms: [] });
    return poles.get(n)!;
  };
  for (const site of sites) poleAt(site.spot);

  // The crossarms of a pole stand square to most of its wires: angles are added up doubled, so that opposite ways agree.
  const spans = routes.map(({ spots: way }) => way.slice(1).map((to, i) => {
    const a = spots[way[i]!]!, b = spots[to]!, length = Math.hypot(b.x - a.x, b.z - a.z) || 1;
    return { from: way[i]!, to, length, x: (b.x - a.x) / length, z: (b.z - a.z) / length };
  }));
  for (const span of spans.flat()) for (const end of [span.from, span.to]) {
    const pole = poleAt(end);
    pole.axisX += span.x * span.x - span.z * span.z;
    pole.axisZ += 2 * span.x * span.z;
  }
  const lateral = (pole: Pole, span: { x: number; z: number }) => {
    const angle = Math.atan2(pole.axisZ, pole.axisX) / 2, armX = -Math.sin(angle), armZ = Math.cos(angle);
    const agree = armX * -span.z + armZ * span.x;
    return Math.abs(agree) > 0.75 ? [Math.sign(agree) * armX, Math.sign(agree) * armZ] as const : [-span.z, span.x] as const;
  };

  const found: Model["routes"] = [];
  routes.forEach((route, n) => {
    const line = topology.lines[route.line]!, [busA, busB] = [index.get(line.from)!, index.get(line.to)!];
    const at = heightOf(route.low, route.tier), places = arrange(line.phases.length, route.low);
    const total = spans[n]!.reduce((sum, span) => sum + span.length, 0) || 1, points: Vector[] = [];
    let gone = 0;
    for (const span of spans[n]!) {
      const ends = [span.from, span.to].map((end) => {
        const pole = poleAt(end), [x, z] = lateral(pole, span);
        addArm(pole, { at, x, z, half: route.low ? 0 : Math.max(...places.map(([side]) => Math.abs(side))) + 0.15 });
        return { x: spots[end]!.x, y: pole.ground + at, z: spots[end]!.z, sideX: x, sideZ: z };
      }) as [End, End];
      const t0 = gone / total, t1 = (gone += span.length) / total;
      for (const [side, up] of places) addWire(wires, ends, side, up, span.length, busA, busB, t0, t1, route.low);
      points.push(...addWire(route.low ? halos : strand(), ends, 0, 0, span.length, busA, busB, t0, t1, route.low).filter((_, i) => i === 0 || i === PIECES));
    }
    found.push({ points, items: [line] });
  });

  for (const site of sites) markSite(site, spots[site.spot]!, poleAt(site.spot), marks);
  for (const [n, pole] of poles) addPole(solids, spots[n]!, pole, n);
  for (const site of sites) addEquipment(solids, site, spots[site.spot]!, poleAt(site.spot));

  for (const service of services) {
    const pole = poleAt(sites[service.site]!.spot), spot = spots[sites[service.site]!.spot]!;
    const x = service.x + service.normalX * 0.3, z = service.z + service.normalZ * 0.3, ground = height(x, z);
    const y = service.wall ? Math.max(Math.min(ground + 3.8, service.wall.top - 0.4), ground + 1.6) : ground + 3.4;
    const line = service.line === null ? null : topology.lines[service.line]!;
    const bus = index.get(service.bus.id)!, host = line ? index.get(line.from === service.bus.id ? line.to : line.from)! : bus;
    const length = Math.hypot(x - spot.x, z - spot.z);
    const ends: [End, End] = [
      { x: spot.x, y: pole.ground + DROP_FROM, z: spot.z, sideX: 0, sideZ: 0 }, { x, y, z, sideX: 0, sideZ: 0 }];
    if (length > 0.5) {
      addWire(wires, ends, 0, 0, length, host, bus, 0, 1, true);
      const points = addWire(halos, ends, 0, 0, length, host, bus, 0, 1, true);
      if (line) found.push({ points: [points[0]!, points.at(-1)!], items: [line] });
    }
    addService(solids, service, ground, y);
    marks.push({
      at: [x + service.normalX * 0.5, y + 0.1, z + service.normalZ * 0.5], radius: RADII.load, pixels: PIXELS.load,
      show: service.devices.length ? { devices: service.devices } : { bus: service.bus }, items: [service.bus, ...service.devices] });
    const pv = service.devices.filter((device) => device.kind === "pv");
    if (pv.length && pv.length < service.devices.length) {
      marks.at(-1)!.show = { devices: service.devices.filter((device) => device.kind !== "pv") };
      marks.push({
        at: [x + service.normalX * 0.9, y + 1.9, z + service.normalZ * 0.9], radius: RADII.pv, pixels: PIXELS.pv,
        show: { devices: pv }, items: [service.bus, ...service.devices] });
    }
    marks.push({
      at: [x + service.normalX * 0.5, y + 0.1, z + service.normalZ * 0.5], radius: 0.8, pixels: 3.5,
      show: { bus: service.bus }, items: [service.bus, ...service.devices] });
  }
  return { solids, wires, halos, marks, routes: found };
}

interface Arm { at: number; x: number; z: number; half: number }
interface Pole { ground: number; axisX: number; axisZ: number; arms: Arm[] }
interface End { x: number; y: number; z: number; sideX: number; sideZ: number }

const strand = (): Strand => ({ from: [], to: [], busA: [], busB: [], t0: [], t1: [], secondary: [] });

/** One wire between two poles, hanging as wires do. Returns the points that it passes. */
function addWire(out: Strand, [a, b]: [End, End], side: number, up: number, length: number, busA: number, busB: number, t0: number, t1: number, secondary: boolean): Vector[] {
  const sag = Math.min(1.1, (length / 50) ** 2), points: Vector[] = [];
  for (let i = 0; i <= PIECES; i++) {
    const t = i / PIECES, mix = (from: number, to: number) => from + (to - from) * t;
    points.push([
      mix(a.x + a.sideX * side, b.x + b.sideX * side),
      mix(a.y, b.y) + up - 4 * sag * t * (1 - t),
      mix(a.z + a.sideZ * side, b.z + b.sideZ * side)]);
  }
  for (let i = 0; i < PIECES; i++) {
    out.from.push(...points[i]!);
    out.to.push(...points[i + 1]!);
    out.busA.push(busA);
    out.busB.push(busB);
    out.t0.push(t0 + ((t1 - t0) * i) / PIECES);
    out.t1.push(t0 + ((t1 - t0) * (i + 1)) / PIECES);
    out.secondary.push(secondary);
  }
  return points;
}

/** Wires that go the same way at the same height share a crossarm. */
function addArm(pole: Pole, arm: Arm) {
  const same = pole.arms.find((other) => other.at === arm.at && Math.abs(other.x * arm.x + other.z * arm.z) > 0.95);
  if (same) same.half = Math.max(same.half, arm.half);
  else pole.arms.push(arm);
}

const topOf = (pole: Pole) => Math.max(POLE, ...pole.arms.map((arm) => arm.at));

function markSite(site: Site, { x, z }: Spot, pole: Pole, marks: Mark[]) {
  const items: Item[] = [...site.buses, ...site.switches, ...site.devices], top = pole.ground + topOf(pole);
  for (const low of [false, true]) {
    const buses = site.buses.filter((bus) => bus.kv < 1 === low);
    for (const bus of buses.slice(0, 1))
      marks.push({ at: [x, low && site.buses.length > buses.length ? pole.ground + LOW : top + 0.5, z], radius: 0.9, pixels: 4, show: { bus }, items });
  }
  let up = top + 1.2;
  for (const kind of ORDER) {
    const devices = site.devices.filter((device) => device.kind === kind);
    if (!devices.length) continue;
    marks.push({ at: [x, up + RADII[kind], z], radius: RADII[kind], pixels: PIXELS[kind], show: { devices }, items });
    up += 2 * RADII[kind] + 0.3;
  }
}

type Solids = ReturnType<typeof createSolids>;

function createSolids() {
  const position: number[] = [], colour: number[] = [];
  const triangle = (a: Vector, b: Vector, c: Vector, [red, green, blue]: Rgb, width: number) => {
    for (const corner of [a, b, c]) {
      position.push(...corner);
      colour.push(red, green, blue, Math.min(255, Math.round(width * 64)));
    }
  };
  const quad = (a: Vector, b: Vector, c: Vector, d: Vector, paint: Rgb, width: number) => {
    triangle(a, b, c, paint, width);
    triangle(a, c, d, paint, width);
  };
  return {
    position, colour, quad,
    /** About a middle, with its first side along (dirX, dirZ): half lengths along, up and across. */
    box([x, y, z]: Vector, dirX: number, dirZ: number, [along, up, across]: Vector, paint: Rgb) {
      const corner = (i: number): Vector => {
        const [a, u, c] = [i & 1 ? along : -along, i & 2 ? up : -up, i & 4 ? across : -across];
        return [x + dirX * a - dirZ * c, y + u, z + dirZ * a + dirX * c];
      };
      const c = Array.from({ length: 8 }, (_, i) => corner(i));
      for (const [p, q, r, s] of [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]] as const)
        quad(c[p]!, c[q]!, c[r]!, c[s]!, paint, 2 * Math.max(Math.min(along, up), Math.min(up, across), Math.min(along, across)));
    },
    post(x: number, y0: number, y1: number, z: number, r0: number, r1: number, paint: Rgb, sides = 6) {
      const ring = (r: number, y: number) => Array.from({ length: sides }, (_, i): Vector =>
        [x + r * Math.cos((2 * Math.PI * i) / sides), y, z + r * Math.sin((2 * Math.PI * i) / sides)]);
      const low = ring(r0, y0), high = ring(r1, y1);
      for (let i = 0; i < sides; i++) {
        const next = (i + 1) % sides;
        quad(low[i]!, high[i]!, high[next]!, low[next]!, paint, 2 * r0);
        triangle([x, y1, z], high[next]!, high[i]!, paint, 2 * r0);
      }
    },
  };
}

function addPole(solids: Solids, { x, z }: Spot, pole: Pole, n: number) {
  const worn = 0.86 + 0.28 * (((n * 2654435761) >>> 0) / 2 ** 32), shade = (colour: Rgb) => colour.map((part) => part * worn) as Rgb;
  solids.post(x, pole.ground - 0.8, pole.ground + topOf(pole) + 0.25, z, 0.2, 0.13, shade(WOOD));
  for (const arm of pole.arms) if (arm.half) solids.box([x, pole.ground + arm.at, z], arm.x, arm.z, [arm.half, 0.07, 0.07], shade(ARM));
}

/** Transformers and regulators as cans on the pole, capacitor banks as a rack of boxes. */
function addEquipment(solids: Solids, site: Site, { x, z }: Spot, pole: Pole) {
  const angle = Math.atan2(pole.axisZ, pole.axisX) / 2, dirX = Math.cos(angle), dirZ = Math.sin(angle);
  const cans = (at: number, count: number, radius: number, tall: number, band: string) => {
    for (let i = 0; i < count; i++) {
      const side = (i - (count - 1) / 2) * (2 * radius + 0.12), out = count > 1 ? radius + 0.25 : radius + 0.2;
      const cx = x + dirX * side - dirZ * out, cz = z + dirZ * side + dirX * out, y = pole.ground + at;
      solids.post(cx, y, y + tall, cz, radius, radius, STEEL, 10);
      solids.post(cx, y + tall * 0.55, y + tall * 0.75, cz, radius * 1.04, radius * 1.04, rgb(band), 10);
    }
    if (count > 1) solids.box([x - dirZ * (radius + 0.25), pole.ground + at - 0.08, z + dirX * (radius + 0.25)], dirX, dirZ, [count * (radius + 0.06), 0.06, 0.1], ARM);
  };
  const of = (kind: Device["kind"]) => site.devices.filter((device) => device.kind === kind);
  const transformers = of("transformer");
  if (transformers.length) cans(8.2, Math.min(3, Math.max(transformers.length, ...transformers.map((t) => t.phases.length))), 0.3, 1.1, COLOURS.transformer);
  if (of("regulator").length) cans(7.9, Math.min(3, of("regulator").length), 0.42, 1.7, COLOURS.regulator);
  const banks = of("bank");
  for (let i = 0; i < (banks.length ? 3 : 0); i++)
    solids.box([x + dirX * (i - 1) * 0.55 - dirZ * 0.45, pole.ground + 8.6, z + dirZ * (i - 1) * 0.55 + dirX * 0.45], dirX, dirZ, [0.2, 0.45, 0.16], rgb(COLOURS.bank));
  if (of("source").length) solids.post(x, pole.ground - 0.8, pole.ground + topOf(pole) + 1, z, 0.36, 0.22, STEEL, 10);
}

/** A meter on the wall with the pipe up to where the drop arrives, and a panel over it for PV. */
function addService(solids: Solids, service: Service, ground: number, y: number) {
  const { normalX: nx, normalZ: nz } = service, out = (by: number, up: number): Vector => [service.x + nx * by, up, service.z + nz * by];
  if (!service.wall) solids.post(service.x + nx * 0.3, ground - 0.4, y + 0.1, service.z + nz * 0.3, 0.09, 0.07, STEEL);
  else solids.box(out(0.14, (ground + 1.9 + y) / 2), -nz, nx, [0.04, Math.max(0.1, (y - ground - 1.9) / 2), 0.04], STEEL);
  solids.box(out(service.wall ? 0.16 : 0.45, ground + 1.55), -nz, nx, [0.24, 0.36, 0.14], METER);
  if (!service.devices.some((device) => device.kind === "pv")) return;
  const corner = (side: number, by: number, up: number): Vector => [service.x + nx * by - nz * side, y + up, service.z + nz * by + nx * side];
  solids.quad(corner(-1, 0.15, 1.5), corner(1, 0.15, 1.5), corner(1, 0.95, 0.75), corner(-1, 0.95, 0.75), PANEL, 1.2);
}

/** Colours of everything that depends on the page and the scenario, as bytes. The fourth byte of a line says how
 * strongly it takes its voltage's colour, and glows; of a mark's fill, ring and glow, how far they cover. Only buses and
 * the way from them to the loads show voltages: the primary lines are silver on every page. */
export function paint(model: Model, topology: Topology, result: ScenarioResult | null, step: Step, phase: Phase) {
  const vm = result && step !== "model" ? voltages(result, step) : null;
  const values = topology.buses.map((bus) => (vm ? busVoltage(bus, vm, phase) : null));
  const end = (strand: Strand, i: number, t: number): [number, number, number, number] => {
    if (!strand.secondary[i]) return [...SILVER, 0];
    const a = values[strand.busA[i]!] ?? null, b = values[strand.busB[i]!] ?? null;
    return a === null || b === null ? [...SILVER, 0] : [...voltageColour(a + (b - a) * t), 255];
  };
  const along = (strand: Strand) => strand.busA.flatMap((_, i) => [...end(strand, i, strand.t0[i]!), ...end(strand, i, strand.t1[i]!)]);

  const moved = movedControls(topology, step === "controls" ? result : null);
  const valueOf = new Map(topology.buses.map((bus, i) => [bus, values[i]!]));
  const WHITE: Rgb = [255, 255, 255], BLACK: Rgb = [17, 17, 17], none = [0, 0, 0, 0];
  const marks = model.marks.map(({ show }) => {
    if ("bus" in show) {
      if (step === "model") return { fill: none, ring: none, glow: none };
      const value = valueOf.get(show.bus) ?? null;
      if (value === null) return { fill: none, ring: [...DARK, 255], glow: none };
      const colour = [...voltageColour(value), 255];
      return { fill: colour, ring: isOutside(value) ? [...BLACK, 255] : [...DARK, 190], glow: colour };
    }
    const { kind } = show.devices[0]!, colour = rgb((step === "controls" ? CONTROL_COLOURS : COLOURS)[kind]), control = kind === "regulator" || kind === "bank";
    if (kind === "source" || step === "model") return { fill: [...colour, 255], ring: [...WHITE, 255], glow: none };
    if (step !== "controls" || !control) return { fill: none, ring: none, glow: none };
    return { fill: show.devices.some((device) => moved.has(device)) ? [...colour, 255] : none, ring: [...colour, 255], glow: none };
  });
  return {
    wires: along(model.wires), halos: along(model.halos),
    fills: marks.flatMap((mark) => mark.fill), rings: marks.flatMap((mark) => mark.ring), glows: marks.flatMap((mark) => mark.glow),
  };
}

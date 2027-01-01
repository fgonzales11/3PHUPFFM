import type { Bus, Device, Line, Topology } from "../../shared/types.ts";
import type { Ground } from "./ground.ts";
import { isFree, type Spot } from "./streets.ts";

/** Buses on one pole: those at one place, and the two sides of a transformer, regulator or closed switch. */
export interface Site { spot: number; buses: Bus[]; devices: Device[]; switches: Line[] }
/** A line from pole to pole along the streets. `tier` counts the circuits above it on the same poles. */
export interface Route { line: number; from: number; to: number; spots: number[]; low: boolean; tier: number }
/** A load or PV system with its drop from the pole: on the wall of a building, or at the kerb where none is in reach. */
export interface Service {
  site: number;
  bus: Bus;
  /** The service line, for a bus that has nothing else. */
  line: number | null;
  devices: Device[];
  x: number;
  z: number;
  /** Away from the wall, or from the pole. */
  normalX: number;
  normalZ: number;
  wall: { foot: number; top: number } | null;
}
export interface Layout { sites: Site[]; routes: Route[]; services: Service[] }

const PER_SITE = 3, SPARE = 30;             // pole places for each pole with buses, so that lines find a way
const DENSITY = 450;                        // pole places in a square kilometre of city
const DROP = 46;                            // longest service drop
const BETWEEN = 4.5;                        // metres between services on walls

/** Half the width of the area that a network needs. */
export const reachOf = (sites: number) =>
  Math.min(2400, Math.max(200, (Math.sqrt((PER_SITE * sites + SPARE) / DENSITY) * 1000) / 2));

/** The network as poles and services, before any of them has a place. */
export function group(topology: Topology) {
  const { buses, lines, devices } = topology;
  const at = new Map(buses.map((bus, i) => [bus.id, i]));
  const degree = new Int32Array(buses.length), busy = new Uint8Array(buses.length);
  for (const line of lines) for (const id of [line.from, line.to]) degree[at.get(id)!]!++;
  for (const device of devices) {
    if (device.to !== undefined) busy[at.get(device.to)!] = 1;
    if (device.kind !== "load" && device.kind !== "pv") busy[at.get(device.bus)!] = 1;
  }
  // A low-voltage bus at the end of one line, with nothing but load or PV, is the customer's.
  const customer = new Map<number, number>();
  const ends = (bus: number) => buses[bus]!.kv < 1 && degree[bus] === 1 && !busy[bus];
  const supplied = new Set(devices.map((device) => at.get(device.bus)!));
  lines.forEach((line, n) => {
    const from = at.get(line.from)!, to = at.get(line.to)!;
    if (ends(to) && supplied.has(to) && !customer.has(from)) customer.set(to, n);
    else if (ends(from) && supplied.has(from) && !customer.has(to)) customer.set(from, n);
  });

  const parent = buses.map((_, i) => i);
  const root = (i: number): number => (parent[i] === i ? i : (parent[i] = root(parent[i]!)));
  const join = (a: number, b: number) => (parent[root(b)] = root(a));
  for (const device of devices) if (device.to !== undefined) join(at.get(device.bus)!, at.get(device.to)!);
  for (const line of lines) if (line.km === 0) join(at.get(line.from)!, at.get(line.to)!);
  const places = new Map<string, number>();
  buses.forEach((bus, i) => {
    if (customer.has(i)) return;
    const place = `${bus.x},${bus.y}`, other = places.get(place);
    if (other === undefined) places.set(place, i);
    else join(other, i);
  });

  const siteOf = new Map<number, number>(), sites: Site[] = [];
  buses.forEach((bus, i) => {
    if (customer.has(i)) return;
    const name = root(i);
    if (!siteOf.has(name)) siteOf.set(name, sites.push({ spot: -1, buses: [], devices: [], switches: [] }) - 1);
    sites[siteOf.get(name)!]!.buses.push(bus);
  });
  const site = (i: number): number => siteOf.get(root(i))!;

  const services = new Map<number, Pick<Service, "site" | "bus" | "line" | "devices">>();
  for (const device of devices) {
    const i = at.get(device.bus)!;
    if (device.kind !== "load" && device.kind !== "pv") {
      sites[site(i)]!.devices.push(device);
      continue;
    }
    const line = customer.get(i) ?? null;
    if (!services.has(i)) {
      const host = line === null ? i : at.get(lines[line]!.from === device.bus ? lines[line]!.to : lines[line]!.from)!;
      services.set(i, { site: site(host), bus: buses[i]!, line, devices: [] });
    }
    services.get(i)!.devices.push(device);
  }
  const own = new Set(customer.values());
  const links = lines.flatMap((line, n) => {
    if (own.has(n)) return [];
    const from = site(at.get(line.from)!), to = site(at.get(line.to)!);
    if (from === to) sites[from]!.switches.push(line);
    return from === to ? [] : [{ line: n, from, to, low: buses[at.get(line.from)!]!.kv < 1 }];
  });
  return { sites, links, services: [...services.values()] };
}

/** Lays a network out along the streets around a centre. Its shape is kept roughly, its distances are not.
 * Null when there are too few pole places. */
export function layOut(network: ReturnType<typeof group>, spots: Spot[], ground: Ground, centreX: number, centreZ: number): Layout | null {
  if (spots.length < network.sites.length) return null;
  // It grows from its source, and comes to lie to one side. Then it starts as much farther to the other side.
  const enough = Math.max(30, reachOf(network.sites.length) * 0.08);
  let offX = 0, offZ = 0, wires = null as ReturnType<typeof string> | null, least = Infinity;
  for (let pass = 0; pass < 4 && least > enough; pass++) {
    const next = string(network, spots, centreX, centreZ, offX, offZ);
    const mean = (axis: "x" | "z") => next.sites.reduce((sum, site) => sum + spots[site.spot]![axis], 0) / next.sites.length;
    const awayX = mean("x") - centreX, awayZ = mean("z") - centreZ, away = Math.hypot(awayX, awayZ);
    if (away < least) [wires, least] = [next, away];
    offX -= awayX;
    offZ -= awayZ;
  }
  if (!wires) return null;
  return { ...wires, services: placeServices(network.services, wires.sites, spots, ground) };
}

/** The poles and lines, with everything wished for so far from where it would be. */
function string(network: ReturnType<typeof group>, spots: Spot[], centreX: number, centreZ: number, offX: number, offZ: number) {
  const sites = network.sites.map((site) => ({ ...site }));
  const reach = Math.min(reachOf(sites.length), ...[Math.max(...spots.map((s) => Math.max(Math.abs(s.x - centreX), Math.abs(s.z - centreZ))))]);
  const wanted = targets(sites, centreX + offX, centreZ + offZ, reach * 0.94);
  const roads = createRoutes(spots);

  const neighbours: number[][] = sites.map(() => []);
  for (const { from, to } of network.links) {
    neighbours[from]!.push(to);
    neighbours[to]!.push(from);
  }
  const main = Math.max(0, sites.findIndex((site) => site.devices.some((device) => device.kind === "source")));
  const ways = new Map<string, number[]>(), order = [main, ...sites.keys()];
  for (const start of order) {
    if (sites[start]!.spot !== -1) continue;
    sites[start]!.spot = roads.nearest(wanted[start]!);
    roads.take(sites[start]!.spot);
    const queue = [start];
    for (let n = 0; n < queue.length; n++) {
      const from = queue[n]!;
      for (const to of neighbours[from]!) {
        if (sites[to]!.spot !== -1) continue;
        const way = roads.find(sites[from]!.spot, wanted[to]!) ?? [sites[from]!.spot, roads.nearest(wanted[to]!)];
        sites[to]!.spot = way.at(-1)!;
        roads.take(sites[to]!.spot);
        roads.use(way);
        ways.set(`${from},${to}`, way);
        queue.push(to);
      }
    }
  }

  const taken = new Map<string, number>();
  const routes = [...network.links].sort((a, b) => Number(a.low) - Number(b.low)).map(({ line, from, to, low }) => {
    const known = ways.get(`${from},${to}`) ?? ways.get(`${to},${from}`)?.toReversed();
    const found = known ?? roads.join(sites[from]!.spot, sites[to]!.spot) ?? [sites[from]!.spot, sites[to]!.spot];
    if (!known) {
      ways.set(`${from},${to}`, found);
      roads.use(found);
    }
    const spans = found.slice(1).map((spot, i) => `${low},${Math.min(spot, found[i]!)},${Math.max(spot, found[i]!)}`);
    let tier = 0;
    while (spans.some((span) => ((taken.get(span) ?? 0) >> tier) & 1)) tier++;
    for (const span of spans) taken.set(span, (taken.get(span) ?? 0) | (1 << tier));
    return { line, from, to, spots: found, low, tier };
  });
  return { sites, routes };
}

/** Where each site would be if there were a pole anywhere. Half of its place follows the coordinates, and half its
 * rank among them, which makes room in the dense parts. */
function targets(sites: Site[], centreX: number, centreZ: number, reach: number) {
  const axis = (value: (bus: Bus) => number) => {
    const values = sites.map((site) => value(site.buses[0]!));
    const low = values.reduce((a, b) => Math.min(a, b), Infinity), high = values.reduce((a, b) => Math.max(a, b), -Infinity);
    const sorted = [...new Set(values)].sort((a, b) => a - b), rank = new Map(sorted.map((v, i) => [v, i]));
    return { values, middle: (low + high) / 2, half: (high - low) / 2, rank: (v: number) => (sorted.length > 1 ? (2 * rank.get(v)!) / (sorted.length - 1) - 1 : 0) };
  };
  const x = axis((bus) => bus.x), y = axis((bus) => bus.y), half = Math.max(x.half, y.half) || 1;
  const mix = ({ values, middle, rank }: typeof x, i: number) => (0.5 * (values[i]! - middle)) / half + 0.5 * rank(values[i]!);
  return sites.map((_, i) => ({ x: centreX + mix(x, i) * reach, z: centreZ - mix(y, i) * reach }));
}

type Place = { x: number; z: number };
// Metres added for a pole with buses, share added for every circuit on a span, metres added for every span, and how much
// a metre of way counts against a metre away from the target.
const OCCUPIED = 150, SHARED = 4, HOP = 5, WAY = 0.75;

/** Finds ways from pole to pole. Poles with buses and spans with wires cost more, so that lines keep apart. */
function createRoutes(spots: Spot[]) {
  const occupied = new Uint8Array(spots.length), used = new Map<number, number>();
  const cost = new Float64Array(spots.length), before = new Int32Array(spots.length), stamp = new Int32Array(spots.length);
  let run = 0;
  const span = (a: number, b: number) => Math.min(a, b) * spots.length + Math.max(a, b);
  const away = (n: number, { x, z }: Place) => Math.hypot(spots[n]!.x - x, spots[n]!.z - z);

  /** Dijkstra's algorithm from a pole, until `visit` has seen enough. */
  function search(from: number, visit: (spot: number, cost: number) => boolean) {
    run++;
    const heap = createHeap();
    const reached = (n: number, value: number, via: number) => {
      if (stamp[n] === run && cost[n]! <= value) return;
      [stamp[n], cost[n], before[n]] = [run, value, via];
      heap.push(value, n);
    };
    reached(from, 0, -1);
    for (let next = heap.pop(); next; next = heap.pop()) {
      const [value, n] = next;
      if (value > cost[n]!) continue;
      if (visit(n, value)) return;
      const through = value + (occupied[n] && n !== from ? OCCUPIED : 0);
      for (const { to, length } of spots[n]!.links) reached(to, through + length * (1 + SHARED * (used.get(span(n, to)) ?? 0)) + HOP, n);
    }
  }
  function back(to: number) {
    const way = [to];
    for (let n = before[to]!; n !== -1; n = before[n]!) way.push(n);
    return way.reverse();
  }
  return {
    /** To the free pole that is best for a target: close to it, and not far to go. */
    find(from: number, target: Place) {
      let best = Infinity, found = -1;
      search(from, (n, value) => {
        if (value * WAY >= best) return true;
        const total = value * WAY + away(n, target);
        if (!occupied[n] && total < best) [best, found] = [total, n];
        return false;
      });
      return found === -1 ? null : back(found);
    },
    join(from: number, to: number) {
      let found = false;
      search(from, (n) => (found = n === to));
      return found ? back(to) : null;
    },
    nearest(target: Place) {
      let found = -1;
      spots.forEach((_, n) => {
        if (!occupied[n] && (found === -1 || away(n, target) < away(found, target))) found = n;
      });
      return found;
    },
    take: (n: number) => void (occupied[n] = 1),
    use: (way: number[]) => way.slice(1).forEach((n, i) => used.set(span(n, way[i]!), (used.get(span(n, way[i]!)) ?? 0) + 1)),
  };
}

function createHeap() {
  const items: [number, number][] = [];
  const swap = (a: number, b: number) => ([items[a], items[b]] = [items[b]!, items[a]!]);
  return {
    push(value: number, n: number) {
      let i = items.push([value, n]) - 1;
      for (let up = (i - 1) >> 1; i > 0 && items[i]![0] < items[up]![0]; up = (i - 1) >> 1) {
        swap(i, up);
        i = up;
      }
    },
    pop() {
      const first = items[0], last = items.pop();
      if (!first || !items.length) return first;
      items[0] = last!;
      for (let i = 0; ; ) {
        let least = i;
        for (const child of [2 * i + 1, 2 * i + 2]) if (child < items.length && items[child]![0] < items[least]![0]) least = child;
        if (least === i) return first;
        swap(i, least);
        i = least;
      }
    },
  };
}

const RAYS = 120;
/** Every customer gets the nearest free place on a wall that can be seen from the pole. */
function placeServices(wanted: ReturnType<typeof group>["services"], sites: Site[], spots: Spot[], ground: Ground): Service[] {
  const taken = new Map<string, Place[]>();
  const cell = (x: number, z: number) => `${Math.floor(x / BETWEEN)},${Math.floor(z / BETWEEN)}`;
  const isTaken = ({ x, z }: Place) => {
    for (const i of [-BETWEEN, 0, BETWEEN]) for (const j of [-BETWEEN, 0, BETWEEN])
      if (taken.get(cell(x + i, z + j))?.some((other) => Math.hypot(other.x - x, other.z - z) < BETWEEN)) return true;
    return false;
  };
  const take = (place: Place) => {
    const name = cell(place.x, place.z), list = taken.get(name);
    if (list) list.push(place);
    else taken.set(name, [place]);
  };
  const walls = new Map<number, (Place & Pick<Service, "normalX" | "normalZ" | "wall">)[]>();
  const wallsAt = (spot: number) => {
    const known = walls.get(spot);
    if (known) return known;
    const { x, z } = spots[spot]!;
    const hits = Array.from({ length: RAYS }, (_, i) => {
      const angle = (2 * Math.PI * i) / RAYS, dx = Math.cos(angle), dz = Math.sin(angle);
      const hit = ground.firstWall(x, z, x + dx * DROP, z + dz * DROP);
      // Not along the wall, and not on a shed or fence.
      return hit && hit.distance > 2 && -(hit.normalX * dx + hit.normalZ * dz) > 0.4 && hit.top - hit.foot > 2.8 ? hit : null;
    }).filter((hit) => hit !== null).sort((a, b) => a.distance - b.distance);
    const found = hits.map((hit) => ({ ...hit, wall: { foot: hit.foot, top: hit.top } }));
    walls.set(spot, found);
    return found;
  };
  return wanted.map((service) => {
    const spot = sites[service.site]!.spot, pole = spots[spot]!;
    const wall = wallsAt(spot).find((place) => !isTaken(place));
    if (wall) {
      take(wall);
      return { ...service, x: wall.x, z: wall.z, normalX: wall.normalX, normalZ: wall.normalZ, wall: wall.wall };
    }
    for (let ring = 2; ring <= 14; ring += 1.5) for (let i = 0; i < 16; i++) {
      const normalX = Math.cos((Math.PI * i) / 8), normalZ = Math.sin((Math.PI * i) / 8);
      const place = { x: pole.x + normalX * ring, z: pole.z + normalZ * ring };
      if (!isFree(ground, place.x, place.z) || isTaken(place) || ground.firstWall(pole.x, pole.z, place.x, place.z)) continue;
      take(place);
      return { ...service, ...place, normalX, normalZ, wall: null };
    }
    return { ...service, x: pole.x, z: pole.z, normalX: 1, normalZ: 0, wall: null };       // on the pole itself
  });
}

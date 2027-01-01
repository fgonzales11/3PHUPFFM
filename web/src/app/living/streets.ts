import { type Ground, type Road, ROAD } from "./ground.ts";

/** Where a pole can stand, at the kerb of a street, and the places that its wires can reach. */
export interface Spot { x: number; z: number; links: { to: number; length: number }[] }

const PITCH = 34;          // metres between poles
const REACH = 54;          // longest span
const APART = 13;          // of spots from different streets
const KERB = 0.9;          // from the road's edge to the pole

/** Pole places along the streets within `reach` metres of a centre, all on one side of each street. */
export function findSpots(ground: Ground, centreX: number, centreZ: number, reach: number): Spot[] {
  const spots: (Spot & { road: number; order: number })[] = [];
  const near = createGrid(REACH);
  ground.roads.forEach((road, index) => {
    const sides = ([1, -1] as const).map((side) => walk(ground, road, side * canonical(road)));
    // The same side for the pieces of one street, unless the other has far more room.
    const places = sides[0]!.length >= 0.6 * sides[1]!.length ? sides[0]! : sides[1]!;
    places.forEach(({ x, z }, order) => {
      if (Math.abs(x - centreX) > reach || Math.abs(z - centreZ) > reach) return;
      if (near(x, z, APART).some((n) => distance(spots[n]!, { x, z }) < APART)) return;
      near.add(x, z, spots.length);
      spots.push({ x, z, links: [], road: index, order });
    });
  });
  spots.forEach((spot, n) => {
    for (const m of near(spot.x, spot.z, REACH)) {
      const other = spots[m]!;
      const length = distance(spot, other);
      if (m <= n || length > REACH) continue;
      if (spot.road === other.road && Math.abs(spot.order - other.order) !== 1) continue;
      if (ground.firstWall(spot.x, spot.z, other.x, other.z)) continue;
      spot.links.push({ to: m, length });
      other.links.push({ to: n, length });
    }
  });
  return largestPart(spots);
}

const distance = (a: { x: number; z: number }, b: { x: number; z: number }) => Math.hypot(a.x - b.x, a.z - b.z);

/** Which side of a road's own direction is the one that all roads like it take: north, or else east. */
const canonical = ({ halfX, halfZ }: Road) => (halfZ[0]! * 0.94 - halfX[0]! * 0.34 < 0 ? 1 : -1);

/** Free places beside a road, every PITCH metres or the closest to it. */
function walk(ground: Ground, road: Road, side: number) {
  const along = [0];
  for (let i = 1; i < road.x.length; i++) along.push(along[i - 1]! + Math.hypot(road.x[i]! - road.x[i - 1]!, road.z[i]! - road.z[i - 1]!));
  const length = along.at(-1)!;
  const place = (at: number) => {
    let i = 1;
    while (i < along.length - 1 && along[i]! < at) i++;
    const t = (at - along[i - 1]!) / Math.max(1e-6, along[i]! - along[i - 1]!);
    const mix = (list: number[]) => list[i - 1]! + (list[i]! - list[i - 1]!) * t;
    const [x, z, halfX, halfZ] = [mix(road.x), mix(road.z), mix(road.halfX), mix(road.halfZ)];
    const half = Math.hypot(halfX, halfZ), nx = (side * halfX) / half, nz = (side * halfZ) / half;
    for (let out = half + KERB; out <= half + KERB + 2.5; out += 0.5) {
      const spot = { x: x + nx * out, z: z + nz * out };
      if (isFree(ground, spot.x, spot.z)) return ground.at(x + nx * (out + 4), z + nz * (out + 4)) & ROAD ? null : spot;     // not on a median
    }
    return null;
  };
  const found: { x: number; z: number }[] = [];
  const first = length < PITCH ? length / 2 : ((length % PITCH) + (length >= 2 * PITCH ? 0 : PITCH)) / 2;
  for (let at = first; at < length; at += PITCH) {
    for (const slide of [0, 4, -4, 8, -8, 12, -12]) {
      const spot = at + slide >= 0 && at + slide <= length ? place(at + slide) : null;
      if (!spot) continue;
      if (!found.length || distance(found.at(-1)!, spot) >= APART) found.push(spot);
      break;
    }
  }
  return found;
}

/** Open ground with room for a pole: no road, water or building within half a metre, and no wall. */
export function isFree(ground: Ground, x: number, z: number) {
  for (const [dx, dz] of [[0, 0], [0.45, 0], [-0.45, 0], [0, 0.45], [0, -0.45]] as const)
    if (ground.at(x + dx, z + dz)) return false;
  return !ground.firstWall(x - 0.6, z, x + 0.6, z) && !ground.firstWall(x, z - 0.6, x, z + 0.6);
}

/** Numbers by place. */
function createGrid(cell: number) {
  const cells = new Map<string, number[]>();
  const grid = (x: number, z: number, r: number) => {
    const found: number[] = [];
    for (let i = Math.floor((x - r) / cell); i <= Math.floor((x + r) / cell); i++)
      for (let j = Math.floor((z - r) / cell); j <= Math.floor((z + r) / cell); j++) found.push(...(cells.get(`${i},${j}`) ?? []));
    return found;
  };
  grid.add = (x: number, z: number, n: number) => {
    const key = `${Math.floor(x / cell)},${Math.floor(z / cell)}`;
    const list = cells.get(key);
    if (list) list.push(n);
    else cells.set(key, [n]);
  };
  return grid;
}

/** The places that wires can join to one another. */
function largestPart(spots: Spot[]): Spot[] {
  const part = new Int32Array(spots.length).fill(-1), sizes: number[] = [];
  spots.forEach((_, start) => {
    if (part[start] !== -1) return;
    const queue = [start], name = sizes.length;
    part[start] = name;
    for (let n = 0; n < queue.length; n++)
      for (const { to } of spots[queue[n]!]!.links)
        if (part[to] === -1) {
          part[to] = name;
          queue.push(to);
        }
    sizes.push(queue.length);
  });
  const largest = sizes.indexOf(Math.max(...sizes)), index = new Map<number, number>();
  spots.forEach((_, n) => part[n] === largest && index.set(n, index.size));
  return [...index.keys()].map((n) => ({
    x: spots[n]!.x, z: spots[n]!.z, links: spots[n]!.links.map(({ to, length }) => ({ to: index.get(to)!, length })) }));
}

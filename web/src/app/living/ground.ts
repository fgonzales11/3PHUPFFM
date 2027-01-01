/** What stands on the ground of the 3D basemap, read from the map tiles that it draws itself: road surface, water,
 * buildings and their walls. Coordinates are the basemap's metres: x to the east, z to the south, y up. */

/** Sections of a decoded tile (src/stream in living-world): `p` positions, `a` attributes, `i` triangles. */
export type Sections = Record<string, Int16Array | Uint16Array | Uint32Array | Uint8Array | undefined>;

/** A driven road: for every step its middle, and half its width as a vector to one side. */
export interface Road { x: number[]; z: number[]; halfX: number[]; halfZ: number[] }
/** A hit on a wall: the place, the wall's normal towards the viewer, and the heights of its foot and top. */
export interface Hit { distance: number; x: number; z: number; normalX: number; normalZ: number; foot: number; top: number }

export const ROAD = 1, WATER = 2, BUILDING = 4;
const TILE = 1000;                                    // metres, and cells of one metre
const UNIT = 1 / 16;                                  // metres in one step of a tile's positions
const ROAD_KINDS = new Set([29, 30, 31, 32, 33, 34, 35, 39]), WATER_KINDS = new Set([26, 37]);
const STREET = 30, AVENUE = 31;                       // where distribution poles stand
const CELL = 16;                                      // of the grid that finds walls

export type Ground = ReturnType<typeof createGround>;

export function createGround() {
  const cells = new Map<string, Uint8Array>();
  const streets: { tx: number; ty: number; roads: Road[] }[] = [];
  const walls: number[] = [];                         // six numbers each: x0, z0, x1, z1, foot, top
  const wallsIn = new Map<number, number[]>();
  const key = (x: number, z: number) => (Math.floor(x / CELL) + 32768) * 65536 + Math.floor(z / CELL) + 32768;

  const raster = (tx: number, ty: number) => {
    const name = `${tx}_${ty}`;
    if (!cells.has(name)) cells.set(name, new Uint8Array(TILE * TILE));
    return cells.get(name)!;
  };

  /** Ground tile (tx, ty): kilometres to the east and to the north. */
  function addGround(tx: number, ty: number, s: Sections) {
    const grid = raster(tx, ty), roads: Road[] = [];
    for (const layer of ["o", "w"]) {
      const [p, a, i] = [s[`${layer}p`], s[`${layer}a`], s[`${layer}i`]];
      if (p && a && i) fill(grid, p, i, (v) => (ROAD_KINDS.has(a[v * 4]!) ? ROAD : WATER_KINDS.has(a[v * 4]!) ? WATER : 0));
    }
    readRoads(s, tx * TILE + TILE / 2, -(ty * TILE + TILE / 2), roads);
    // By place, since tiles arrive in any order and poles are placed street after street.
    streets.push({ tx, ty, roads });
    streets.sort((a, b) => a.tx - b.tx || a.ty - b.ty);
  }

  function addBuildings(tx: number, ty: number, s: Sections) {
    const { p, i } = s;
    if (!p || !i) return;
    fill(raster(tx, ty), p, i, () => BUILDING);
    const cx = tx * TILE + TILE / 2, cz = -(ty * TILE + TILE / 2);
    const seen = new Map<string, number>();
    for (let t = 0; t + 2 < i.length; t += 3) {
      const corner = [i[t]! * 4, i[t + 1]! * 4, i[t + 2]! * 4];
      const [a, b, c] = corner as [number, number, number];
      const area = (p[b]! - p[a]!) * (p[c + 2]! - p[a + 2]!) - (p[b + 2]! - p[a + 2]!) * (p[c]! - p[a]!);
      // A wall has no area from above: its ends are the two corners farthest apart.
      let [from, to, far] = [a, b, 0];
      for (const [u, v] of [[a, b], [b, c], [c, a]] as const) {
        const d = Math.hypot(p[u]! - p[v]!, p[u + 2]! - p[v + 2]!);
        if (d > far) [from, to, far] = [u, v, d];
      }
      if (far < 8 || Math.abs(area) > far * 2) continue;
      const ends = [from, to].map((v) => `${p[v]},${p[v + 2]}`).sort().join(";");
      const foot = Math.min(...corner.map((v) => p[v + 1]!)) * UNIT, top = Math.max(...corner.map((v) => p[v + 1]!)) * UNIT;
      const known = seen.get(ends);
      if (known !== undefined) {
        walls[known + 4] = Math.min(walls[known + 4]!, foot);
        walls[known + 5] = Math.max(walls[known + 5]!, top);
        continue;
      }
      const n = walls.length;
      seen.set(ends, n);
      const [x0, z0, x1, z1] = [cx + p[from]! * UNIT, cz + p[from + 2]! * UNIT, cx + p[to]! * UNIT, cz + p[to + 2]! * UNIT];
      walls.push(x0, z0, x1, z1, foot, top);
      const steps = Math.ceil(Math.hypot(x1 - x0, z1 - z0) / (CELL / 4));
      let last = -1;
      for (let k = 0; k <= steps; k++) {
        const at = key(x0 + ((x1 - x0) * k) / steps, z0 + ((z1 - z0) * k) / steps);
        if (at === last) continue;
        last = at;
        const list = wallsIn.get(at);
        if (!list) wallsIn.set(at, [n]);
        else if (!list.includes(n)) list.push(n);
      }
    }
  }

  /** ROAD, WATER and BUILDING bits of a place. */
  function at(x: number, z: number): number {
    const tx = Math.floor(x / TILE), ty = Math.floor(-z / TILE);
    const grid = cells.get(`${tx}_${ty}`);
    if (!grid) return 0;
    const i = Math.min(TILE - 1, Math.floor(x - tx * TILE)), j = Math.min(TILE - 1, Math.max(0, Math.floor(z + (ty + 1) * TILE)));
    return grid[j * TILE + i]!;
  }

  /** The first wall on the straight way from one place to another, from above. */
  function firstWall(x0: number, z0: number, x1: number, z1: number): Hit | null {
    const dx = x1 - x0, dz = z1 - z0, length = Math.hypot(dx, dz);
    if (length < 1e-6) return null;
    let best = Infinity, found = -1;
    const steps = Math.ceil(length / (CELL / 2)), visited = new Set<number>();
    for (let k = 0; k <= steps; k++) {
      // Cells beside the way too, since it can cut a corner between two samples.
      for (const side of [0, -CELL / 3, CELL / 3]) {
        const cell = key(x0 + (dx * k) / steps - (dz / length) * side, z0 + (dz * k) / steps + (dx / length) * side);
        if (visited.has(cell)) continue;
        visited.add(cell);
        for (const n of wallsIn.get(cell) ?? []) {
          const ax = walls[n]!, az = walls[n + 1]!, ex = walls[n + 2]! - ax, ez = walls[n + 3]! - az;
          const cross = dx * ez - dz * ex;
          if (Math.abs(cross) < 1e-9) continue;
          const t = ((ax - x0) * ez - (az - z0) * ex) / cross, u = ((ax - x0) * dz - (az - z0) * dx) / cross;
          if (t > 0 && t <= 1 && u >= 0 && u <= 1 && t < best) [best, found] = [t, n];
        }
      }
      if (best * length < ((k - 1) * length) / steps) break;
    }
    if (found < 0) return null;
    const ex = walls[found + 2]! - walls[found]!, ez = walls[found + 3]! - walls[found + 1]!, l = Math.hypot(ex, ez);
    const sign = -ez * dx + ex * dz > 0 ? -1 : 1;
    return {
      distance: best * length, x: x0 + dx * best, z: z0 + dz * best,
      normalX: (sign * -ez) / l, normalZ: (sign * ex) / l, foot: walls[found + 4]!, top: walls[found + 5]!,
    };
  }

  return { addGround, addBuildings, at, firstWall, get roads(): readonly Road[] { return streets.flatMap((tile) => tile.roads); } };
}

/** Sets the bits of every cell whose middle lies in a triangle. Positions are about the middle of the tile. */
function fill(grid: Uint8Array, p: ArrayLike<number>, index: ArrayLike<number>, bits: (vertex: number) => number) {
  const at = (v: number, axis: 0 | 2) => p[v * 4 + axis]! * UNIT + TILE / 2;
  const clamp = (value: number) => Math.max(0, Math.min(TILE - 1, value));
  for (let t = 0; t + 2 < index.length; t += 3) {
    const [a, b, c] = [index[t]!, index[t + 1]!, index[t + 2]!];
    const bit = bits(a);
    if (!bit) continue;
    const ax = at(a, 0), az = at(a, 2), bx = at(b, 0), bz = at(b, 2), cx = at(c, 0), cz = at(c, 2);
    const area = (bx - ax) * (cz - az) - (bz - az) * (cx - ax);
    if (Math.abs(area) < 1e-3) continue;
    const i0 = clamp(Math.floor(Math.min(ax, bx, cx) - 0.5)), i1 = clamp(Math.ceil(Math.max(ax, bx, cx) - 0.5));
    const j0 = clamp(Math.floor(Math.min(az, bz, cz) - 0.5)), j1 = clamp(Math.ceil(Math.max(az, bz, cz) - 0.5));
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const x = i + 0.5, z = j + 0.5;
      if (((bx - ax) * (z - az) - (bz - az) * (x - ax)) / area < -1e-4) continue;
      if (((cx - bx) * (z - bz) - (cz - bz) * (x - bx)) / area < -1e-4) continue;
      if (((ax - cx) * (z - cz) - (az - cz) * (x - cx)) / area < -1e-4) continue;
      grid[j * TILE + i]! |= bit;
    }
  }
}

/** The streets of a tile, from the strips that it draws: two corners a step, one on each side of the middle. */
function readRoads(s: Sections, cx: number, cz: number, out: Road[]) {
  const { op: p, oa: a } = s;
  if (!p || !a) return;
  let road: Road = { x: [], z: [], halfX: [], halfZ: [] }, last = { kind: 0, info: 0, width: 0, along: 0 };
  const end = () => {
    if (road.x.length > 1) out.push(road);
    road = { x: [], z: [], halfX: [], halfZ: [] };
  };
  for (let v = 0; v + 1 < a.length / 4; v++) {
    const l = v * 4, r = l + 4, kind = a[l]!;
    const step = (kind === STREET || kind === AVENUE) && a[l + 1] === 0 && a[r + 1] === 255 && a[r] === kind && p[l + 3] === p[r + 3];
    if (!step) {
      end();
      continue;
    }
    const x = cx + ((p[l]! + p[r]!) * UNIT) / 2, z = cz + ((p[l + 2]! + p[r + 2]!) * UNIT) / 2;
    const here = { kind, info: a[l + 3]!, width: a[l + 2]!, along: p[l + 3]! / 4 };
    const n = road.x.length - 1;
    if (n >= 0) {
      const gone = Math.hypot(x - road.x[n]!, z - road.z[n]!), same = kind === last.kind && here.info === last.info && here.width === last.width;
      if (!same || here.along <= last.along || Math.abs(gone - (here.along - last.along)) > 1.2) end();
    }
    road.x.push(x);
    road.z.push(z);
    road.halfX.push(((p[r]! - p[l]!) * UNIT) / 2);
    road.halfZ.push(((p[r + 2]! - p[l + 2]!) * UNIT) / 2);
    last = here;
    v++;
  }
  end();
}

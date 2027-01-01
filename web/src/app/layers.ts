import type { Feature, FeatureCollection, LineString, Point, Position } from "geojson";
import type { Bus, Device, ScenarioResult, Topology } from "../shared/types.ts";
import { busVoltage, isOutside, voltages } from "./format.ts";
import type { Phase, Step } from "./store.ts";

/** Kilometres in a degree at the equator, where synthetic feeders are drawn. */
export const KM = 111.32;

export interface Features {
  lines: FeatureCollection<LineString>;
  buses: FeatureCollection<Point>;
  devices: FeatureCollection<Point>;
}

const place = ({ geographic }: Topology, x: number, y: number): Position => (geographic ? [x, y] : [x / KM, y / KM]);

const collection = <G extends LineString | Point>(features: Feature<G>[]): FeatureCollection<G> => ({
  type: "FeatureCollection", features });

const feature = <G extends LineString | Point>(geometry: G, properties: Record<string, unknown>): Feature<G> => ({
  type: "Feature", geometry, properties });

/** What the map draws: values as properties, which the layers in map.ts turn into colours. */
export function toFeatures(topology: Topology, result: ScenarioResult | null, step: Step, phase: Phase): Features {
  const at = new Map(topology.buses.map((bus) => [bus.id, bus]));
  const point = (bus: Bus): Point => ({ type: "Point", coordinates: place(topology, bus.x, bus.y) });
  const vm = result && step !== "model" ? voltages(result, step) : null;

  const lines = topology.lines.map((line, index) => {
    const ends = [at.get(line.from)!, at.get(line.to)!];
    const route = line.path.length ? line.path : ends.map((bus) => [bus.x, bus.y] as const);
    return feature<LineString>(
      { type: "LineString", coordinates: route.map(([x, y]) => place(topology, x, y)) },
      { index, phases: line.phases.length, service: ends[0]!.kv < 1 });
  });

  const buses = topology.buses.map((bus) => {
    const value = vm ? busVoltage(bus, vm, phase) : null;
    const known = value === null ? (step !== "model" ? { empty: true } : {}) : { value, outside: isOutside(value) };
    return feature(point(bus), { id: bus.id, ...known });
  });

  const visible = (device: Device) =>
    step === "model" || device.kind === "source" || (step === "controls" && (device.kind === "regulator" || device.kind === "bank"));
  const moved = movedControls(topology, step === "controls" ? result : null);
  const devices = topology.devices.filter(visible).map((device) =>
    feature(point(at.get(device.bus)!), { kind: device.kind, changed: moved.has(device) }));

  return { lines: collection(lines), buses: collection(buses), devices: collection(devices) };
}

/** Regulators and banks that are not where they started. */
export function movedControls({ devices }: Topology, result: ScenarioResult | null): Set<Device> {
  if (!result) return new Set();
  const { taps, banks } = result.controls;
  const changed = (list: { before: unknown; after: unknown }[], kind: Device["kind"]) =>
    devices.filter((device) => device.kind === kind).filter((_, i) => {
      const control = list[i];
      return control && control.after !== null && control.after !== control.before;
    });
  return new Set([...changed(taps, "regulator"), ...changed(banks, "bank")]);
}

/** Every bus at a position, and the equipment on them: several buses often share one place. */
export function itemsAt(topology: Topology, x: number, y: number): { buses: Bus[]; devices: Device[] } {
  const buses = topology.buses.filter((bus) => bus.x === x && bus.y === y);
  const ids = new Set(buses.map((bus) => bus.id));
  return { buses, devices: topology.devices.filter((device) => ids.has(device.bus)) };
}

/** South-west and north-east corners in map coordinates. */
export function bounds(topology: Topology): [[number, number], [number, number]] {
  let [west, south, east, north] = [Infinity, Infinity, -Infinity, -Infinity];
  const add = (x: number, y: number) => {
    [west, south] = [Math.min(west, x), Math.min(south, y)];
    [east, north] = [Math.max(east, x), Math.max(north, y)];
  };
  for (const bus of topology.buses) add(bus.x, bus.y);
  for (const line of topology.lines) for (const [x, y] of line.path) add(x, y);
  return [place(topology, west, south), place(topology, east, north)] as [[number, number], [number, number]];
}

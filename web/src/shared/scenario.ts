import listed from "../../feeders.json" with { type: "json" };
import generated from "../../generated.json" with { type: "json" };
import presets from "../../presets.json" with { type: "json" };

export interface Feeder {
  name: string;
  label: string;
  category: string;
  subset: string;
}

export interface Scenario {
  feeder: string;
  /** Multiples of the saved load and solar power, in steps of `STEP`. */
  load: number;
  solar: number;
}

export type PresetKey = keyof typeof presets;

/** The same list as FEEDERS in service/registry.py. */
export const FEEDERS: Feeder[] = listed.map(({ name, label, category, subset }) => ({ name, label, category, subset }));
{
  const names = new Set(FEEDERS.map((feeder) => feeder.name));
  for (const set of generated)
    for (let number = 0; number < 10; number++) {
      const name = `${set.name}_${String(number).padStart(3, "0")}`;
      if (!names.has(name)) FEEDERS.push({ name, label: name, category: "Generated", subset: set.subset });
    }
}
export const PRESETS: Record<PresetKey, { label: string; load: number; solar: number }> = presets;
export const MAX_LOAD = 10;
export const MAX_SOLAR = 2;
export const STEP = 0.05;
export const MAX_IMPORT_BYTES = 50_000_000;

/** The service gives an imported network a name that only its visitor knows. */
export const isImport = (name: string) => /^import-[\w-]{22}$/.test(name);

const names = new Set(FEEDERS.map((feeder) => feeder.name));

/** A scenario from query parameters, or the reason it cannot be run. */
export function parseScenario(params: URLSearchParams): Scenario | { status: 400 | 404; error: string } {
  const feeder = params.get("feeder") ?? "";
  if (!names.has(feeder) && !isImport(feeder)) return { status: 404, error: "Unknown feeder" };
  const load = multiple(params.get("load"), MAX_LOAD);
  const solar = multiple(params.get("solar"), MAX_SOLAR);
  if (load === null) return { status: 400, error: `Load must be 0 to ${MAX_LOAD} in steps of ${STEP}` };
  if (solar === null) return { status: 400, error: `Solar must be 0 to ${MAX_SOLAR} in steps of ${STEP}` };
  return { feeder, load, solar };
}

export function presetOf({ load, solar }: Pick<Scenario, "load" | "solar">): PresetKey | null {
  const found = Object.entries(PRESETS).find(([, preset]) => preset.load === load && preset.solar === solar);
  return found ? (found[0] as PresetKey) : null;
}

/** Whole steps, so that 0.15000000000000002 is 0.15. */
export const toStep = (value: number) => Math.round(value / STEP) / (1 / STEP);

function multiple(text: string | null, max: number): number | null {
  if (!text || !/^\d+(\.\d+)?$/.test(text)) return null;
  const value = Number(text);
  return value <= max && Math.abs(value - toStep(value)) < 1e-9 ? toStep(value) : null;
}

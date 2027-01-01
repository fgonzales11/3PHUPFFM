export const COLOURS = {
  load: "#D55E00", pv: "#E69F00", transformer: "#56B4E9", regulator: "#CC79A7", bank: "#009E73", source: "#000000",
};
/** Among voltages: there green means a good one, so a capacitor bank is blue. */
export const CONTROL_COLOURS = { ...COLOURS, bank: "#1F6FEB" };
/** Yellow is low, green is good and red is high. The change lies just inside the limits, 0.95 and 1.05, and is short,
 * since green turns brown on its way to red. */
export const VOLTAGE_SCALE = [
  [0.9, "#FFB700"], [0.95, "#FFE01A"], [0.97, "#86D63A"], [1.0, "#22C55E"], [1.045, "#12B05A"], [1.05, "#F0322D"], [1.1, "#B00D1E"],
] as const;

export type Rgb = [number, number, number];

export const rgb = (hex: string): Rgb => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16)) as Rgb;

const STOPS = VOLTAGE_SCALE.map(([value, colour]) => [value, rgb(colour)] as const);

/** The colour of a voltage in pu, as the scale blends it. */
export function voltageColour(value: number): Rgb {
  const next = STOPS.findIndex(([stop]) => value < stop);
  if (next === 0) return STOPS[0]![1];
  if (next === -1) return STOPS.at(-1)![1];
  const [low, from] = STOPS[next - 1]!, [high, to] = STOPS[next]!, t = (value - low) / (high - low);
  return from.map((part, i) => part + (to[i]! - part) * t) as Rgb;
}

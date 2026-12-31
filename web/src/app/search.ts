import { FEEDERS, type Feeder } from "../shared/scenario.ts";
import type { NetworkIndex } from "../shared/types.ts";

export interface NetworkRow extends Feeder {
  /** Null when the index could not be loaded. */
  totals: NetworkIndex[string] | null;
}

export interface NetworkFilter {
  text: string;
  category: string;
  subset: string;
  minBuses: number | null;
  maxBuses: number | null;
  pv: "" | "with" | "without";
}

export const ANY: NetworkFilter = { text: "", category: "", subset: "", minBuses: null, maxBuses: null, pv: "" };

/** True when every typed word occurs in the text. A number has to be the start of one:
 * "20" finds 20 kV and 20000, but not 22000. */
export function matcher(query: string) {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean).map((word) => {
    const literal = word.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    return new RegExp(/^\d/.test(word) ? `(?<![\\d.])${literal}` : literal);
  });
  return (text: string) => words.every((word) => word.test(text.toLowerCase()));
}

const textOf = ({ category, subset, label, name }: Feeder) => `${category} ${subset} ${label} ${name}`;

export function searchFeeders(query: string, feeders: Feeder[] = FEEDERS): Feeder[] {
  const matches = matcher(query);
  return feeders.filter((feeder) => matches(textOf(feeder)));
}

export function filterNetworks(rows: NetworkRow[], filter: NetworkFilter): NetworkRow[] {
  const { category, subset, minBuses, maxBuses, pv } = filter;
  const matches = matcher(filter.text);
  return rows.filter((row) => {
    if (category && row.category !== category) return false;
    if (subset && row.subset !== subset) return false;
    if (!matches(textOf(row))) return false;
    if (minBuses === null && maxBuses === null && !pv) return true;
    if (!row.totals) return false;
    const { buses } = row.totals;
    return buses >= (minBuses ?? 0) && buses <= (maxBuses ?? Infinity) && (!pv || (pv === "with") === row.totals.pv > 0);
  });
}

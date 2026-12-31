import { FEEDERS } from "../shared/scenario.ts";
import type { NetworkIndex } from "../shared/types.ts";
import { power } from "./format.ts";
import { ANY, filterNetworks, type NetworkFilter } from "./search.ts";
import { createTable, type Column } from "./table.ts";

const count = (value: number) => value.toLocaleString("en-US");
const COLUMNS: Column[] = [
  { label: "Category" }, { label: "Sub-set" }, { label: "Name" },
  { label: "Buses", format: count }, { label: "Lines", format: count }, { label: "Transformers", format: count },
  { label: "Loads", format: count }, { label: "PV", format: count }, { label: "Total load", format: power },
];

const distinct = (values: string[]) => [...new Set(values)];
const number = (input: HTMLInputElement) => (Number.isFinite(input.valueAsNumber) ? input.valueAsNumber : null);

/** The page with all networks. `open` shows one in the viewer. */
export function createList(section: HTMLElement, open: (feeder: string) => void) {
  const form = section.querySelector("form")!;
  const field = <E extends Element>(name: string) => form.elements.namedItem(name) as unknown as E;
  const text = field<HTMLInputElement>("text");
  const category = field<HTMLSelectElement>("category");
  const subset = field<HTMLSelectElement>("subset");
  const smallest = field<HTMLInputElement>("min");
  const largest = field<HTMLInputElement>("max");
  const pv = field<HTMLSelectElement>("pv");
  const status = section.querySelector<HTMLElement>("[role=status]")!;
  const table = createTable(section.querySelector(".table")!, "Networks", {
    label: "View", run: open, describe: (row) => `View ${row.cells[2]}` });
  let index: NetworkIndex | null = null;
  let failed = false;

  category.append(new Option("All", ""), ...distinct(FEEDERS.map((feeder) => feeder.category)).map((name) => new Option(name)));

  function drawSubsets() {
    const chosen = FEEDERS.filter((feeder) => !category.value || feeder.category === category.value);
    subset.replaceChildren(new Option("All", ""), ...distinct(chosen.map((feeder) => feeder.subset)).map((name) => new Option(name)));
  }

  function draw() {
    const filter: NetworkFilter = {
      ...ANY, text: text.value, category: category.value, subset: subset.value,
      minBuses: number(smallest), maxBuses: number(largest), pv: pv.value as NetworkFilter["pv"],
    };
    const found = filterNetworks(FEEDERS.map((feeder) => ({ ...feeder, totals: index?.[feeder.name] ?? null })), filter);
    table.show(COLUMNS, found.map(({ name, label, category, subset, totals: t }) => ({
      id: name,
      cells: [category, subset, label, ...(t ? [t.buses, t.lines, t.transformers, t.loads, t.pv, t.loadKw] : Array(6).fill(null))],
    })), "No network matches these filters.");
    const total = count(FEEDERS.length);
    status.textContent = `${found.length === FEEDERS.length ? total : `${count(found.length)} of ${total}`} networks${
      failed ? ". Their sizes could not be loaded. Reload the page to try again." : ""}`;
  }

  form.addEventListener("input", (event) => {
    if (event.target === category) drawSubsets();       // before the list is filtered by them
    draw();
  });
  form.addEventListener("submit", (event) => event.preventDefault());
  form.addEventListener("reset", () => queueMicrotask(() => {
    drawSubsets();
    draw();
  }));
  drawSubsets();
  draw();

  return {
    async load(fetcher: typeof fetch) {
      try {
        const response = await fetcher("/feeders/index.json");
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        index = (await response.json()) as NetworkIndex;
      } catch (error) {
        console.warn("The network index is not available", error);
        failed = true;
      }
      draw();
    },
  };
}

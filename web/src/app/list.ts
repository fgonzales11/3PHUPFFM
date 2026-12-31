import type { Feeder } from "../shared/scenario.ts";
import type { NetworkIndex } from "../shared/types.ts";
import { power } from "./format.ts";
import type { Imports } from "./imports.ts";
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
export function createList(section: HTMLElement, imports: Imports, open: (feeder: string) => void) {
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

  const fill = (select: HTMLSelectElement, feeders: Feeder[], key: "category" | "subset") =>
    select.replaceChildren(new Option("All", ""), ...distinct(feeders.map((feeder) => feeder[key])).map((name) => new Option(name)));

  function drawCategories() {
    const { value } = category;
    fill(category, imports.networks(), "category");
    category.value = value;
  }

  function drawSubsets() {
    fill(subset, imports.networks().filter((feeder) => !category.value || feeder.category === category.value), "subset");
  }

  function draw() {
    const filter: NetworkFilter = {
      ...ANY, text: text.value, category: category.value, subset: subset.value,
      minBuses: number(smallest), maxBuses: number(largest), pv: pv.value as NetworkFilter["pv"],
    };
    const networks = imports.networks();
    const found = filterNetworks(networks.map((feeder) => ({
      ...feeder, totals: index?.[feeder.name] ?? imports.find(feeder.name)?.topology.totals ?? null })), filter);
    table.show(COLUMNS, found.map(({ name, label, category, subset, totals: t }) => ({
      id: name,
      cells: [category, subset, label, ...(t ? [t.buses, t.lines, t.transformers, t.loads, t.pv, t.loadKw] : Array(6).fill(null))],
    })), "No network matches these filters.");
    const total = count(networks.length);
    status.textContent = `${found.length === networks.length ? total : `${count(found.length)} of ${total}`} networks${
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
  drawCategories();
  drawSubsets();
  draw();
  createImportForm(section.querySelector(".import")!, imports, (name) => {
    drawCategories();
    form.reset();               // so that the new network is in the list
    open(name);
  });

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

/** Sends the chosen files; `done` gets the name of the new network. */
function createImportForm(panel: HTMLDetailsElement, imports: Imports, done: (feeder: string) => void) {
  const input = panel.querySelector("input")!;
  const button = panel.querySelector("button")!;
  const message = panel.querySelector<HTMLElement>("[role=status]")!;
  button.addEventListener("click", () => input.click());
  input.addEventListener("change", async () => {
    const files = [...(input.files ?? [])];
    input.value = "";                         // the same files can be chosen again
    if (!files.length) return;
    button.disabled = true;
    message.className = "";
    message.textContent = "Reading the network. A large one can take a minute.";
    try {
      const { name } = await imports.add(files);
      message.textContent = "";
      panel.open = false;
      done(name);
    } catch (error) {
      message.className = "warn";
      message.textContent = (error as Error).message;
    } finally {
      button.disabled = false;
    }
  });
}

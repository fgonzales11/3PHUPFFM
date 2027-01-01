import type { Topology } from "../shared/types.ts";
import { describeItem, type Item } from "./format.ts";
import type { State } from "./store.ts";

/** What a popup says about the buses, equipment or lines at a place. */
export function itemList(topology: Topology, items: Item[], { result, step }: Pick<State, "result" | "step">): HTMLElement {
  const list = document.createElement("ul");
  list.className = "items";
  for (const item of items) {
    const { title, detail } = describeItem(topology, item, result, step);
    const row = list.appendChild(document.createElement("li"));
    row.appendChild(document.createElement("strong")).textContent = title;
    row.appendChild(document.createElement("span")).textContent = detail;
  }
  return list;
}

import { resultTable, TABS, type Tab } from "./results.ts";
import { matcher } from "./search.ts";
import type { Store } from "./store.ts";
import { createTable } from "./table.ts";

/** The page that compares predicted and calculated values in tabs. */
export function createResults(section: HTMLElement, store: Store) {
  const bar = section.querySelector("[role=tablist]")!;
  const panel = section.querySelector<HTMLElement>("[role=tabpanel]")!;
  const settled = section.querySelector("fieldset")!;
  const search = section.querySelector<HTMLInputElement>("input[type=search]")!;
  const status = section.querySelector<HTMLElement>("[role=status]")!;
  const note = section.querySelector<HTMLElement>(".note")!;
  const table = createTable(panel, "Predicted and calculated values");
  let tab: Tab = "buses";
  let drawn: unknown[] = [];

  const buttons = TABS.map(([key, label]) => {
    const button = bar.appendChild(document.createElement("button"));
    Object.assign(button, { type: "button", id: `tab-${key}`, textContent: label });
    button.setAttribute("role", "tab");
    button.setAttribute("aria-controls", panel.id);
    button.addEventListener("click", () => select(key));
    return button;
  });

  function select(key: Tab) {
    tab = key;
    search.value = "";
    draw();
  }

  bar.addEventListener("keydown", (event) => {
    const { key } = event as KeyboardEvent;
    const now = TABS.findIndex(([name]) => name === tab);
    const next = { ArrowRight: now + 1, ArrowLeft: now - 1, Home: 0, End: TABS.length - 1 }[key];
    if (next === undefined) return;
    event.preventDefault();
    const index = (next + TABS.length) % TABS.length;
    select(TABS[index]![0]);
    buttons[index]!.focus();
  });
  settled.addEventListener("change", () =>
    store.setSettled(settled.querySelector<HTMLInputElement>("input:checked")!.value === "settled"));
  search.addEventListener("input", draw);

  /** Large tables: drawn only when what they show has changed. */
  function draw() {
    const { topology, result, step } = store.state;
    if (step !== "results") return;
    const wanted = [topology, result, tab, store.state.settled, search.value];
    if (wanted.every((value, i) => value === drawn[i])) return;
    drawn = wanted;
    TABS.forEach(([key], i) => {
      buttons[i]!.setAttribute("aria-selected", String(key === tab));
      buttons[i]!.tabIndex = key === tab ? 0 : -1;
    });
    panel.setAttribute("aria-labelledby", `tab-${tab}`);
    if (!topology || !result) {
      table.show([], [], "");
      status.textContent = note.textContent = "";
      return;
    }
    const { columns, rows, empty, note: text } = resultTable(topology, result, tab, store.state.settled);
    const matches = matcher(search.value);
    const found = rows.filter(({ cells }) => matches(String(cells[0])));
    table.show(columns, found, rows.length ? "No name matches this search." : empty);
    const count = (value: number) => value.toLocaleString("en-US");
    status.textContent = `${found.length === rows.length ? "" : `${count(found.length)} of `}${count(rows.length)} ${rows.length === 1 ? "row" : "rows"}`;
    note.textContent = rows.length ? text : "";
  }

  return { draw };
}

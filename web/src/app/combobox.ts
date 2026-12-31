import type { Feeder } from "../shared/scenario.ts";
import { searchFeeders } from "./search.ts";

/** A text box that searches the networks; the choice is made in the list below it. */
export function createCombobox(input: HTMLInputElement, list: HTMLElement, networks: () => Feeder[], choose: (feeder: string) => void) {
  let current: Feeder | null = null;
  let options: HTMLElement[] = [];
  let active = -1;

  function open(query: string) {
    const found = searchFeeders(query, networks());
    options = [];
    const groups = [...new Set(found.map((feeder) => feeder.category))].map((category, i) => {
      const group = document.createElement("div");
      group.setAttribute("role", "group");
      const title = group.appendChild(document.createElement("strong"));
      title.id = `${list.id}-group-${i}`;
      title.textContent = category;
      group.setAttribute("aria-labelledby", title.id);
      for (const feeder of found) {
        if (feeder.category !== category) continue;
        const option = group.appendChild(document.createElement("div"));
        option.id = `${list.id}-${options.length}`;
        option.dataset.name = feeder.name;
        option.setAttribute("role", "option");
        option.setAttribute("aria-selected", String(feeder.name === current?.name));
        option.appendChild(document.createElement("span")).textContent = feeder.label;
        option.appendChild(document.createElement("small")).textContent = feeder.subset;
        options.push(option);
      }
      return group;
    });
    if (!found.length) {
      const none = document.createElement("p");
      none.textContent = "No network matches.";
      groups.push(none as unknown as HTMLDivElement);
    }
    list.replaceChildren(...groups);
    list.hidden = false;
    input.setAttribute("aria-expanded", "true");
    const selected = options.findIndex((option) => option.dataset.name === current?.name);
    activate(query ? (options.length ? 0 : -1) : selected);
  }

  function activate(index: number) {
    options[active]?.classList.remove("active");
    active = index;
    const option = options[active];
    if (option) {
      option.classList.add("active");
      option.scrollIntoView({ block: "nearest" });
      input.setAttribute("aria-activedescendant", option.id);
    } else input.removeAttribute("aria-activedescendant");
  }

  function close() {
    list.hidden = true;
    list.replaceChildren();
    options = [];
    activate(-1);
    input.setAttribute("aria-expanded", "false");
    input.value = current?.label ?? "";
  }

  function take(option: HTMLElement | undefined) {
    if (!option) return;
    const name = option.dataset.name!;
    close();
    choose(name);
  }

  input.addEventListener("focus", () => input.select());
  input.addEventListener("click", () => list.hidden && open(""));
  input.addEventListener("input", () => open(input.value));
  input.addEventListener("blur", close);
  input.addEventListener("keydown", (event) => {
    const { key } = event;
    if (key === "ArrowDown" || key === "ArrowUp") {
      event.preventDefault();
      if (list.hidden) return open("");
      const step = key === "ArrowDown" ? 1 : -1;
      if (options.length) activate(active < 0 ? (step > 0 ? 0 : options.length - 1) : (active + step + options.length) % options.length);
    } else if (key === "Enter" && !list.hidden) {
      event.preventDefault();
      take(options[active]);
    } else if (key === "Escape" && !list.hidden) {
      event.preventDefault();
      close();
      input.select();
    }
  });
  // Keeps the focus in the box, so that `blur` does not close the list before the click.
  list.addEventListener("mousedown", (event) => event.preventDefault());
  list.addEventListener("click", (event) => take((event.target as Element).closest<HTMLElement>("[role=option]") ?? undefined));

  return {
    set(feeder: Feeder | null) {
      if (feeder?.name === current?.name) return;
      current = feeder;
      if (list.hidden) input.value = current?.label ?? "";
    },
  };
}

import "@fontsource/barlow/latin-400.css";
import "@fontsource/barlow/latin-500.css";
import "@fontsource/barlow/latin-600.css";
import "./styles.css";
import { isImport, MAX_LOAD, MAX_SOLAR, PRESETS, presetOf, STEP, toStep, type PresetKey } from "../shared/scenario.ts";
import { notices, summary, tiles, voltageTitle } from "./format.ts";
import { COLOURS, createMap, VOLTAGE_SCALE } from "./map.ts";
import { createCombobox } from "./combobox.ts";
import { createImports } from "./imports.ts";
import { createList } from "./list.ts";
import { createResults } from "./resultsPage.ts";
import { createStore, type Phase, type Step } from "./store.ts";

/** It has regulators and capacitor banks, so every page shows something. */
const FIRST = "p3rhs0_1247--p3rdt836";

const get = <E extends HTMLElement>(id: string) => document.getElementById(id) as E;
const imports = createImports((input, init) => fetch(input, init));
const store = createStore((input, init) => fetch(input, init), imports);
const { state } = store;

/** From the list or the Dataset box. A network that is already open keeps its scenario. */
function choose(name: string) {
  if (name !== state.feeder || state.status === "missing") store.selectFeeder(name);
  if (state.step === "overview" || state.step === "list") store.setStep("model");
}
const dataset = createCombobox(get("feeder"), get("feeder-list"), imports.networks, choose);
const list = createList(get("list"), imports, choose);
const results = createResults(get("results"), store);

const scenario = get<HTMLSelectElement>("scenario");
for (const [key, preset] of Object.entries(PRESETS)) scenario.appendChild(new Option(preset.label, key));
const custom = scenario.appendChild(new Option("Custom", ""));
custom.disabled = true;
scenario.addEventListener("change", () => {
  const { load, solar } = PRESETS[scenario.value as PresetKey];
  store.setScenario(load, solar);
});

const load = get<HTMLInputElement>("load");
const solar = get<HTMLInputElement>("solar");
for (const [input, max] of [[load, MAX_LOAD], [solar, MAX_SOLAR]] as const) {
  Object.assign(input, { min: "0", max: String(max), step: String(STEP) });
  input.addEventListener("input", () => store.setScenario(toStep(load.valueAsNumber), toStep(solar.valueAsNumber)));
}

const steps = [...document.querySelectorAll<HTMLButtonElement>("#steps button")];
for (const button of steps) button.addEventListener("click", () => store.setStep(button.dataset.step as Step));

const film = get<HTMLVideoElement>("film");
const phase = get<HTMLFieldSetElement>("phase");
phase.addEventListener("change", () => {
  const { value } = phase.querySelector<HTMLInputElement>("input:checked")!;
  store.setPhase(value === "worst" ? value : (Number(value) as Phase));
});

function element(tag: string, text: string, className = "") {
  const created = document.createElement(tag);
  created.textContent = text;
  created.className = className;
  return created;
}

function render() {
  const { step, topology } = state;
  document.body.dataset.step = step;
  if (step !== "overview") film.pause();
  document.body.dataset.status = state.status;
  dataset.set(imports.networks().find((entry) => entry.name === state.feeder) ?? null);
  scenario.value = presetOf(state) ?? "";
  custom.hidden = presetOf(state) !== null;
  for (const button of steps) {
    if (button.dataset.step === step) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }

  const cells = tiles(state).map(({ label, value, warn }) => {
    const cell = element("div", "", warn ? "warn" : "");
    cell.appendChild(element("dt", label));
    cell.appendChild(element("dd", value));
    return cell;
  });
  get("tiles").replaceChildren(...cells);

  get("summary").textContent = summary(state);
  const shares = topology?.totals.loadKwByPhase ?? [0, 0, 0];
  [...get("balance-bar").children].forEach((bar, i) => ((bar as HTMLElement).style.flexGrow = String(shares[i])));

  load.value = String(state.load);
  solar.value = String(state.solar);
  get("load-value").textContent = `${state.load.toFixed(2)} × saved`;
  get("solar-value").textContent = `${state.solar.toFixed(2)} × saved`;
  const limit = get("limit");
  limit.hidden = !topology || topology.loadLimit > MAX_LOAD;        // small imported networks can take far more
  get("map-area").classList.toggle("unscaled", !topology?.geographic && isImport(topology?.name ?? ""));
  if (topology) {
    limit.style.setProperty("--at", String(topology.loadLimit / MAX_LOAD));
    limit.dataset.label = `Solver limit ${topology.loadLimit.toFixed(1)}`;
    limit.title = "Load at which the exact solver stops converging, with solar at 1.00";
  }

  const lines = notices(state).map((text) => element("p", text));
  const box = get("notices");
  if (box.textContent !== lines.map((line) => line.textContent).join("")) box.replaceChildren(...lines);
  const assumed = (step === "model" && imports.find(state.feeder)?.notes) || [];
  const details = get("import-notes");
  details.hidden = assumed.length === 0;
  details.querySelector("summary")!.textContent = `Import notes (${assumed.length})`;
  details.querySelector("ul")!.replaceChildren(...assumed.map((text) => element("li", text)));
  drawLegend();
  results.draw();
}

function drawLegend() {
  const { step, topology, result } = state;
  const legend = get("legend");
  if (!topology || !result) return legend.replaceChildren();
  const list = element("ul", "");
  const entry = (text: string, colour: string, className = "") => {
    const item = list.appendChild(element("li", text));
    const mark = element("i", "", className);
    mark.style.setProperty("--colour", colour);
    item.prepend(mark);
  };
  const { totals } = topology;
  const parts: HTMLElement[] = [];
  if (step !== "model") {
    const scale = element("div", "", "scale");
    scale.appendChild(element("span", voltageTitle(result, step)));
    const bar = scale.appendChild(element("i", ""));
    bar.style.background = `linear-gradient(90deg, ${VOLTAGE_SCALE.map(([, colour]) => colour).join(", ")})`;
    const ticks = scale.appendChild(element("div", ""));
    for (const [value] of VOLTAGE_SCALE) ticks.appendChild(element("span", value.toFixed(2)));
    parts.push(scale);
    entry("Outside 0.95 to 1.05", "#111111", "ring");
    entry("No voltage on this phase", "#6B7A80", "thin ring");
  }
  if (step === "model") {
    if (totals.loads) entry("Load", COLOURS.load);
    if (totals.pv) entry("PV", COLOURS.pv);
    if (totals.transformers) entry("Transformer", COLOURS.transformer);
    if (totals.regulators) entry("Regulator", COLOURS.regulator);
    if (totals.banks) entry("Capacitor bank", COLOURS.bank);
  }
  if (step === "controls") {
    if (totals.regulators) entry("Regulator", COLOURS.regulator, "ring");
    if (totals.banks) entry("Capacitor bank", COLOURS.bank, "ring");
    if (totals.regulators + totals.banks) entry("Filled: moved", "#40525A");
  }
  entry("Source", COLOURS.source);
  legend.replaceChildren(...parts, list);
}

store.subscribe(render);
createMap(get("map"), store);
store.selectFeeder(FIRST);
void list.load((input, init) => fetch(input, init));

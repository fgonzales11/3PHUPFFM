import type { Topology } from "../../shared/types.ts";
import type { Item } from "../format.ts";
import { itemList } from "../itemList.ts";
import type { Store } from "../store.ts";
import { type Engine, findClasses, type LivingWindow } from "./frame.ts";
import { createGround } from "./ground.ts";
import { group, layOut, reachOf } from "./layout.ts";
import { build, type Model, paint } from "./model.ts";
import { AZIMUTH, overlook, TILT } from "./overlook.ts";
import { createScene, type Scene } from "./scene.ts";
import { findSpots } from "./streets.ts";

/** The place whose tiles tools/living.mjs puts beside the page, and where in it the networks stand. */
const CITY = { name: "San Francisco", lat: 37.7936, lon: -122.3965, half: 12 };
const NOE_VALLEY = { lat: 37.7503, lon: -122.4337 };
const PAGE = "/living/index.html", TILES = "/living/tiles/index.json";
const LOAD_LIMIT_MS = 90_000;
const MARGIN = 60;                 // metres of ground around the poles

/** The page's tools for other uses; its title and welcome; and its menus to the left, clear of the legend. */
const STYLE = `.mast,.goto,.gobox,.card,.feedbox,.tbar,.status,#b-search,#b-enter,#b-places,#b-ambient{display:none!important}
.rail{left:12px!important;right:auto!important;top:12px!important}
.drawer,.panel{left:12px!important;right:auto!important;top:62px!important;bottom:auto!important;width:318px!important;max-width:calc(100vw - 24px)!important;max-height:calc(100vh - 130px)!important}`;

/** Metres of the page's world from its middle, as it works them out: x to the east, z to the south. */
function metres({ lat, lon }: { lat: number; lon: number }) {
  const angle = (CITY.lat * Math.PI) / 180;
  const perLat = 111132.954 - 559.822 * Math.cos(2 * angle) + 1.175 * Math.cos(4 * angle);
  const perLon = 111412.84 * Math.cos(angle) - 93.5 * Math.cos(3 * angle) + 0.118 * Math.cos(5 * angle);
  return { x: (lon - CITY.lon) * perLon, z: -(lat - CITY.lat) * perLat };
}
const CENTRE = metres(NOE_VALLEY);

function link(href: string, text: string) {
  return Object.assign(document.createElement("a"), { href, textContent: text, target: "_blank", rel: "noopener" });
}

/** The 3D map. One page serves all steps: it is loaded when first wanted, and only stops drawing while hidden. */
export function createLiving(container: HTMLElement, store: Store) {
  const message = container.appendChild(document.createElement("p"));
  message.setAttribute("role", "status");
  const popup = container.appendChild(document.createElement("div"));
  popup.className = "popup";
  popup.hidden = true;
  const credit = container.appendChild(document.createElement("small"));
  credit.append("3D map: Living Places | Data: ", link("https://www.openstreetmap.org/copyright", "© OpenStreetMap"), ", ", link("https://docs.overturemaps.org/attribution/", "Overture Maps"));
  let frame: HTMLIFrameElement | null = null;
  let living: { window: LivingWindow; engine: Engine; scene: Scene } | null = null;
  let drawn: { topology: Topology; model: Model } | null = null;
  let wanted: Topology | null = null;
  let painted: unknown[] = [];
  let selected: { items: Item[]; at: [number, number, number] } | null = null;
  const ground = createGround(), loaded = new Map<string, Promise<void>>();

  const say = (text: string) => {
    message.textContent = text;
    message.hidden = text === "";
  };
  say("");

  function fail(reason: string) {
    console.warn("3D map:", reason);
    frame?.remove();
    frame = living = drawn = wanted = null;
    select(null);
    store.setBasemap("2d", `The 3D map is not available: ${reason}.`);
  }

  async function open() {
    frame = container.appendChild(document.createElement("iframe"));
    frame.title = `3D map of ${CITY.name}`;
    const mine = frame;
    const index = await fetch(TILES).then((answer) => (answer.ok ? answer.json() : null)).catch(() => null);
    if (frame !== mine) return;
    if (!index) return fail("its files are not on this server");
    try {
      const layers = JSON.parse(localStorage.getItem("lb.layers") ?? "{}") as Record<string, boolean>;
      localStorage.setItem("lb.layers", JSON.stringify({ camfeeds: false, cameras: false, ...layers }));
    } catch {
      // Private mode: the page then shows its marks for cameras.
    }
    const query = new URLSearchParams({ at: `${CITY.lat},${CITY.lon},${CITY.half}`, name: CITY.name });
    frame.src = `${PAGE}?${query}#${[CENTRE.x, CENTRE.z, 1100, AZIMUTH, TILT].map(Math.round).join(",")}`;
    frame.addEventListener("load", () => void attach(mine));
  }

  async function attach(mine: HTMLIFrameElement) {
    const window = mine.contentWindow as LivingWindow, style = window.document.createElement("style");
    // The page loads itself again when it loses its graphics context.
    living = drawn = wanted = null;
    style.textContent = STYLE;
    window.document.head.appendChild(style);
    const end = performance.now() + LOAD_LIMIT_MS;
    for (;;) {
      if (frame !== mine || mine.contentWindow?.document !== window.document) return;
      if (window.lb?.fallback) return fail(window.lb.fallback);
      const engine = window.lb?.e, classes = engine?.rig && window.lb?.U?.uRes && findClasses(window, engine);
      if (engine && classes) {
        try {
          living = { window, engine, scene: createScene(window, engine, classes) };
        } catch (error) {
          return fail(error instanceof Error ? error.message : "its page has changed");
        }
        break;
      }
      if (performance.now() > end) return fail("it did not finish loading");
      await new Promise((resolve) => setTimeout(resolve, 200));
    }
    const { engine } = living;
    engine.onFrame.push(() => {
      // Low clouds would stand between the camera and the network, and mist over the edge of the map.
      for (const name of ["uCloud", "uEdgeMist"]) if (window.lb!.U![name]) window.lb!.U![name]!.value = 0;
      if (window.lb!.weather) window.lb!.weather.cloudsOn = false;
      const size = window.lb!.U!.uRes!.value as { y: number };
      living?.scene.setView(size.y / Math.max(1, engine.canvas.clientHeight), engine.rig.pose.dist);
      movePopup();
    });
    window.addEventListener("click", click, true);
    window.addEventListener("pointermove", (event) => {
      if (event.target === engine.canvas && !event.buttons) engine.canvas.style.cursor = find(event) ? "pointer" : "";
    });
    window.addEventListener("keydown", (event) => event.key === "Escape" && select(null));
    draw();
  }

  /** The ground within so many metres of the centre, from the tiles that the page itself draws. */
  async function loadGround({ city }: Engine, reach: number) {
    const jobs: (() => Promise<void>)[] = [], far = reach + MARGIN;
    for (let tx = Math.floor((CENTRE.x - far) / 1000); tx <= Math.floor((CENTRE.x + far) / 1000); tx++)
      for (let ty = Math.floor((-CENTRE.z - far) / 1000); ty <= Math.floor((-CENTRE.z + far) / 1000); ty++) {
        const name = `${tx}_${ty}`;
        const load = async () => {
          const read = async (kind: "g" | "b") =>
            city.have[kind]?.has(name) ? (await city.decode(`/city/${kind}/${name}.bin?v=${city.version}`))?.s : undefined;
          const [streets, buildings] = await Promise.all([read("g"), read("b")]);
          if (streets) ground.addGround(tx, ty, streets);
          if (buildings) ground.addBuildings(tx, ty, buildings);
        };
        jobs.push(() => {
          if (!loaded.has(name)) loaded.set(name, load().catch((error: unknown) => {
            loaded.delete(name);                     // to be asked for again
            throw error;
          }));
          return loaded.get(name)!;
        });
      }
    const work = async () => {
      for (let job = jobs.shift(); job; job = jobs.shift()) await job();
    };
    await Promise.all([work(), work(), work(), work()]);
  }

  async function place(topology: Topology) {
    wanted = topology;
    const { engine, scene } = living!;
    select(null);
    scene.clear();
    drawn = null;
    say("Placing the network along the streets");
    const isOld = () => wanted !== topology || living?.engine !== engine;
    try {
      const network = group(topology);
      let layout = null, spots: ReturnType<typeof findSpots> = [];
      for (let reach = reachOf(network.sites.length); !layout && reach < 5000; reach *= 1.4) {
        await loadGround(engine, reach);
        if (isOld()) return;
        spots = findSpots(ground, CENTRE.x, CENTRE.z, reach);
        layout = layOut(network, spots, ground, CENTRE.x, CENTRE.z);
      }
      if (!layout) return say("This network is too large for the 3D map.");
      const model = build(topology, layout, spots, (x, z) => engine.city.height(x, z));
      scene.show(model);
      drawn = { topology, model };
      reset(1.2);
      say("");
    } catch (error) {
      if (isOld()) return;
      console.error(error);
      say("The network could not be placed on the 3D map.");
    }
  }

  /** Overlooks the whole network, in the size that the map has now. */
  function reset(seconds?: number) {
    if (!living || !drawn) return;
    const { rig, city } = living.engine;
    const points = drawn.model.marks.map(({ at }) => at);
    const aspect = container.clientWidth / Math.max(1, container.clientHeight);
    rig.flyTo(overlook(points, rig.cam.projectionMatrix.elements[5]!, aspect, (x, z) => city.height(x, z)), seconds);
  }

  const isShown = () => store.state.basemap === "3d" && ["model", "flow", "controls"].includes(store.state.step);

  function draw() {
    const { topology, result, step, phase } = store.state, shown = isShown();
    if (shown && !frame) void open();
    if (!living) return;
    const { engine, scene } = living;
    if (engine.manual === shown) {
      engine.manual = !shown;
      if (shown) requestAnimationFrame(() => engine.resize());       // the page had no size while it was hidden
    }
    if (!shown) return;
    if (!topology) {
      if (wanted) scene.clear();
      wanted = drawn = null;
      select(null);
      return;
    }
    if (topology !== wanted) {
      painted = [];
      void place(topology).then(draw);
      return;
    }
    if (drawn?.topology !== topology) return;
    const colours = [topology, result, step, phase];
    if (colours.some((value, i) => value !== painted[i])) {
      painted = colours;
      scene.colour(paint(drawn.model, topology, result, step, phase), step !== "model");
      if (selected) popup.querySelector(".items")!.replaceWith(itemList(topology, selected.items, store.state));
    }
  }

  /** From the page's world to pixels of its window; null behind the camera. */
  function projection() {
    const { rig: { cam }, canvas: { clientWidth, clientHeight } } = living!.engine;
    const [p, v] = [cam.projectionMatrix.elements, cam.matrixWorldInverse.elements];
    const row = (r: number) => [0, 1, 2, 3].map((c) => [0, 1, 2, 3].reduce((sum, k) => sum + p[r + 4 * k]! * v[k + 4 * c]!, 0));
    const [right, up, , depth] = [0, 1, 2, 3].map(row) as [number[], number[], number[], number[]];
    return ([x, y, z]: readonly [number, number, number]) => {
      const by = (m: number[]) => m[0]! * x + m[1]! * y + m[2]! * z + m[3]!, w = by(depth);
      return w <= 0 ? null : { x: ((by(right) / w + 1) / 2) * clientWidth, y: ((1 - by(up) / w) / 2) * clientHeight };
    };
  }

  /** The symbol or else the line under the pointer. */
  function find({ clientX, clientY }: MouseEvent): typeof selected {
    if (!drawn || !painted.length) return null;
    const project = projection();
    let best = 13, found: typeof selected = null;
    for (const { at, items } of drawn.model.marks) {
      const point = project(at), away = point ? Math.hypot(point.x - clientX, point.y - clientY) : Infinity;
      if (away < best) [best, found] = [away, { at, items }];
    }
    if (found) return found;
    best = 7;
    for (const { points, items } of drawn.model.routes) for (let i = 1; i < points.length; i++) {
      const a = project(points[i - 1]!), b = project(points[i]!);
      if (!a || !b) continue;
      const dx = b.x - a.x, dy = b.y - a.y, t = Math.max(0, Math.min(1, ((clientX - a.x) * dx + (clientY - a.y) * dy) / (dx * dx + dy * dy || 1)));
      const away = Math.hypot(a.x + dx * t - clientX, a.y + dy * t - clientY);
      if (away < best) [best, found] = [away, { items, at: points[i - 1]!.map((from, axis) => from + (points[i]![axis]! - from) * t) as [number, number, number] }];
    }
    return found;
  }

  function click(event: MouseEvent) {
    if (!living || event.target !== living.engine.canvas || living.engine.rig.wasDrag) return;
    const hit = find(event);
    select(hit);
    if (hit) event.stopImmediatePropagation();       // the page would describe the ground there
  }

  function select(next: typeof selected) {
    selected = next;
    popup.hidden = !next;
    if (!next || !drawn) return;
    const box = document.createElement("div"), close = document.createElement("button");
    Object.assign(close, { type: "button", textContent: "×" });
    close.setAttribute("aria-label", "Close");
    close.addEventListener("click", () => select(null));
    box.append(itemList(drawn.topology, next.items, store.state), close);
    popup.replaceChildren(box);
    movePopup();
  }

  function movePopup() {
    if (!selected) return;
    const point = projection()(selected.at);
    popup.style.visibility = point ? "" : "hidden";
    if (!point) return;
    const box = popup.firstElementChild as HTMLElement, half = box.offsetWidth / 2 + 8, width = container.clientWidth;
    popup.classList.toggle("below", point.y < box.offsetHeight + 20 && point.y < container.clientHeight / 2);
    box.style.translate = `${Math.max(half, Math.min(width - half, point.x)) - point.x}px`;
    popup.style.translate = `${point.x}px ${point.y}px`;
  }

  store.subscribe(draw);
  return { reset: () => reset() };
}

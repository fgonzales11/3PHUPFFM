import { type GeoJSONSource, type LngLatLike, Map as MapLibreMap, NavigationControl, Popup, ScaleControl, setWorkerUrl, type ExpressionSpecification, type StyleSpecification } from "maplibre-gl";
import workerUrl from "maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url";
import "maplibre-gl/dist/maplibre-gl.css";
import type { Topology } from "../shared/types.ts";
import { describeItem, type Item } from "./format.ts";
import { bounds, itemsAt, KM, toFeatures, type Features } from "./layers.ts";
import type { Store } from "./store.ts";
import { surroundings } from "./surroundings.ts";

setWorkerUrl(workerUrl);

const STREETS = "https://tiles.openfreemap.org/styles/positron";
const PLAIN: StyleSpecification = {
  version: 8, sources: {}, layers: [{ id: "background", type: "background", paint: { "background-color": "#f2f3f0" } }] };

export const COLOURS = {
  load: "#D55E00", pv: "#E69F00", transformer: "#56B4E9", regulator: "#CC79A7", bank: "#009E73", source: "#000000",
};
export const VOLTAGE_SCALE = [
  [0.9, "#2166AC"], [0.95, "#67A9CF"], [1.0, "#BDBDBD"], [1.05, "#EF8A62"], [1.1, "#B2182B"],
] as const;

const flag = (name: string): ExpressionSpecification => ["boolean", ["get", name], false];
const hasValue: ExpressionSpecification = ["has", "value"];
const voltage: ExpressionSpecification = ["interpolate", ["linear"], ["get", "value"], ...VOLTAGE_SCALE.flat()];
const kind = (values: Record<string, string | number>, other: string | number) =>
  ["match", ["get", "kind"], ...Object.entries(values).flat(), other] as unknown as ExpressionSpecification;
/** Symbols grow as the reader zooms in. */
const zoomed = (size: number | ExpressionSpecification) =>
  ["interpolate", ["linear"], ["zoom"], 11, ["*", size, 0.55], 15, size, 19, ["*", size, 1.8]] as unknown as ExpressionSpecification;

export function createMap(container: HTMLElement, store: Store) {
  const map = new MapLibreMap({ container, style: PLAIN, center: [0, 0], zoom: 10, maxZoom: 21, dragRotate: false, pitchWithRotate: false });
  map.touchZoomRotate.disableRotation();
  map.keyboard.disableRotation();
  map.addControl(new NavigationControl({ showCompass: false }), "top-left");
  map.addControl(new ScaleControl(), "bottom-right");

  const popup = new Popup({ maxWidth: "320px" });
  let selected: Item[] | null = null;
  let shown: Topology | null = null;
  let fitted: Topology | null = null;
  let grounded: Topology | null = null;
  let streets: Promise<StyleSpecification> | null = null;
  let styled: "plain" | "streets" = "plain";
  popup.on("close", () => (selected = null));

  map.on("style.load", () => {
    addLayers(map);
    grounded = null;
    draw();
  });
  // One message for each failed tile would only repeat that the basemap is missing.
  map.on("error", ({ error }) => console.warn("Map:", error?.message));

  map.on("click", (event) => {
    const { topology } = store.state;
    const layers = ["controls", "devices", "buses", "lines"].filter((id) => map.getLayer(id));
    const reach = 6;
    const { x, y } = event.point;
    const hit = map.queryRenderedFeatures([[x - reach, y - reach], [x + reach, y + reach]], { layers });
    const nearest = hit
      .map((feature) => (feature.geometry.type === "Point" ? (feature.geometry.coordinates as [number, number]) : null))
      .filter((position) => position !== null)
      .map((position) => ({ position, distance: map.project(position).dist(event.point) }))
      .sort((a, b) => a.distance - b.distance)[0];
    if (!topology || !hit.length) return;
    if (!nearest) {
      const lines = new Set(hit.map((feature) => topology.lines[feature.properties.index as number]!));
      return open(topology, [...lines], event.lngLat);
    }
    // Rendered positions are rounded to the tile grid: take the closest bus itself.
    const [lng, lat] = nearest.position;
    const scale = topology.geographic ? 1 : KM;
    const bus = topology.buses.reduce((a, b) => {
      const away = (c: { x: number; y: number }) => Math.hypot(c.x - lng * scale, c.y - lat * scale);
      return away(b) < away(a) ? b : a;
    });
    const { buses, devices } = itemsAt(topology, bus.x, bus.y);
    open(topology, [...buses, ...devices], [bus.x / scale, bus.y / scale]);
  });

  function open(topology: Topology, items: Item[], position: LngLatLike) {
    popup.setLngLat(position).setDOMContent(content(topology, items)).addTo(map);
    selected = items;           // after `addTo`, which first closes an open popup
  }
  for (const layer of ["controls", "devices", "buses", "lines"]) {
    map.on("mouseenter", layer, () => (map.getCanvas().style.cursor = "pointer"));
    map.on("mouseleave", layer, () => (map.getCanvas().style.cursor = ""));
  }

  function content(topology: Topology, items: Item[]): HTMLElement {
    const list = document.createElement("ul");
    list.className = "items";
    for (const item of items) {
      const { title, detail } = describeItem(topology, item, store.state.result, store.state.step);
      const row = list.appendChild(document.createElement("li"));
      row.appendChild(document.createElement("strong")).textContent = title;
      row.appendChild(document.createElement("span")).textContent = detail;
    }
    return list;
  }

  function draw() {
    const { topology, result, step, phase } = store.state;
    if (!map.getSource("buses")) return;
    if (topology && topology !== grounded) {
      grounded = topology;
      (map.getSource("surroundings") as GeoJSONSource).setData(surroundings(topology));
    }
    const features: Features | null = topology && toFeatures(topology, result, step, phase);
    for (const name of ["lines", "buses", "devices"] as const)
      (map.getSource(name) as GeoJSONSource).setData(features?.[name] ?? { type: "FeatureCollection", features: [] });
    map.setLayoutProperty("devices", "visibility", step === "controls" ? "none" : "visible");
    map.setLayoutProperty("controls", "visibility", step === "controls" ? "visible" : "none");
  }

  /** The street map for real coordinates. Other networks are drawn on a ground of the same
   * colour, with `surroundings`. */
  async function setBasemap(topology: Topology) {
    const wanted = topology.geographic ? "streets" : "plain";
    if (wanted === styled) return;
    let style = PLAIN;
    if (wanted === "streets") {
      try {
        streets ??= fetch(STREETS, { signal: AbortSignal.timeout(8000) }).then((response) => {
          if (!response.ok) throw new Error(`HTTP ${response.status}`);
          return response.json() as Promise<StyleSpecification>;
        });
        style = await streets;
      } catch (error) {
        streets = null;
        console.warn("The street map is not available", error);
        return;
      }
      if (store.state.topology !== topology) return;
    }
    styled = wanted;
    map.setStyle(style, { diff: false });
  }

  store.subscribe(() => {
    const { topology, step } = store.state;
    if (topology !== shown) {
      shown = topology;
      popup.remove();
    }
    if (step === "list" || step === "results") return;          // the map is hidden and has no size
    if (topology && topology !== fitted) {
      fitted = topology;
      map.resize();             // the texts above the map have just changed its height
      map.fitBounds(bounds(topology), { padding: 48, animate: false });
      void setBasemap(topology);
    }
    draw();
    if (selected && topology) popup.setDOMContent(content(topology, selected));
  });
  return map;
}

/** Width in pixels of a street or road, as on the street map. */
const wide = (near: number, far: number): ExpressionSpecification =>
  ["interpolate", ["exponential", 1.5], ["zoom"], 12, near, 20, far];

function addLayers(map: MapLibreMap) {
  map.addSource("surroundings", { type: "geojson", data: { type: "FeatureCollection", features: [] }, maxzoom: 18 });
  const only = (...kinds: string[]): ExpressionSpecification => ["in", ["get", "kind"], ["literal", kinds]];
  const fills = { wood: "#DFE4DD", field: "#EBECE7", water: "#C9D0D3", block: "#E3E4E0", park: "#D8DFD5", building: "#CDCFCA" };
  const colour = kind(fills, "#E3E4E0");
  map.addLayer({
    id: "invented-ground", type: "fill", source: "surroundings", filter: only("wood", "field", "water", "block", "park"),
    paint: { "fill-color": colour } });
  const round = { "line-cap": "round", "line-join": "round" } as const;
  map.addLayer({
    id: "invented-road-edge", type: "line", source: "surroundings", filter: only("road"), layout: round,
    paint: { "line-color": "#D5D5D5", "line-width": wide(3, 30) } });
  map.addLayer({
    id: "invented-street", type: "line", source: "surroundings", filter: only("street"), layout: round,
    paint: { "line-color": "#FAFAF8", "line-width": wide(1, 20) } });
  map.addLayer({
    id: "invented-road", type: "line", source: "surroundings", filter: only("road"), layout: round,
    paint: { "line-color": "#FFFFFF", "line-width": wide(2, 26) } });
  map.addLayer({
    id: "invented-building", type: "fill", source: "surroundings", filter: only("building"), minzoom: 14, paint: { "fill-color": colour } });
  for (const id of ["lines", "buses", "devices"])
    map.addSource(id, { type: "geojson", data: { type: "FeatureCollection", features: [] }, maxzoom: 20, tolerance: 0.1 });
  map.addLayer({
    id: "lines", type: "line", source: "lines", layout: { "line-cap": "round", "line-join": "round" },
    paint: {
      "line-color": ["case", ["get", "service"], "#8C9BA1", "#40525A"],
      "line-width": ["interpolate", ["linear"], ["zoom"], 11, ["*", ["get", "phases"], 0.45], 18, ["*", ["get", "phases"], 1.3]],
    },
  });
  map.addLayer({
    id: "buses", type: "circle", source: "buses",
    layout: { "circle-sort-key": ["case", hasValue, ["abs", ["-", ["get", "value"], 1]], 0] },
    paint: {
      "circle-radius": zoomed(["case", hasValue, 5, flag("empty"), 3.5, 2.5]),
      "circle-color": ["case", hasValue, voltage, "#7A7A7A"],
      "circle-opacity": ["case", flag("empty"), 0, 1],
      "circle-stroke-color": ["case", flag("outside"), "#111111", "#6B7A80"],
      "circle-stroke-width": ["case", flag("outside"), 2, flag("empty"), 1, hasValue, 0.5, 0],
    },
  });
  const symbols = {
    "circle-radius": zoomed(kind({ load: 3.5, pv: 5.5, transformer: 5, regulator: 8, bank: 8, source: 9 }, 4)),
    "circle-color": kind(COLOURS, "#7A7A7A"),
    "circle-stroke-color": "#FFFFFF",
    "circle-stroke-width": 1,
  };
  map.addLayer({
    id: "devices", type: "circle", source: "devices",
    // Small symbols on top of the large ones that share their place.
    layout: { "circle-sort-key": kind({ transformer: 1, pv: 2, load: 3, bank: 4, regulator: 4, source: 5 }, 0) },
    paint: symbols,
  });
  map.addLayer({
    id: "controls", type: "circle", source: "devices", layout: { "circle-sort-key": ["case", ["get", "changed"], 1, 0] },
    paint: {
      ...symbols,
      "circle-radius": zoomed(9),
      "circle-opacity": ["case", ["any", ["get", "changed"], ["==", ["get", "kind"], "source"]], 1, 0],
      "circle-stroke-color": kind(COLOURS, "#7A7A7A"),
      "circle-stroke-width": 3,
    },
  });
}

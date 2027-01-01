import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { createStore } from "../src/app/store.ts";
import { FEEDER, OTHER, result, topology } from "./fixtures.ts";

/** Requests in order; each is answered by the test, or at once for static files. */
function network() {
  const api: { url: string; answer: (response: Response | Error) => void; aborted: () => boolean }[] = [];
  const files: string[] = [];
  const fetcher = vi.fn((input: string, init?: RequestInit) => {
    if (input.startsWith("/feeders/")) {
      files.push(input);
      const [, , name, file] = input.split("/");
      const body = file === "topology.json" ? topology({ name }) : result({ feeder: name, load: file === "base.json" ? 1 : 1.3 });
      return Promise.resolve(Response.json(body));
    }
    return new Promise<Response>((resolve, reject) => {
      api.push({
        url: input,
        answer: (value) => (value instanceof Error ? reject(value) : resolve(value)),
        aborted: () => init?.signal?.aborted ?? false,
      });
    });
  });
  return { api, files, fetcher: fetcher as unknown as typeof fetch };
}

const settle = () => vi.advanceTimersByTimeAsync(0);

async function ready(feeder = FEEDER) {
  const net = network();
  const store = createStore(net.fetcher);
  store.selectFeeder(feeder);
  await settle();
  return { ...net, store };
}

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

test("a feeder opens with its topology and base case, without the live model", async () => {
  const { api, files, store } = await ready();
  expect(files.sort()).toEqual([`/feeders/${FEEDER}/base.json`, `/feeders/${FEEDER}/topology.json`]);
  expect(api).toHaveLength(0);
  expect(store.state).toMatchObject({ feeder: FEEDER, load: 1, solar: 1, status: "ready" });
  expect(store.state.topology?.name).toBe(FEEDER);
  expect(store.state.result?.load).toBe(1);
});

test("the overview comes first", () => {
  expect(createStore(network().fetcher).state.step).toBe("overview");
});

test("a preset is read from its file", async () => {
  const { api, files, store } = await ready();
  store.setScenario(1.3, 0.2);
  await settle();
  expect(files.at(-1)).toBe(`/feeders/${FEEDER}/peak.json`);
  expect(store.state).toMatchObject({ status: "ready", result: { load: 1.3 } });
  await vi.advanceTimersByTimeAsync(1000);
  expect(api).toHaveLength(0);
});

test("moving a slider sends one request, 250 ms after it stops", async () => {
  const { api, store } = await ready();
  for (const load of [1.1, 1.15, 1.2]) {
    store.setScenario(load, 1);
    await vi.advanceTimersByTimeAsync(100);
  }
  expect(api).toHaveLength(0);
  await vi.advanceTimersByTimeAsync(150);
  expect(api.map((call) => call.url)).toEqual([`/api/scenario?feeder=${FEEDER}&load=1.2&solar=1`]);
  expect(store.state).toMatchObject({ status: "loading", load: 1.2, result: { load: 1 } });
  api[0]!.answer(Response.json(result({ load: 1.2 })));
  await settle();
  expect(store.state).toMatchObject({ status: "ready", result: { load: 1.2 } });
});

test("an older answer never replaces a newer one", async () => {
  const { api, store } = await ready();
  store.setScenario(2, 1);
  await vi.advanceTimersByTimeAsync(250);
  store.setScenario(3, 1);
  await vi.advanceTimersByTimeAsync(250);
  expect(api[0]!.aborted()).toBe(true);
  api[1]!.answer(Response.json(result({ load: 3 })));
  await settle();
  api[0]!.answer(Response.json(result({ load: 2 })));
  await settle();
  expect(store.state).toMatchObject({ load: 3, status: "ready", result: { load: 3 } });
});

test("an answer for a feeder that is no longer selected is dropped", async () => {
  const { api, store } = await ready();
  store.setScenario(2, 1);
  await vi.advanceTimersByTimeAsync(250);
  store.selectFeeder(OTHER);
  api[0]!.answer(Response.json(result({ load: 2 })));
  await settle();
  expect(store.state).toMatchObject({ feeder: OTHER, load: 1, topology: { name: OTHER }, result: { feeder: OTHER, load: 1 } });
});

test("a change of feeder never shows one feeder's result on another", async () => {
  const { store } = await ready();
  const seen: string[] = [];
  store.subscribe(() => {
    const { topology, result } = store.state;
    if (topology && result) seen.push(`${topology.name} ${result.feeder}`);
  });
  store.selectFeeder(OTHER);
  await settle();
  expect(new Set(seen)).toEqual(new Set([`${OTHER} ${OTHER}`]));
});

test("a slow answer is announced after 2 seconds", async () => {
  const { api, store } = await ready();
  store.setScenario(2, 1);
  await vi.advanceTimersByTimeAsync(250 + 1999);
  expect(store.state.status).toBe("loading");
  await vi.advanceTimersByTimeAsync(1);
  expect(store.state.status).toBe("slow");
  api[0]!.answer(Response.json(result({ load: 2 })));
  await settle();
  expect(store.state.status).toBe("ready");
  await vi.advanceTimersByTimeAsync(5000);
  expect(store.state.status).toBe("ready");
});

test.each([
  ["a 503", () => Response.json({ error: "x" }, { status: 503 }), "unavailable"],
  ["a network error", () => new TypeError("Failed to fetch"), "unavailable"],
  ["a page instead of a result", () => new Response("<html>"), "unavailable"],
  ["a 429", () => Response.json({ error: "x" }, { status: 429 }), "limited"],
])("%s keeps the last result, and presets still work", async (_, answer, status) => {
  const { api, store } = await ready();
  store.setScenario(2, 1);
  await vi.advanceTimersByTimeAsync(250);
  api[0]!.answer(answer());
  await settle();
  expect(store.state).toMatchObject({ status, load: 2, result: { load: 1 } });
  store.setScenario(1.3, 0.2);
  await settle();
  expect(store.state).toMatchObject({ status: "ready", result: { load: 1.3 } });
});

test("a feeder that cannot be loaded is reported and can be tried again", async () => {
  const net = network();
  let broken = true;
  const store = createStore(((input: string) =>
    broken ? Promise.reject(new TypeError("offline")) : net.fetcher(input)) as unknown as typeof fetch);
  store.selectFeeder(FEEDER);
  await settle();
  expect(store.state).toMatchObject({ status: "missing", topology: null });
  broken = false;
  store.selectFeeder(FEEDER);
  await settle();
  expect(store.state).toMatchObject({ status: "ready", topology: { name: FEEDER } });
});

test("step and phase change without a request", async () => {
  const { store, fetcher } = await ready();
  const changes = vi.fn();
  store.subscribe(changes);
  const before = vi.mocked(fetcher).mock.calls.length;
  store.setStep("flow");
  store.setPhase(3);
  expect(store.state).toMatchObject({ step: "flow", phase: 3 });
  expect(changes).toHaveBeenCalledTimes(2);
  expect(vi.mocked(fetcher).mock.calls).toHaveLength(before);
});

test("the basemap stays when the step and the network change, until there is a problem with it", async () => {
  const { store } = await ready();
  expect(store.state.basemap).toBe("2d");
  store.setBasemap("3d");
  store.setStep("controls");
  store.selectFeeder(OTHER);
  await settle();
  expect(store.state).toMatchObject({ basemap: "3d", basemapProblem: "", feeder: OTHER });
  store.setBasemap("2d", "No 3D here.");
  expect(store.state).toMatchObject({ basemap: "2d", basemapProblem: "No 3D here." });
  store.setBasemap("3d");
  expect(store.state.basemapProblem).toBe("");
});

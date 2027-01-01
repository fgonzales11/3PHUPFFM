import { PRESETS, presetOf } from "../shared/scenario.ts";
import type { ScenarioResult, Topology } from "../shared/types.ts";
import type { Imports } from "./imports.ts";

/** The pages, in their order. */
export type Step = "overview" | "list" | "model" | "flow" | "controls" | "results";
export type Phase = "worst" | 1 | 2 | 3;

export interface State {
  feeder: string;
  /** Always of the same feeder as `result`; null while a feeder loads. */
  topology: Topology | null;
  /** The last answer, which can be older than `load` and `solar`. */
  result: ScenarioResult | null;
  load: number;
  solar: number;
  step: Step;
  phase: Phase;
  /** What the network is drawn on. Both maps are kept while the other shows. */
  basemap: "2d" | "3d";
  /** Why the 3D map closed by itself. */
  basemapProblem: string;
  /** On the results page: after the controls have acted, instead of as saved. */
  settled: boolean;
  /** Of the live model, or "missing" when the files of a feeder cannot be loaded. */
  status: "ready" | "loading" | "slow" | "unavailable" | "limited" | "missing";
}

export type Store = ReturnType<typeof createStore>;

const PAUSE_MS = 250;
const SLOW_MS = 2000;

export function createStore(fetcher: typeof fetch, imports?: Pick<Imports, "find" | "renew">) {
  const state: State = {
    feeder: "", topology: null, result: null, ...values(PRESETS.base), step: "overview", phase: "worst", basemap: "2d", basemapProblem: "", settled: false, status: "loading",
  };
  const listeners = new Set<() => void>();
  let current = new AbortController();
  let timers: ReturnType<typeof setTimeout>[] = [];

  function update(change: Partial<State>) {
    Object.assign(state, change);
    for (const listener of listeners) listener();
  }

  /** Ends all earlier work, so that only the latest choice can change the state. */
  function begin() {
    current.abort();
    timers.forEach(clearTimeout);
    timers = [];
    current = new AbortController();
    return current.signal;
  }

  async function read<T>(url: string, signal: AbortSignal): Promise<T> {
    const response = await fetcher(url, { signal });
    if (!response.ok) throw new HttpError(response.status);
    return (await response.json()) as T;
  }

  /** Asks the live model. */
  async function solve(feeder: string, load: number, solar: number, signal: AbortSignal) {
    const own = imports?.find(feeder);
    const ask = () => read<ScenarioResult>(
      `/api/scenario?${new URLSearchParams({ feeder: own?.remote ?? feeder, load: String(load), solar: String(solar) })}`, signal);
    try {
      return await ask();
    } catch (error) {
      if (!own || !(error instanceof HttpError) || error.status !== 404) throw error;
      await imports!.renew(own, signal);
      return ask();
    }
  }

  const liveFailure = (error: unknown) => (error instanceof HttpError && error.status === 429 ? "limited" : "unavailable");
  const slowSoon = () => timers.push(setTimeout(() => update({ status: "slow" }), SLOW_MS));

  /** Runs `work` and applies its outcome, unless something newer has begun. */
  async function apply(signal: AbortSignal, work: Promise<Partial<State>>, failed: (error: unknown) => State["status"]) {
    let change: Partial<State>;
    try {
      change = { ...(await work), status: "ready" };
    } catch (error) {
      change = { status: failed(error) };
    }
    if (signal.aborted) return;
    timers.forEach(clearTimeout);
    update(change);
  }

  return {
    state: state as Readonly<State>,

    subscribe(listener: () => void) {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },

    selectFeeder(feeder: string) {
      const signal = begin();
      const own = imports?.find(feeder);
      update({ feeder, topology: own?.topology ?? null, result: null, ...values(PRESETS.base), status: "loading" });
      if (own) {
        slowSoon();
        void apply(signal, solve(feeder, 1, 1, signal).then((result) => ({ result })), liveFailure);
        return;
      }
      const files = Promise.all([
        read<Topology>(`/feeders/${feeder}/topology.json`, signal),
        read<ScenarioResult>(`/feeders/${feeder}/base.json`, signal),
      ]);
      void apply(signal, files.then(([topology, result]) => ({ topology, result })), () => "missing");
    },

    setScenario(load: number, solar: number) {
      if (!state.topology) return;
      const signal = begin();
      update({ load, solar, status: "loading" });
      const preset = presetOf({ load, solar });
      if (preset && !imports?.find(state.feeder)) {
        const file = read<ScenarioResult>(`/feeders/${state.feeder}/${preset}.json`, signal);
        void apply(signal, file.then((result) => ({ result })), () => "unavailable");
        return;
      }
      timers.push(setTimeout(() => {
        slowSoon();
        void apply(signal, solve(state.feeder, load, solar, signal).then((result) => ({ result })), liveFailure);
      }, PAUSE_MS));
    },

    setStep: (step: Step) => update({ step }),
    setPhase: (phase: Phase) => update({ phase }),
    setBasemap: (basemap: State["basemap"], basemapProblem = "") => update({ basemap, basemapProblem }),
    setSettled: (settled: boolean) => update({ settled }),
  };
}

class HttpError extends Error {
  constructor(readonly status: number) {
    super(`HTTP ${status}`);
  }
}

const values = ({ load, solar }: { load: number; solar: number }) => ({ load, solar });

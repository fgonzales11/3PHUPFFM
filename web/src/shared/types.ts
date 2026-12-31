/** Data written by the Python service: service/topology.py and service/scenario.py. */

export interface Bus {
  id: number;
  name: string;
  /** Nominal line-to-line voltage. For a split-phase service, one leg is kv / sqrt(3). */
  kv: number;
  /** Longitude and latitude, or kilometres on a synthetic feeder. */
  x: number;
  y: number;
  /** 1 to 3 are A to C, or the two legs of a split-phase service. */
  phases: number[];
  /** Position of its first phase in every `vm` array. */
  row: number;
  split: boolean;
}

export interface Line {
  name: string;
  from: number;
  to: number;
  phases: number[];
  /** 0 for a switch. */
  km: number;
  /** Route from `from` to `to`; empty when only the ends are known. */
  path: [number, number][];
  /** First of its phases in `Flows`; a switch has none. */
  row?: number;
}

export interface Device {
  kind: "load" | "pv" | "transformer" | "regulator" | "bank" | "source";
  name: string;
  bus: number;
  to?: number;
  phases: number[];
  kw?: number;
  kvar?: number;
  kva?: number;
  /** Of a transformer: the first of its phases in `Flows`. */
  row?: number;
}

export interface Topology {
  name: string;
  label: string;
  geographic: boolean;
  hz: number;
  buses: Bus[];
  lines: Line[];
  /** Regulators (one per single-phase unit) and banks follow the order of `controls`. */
  devices: Device[];
  totals: {
    buses: number;
    lines: number;
    transformers: number;
    /** Buses with load, and buses with PV. */
    loads: number;
    pv: number;
    regulators: number;
    banks: number;
    loadKw: number;
    loadKwByPhase: [number, number, number];
    pvKw: number;
  };
  /** Multiple of the saved load at which the exact solver stops converging. */
  loadLimit: number;
}

/** One value per phase of every line, at its start, and of every transformer, at its primary side. */
export interface Flows {
  amps: (number | null)[];
  /** Positive into the element. */
  kw: (number | null)[];
}

/** Numbers of the network list, by network. */
export type NetworkIndex = Record<string, Pick<Topology["totals"], "buses" | "lines" | "transformers" | "loads" | "pv" | "loadKw">>;

/** Answer to POST /api/import. */
export interface ImportAnswer {
  topology: Topology;
  /** The kind of file. */
  subset: string;
  notes: string[];
}

export interface ScenarioResult {
  feeder: string;
  load: number;
  solar: number;
  /** The model's estimate. */
  pConverge: number;
  /** The exact solver's outcome. Without convergence there are no voltages. */
  converged: boolean;
  /** Predicted voltage in pu per bus phase, see `Bus.row`; null when de-energised. */
  vm: (number | null)[];
  /** The same from the exact solver. */
  exactVm: (number | null)[];
  /** Null without convergence. */
  flows: { predicted: Flows; exact: Flows } | null;
  errMean: number | null;
  errMax: number | null;
  /** After the regulators and capacitor banks have acted. */
  controls: {
    /** `after` is the model's position, or that of the exact loop when it took over. */
    taps: { before: number; after: number | null; exact: number | null }[];
    banks: { before: boolean; after: boolean | null; exact: boolean | null }[];
    vm: (number | null)[];
    exactVm: (number | null)[];
    /** Nothing is predicted when the exact loop took over. */
    flows: { predicted: Flows | null; exact: Flows } | null;
    settled: boolean;
    /** The convergence estimate was too low to act on, so the exact loop ran instead. */
    exactLoop: boolean;
    /** Null when neither the model nor the exact loop settles, or nothing converged. */
    matchesExact: boolean | null;
    /** Of `vm` against the exact loop; null where `matchesExact` is, or when `vm` is its result. */
    errMean: number | null;
    errMax: number | null;
  };
}

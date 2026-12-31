import { FEEDERS, MAX_IMPORT_BYTES, type Feeder } from "../shared/scenario.ts";
import type { ImportAnswer, Topology } from "../shared/types.ts";

export interface ImportedNetwork extends Feeder {
  topology: Topology;
  /** What the reader had to assume. */
  notes: string[];
  files: File[];
  /** Its name on the server, which changes when the files are sent again. */
  remote: string;
}

export type Imports = ReturnType<typeof createImports>;

const UNREACHABLE = "The server could not be reached. Try again in a minute.";

/** Networks from the reader's own files. The page keeps the files, because the server keeps
 * a network only in memory and may have forgotten it when the next scenario is asked for. */
export function createImports(fetcher: typeof fetch) {
  const own: ImportedNetwork[] = [];

  async function send(files: File[], signal?: AbortSignal): Promise<ImportAnswer> {
    if (files.reduce((sum, file) => sum + file.size, 0) > MAX_IMPORT_BYTES)
      throw new Error(`The files are too large. The limit is ${MAX_IMPORT_BYTES / 1e6} MB.`);
    const list = files.map(({ name, size }) => ({ name, size }));
    let response: Response;
    try {
      response = await fetcher("/api/import", {
        method: "POST", body: new Blob([`${JSON.stringify(list)}\n`, ...files]), signal: signal ?? null });
    } catch (error) {
      throw new Error(UNREACHABLE, { cause: error });
    }
    if (response.status === 429) throw new Error("Too many requests. Wait a minute and try again.");
    const answer = (await response.json().catch(() => null)) as (ImportAnswer & { error?: string }) | null;
    if (response.ok && answer) return answer;
    throw new Error(answer?.error && response.status < 500 ? answer.error : UNREACHABLE);
  }

  return {
    networks: (): Feeder[] => [...own, ...FEEDERS],
    find: (name: string) => own.find((network) => network.name === name),

    async add(files: File[]): Promise<ImportedNetwork> {
      const { topology, subset, notes } = await send(files);
      const same = own.filter(({ topology: other }) => other.label === topology.label).length;
      const network: ImportedNetwork = {
        name: topology.name, label: same ? `${topology.label} (${same + 1})` : topology.label,
        category: "Imported", subset, topology, notes, files, remote: topology.name,
      };
      own.unshift(network);
      return network;
    },

    /** Sends the files of a network again. */
    async renew(network: ImportedNetwork, signal: AbortSignal) {
      network.remote = (await send(network.files, signal)).topology.name;
    },
  };
}

import { afterEach, beforeEach, expect, test, vi } from "vitest";
import { createImports } from "../src/app/imports.ts";
import { notices } from "../src/app/format.ts";
import { searchFeeders } from "../src/app/search.ts";
import { createStore } from "../src/app/store.ts";
import { FEEDERS } from "../src/shared/scenario.ts";
import { FEEDER, result, topology } from "./fixtures.ts";

const NAME = "import-AAAAAAAAAAAAAAAAAAAAAA";
const file = (name: string, text: string) => new File([text], name);

/** A server that knows the networks sent to it, until it forgets them. */
function server() {
  const known = new Set<string>();
  const bodies: string[] = [];
  const asked: string[] = [];
  let count = 0;
  const fetcher = vi.fn(async (input: string, init?: RequestInit) => {
    if (input === "/api/import") {
      bodies.push(await (init!.body as Blob).text());
      const name = NAME.slice(0, -1) + String.fromCharCode(65 + count++);
      known.add(name);
      return Response.json({ topology: topology({ name, label: "mine", geographic: false }), subset: "OpenDSS", notes: ["A note."] });
    }
    const query = new URL(input, "http://x").searchParams;
    asked.push(`${query.get("feeder")} ${query.get("load")} ${query.get("solar")}`);
    if (!known.has(query.get("feeder")!)) return Response.json({ error: "Unknown feeder" }, { status: 404 });
    return Response.json(result({ load: Number(query.get("load")), solar: Number(query.get("solar")) }));
  }) as unknown as typeof fetch;
  return { fetcher, known, bodies, asked };
}

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());
const settle = () => vi.advanceTimersByTimeAsync(300);

test("files are sent with a list of their names and sizes", async () => {
  const { fetcher, bodies } = server();
  const imports = createImports(fetcher);
  const own = await imports.add([file("a.dss", "New"), file("b.csv", "é")]);
  expect(bodies).toEqual(['[{"name":"a.dss","size":3},{"name":"b.csv","size":2}]\nNewé']);
  expect(own).toMatchObject({ name: NAME, label: "mine", category: "Imported", subset: "OpenDSS", notes: ["A note."] });
  expect(imports.networks()).toHaveLength(FEEDERS.length + 1);
  expect(searchFeeders("imported mine", imports.networks())).toHaveLength(1);
});

test("a second network with one name can be told apart", async () => {
  const imports = createImports(server().fetcher);
  await imports.add([file("a.dss", "1")]);
  expect((await imports.add([file("a.dss", "2")])).label).toBe("mine (2)");
});

test.each([
  [async () => Response.json({ error: "No network among the files." }, { status: 422 }), "No network among the files."],
  [async () => Response.json({ error: "Too many requests" }, { status: 429 }), "Too many requests. Wait a minute and try again."],
  [async () => new Response("<html>", { status: 502 }), "The server could not be reached. Try again in a minute."],
  [async () => { throw new TypeError("failed"); }, "The server could not be reached. Try again in a minute."],
])("a failed import says why", async (answer, message) => {
  const imports = createImports(answer as unknown as typeof fetch);
  await expect(imports.add([file("a.csv", "1")])).rejects.toThrow(message);
  expect(imports.networks()).toHaveLength(FEEDERS.length);
});

test("too large files are not sent", async () => {
  const { fetcher } = server();
  const large = Object.defineProperty(file("a.dss", "1"), "size", { value: 50_000_001 });
  await expect(createImports(fetcher).add([large])).rejects.toThrow("The files are too large. The limit is 50 MB.");
  expect(fetcher).not.toHaveBeenCalled();
});

test("an imported network asks the live model for every scenario", async () => {
  const { fetcher, asked } = server();
  const imports = createImports(fetcher);
  const { name } = await imports.add([file("a.dss", "1")]);
  const store = createStore(fetcher, imports);
  store.selectFeeder(name);
  await settle();
  expect(store.state).toMatchObject({ feeder: name, status: "ready", topology: { label: "mine" }, result: { load: 1 } });
  store.setScenario(1.3, 0.2);
  await settle();
  expect(store.state.result?.load).toBe(1.3);
  expect(asked).toEqual([`${name} 1 1`, `${name} 1.3 0.2`]);
});

test("the files are sent again when the server has forgotten the network", async () => {
  const { fetcher, known, bodies, asked } = server();
  const imports = createImports(fetcher);
  const { name } = await imports.add([file("a.dss", "1")]);
  known.clear();
  const store = createStore(fetcher, imports);
  store.selectFeeder(name);
  await settle();
  expect(store.state).toMatchObject({ feeder: name, status: "ready" });
  expect(bodies).toHaveLength(2);
  expect(asked[1]).not.toContain(name);
  expect(imports.networks()).toHaveLength(FEEDERS.length + 1);
});

test("a listed network is not sent again", async () => {
  const fetcher = vi.fn(async () => Response.json({}, { status: 404 })) as unknown as typeof fetch;
  const store = createStore(fetcher, createImports(fetcher));
  store.selectFeeder(FEEDER);
  await settle();
  expect(store.state.status).toBe("missing");
});

test("what the page says about an imported network", async () => {
  const { fetcher, known } = server();
  const imports = createImports(fetcher);
  const { name } = await imports.add([file("a.dss", "1")]);
  const store = createStore(fetcher, imports);
  store.setStep("model");
  store.selectFeeder(name);
  await settle();
  expect(notices(store.state).join(" ")).toContain("not to scale");
  expect(notices(store.state).join(" ")).not.toMatch(/SMART-DS|[Ss]ynthetic/);
  store.setStep("flow");
  expect(notices({ ...store.state, status: "unavailable" })[0]).toBe("The live model is not available. Try again in a minute.");
  expect(known.size).toBe(1);
});

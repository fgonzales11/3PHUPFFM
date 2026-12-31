import { expect, test, vi } from "vitest";
import { handleApi } from "../src/worker/api.ts";

const good = "/api/scenario?feeder=p3rhs1_1247--p3rdt1205&load=1.3&solar=0.2";

function call(url: string, options: { init?: RequestInit; allowed?: boolean; answer?: () => Promise<Response> } = {}) {
  const allow = vi.fn(async (_key: string) => options.allowed ?? true);
  const compute = vi.fn(async (_path: string, _body?: BodyInit | null) =>
    options.answer ? options.answer() : Response.json({ ok: 1 }, { headers: { "Cache-Control": "public, max-age=86400" } }));
  return { allow, compute, response: handleApi(new Request(`https://viewer.test${url}`, options.init), { allow, compute }) };
}

test("passes a result through", async () => {
  const { compute, response } = call(good);
  expect((await response).status).toBe(200);
  expect(await (await response).json()).toEqual({ ok: 1 });
  expect(compute).toHaveBeenCalledWith("/scenario/p3rhs1_1247--p3rdt1205/1.30/0.20");
});

test("browsers do not keep results beyond a deployment", async () => {
  expect((await call(good).response).headers.get("Cache-Control")).toBe("no-cache");
});

test("spellings of one number share one path", async () => {
  const { compute, response } = call(good.replace("1.3", "1.30"));
  await response;
  expect(compute).toHaveBeenCalledWith("/scenario/p3rhs1_1247--p3rdt1205/1.30/0.20");
});

test("limits by visitor address", async () => {
  const { allow, compute, response } = call(good, { allowed: false, init: { headers: { "CF-Connecting-IP": "192.0.2.1" } } });
  expect((await response).status).toBe(429);
  expect(allow).toHaveBeenCalledWith("192.0.2.1");
  expect(compute).not.toHaveBeenCalled();
});

test.each([
  ["/api/scenario?feeder=unknown&load=1&solar=1", {}, 404],
  ["/api/scenario?feeder=p3rhs1_1247--p3rdt1205&load=11&solar=1", {}, 400],
  ["/api/other", {}, 404],
  [good, { method: "POST" }, 405],
])("rejects %s", async (url, init, status) => {
  const { compute, response } = call(url, { init });
  expect((await response).status).toBe(status);
  expect(await (await response).json()).toHaveProperty("error");
  expect(compute).not.toHaveBeenCalled();
});

test.each([
  ["throws", () => Promise.reject(new Error("internal detail"))],
  ["fails", async () => new Response("internal detail", { status: 500 })],
])("answers 503 when the model %s", async (_, answer) => {
  const quiet = vi.spyOn(console, "error").mockImplementation(() => {});
  const response = await call(good, { answer }).response;
  expect(response.status).toBe(503);
  expect(response.headers.get("Cache-Control")).toBe("no-store");
  expect(await response.text()).not.toContain("internal detail");
  expect(quiet).toHaveBeenCalled();
  quiet.mockRestore();
});

const own = "import-abcdefghijklmnopqrst_-";
test("an imported network is asked for by its secret name", async () => {
  const { compute, response } = call(`/api/scenario?feeder=${own}&load=1&solar=1`);
  expect((await response).status).toBe(200);
  expect(compute).toHaveBeenCalledWith(`/scenario/${own}/1.00/1.00`);
});

test("a network that the service has forgotten is not found", async () => {
  const { response } = call(`/api/scenario?feeder=${own}&load=1&solar=1`, { answer: async () => Response.json({}, { status: 404 }) });
  expect((await response).status).toBe(404);
});

test.each(["import-", "import-../../x", `${own}x`])("%s is no name", async (name) => {
  expect((await call(`/api/scenario?feeder=${encodeURIComponent(name)}&load=1&solar=1`).response).status).toBe(404);
});

const post = (init: RequestInit = {}) => ({ init: { method: "POST", body: "[]\n", ...init } });
test("an import passes the files on, and the reason when it fails", async () => {
  const { compute, response } = call("/api/import", post());
  expect((await response).status).toBe(200);
  expect(compute.mock.calls[0]![0]).toBe("/import");
  expect(await new Response(compute.mock.calls[0]![1]).text()).toBe("[]\n");
  const failed = await call("/api/import", { ...post(), answer: async () => Response.json({ error: "No network" }, { status: 422 }) }).response;
  expect([failed.status, await failed.json()]).toEqual([422, { error: "No network" }]);
});

test("imports are limited in number and size", async () => {
  expect((await call("/api/import", { ...post(), allowed: false }).response).status).toBe(429);
  const large = call("/api/import", post({ headers: { "Content-Length": "50000001" } }));
  expect((await large.response).status).toBe(413);
  expect(large.compute).not.toHaveBeenCalled();
  expect((await call("/api/import").response).status).toBe(405);
});

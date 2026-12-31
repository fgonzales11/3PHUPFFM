import { MAX_IMPORT_BYTES, parseScenario } from "../shared/scenario.ts";

export interface Dependencies {
  /** False when the visitor has made too many requests. */
  allow(key: string): Promise<boolean>;
  /** Asks the model service, or its cache, for a path; with a body, imports a network. */
  compute(path: string, body?: ReadableStream | null): Promise<Response>;
}

/** GET /api/scenario?feeder=&load=&solar= and POST /api/import */
export async function handleApi(request: Request, dependencies: Dependencies): Promise<Response> {
  const { allow, compute } = dependencies;
  const url = new URL(request.url);
  if (url.pathname === "/api/import") return handleImport(request, dependencies);
  if (url.pathname !== "/api/scenario") return failure(404, "Not found");
  if (request.method !== "GET") return failure(405, "Only GET is allowed", { Allow: "GET" });
  const scenario = parseScenario(url.searchParams);
  if ("error" in scenario) return failure(scenario.status, scenario.error);
  if (!(await allow(visitor(request)))) return tooMany();
  const { feeder, load, solar } = scenario;
  try {
    const answer = await compute(`/scenario/${feeder}/${load.toFixed(2)}/${solar.toFixed(2)}`);
    if (answer.status === 404) return failure(404, "Unknown feeder");      // an import that the service has forgotten
    if (!answer.ok) throw new Error(`Model service answered ${answer.status}`);
    // The Worker's own cache starts empty with every deployment; a browser's would not.
    return new Response(answer.body, { headers: { "Content-Type": "application/json", "Cache-Control": "no-cache" } });
  } catch (error) {
    console.error("Scenario failed", { feeder, load, solar, error: String(error) });
    return failure(503, "The live model is not available");
  }
}

async function handleImport(request: Request, { allow, compute }: Dependencies): Promise<Response> {
  if (request.method !== "POST") return failure(405, "Only POST is allowed", { Allow: "POST" });
  if (Number(request.headers.get("Content-Length")) > MAX_IMPORT_BYTES)
    return failure(413, `The files are too large. The limit is ${MAX_IMPORT_BYTES / 1e6} MB.`);
  if (!(await allow(visitor(request)))) return tooMany();
  try {
    const answer = await compute("/import", request.body);
    // 4xx: the reason why these files cannot be imported, for the reader.
    if (!answer.ok && !(answer.status >= 400 && answer.status < 500)) throw new Error(`Model service answered ${answer.status}`);
    return new Response(answer.body, { status: answer.status, headers: { "Content-Type": "application/json", "Cache-Control": "no-store" } });
  } catch (error) {
    console.error("Import failed", { error: String(error) });
    return failure(503, "The live model is not available");
  }
}

const visitor = (request: Request) => request.headers.get("CF-Connecting-IP") ?? "unknown";
const tooMany = () => failure(429, "Too many requests", { "Retry-After": "60" });

function failure(status: number, error: string, headers: Record<string, string> = {}) {
  return Response.json({ error }, { status, headers: { "Cache-Control": "no-store", ...headers } });
}

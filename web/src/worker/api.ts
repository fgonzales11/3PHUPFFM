import { parseScenario } from "../shared/scenario.ts";

export interface Dependencies {
  /** False when the visitor has made too many requests. */
  allow(key: string): Promise<boolean>;
  /** Asks the model service, or its cache, for a path. */
  compute(path: string): Promise<Response>;
}

/** GET /api/scenario?feeder=&load=&solar= */
export async function handleApi(request: Request, { allow, compute }: Dependencies): Promise<Response> {
  const url = new URL(request.url);
  if (url.pathname !== "/api/scenario") return failure(404, "Not found");
  if (request.method !== "GET") return failure(405, "Only GET is allowed", { Allow: "GET" });
  const scenario = parseScenario(url.searchParams);
  if ("error" in scenario) return failure(scenario.status, scenario.error);
  if (!(await allow(request.headers.get("CF-Connecting-IP") ?? "unknown")))
    return failure(429, "Too many requests", { "Retry-After": "60" });
  const { feeder, load, solar } = scenario;
  try {
    const answer = await compute(`/scenario/${feeder}/${load.toFixed(2)}/${solar.toFixed(2)}`);
    if (!answer.ok) throw new Error(`Model service answered ${answer.status}`);
    // The Worker's own cache starts empty with every deployment; a browser's would not.
    return new Response(answer.body, { headers: { "Content-Type": "application/json", "Cache-Control": "no-cache" } });
  } catch (error) {
    console.error("Scenario failed", { feeder, load, solar, error: String(error) });
    return failure(503, "The live model is not available");
  }
}

function failure(status: number, error: string, headers: Record<string, string> = {}) {
  return Response.json({ error }, { status, headers: { "Cache-Control": "no-store", ...headers } });
}

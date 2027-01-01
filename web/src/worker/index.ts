import { DurableObject, WorkerEntrypoint } from "cloudflare:workers";
import { handleApi } from "./api.ts";
import { sendPart } from "./film.ts";
import { createQueue } from "./queue.ts";
import { handleTiles } from "./tiles.ts";

const PORT = 8080;
const START_LIMIT_MS = 60_000;
const IDLE_MS = 5 * 60_000;
/** Once the service has answered, longer silences mean that it hangs. */
const HEALTH_LIMIT_MS = 10_000;
const ANSWER_LIMIT_MS = 30_000;
/** The service itself stops reading files after 90 s. */
const IMPORT_LIMIT_MS = 150_000;
const MAX_WAITING = 4;

/** The gateway: checks and limits every request, and is itself never cached. */
export default {
  async fetch(request, env, ctx) {
    const { pathname } = new URL(request.url);
    if (pathname.startsWith("/living/")) return handleTiles(request, (file) => env.ASSETS.fetch(file));
    if (!pathname.startsWith("/api/")) return sendPart(request, await env.ASSETS.fetch(request));
    return handleApi(request, {
      allow: async (key) => (await env.LIMITER.limit({ key })).success,
      compute: (path, body) => body === undefined
        ? ctx.exports.Scenarios.fetch(new Request(`https://model${path}`, { signal: request.signal }))
        : ctx.exports.ModelServer.getByName("model").fetch(new Request(`https://model${path}`, {
          method: "POST", body, headers: size(request), signal: request.signal })),
    });
  },
} satisfies ExportedHandler<Env>;

/** The service needs the length of the files in advance. */
const size = (request: Request) => ({ "Content-Length": request.headers.get("Content-Length") ?? "" });

/** Results of the model. Cached (cloudflare.config.ts): one scenario always has one result. */
export class Scenarios extends WorkerEntrypoint<Env> {
  async fetch(request: Request): Promise<Response> {
    const answer = await this.ctx.exports.ModelServer.getByName("model").fetch(new Request(request, { signal: request.signal }));
    const headers = new Headers(answer.headers);
    headers.set("Cache-Control", answer.ok ? "public, max-age=86400" : "no-store");
    return new Response(answer.body, { status: answer.status, headers });
  }
}

/** Owns the one container that runs the Python model service. */
export class ModelServer extends DurableObject<Env> {
  private readonly run = createQueue(MAX_WAITING);
  private ready = false;
  private readonly container: Container;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    if (!ctx.container) throw new Error("No container is configured");
    this.container = ctx.container;
    if (this.container.running) void ctx.blockConcurrencyWhile(() => this.container.setInactivityTimeout(IDLE_MS));
  }

  fetch(request: Request): Promise<Response> {
    return this.run(request.signal, async () => {
      await this.start();
      try {
        const answer = await this.container
          .getTcpPort(PORT)
          .fetch(`http://container${new URL(request.url).pathname}`, request.method === "POST"
            ? { method: "POST", body: request.body, headers: request.headers, signal: AbortSignal.timeout(IMPORT_LIMIT_MS) }
            : { signal: AbortSignal.timeout(ANSWER_LIMIT_MS) });
        return new Response(await answer.arrayBuffer(), answer);
      } catch (error) {
        if (error instanceof Error && error.name === "TimeoutError") await this.replace();
        throw error;
      }
    });
  }

  /** Ends a service that hangs, so that the next request starts a new one. */
  private async replace(): Promise<void> {
    this.ready = false;
    await this.container.destroy();
  }

  /** Resolves once the service answers; the model loads before its port opens. */
  private async start(): Promise<void> {
    if (!this.container.running) {
      this.ready = false;
      this.container.start({ enableInternet: false });
    }
    await this.container.setInactivityTimeout(IDLE_MS);
    const deadline = Date.now() + (this.ready ? HEALTH_LIMIT_MS : START_LIMIT_MS);
    let reason: unknown;
    while (Date.now() < deadline) {
      try {
        const health = await this.container
          .getTcpPort(PORT)
          .fetch("http://container/health", { signal: AbortSignal.timeout(2000) });
        await health.body?.cancel();
        if (health.ok) {
          this.ready = true;
          return;
        }
        reason = `health check answered ${health.status}`;
      } catch (error) {
        reason = error;
      }
      await scheduler.wait(250);
    }
    if (this.ready) await this.replace();
    throw new Error("The model service did not answer", { cause: reason });
  }
}

import { DurableObject, WorkerEntrypoint } from "cloudflare:workers";
import { handleApi } from "./api.ts";

const PORT = 8080;
const START_LIMIT_MS = 60_000;
const IDLE_MS = 5 * 60_000;

/** The gateway: checks and limits every request, and is itself never cached. */
export default {
  fetch(request, env, ctx) {
    return handleApi(request, {
      allow: async (key) => (await env.LIMITER.limit({ key })).success,
      compute: (path) => ctx.exports.Scenarios.fetch(new Request(`https://model${path}`)),
    });
  },
} satisfies ExportedHandler<Env>;

/** Results of the model. Cached (cloudflare.config.ts): one scenario always has one result. */
export class Scenarios extends WorkerEntrypoint<Env> {
  async fetch(request: Request): Promise<Response> {
    const answer = await this.ctx.exports.ModelServer.getByName("model").fetch(request);
    const headers = new Headers(answer.headers);
    headers.set("Cache-Control", answer.ok ? "public, max-age=86400" : "no-store");
    return new Response(answer.body, { status: answer.status, headers });
  }
}

/** Owns the one container that runs the Python model service. */
export class ModelServer extends DurableObject<Env> {
  private starting: Promise<void> | undefined;
  private readonly container: Container;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    if (!ctx.container) throw new Error("No container is configured");
    this.container = ctx.container;
    if (this.container.running) void ctx.blockConcurrencyWhile(() => this.container.setInactivityTimeout(IDLE_MS));
  }

  async fetch(request: Request): Promise<Response> {
    this.starting ??= this.start().finally(() => (this.starting = undefined));
    await this.starting;
    return this.container.getTcpPort(PORT).fetch(`http://container${new URL(request.url).pathname}`);
  }

  /** Resolves once the service answers; the model loads before its port opens. */
  private async start(): Promise<void> {
    if (!this.container.running) this.container.start({ enableInternet: false });
    await this.container.setInactivityTimeout(IDLE_MS);
    const deadline = Date.now() + START_LIMIT_MS;
    let reason: unknown;
    while (Date.now() < deadline) {
      try {
        const health = await this.container
          .getTcpPort(PORT)
          .fetch("http://container/health", { signal: AbortSignal.timeout(2000) });
        await health.body?.cancel();
        if (health.ok) return;
        reason = `health check answered ${health.status}`;
      } catch (error) {
        reason = error;
      }
      await scheduler.wait(250);
    }
    throw new Error("The model service did not start", { cause: reason });
  }
}

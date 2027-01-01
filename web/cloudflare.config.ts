import { bindings, defineConfig, defineContainer, exports } from "cf/config";
import * as entrypoint from "./src/worker/index.ts" with { type: "cf-worker" };

/** The Python model service. One instance, so the cost has an upper bound. */
const model = defineContainer({
  name: "threephupffm-model",
  schedulingPolicy: "default",
  image: { dockerfile: "./service/Dockerfile", buildContext: ".." },
  instanceType: "standard-2",
  maxInstances: 1,
});

export default defineConfig({
  worker: {
    name: "threephupffm-viewer",
    entrypoint,
    compatibilityDate: "2026-12-30",
    observability: { enabled: true },
    assets: { runWorkerFirst: ["/api/*", "/assets/*.mp4", "/living/tiles/*"] },
    cache: { enabled: true },
    env: {
      ASSETS: bindings.assets(),
      LIMITER: bindings.rateLimit({ namespace: "1001", simple: { limit: 60, period: 60 } }),
    },
    exports: {
      default: exports.worker({ cache: { enabled: false } }),
      Scenarios: exports.worker({ cache: { enabled: true } }),
      ModelServer: exports.durableObject({ storage: "sqlite", container: model }),
    },
  },
  containers: [model],
});

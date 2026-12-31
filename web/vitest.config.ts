import { defineConfig } from "vitest/config";

// Without the Cloudflare plugin: the tested modules do not depend on the Workers runtime.
export default defineConfig({ test: { include: ["tests/**/*.test.ts"] } });

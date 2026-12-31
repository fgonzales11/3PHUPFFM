import { defineConfig } from "vite";

// The page alone, without the Worker: on Hugging Face service/space.py answers /api.
export default defineConfig({ build: { outDir: ".space/page", emptyOutDir: true } });

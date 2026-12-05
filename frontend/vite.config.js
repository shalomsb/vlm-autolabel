import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Dev: `npm run dev` on :5173, API proxied to `autolabel serve` on :8080.
// Build: writes the static UI into the Python package, served by `autolabel serve`.
export default defineConfig({
  plugins: [react()],
  server: {
    host: "0.0.0.0",
    port: 5173,
    proxy: { "/api": { target: "http://localhost:8080", changeOrigin: true } },
  },
  build: { outDir: "../autolabel/web", emptyOutDir: true },
});

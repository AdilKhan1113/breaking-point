/// <reference types="vitest/config" />
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the API runs on :8000 (uv run uvicorn api.main:app) and is proxied at /api.
// In production set VITE_API_URL to the deployed API's base URL.
const apiTarget = process.env.BREAKINGPOINT_API ?? "http://127.0.0.1:8000";

export default defineConfig({
  plugins: [react()],
  // The main chunk is mostly Cytoscape + dagre (~250 kB gzipped in total); the editor and the
  // KaTeX page are split off and load on demand.
  build: { chunkSizeWarningLimit: 900 },
  server: {
    port: 5173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
  preview: {
    port: 4173,
    proxy: {
      "/api": { target: apiTarget, changeOrigin: true, rewrite: (p) => p.replace(/^\/api/, "") },
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts", "src/**/*.test.tsx"],
  },
});

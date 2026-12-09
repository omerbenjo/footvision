import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";
import { localData } from "./localData";

// Dev: the API runs on 127.0.0.1:8010 (`footvision serve`); /api/* is proxied to it.
// /local-data/* serves results from ../outputs for the #/local screens (dev only).
export default defineConfig({
  plugins: [react(), localData(fileURLToPath(new URL("..", import.meta.url)))],
  server: {
    proxy: {
      "/api": {
        target: process.env.FOOTVISION_API ?? "http://127.0.0.1:8010",
        rewrite: (p) => p.replace(/^\/api/, ""),
      },
    },
  },
  test: { environment: "node" },
});

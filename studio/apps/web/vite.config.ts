import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";
import { fileURLToPath, URL } from "node:url";

const proxy = process.env.STUDIO_API_PROXY ?? "http://127.0.0.1:8000";

export default defineConfig({
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      "/v1": { target: proxy, changeOrigin: true },
      "^/mcp(?:[?]|$)": { target: proxy, changeOrigin: false },
      "/healthz": { target: proxy, changeOrigin: true },
      "/readyz": { target: proxy, changeOrigin: true },
    },
  },
  build: { outDir: "dist", sourcemap: false },
});

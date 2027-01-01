import { defineConfig } from "@playwright/test";
export default defineConfig({
  testDir: "tests",
  testMatch: "*.spec.mjs",
  retries: 0,
  timeout: 45000,
  workers: 2,
  outputDir: "../../build/docs-browser",
  use: { baseURL: "http://127.0.0.1:8791/sprezzatura/", viewport: { width: 1270, height: 790 } },
  webServer: {
    command: "node tests/server.mjs",
    url: "http://127.0.0.1:8791/sprezzatura/",
    timeout: 15000,
  },
});

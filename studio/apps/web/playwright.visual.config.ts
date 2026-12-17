import { defineConfig } from "@playwright/test";

export default defineConfig({
  testDir: "./e2e",
  testMatch: "reference-visual.spec.ts",
  outputDir: "test-results/visual",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 30_000,
  expect: { timeout: 10_000, toHaveScreenshot: { animations: "disabled", threshold: 0.2, maxDiffPixelRatio: 0.005 } },
  use: {
    baseURL: "http://127.0.0.1:5173",
    locale: "en-US",
    timezoneId: "UTC",
    reducedMotion: "reduce",
    trace: "retain-on-failure",
  },
  projects: [
    { name: "desktop", use: { viewport: { width: 1586, height: 992 } } },
    { name: "custom-desktop", use: { viewport: { width: 1424, height: 1105 } } },
    { name: "tablet", use: { viewport: { width: 1024, height: 768 } } },
    { name: "mobile", use: { viewport: { width: 390, height: 844 } } },
  ],
  webServer: {
    env: { VITE_NATIVE_ENGINE: "0" },
    command: "npm run dev -- --host 127.0.0.1 --port 5173",
    url: "http://127.0.0.1:5173",
    reuseExistingServer: true,
  },
});

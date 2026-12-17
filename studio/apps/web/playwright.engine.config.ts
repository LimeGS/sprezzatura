import { defineConfig } from "@playwright/test";
import base from "./playwright.config";

export default defineConfig({
  ...base,
  webServer: { ...base.webServer, env: {}, reuseExistingServer: false },
  testDir: "./e2e-native",
  timeout: 90_000,
});

import { defineConfig } from "@playwright/test";
import base from "./playwright.config";

const baseIgnore = Array.isArray(base.testIgnore) ? base.testIgnore : base.testIgnore ? [base.testIgnore] : [];

export default defineConfig({
  ...base,
  testIgnore: [...baseIgnore, "studio.spec.ts", "expert-restyle.spec.ts"],
  use: {
    ...base.use,
    ...(process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH
      ? { launchOptions: { executablePath: process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH } }
      : {}),
  },
});

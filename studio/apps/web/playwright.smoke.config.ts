import { defineConfig } from "@playwright/test";
import mocked from "./playwright.mocked.config";

export default defineConfig({
  ...mocked,
  testMatch: [
    "reference-accessibility.spec.ts",
    "focus-visibility.spec.ts",
    "session-auth.spec.ts",
    "onboarding-empty-states.spec.ts",
    "http-idempotency.spec.ts",
  ],
});

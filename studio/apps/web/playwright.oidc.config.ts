import { defineConfig, devices } from "@playwright/test";

const origin = new URL(process.env.STUDIO_WEB_BASE_URL ?? "");
const storageState = process.env.STUDIO_OIDC_STORAGE_STATE;
if (origin.protocol !== "https:" || origin.href !== origin.origin + "/" || !storageState) {
  throw new Error("Set STUDIO_WEB_BASE_URL to an HTTPS origin and STUDIO_OIDC_STORAGE_STATE to a private session file");
}

// This separate suite never starts Vite or records session-bearing traces.
export default defineConfig({
  testDir: "./oidc",
  reporter: "line",
  workers: 1,
  use: { baseURL: origin.origin, storageState, trace: "off", screenshot: "off", video: "off" },
  projects: [
    { name: "desktop", use: devices["Desktop Chrome"] },
    { name: "mobile", use: devices["Pixel 7"] },
  ],
});

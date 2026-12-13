import { expect, test } from "@playwright/test";

test("deployed UI, REST and MCP share an authenticated HTTPS session", async ({ page }) => {
  const projects = page.waitForResponse((res) => new URL(res.url()).pathname === "/v1/projects");
  await page.goto("/");
  expect((await projects).status()).toBe(200);
  await expect(page.getByLabel("Studio view")).toBeVisible();
  const results = await page.evaluate(async () => {
    const api = await fetch("/v1/capabilities", { redirect: "error" });
    const mcp = await fetch("/mcp", {
      method: "POST",
      redirect: "error",
      headers: {
        Accept: "application/json, text/event-stream",
        "Content-Type": "application/json",
        "MCP-Protocol-Version": "2025-11-25",
      },
      body: JSON.stringify({
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "capabilities", arguments: {} },
      }),
    });
    const payload = await mcp.json();
    const result = payload.result;
    return {
      valid: payload.jsonrpc === "2.0" && payload.id === 1 && !("error" in payload) && result?.isError === false,
      status: [api.status, mcp.status, result?.structuredContent?.status],
      rest: (await api.json()).contract_digest,
      mcp: result?.structuredContent?.body?.contract_digest,
    };
  });
  expect(results.valid).toBe(true);
  expect(results.status).toEqual([200, 200, 200]);
  expect(results.rest).toMatch(/^[a-f0-9]{64}$/);
  expect(results.mcp).toBe(results.rest);
});

test.describe("unauthenticated client", () => {
  test.use({ storageState: { cookies: [], origins: [] } });
  test("a development identity cannot grant access", async ({ request }) => {
    for (const path of ["/v1/capabilities", "/mcp"]) {
      const response = await request.get(path, { headers: { "X-Studio-User": "dev" }, maxRedirects: 0 });
      expect([401, 403]).toContain(response.status());
    }
  });
});

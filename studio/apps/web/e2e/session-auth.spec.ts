import { expect, test } from "@playwright/test";

for (const protocol of ["https", "http"]) {
  test(`${protocol} uses one session policy for JSON, blobs, uploads and SSE`, async ({ page, context }) => {
    const origin = `${protocol}://studio.test`;
    const secure = protocol === "https";
    if (secure) {
      await context.addCookies([{ name: "session", value: "fixture", url: origin, httpOnly: true, secure }]);
    }
    const received: Record<string, string>[] = [];
    await page.route(`${origin}/**`, async (route) => {
      const url = new URL(route.request().url());
      if (url.pathname === "/") return route.fulfill({ contentType: "text/html", body: "<title>Session</title>" });
      if (!url.pathname.startsWith("/v1/")) {
        const response = await route.fetch({ url: "http://127.0.0.1:5173" + url.pathname + url.search });
        return route.fulfill({ response });
      }
      received.push(await route.request().allHeaders());
      if (url.pathname.endsWith("/events")) {
        return route.fulfill({
          contentType: "text/event-stream",
          body: 'event: terminal\ndata: {"state":"COMPLETED"}\n\n',
        });
      }
      return route.fulfill({ json: {} });
    });
    await page.goto(origin);
    const finalState = await page.evaluate(async () => {
      localStorage.setItem("studio.user", "local-dev");
      const client = await import("/src/api/client.ts");
      await client.api("list_projects_v1_projects_get", {
        headers: { authorization: "Bearer ignored", "x-studio-user": "ignored", "Idempotency-Key": "retained" },
      });
      await client.apiBlob("download_artifact_v1_projects__project_id__artifacts__artifact_id__download_get", {
        path: { project_id: "project", artifact_id: "asset" },
      });
      await client.uploadChunk("project", "upload", 3, new Blob(["part"]));
      return new Promise<string>((resolve, reject) => {
        client.openRunEvents("project", "run", { onEvent: () => {}, onTerminal: resolve, onError: reject });
      });
    });
    expect(finalState).toBe("COMPLETED");
    expect(received).toHaveLength(4);
    for (const headers of received) {
      expect(headers.authorization).toBeUndefined();
      expect(headers["x-studio-user"]).toBe(secure ? undefined : "local-dev");
      if (secure) expect(headers.cookie).toContain("session=fixture");
    }
    expect(received[0]["idempotency-key"]).toBe("retained");
    expect(received[2]["x-upload-offset"]).toBe("3");
    expect(received[3].accept).toBe("text/event-stream");
  });
}

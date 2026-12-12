import { expect, test } from "@playwright/test";
import { installReferenceApi, openSolver } from "./fixtures/reference-ui";

test("field policy and budgets reach preflight and changes invalidate it", async ({ page }) => {
  await installReferenceApi(page, "full");
  const requests: Record<string, unknown>[] = [];
  await page.route("**/v1/projects/*/plans", async (route) => {
    requests.push(route.request().postDataJSON().parameters);
    await route.fulfill({ json: { id: "policy-plan", state: "READY", preflight: { errors: [], warnings: [] } } });
  });
  await page.goto("/simple");
  await page.getByLabel(/^CT source/).selectOption("p:PHerc0175A:20250521115057");
  await openSolver(page);
  const policy = page.getByLabel("On nonconvergence", { exact: true });
  await expect(policy).toHaveValue("fail", { timeout: 5000 });
  await page.getByRole("button", { name: "Run preflight" }).click();
  await expect(page.getByText("Plan policy-p…")).toBeVisible();
  expect(requests[0]).toMatchObject({ nonconvergence_policy: "fail", rtol: 1e-6, maxiter: 2000, sweeps: 4 });
  await policy.selectOption("continue");
  await expect(page.getByText("Plan policy-p…")).toHaveCount(0);
  await page.getByLabel("Relative residual tolerance", { exact: true }).fill("0.001");
  await page.getByLabel("Iterations per block", { exact: true }).fill("50");
  await page.getByLabel("Sweeps", { exact: true }).fill("2");
  await page.getByRole("button", { name: "Run preflight" }).click();
  await expect(page.getByText("Plan policy-p…")).toBeVisible();
  expect(requests[1]).toMatchObject({ nonconvergence_policy: "continue", rtol: 0.001, maxiter: 50, sweeps: 2 });
  await page.getByLabel("Sweeps", { exact: true }).fill("0");
  await expect(page.getByText("Plan policy-p…")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "Run preflight" })).toHaveCount(0);
});

import assert from "node:assert/strict";

// Notebook reference values in synthetic, synthetic error, CT and private error order.
// The crossing count in an XZ section is a browser illustration, not the native mesh count.
const examples = {
  calibration: ["24, 26, 50", "38 µm", "74.896 µm", "56.172 µm"],
  predictions: ["0 turns", "1 turn", "Peak probability", "0.1192"],
  preparation: ["0.25 raw", "0.125 raw", "4,397 observed nodes", "2,003 extra nodes"],
  field: ["27 µm", "No crossing", "Converged field", "Absolute difference"],
  extraction: ["27 µm", "omitted", "42,774", "0 crossings"],
  rendering: ["Intensity 70", "Intensity 100", "4 of 4,800", "347 of 4,800"],
  verification: ["Within limit", "Above limit", "0 vertices above", "4,800 vertices above"],
  review: ["27, 29, 55", "jump to B", "CT 84.84 · layer 84.84", "shifted CT 115.23"],
};

// Invoke after selecting an example. Stage 06 has its own Three.js controls.
export async function checkLab(page, stage, mode, privateSite) {
  const real = mode !== "synthetic" && privateSite;
  if (mode === "ct" && !privateSite) throw new Error("The public CT tab requires setup instructions");
  const column = Number(real) * 2 + Number(mode === "fail");
  const expected = examples[stage][column];
  const lab = page.locator('[data-lab="' + stage + '"][data-case="' + mode + '"]:visible');
  await lab.filter({ hasText: expected }).waitFor({ state: "visible", timeout: 8000 });
  const initial = await lab.textContent();
  assert(initial.includes(real ? "PHerc0139" : "Synthetic patch"));
  assert.doesNotMatch(initial, /NaN|undefined|Infinity/);
  if (real) {
    const canvas = lab.locator("canvas[tabindex]").first();
    await canvas.press("ArrowRight");
    const expectedColumn = { extraction: 17, rendering: 39, verification: 39, review: 39 };
    const probe = "column " + (expectedColumn[stage] ?? 41);
    await lab.filter({ hasText: probe }).waitFor({ state: "visible", timeout: 3000 });
  } else {
    const range = lab.getByRole("slider").first();
    const before = await range.inputValue();
    await range.press(before === (await range.getAttribute("min")) ? "End" : "Home");
    assert.notEqual(await range.inputValue(), before);
  }
  assert.notEqual(await lab.textContent(), initial);
  await lab.getByRole("button", { name: "Reset example" }).click();
  assert.equal(await lab.textContent(), initial);
}

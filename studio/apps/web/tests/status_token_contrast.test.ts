import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

function resolveIndexCssPath(): string {
  const testDir = path.dirname(fileURLToPath(import.meta.url));
  const direct = path.resolve(testDir, "../src/index.css");
  if (fs.existsSync(direct)) {
    return direct;
  }

  // tests/run_unit_coverage.mjs transpiles into a temporary directory and symlinks
  // studio/apps/web/node_modules into that temporary root.
  const linkedNodeModules = path.resolve(testDir, "../node_modules");
  const webRoot = path.dirname(fs.realpathSync(linkedNodeModules));
  const resolved = path.join(webRoot, "src", "index.css");
  assert.ok(fs.existsSync(resolved), `Expected index.css at ${resolved}`);
  return resolved;
}

function parseRootCssToken(css: string, tokenName: string): string {
  const rootMatch = css.match(/:root\s*\{([\s\S]*?)\}/);
  assert.ok(rootMatch, "Expected :root block in src/index.css");
  const escaped = tokenName.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const tokenMatch = rootMatch[1].match(new RegExp(`${escaped}\\s*:\\s*(#[0-9a-fA-F]{3,6})\\s*;`));
  assert.ok(tokenMatch, `Expected ${tokenName} hex token in :root`);
  return tokenMatch[1].toLowerCase();
}

function hexToRgb(hex: string): [number, number, number] {
  const normalized = hex.length === 4 ? `#${hex[1]}${hex[1]}${hex[2]}${hex[2]}${hex[3]}${hex[3]}` : hex;
  assert.match(normalized, /^#[0-9a-f]{6}$/, `Invalid hex color: ${hex}`);
  return [
    Number.parseInt(normalized.slice(1, 3), 16),
    Number.parseInt(normalized.slice(3, 5), 16),
    Number.parseInt(normalized.slice(5, 7), 16),
  ];
}

function relativeLuminance(hex: string): number {
  const [r, g, b] = hexToRgb(hex).map((channel) => {
    const srgb = channel / 255;
    return srgb <= 0.04045 ? srgb / 12.92 : ((srgb + 0.055) / 1.055) ** 2.4;
  });
  return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

function contrastRatio(hexA: string, hexB: string): number {
  const lumA = relativeLuminance(hexA);
  const lumB = relativeLuminance(hexB);
  const lighter = Math.max(lumA, lumB);
  const darker = Math.min(lumA, lumB);
  return (lighter + 0.05) / (darker + 0.05);
}

test("running status token pair meets WCAG 2.2 AA contrast (>= 4.5:1) and non-text card contrast (>= 3.0:1)", () => {
  const css = fs.readFileSync(resolveIndexCssPath(), "utf8");
  const bg = parseRootCssToken(css, "--status-running-bg");
  const fg = parseRootCssToken(css, "--status-running-fg");
  const card = parseRootCssToken(css, "--card");

  const textContrast = contrastRatio(bg, fg);
  assert.ok(
    textContrast >= 4.5,
    `Expected --status-running-fg (${fg}) on --status-running-bg (${bg}) to have >= 4.5:1 WCAG AA contrast, got ${textContrast.toFixed(2)}:1`,
  );

  const badgeAgainstCardContrast = contrastRatio(bg, card);
  assert.ok(
    badgeAgainstCardContrast >= 3.0,
    `Expected --status-running-bg (${bg}) against --card (${card}) to have >= 3.0:1 non-text contrast, got ${badgeAgainstCardContrast.toFixed(2)}:1`,
  );
});

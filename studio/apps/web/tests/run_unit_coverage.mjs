import { spawnSync } from "node:child_process";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webDir = path.resolve(__dirname, "..");
const srcDir = path.join(webDir, "src");
const testsDir = path.join(webDir, "tests");

const args = process.argv.slice(2);
const withCoverage = args.includes("--coverage");
const requestedTests = args.filter((arg) => arg !== "--coverage");

const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "studio-web-unit-"));
const externalDir = path.join(tmpDir, "external");
let externalCounter = 0;
const externalMap = new Map();

function collectFiles(dir, result = []) {
  if (!fs.existsSync(dir)) return result;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) collectFiles(full, result);
    else if (/\.(ts|tsx)$/.test(entry.name)) result.push(full);
  }
  return result;
}

function toPosix(p) {
  return p.split(path.sep).join("/");
}

function outPathFor(absSourceFile) {
  const rel = path.relative(webDir, absSourceFile);
  return path.join(tmpDir, rel.replace(/\.(ts|tsx)$/, ".js"));
}

function resolveCandidate(basePath) {
  const exact = fs.existsSync(basePath) && fs.statSync(basePath).isFile() ? basePath : null;
  if (exact) return exact;
  for (const ext of [".ts", ".tsx", ".js", ".mjs"]) {
    const candidate = `${basePath}${ext}`;
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
  }
  for (const indexFile of ["index.ts", "index.tsx", "index.js", "index.mjs"]) {
    const candidate = path.join(basePath, indexFile);
    if (fs.existsSync(candidate) && fs.statSync(candidate).isFile()) return candidate;
  }
  return null;
}

function emitExternalJson(absJsonPath) {
  if (externalMap.has(absJsonPath)) return externalMap.get(absJsonPath);
  fs.mkdirSync(externalDir, { recursive: true });
  const name = `${externalCounter++}-${path.basename(absJsonPath)}.js`;
  const target = path.join(externalDir, name);
  const raw = fs.readFileSync(absJsonPath, "utf8");
  fs.writeFileSync(target, `export default ${raw.trim()};\n`, "utf8");
  externalMap.set(absJsonPath, target);
  return target;
}

function emitEmptyModule(absAssetPath) {
  if (externalMap.has(absAssetPath)) return externalMap.get(absAssetPath);
  fs.mkdirSync(externalDir, { recursive: true });
  const name = `${externalCounter++}-${path.basename(absAssetPath)}.js`;
  const target = path.join(externalDir, name);
  fs.writeFileSync(target, "export {};\n", "utf8");
  externalMap.set(absAssetPath, target);
  return target;
}

function rewriteSpecifier(specifier, absSourceFile, outFile) {
  let resolved;
  if (specifier.startsWith("@/")) {
    resolved = resolveCandidate(path.join(srcDir, specifier.slice(2)));
  } else if (specifier.startsWith(".")) {
    resolved = resolveCandidate(path.resolve(path.dirname(absSourceFile), specifier));
  } else {
    return specifier;
  }
  if (!resolved) return specifier;

  let targetOut;
  if (resolved.endsWith(".json")) {
    targetOut = emitExternalJson(resolved);
  } else if (resolved.endsWith(".css")) {
    targetOut = emitEmptyModule(resolved);
  } else if (resolved.startsWith(webDir + path.sep)) {
    targetOut = outPathFor(resolved);
  } else {
    return specifier;
  }

  let rel = toPosix(path.relative(path.dirname(outFile), targetOut));
  if (!rel.startsWith(".")) rel = `./${rel}`;
  return rel;
}

function rewriteCodeSpecifiers(code, absSourceFile, outFile) {
  // Preserve exact line count so inline source maps stay aligned with original TS/TSX lines.
  return code
    .replace(/(\b(?:from|import)\s*)(["'])([^"']+)\2/g, (full, prefix, quote, spec) => {
      const next = rewriteSpecifier(spec, absSourceFile, outFile);
      return next === spec ? full : `${prefix}${quote}${next}${quote}`;
    })
    .replace(/(\bimport\s*\(\s*)(["'])([^"']+)\2(\s*\))/g, (full, prefix, quote, spec, suffix) => {
      const next = rewriteSpecifier(spec, absSourceFile, outFile);
      return next === spec ? full : `${prefix}${quote}${next}${quote}${suffix}`;
    })
    .replace(/(new\s+URL\s*\(\s*)(["'])([^"']+)\2(\s*,\s*import\.meta\.url\s*\))/g, (full, pre, q, spec, post) => {
      const next = rewriteSpecifier(spec, absSourceFile, outFile);
      return next === spec ? full : `${pre}${q}${next}${q}${post}`;
    });
}

async function transpileAll() {
  fs.writeFileSync(path.join(tmpDir, "package.json"), JSON.stringify({ type: "module" }), "utf8");
  fs.symlinkSync(path.join(webDir, "node_modules"), path.join(tmpDir, "node_modules"));
  fs.writeFileSync(
    path.join(tmpDir, "setup-env.mjs"),
    [
      "globalThis.__STUDIO_TEST_ENV__ = globalThis.__STUDIO_TEST_ENV__ ?? {};",
      'const hadWindow = "window" in globalThis;',
      "const prevWindow = globalThis.window;",
      "globalThis.window = { document: { createElement() {} } };",
      'await import("radix-ui");',
      "if (hadWindow) globalThis.window = prevWindow;",
      "else delete globalThis.window;",
      "",
    ].join("\n"),
    "utf8",
  );

  const files = [...collectFiles(srcDir), ...collectFiles(testsDir)];
  await Promise.all(
    files.map(async (absFile) => {
      const source = fs.readFileSync(absFile, "utf8");
      const outFile = outPathFor(absFile);
      fs.mkdirSync(path.dirname(outFile), { recursive: true });
      const transformed = await esbuild.transform(source, {
        loader: absFile.endsWith(".tsx") ? "tsx" : "ts",
        format: "esm",
        jsx: "automatic",
        target: "node22",
        sourcemap: false,
        sourcefile: absFile,
        define: {
          "import.meta.env": "globalThis.__STUDIO_TEST_ENV__",
        },
      });
      const rewritten = rewriteCodeSpecifiers(transformed.code, absFile, outFile);
      fs.writeFileSync(outFile, rewritten, "utf8");
    }),
  );
}

try {
  await transpileAll();

  const allTestFiles = collectFiles(testsDir)
    .filter((f) => /\.test\.(ts|tsx)$/.test(f))
    .sort();
  const selectedTests = requestedTests.length
    ? requestedTests.map((t) => outPathFor(path.resolve(webDir, t)))
    : allTestFiles.map((f) => outPathFor(f));

  if (selectedTests.length === 0) {
    console.error("No test files found under tests/*.test.{ts,tsx}");
    process.exit(1);
  }

  const nodeArgs = [
    "--import",
    path.join(tmpDir, "setup-env.mjs"),
    "--test",
    ...(withCoverage
      ? [
          "--experimental-test-coverage",
          "--test-coverage-include=src/**",
          "--test-coverage-exclude=src/api/schema.js",
          "--test-coverage-exclude=src/api/types.js",
          ...(requestedTests.length === 0 ? ["--test-coverage-lines=85", "--test-coverage-branches=85"] : []),
        ]
      : []),
    ...selectedTests,
  ];

  const result = spawnSync(process.execPath, nodeArgs, {
    cwd: tmpDir,
    stdio: "inherit",
    env: process.env,
  });

  process.exitCode = result.status ?? 1;
} finally {
  fs.rmSync(tmpDir, { recursive: true, force: true });
}

import test from "node:test";
import assert from "node:assert/strict";
import { renderToStaticMarkup } from "react-dom/server";
import type { UploadProgress } from "../src/api/uploads";
import { UploadStatusCard, phaseSubtitle, phaseTitle } from "../src/components/UploadStatusCard";

const noop = () => {};

test("UploadStatusCard returns empty markup when idle with no progress or duplicate prompt", () => {
  const html = renderToStaticMarkup(
    <UploadStatusCard
      progress={null}
      active={false}
      error={null}
      duplicateConfirm={null}
      onCancel={noop}
      onRetry={noop}
      onConfirmDuplicate={noop}
      onCancelDuplicate={noop}
    />,
  );
  assert.equal(html, "");
});

test("UploadStatusCard renders hashing, uploading, retrying, verifying, and registering phases with progress bar and cancel", () => {
  const cases: Array<{ progress: UploadProgress; expectedTitle: string; expectedSubtitle: string }> = [
    {
      progress: { phase: "hashing", loadedBytes: 4 * 1024 * 1024, totalBytes: 8 * 1024 * 1024, percent: 50 },
      expectedTitle: "Hashing file (SHA-256)…",
      expectedSubtitle: "Chunked at 8 MiB · Computing SHA-256 checksum",
    },
    {
      progress: {
        phase: "uploading",
        loadedBytes: 1_240_000_000,
        totalBytes: 2_400_000_000,
        percent: 52,
        chunkIndex: 159,
        totalChunks: 308,
        sha256Verified: true,
      },
      expectedTitle: "Uploading chunk 159 of 308",
      expectedSubtitle: "SHA-256 verified · Auto-retry enabled on transient errors",
    },
    {
      progress: {
        phase: "uploading",
        loadedBytes: 8_388_608,
        totalBytes: 16_777_216,
        percent: 50,
        chunkIndex: 2,
        totalChunks: 2,
        sha256Verified: true,
        detail: "Synchronized offset with server",
      },
      expectedTitle: "Uploading chunk 2 of 2",
      expectedSubtitle: "SHA-256 verified · Synchronized offset with server",
    },
    {
      progress: {
        phase: "retrying",
        loadedBytes: 8_388_608,
        totalBytes: 16_777_216,
        percent: 50,
        chunkIndex: 2,
        totalChunks: 2,
        attempt: 2,
        maxAttempts: 3,
        retryDelayMs: 1000,
        sha256Verified: true,
      },
      expectedTitle: "Retrying chunk 2 of 2 (attempt 2 of 3)…",
      expectedSubtitle: "Transient error · Retrying automatically in 1.0s",
    },
    {
      progress: {
        phase: "verifying",
        loadedBytes: 16_777_216,
        totalBytes: 16_777_216,
        percent: 100,
        chunkIndex: 2,
        totalChunks: 2,
        sha256Verified: true,
      },
      expectedTitle: "Verifying SHA-256 checksum…",
      expectedSubtitle: "All chunks uploaded · Verifying server SHA-256 digest",
    },
    {
      progress: {
        phase: "registering",
        loadedBytes: 16_777_216,
        totalBytes: 16_777_216,
        percent: 100,
        sha256Verified: true,
      },
      expectedTitle: "Registering import…",
      expectedSubtitle: "SHA-256 verified · Creating import job",
    },
  ];

  for (const item of cases) {
    const html = renderToStaticMarkup(
      <UploadStatusCard
        progress={item.progress}
        active={true}
        error={null}
        duplicateConfirm={null}
        onCancel={noop}
        onRetry={noop}
        onConfirmDuplicate={noop}
        onCancelDuplicate={noop}
      />,
    );
    assert.ok(html.includes(item.expectedTitle), `expected title ${item.expectedTitle} in ${html}`);
    assert.ok(html.includes(item.expectedSubtitle), `expected subtitle ${item.expectedSubtitle} in ${html}`);
    assert.ok(html.includes(`aria-valuenow="${item.progress.percent}"`));
    assert.ok(html.includes("Cancel upload"));
  }
});

test("UploadStatusCard preserves last progress on error with Retry and Cancel actions", () => {
  const progress: UploadProgress = {
    phase: "uploading",
    loadedBytes: 8_388_608,
    totalBytes: 16_777_216,
    percent: 50,
    chunkIndex: 2,
    totalChunks: 2,
    sha256Verified: true,
  };
  const html = renderToStaticMarkup(
    <UploadStatusCard
      progress={progress}
      active={false}
      error={new Error("network down")}
      duplicateConfirm={null}
      onCancel={noop}
      onRetry={noop}
      onConfirmDuplicate={noop}
      onCancelDuplicate={noop}
    />,
  );
  assert.ok(html.includes("Upload paused at chunk 2 of 2"));
  assert.ok(html.includes("SHA-256 cached · Retry resumes from server offset without re-hashing"));
  assert.ok(html.includes('aria-valuenow="50"'));
  assert.ok(html.includes("Retry"));
  assert.ok(html.includes("Cancel"));

  assert.equal(
    phaseTitle({ phase: "hashing", loadedBytes: 0, totalBytes: 100, percent: 0 }, false, true),
    "Hashing interrupted",
  );
  assert.equal(
    phaseSubtitle(
      { phase: "hashing", loadedBytes: 0, totalBytes: 100, percent: 0, sha256Verified: false },
      false,
      true,
    ),
    "Retry to restart hashing and upload",
  );
});

test("UploadStatusCard renders inline duplicate confirmation banner with Import second copy and Cancel", () => {
  const html = renderToStaticMarkup(
    <UploadStatusCard
      progress={null}
      active={false}
      error={null}
      duplicateConfirm={{ filename: "scroll1_vol04_ct.zarr.tar", previousUploadId: "u-prev" }}
      onCancel={noop}
      onRetry={noop}
      onConfirmDuplicate={noop}
      onCancelDuplicate={noop}
    />,
  );
  assert.ok(html.includes("This file was already imported"));
  assert.ok(html.includes("scroll1_vol04_ct.zarr.tar"));
  assert.ok(html.includes("Import second copy"));
  assert.ok(html.includes("Cancel"));
});

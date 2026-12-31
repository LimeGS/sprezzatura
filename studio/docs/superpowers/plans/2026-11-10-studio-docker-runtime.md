# Studio published-image-only runtime implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute Studio's CLI exclusively from the newest compatible published Docker image, without host virtual-environment fallback.

**Architecture:** Base the existing Studio backend container on the published CLI image pinned by digest. Isolate control-plane dependencies inside that image, preserving the CLI's installed scientific packages; retain shared absolute storage paths, existing authentication and normal process-group supervision.

**Tech Stack:** Existing Python/Studio services, Docker/Compose, SQLite, Caddy and the published winding-field-cli image.

**Spec:** `docs/superpowers/specs/2026-11-10-studio-docker-runtime-design.md`

## Global constraints
- Preserve native SLIM, managed data, authentication, saved identities and bounded streaming.
- No CLI overlays/rebuilds, host CLI fallback, driver updates, reboot or retries of user runs.
- Use SSH `self-hosted Linux runner`; preserve unrelated workloads and extensive uncommitted work.
- No commits/pushes without a separate request.
- User's follow-up explicitly authorizes building Studio on the published CLI image now, independently of production admission. Build/smoke qualification must not be described as a production cutover or protected-streaming/GPU qualification.

## Review focus
- An image accepting legacy flags but rejecting SLIM must fail admission before production changes.
- Streaming import-module relocation must not become an excuse to bypass transport/coverage checks.
- Stopping a worker must not leave a scientific child process/container running.
- Absolute output/source paths and SQLite identity must survive containerization unchanged.
- Installing API dependencies must not replace the image's scientific libraries or hide the Lasagna interpreter.

### Task 1: qualify the published image (currently BLOCKED)
**Files:** external registry/image evidence; no product changes until admission passes.
**Consumes:** published tag/digest and current Studio recipe/transport contracts.
**Produces:** verified compatible digest and explicit CPU/GPU qualification results.
- [x] Query Docker Hub and inspect the exact local image by digest.
- [x] Run isolated no-network metadata/runtime probes without user data mounts.
- [x] Reproduce current recipe argument compatibility failure: v1.5.2 exits2 for `--flattening-method slim`.
- [x] Verify image Lasagna runtime identity works with Python3.14.
- [x] Verify GPU startup fails CUDA>=12.8 on host driver550.163.01.
- [ ] Obtain a newly published compatible image or explicit user authorization for changed requirements; do not silently remove SLIM.
- [ ] Qualify tiny bounded streaming, inference, CPU and available GPU workflows, including stop/kill cleanup; no user ROI as a test.

### Task 2: containerize the deployed Studio runtime after admission
**Files:** modify `deploy/Dockerfile`, `docker-compose.yml`; add a production Compose override and matching deployment tests after the execution/workspace approach is approved.
**Consumes:** Task1's verified image digest and acceptance results.
**Produces:** one consistent image-bound CLI environment for API probes, worker execution and preview/control services.
- [x] Add RED tests for the deployment's pinned CLI base, explicit CLI paths, absence of host fallback and preserved mounts/ports.
- [x] Set the backend base to the verified published image; install Studio into an isolated control-plane environment, never reinstall CLI/core.
- [x] Include the frozen contract artifacts explicitly and set `STUDIO_CONTRACT_PATH` to the packaged snapshot.
- [ ] Configure existing API/scheduler/preview/worker roles, SQLite and managed storage with unchanged absolute paths and private credentials.
- [ ] Adapt runtime feature detection only to a functionally qualified published streaming interface; retain fail-closed native transport requirements.
- [ ] Run backend, browser, image-installed and deployment verification; compare CLI package/native fingerprints before and after installing Studio.
- [ ] Back up runtime configuration/data metadata, confirm no active runs, stage the new services, verify authenticated health and tiny isolated execution, then switch with rollback available.
- [ ] Verify new runs use only the digest-pinned CLI image and unchanged scientific defaults; leave historical user runs untouched.

## Current outcome
Registry/image qualification completed; no deployment mutation. v1.5.2 is the latest published tag but cannot execute the current required SLIM recipe. Asking for a compatible published image is a rollout safety gate, not a claim that Docker or Lasagna itself is missing.

## Successor admission evidence
CLI main integration is committed locally as `eccd904da789db86f968dd16806eedac74f83273`; candidate1.5.3 image `sha256:f216b1ba0d66f78cea92d46b99a88f1a10fec8b53479ea487559c892fc7c6bf9` passes installed-source/dependency/native/Lasagna/CPU runtime checks. Full installed suite and registry publication remain pending; GPU startup still fails CUDA>=12.8 without any override.

Protected streaming is a separate blocker, not an import rename: an isolated installed-image admission test sets deliberately false channel `metadata_sha256` and `studio_stream.metadata_sha256` pins and expects rejection. `test_studio_imported_metadata_pins_are_enforced` fails `DID NOT RAISE`, proving the committed `lasagna_stream.LasagnaInput` ignores these imported pins. Do not replace the version2 capability guard with the doctor's hardcoded reader label, or weaken transport checks. The uncommitted protected-streaming implementation in the other CLI checkout is deliberately not part of the authorized committed-branch merge. No production runtime changes are permitted until this protection is integrated and qualified in a published CLI release.

## Studio image built independently of deployment admission
User explicitly requested constructing this layer now. `deploy/Dockerfile` defaults to immutable published v1.5.2 and accepts `CLI_IMAGE` for a qualified successor. Studio installs only in `/opt/studio`; Compose uses inherited `/opt/winding-field` CLI paths for every role. No capability guards were weakened. Image `winding-field-studio:cli-layer-20261110` on self-hosted Linux runner (`sha256:76904b46e6885793c71a08da52423e09a8ffe9eca16d083fdecea06a55b08ceb`) passed isolated API health/migration/contract checks and inherited native/Lasagna/CPU verification. CLI asset hashes and distribution RECORD fingerprints are unchanged by Studio installation. Production services, authentication, database and user runs remain untouched. Neither this build nor CPU qualification establishes required SLIM/protected-streaming/GPU deployment readiness.

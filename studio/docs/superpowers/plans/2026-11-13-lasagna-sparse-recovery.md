# Lasagna sparse-input recovery

- [x] Trace failed run `395aa4ca-bedc-4469-a8da-50be2ecea41e`: CT uses S3 stream; imported Lasagna channels use local Volume readers. Shared reader misleadingly reports missing local predictions as CT chunks.
- [x] Verify original transfer inventory: 237457 files, 47713754013 bytes, inventory SHA256 `222e2ea63a2468cc0740eaf313149da4b3353ce4c7a2327027362b431598db32`. No published channel has `16/0/0`; HTTP GET to the grad_mag original returns 404. Local absence alone remains insufficient evidence of fill.
- [x] Use existing authoritative-404 streaming support. Studio import `c9f60e3d-46d4-48ed-a30a-1e53adbcf54e` completed; resource `7d20f8f9-f08d-4ee3-b534-6411f3c1952e`, revision `ca4b2959-c7df-4343-a7a2-a285af056b49`, name `Lasagna 175A · verified sparse streaming`.
- [x] Original ROI/resolution preflight READY: `581073cc-859d-4825-ad17-cbda04aff046`. Original AFV retained. Streaming uses existing bounded cache and excludes authoritative missing prediction chunks from valid support.
- [x] Empty-region check `0ee34b52-bdf2-44aa-8bff-ccd4ed95cf4d`: ROI [4249,4289,0,40,0,40], spacing 172.8 um, until prepare. Original missing-chunk failure is replaced by the expected `no supported sheets in the requested CT domain`. grad_mag ledger records `16/0/0` with authoritative-fill digest `be21efbc51841faa222be95646a0654295fd7be86e70ac31277c9ad2cfe569f1`.
- [x] Supported-region check `3f624cd8-24af-438c-afd8-22b8443afa07`: ROI [4249,4309,5632,5888,4096,4352], same spacing, until prepare. Exit 0, PAUSED at requested stage, PREPARED.json status PREPARED and SHA256 `6af0f359bfb8b71a1b022c91ba442740517fa94f8379226d52cd4dbc0fdac063`. CT reports four downloads / 8388608 bytes.
- [x] Streaming original manifest hash matches downloaded original (`ebfd59112704c790daf4b7870696632fa3396d8e7eeb310e7dbc0c4983f274ee`), preserving all 64 crops.
- [x] Focused existing CLI regressions: remote missing normal/offline replay and missing local prediction fail-closed: 2 passed. Full Lasagna input module hit the 120-second timeout after 38 progress dots; no full-suite success claimed.

This is an operational recovery using the existing streaming import, not a change to local-reader sparse semantics. Original files, revisions and failed run remain intact. Retry of the original run still pins its original local input; a new run must select the streaming resource.

## Authorized full-region execution

User explicitly requested launch and monitoring via MCP. Created run `2c6ab161-9f01-4501-a6ff-73896e005f16` (`Specific section · sparse streaming recovery`) through Studio MCP on 2026-11-13 at 03:13 UTC, with idempotency key `395aa4ca-full-stream-recovery-20261113-1` and fresh READY plan `68c236e6-4e22-42ad-a464-98b98d3c719a`.

Original ROI [4249,8498,0,9363,0,9363], spacing 172.8 um, CUDA, until field, sweeps 4, maxiter 2000, rtol 1e-6, nonconvergence fail; original AFV and verified streaming Lasagna revision. Confirmed RUNNING, attempt `18dea6d7-744f-4783-a0de-182e927b6117`, live heartbeat and stderr `[prepare] started`.

Read-only background monitoring calls `get_run` and `run_logs` through authenticated TLS MCP every 60 seconds, alerts on heartbeat older than 180 seconds, and returns at terminal status or 24-hour deadline. Harness background job `sh_1d2e6f0e8001JWBAvR7wlCodPT`; its completion notification must be reviewed. No completion or numerical-convergence claim yet.

## Full field restarted at user's operational request

On 2026-11-13 the user requested leaving the field running on self-hosted Linux runner without further questions. Paused the small precision baseline cooperatively (exit 0, receipts retained). Retrying the old full run hit a dispatcher bug checking the original output directory instead of the allocated retry path; all prior outputs remain intact. Used a fresh READY plan and created `f5a94276-130c-4abd-bec7-d77bf6918355` through MCP, with the same full ROI, spacing, inputs, CUDA and solver settings, and explicit `--until field`.

Verified RUNNING, attempt `5188a3fe-963e-46b9-9022-0df7c7e50ca6`, live heartbeat, PID 4025262 and calibration checkpoint advancing (`next_tile=497`). This uses the deployed exhaustive algorithm; experimental acceleration remains unvalidated and undeployed. Read-only 24-hour MCP monitor: `sh_1d34b5e2e001tnyGgk7ZDE0DFk`. Field completion is pending; the previous multi-day calibration estimate still applies.

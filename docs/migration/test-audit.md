# Test inventory and release checklist

## Decision

Hold the production release. This review covers main through `d8d9c6e` and
the integration at `f3aa271`. Counts describe the pinned trees. Collection,
local execution and deployed acceptance have different scopes. Do not add
counts across rows.

## What each suite checks

| Surface | Inventory | Interpretation |
| --- | --- | --- |
| Integration | 39 unit files, 43 integration sources and 18 shell scripts | `make check-fast` covers contracts and source integrity. Separate plans check packages and installed scientific products. |
| Native engine and commands | 84 C++ sources under `engine/tests`, CUDA flags, fixtures and shell drivers | The Linux release build exercised 107 CTest cases. Keep standalone scroll, native MCP, SDK, numerical, storage, neural, failure recovery and resource checks. Simulation cannot establish device behavior. |
| Core | 1,720 cases across 61 test files and four benchmark test files | Includes 43 benchmark checks. Additional Lean bridges contribute 97 cases in 12 files. Audit proofs and installed verifier artifacts separately. |
| Installed Python CLI | 4,147 cases across 203 files | Use the [runtime split](#cli-runtime-split). The 242-case replay and restart selection overlap the full collection. |
| CLI packaging and CI | Hidden `.github/tests/test_ci_workflows.py` plus layout and installer tests | Two root workflows invoke the hidden suite explicitly. Nested workflow definitions are upstream artifacts. |
| Studio services | 996 cases in 80 files across unit, integration, contract and adversarial tests | API, scheduler, worker, preview, authentication, storage, backup, REST and MCP. The 93 candidate API tests are a separate selection against the installed CLI. |
| Studio web | 180 Playwright cases in 32 specs, 20 visual comparisons and four OIDC cases | The visual baselines are Darwin images. The Paris4 WebGL case requires an existing authorized OBJ. The 13 cases in `studio.spec.ts` require the running stack. |
| Cross-service | 59 base operations and the scroll-surface extension | The host replay covers REST and MCP routing, including expected refusals. It cannot establish deployed execution or scientific correctness. |
| Offline experiments | Nine `tools/repo/test_quant*.py` files, 91 tests | Keep quantization checks separate from device benchmarks. The topology benchmark and winding UV probe have explicit commands in the [SLIM study](slim-direct.md) and [input study](../guides/field/winding-input.md). |

The release CPU plan includes full CTest, both capacity scripts, fault
injection, session spill and restart, the offline notebook, tile reader
and corruption checks and the quantization tests. The observation helper
runs through `native_prepared.py`. The cuDSS host helper runs through
`cudss_direct.py`. Do not count those helpers twice.

## CLI runtime split

The previous CPU invocation hid CUDA, cleared the historical launcher and
selected Linux and macOS cases together. One ownership fixture requires root.
A separate installer fixture requires an unprivileged user. These constraints
prevented a conclusive run on any single Linux CPU host.

The [case manifest](../../tests/data/cli-profiles.json) assigns 82 individual
node IDs outside the ordinary CPU run. Collection with installed wheels
verified 4,065 CPU cases, an empty intersection and a union of all 4,147 IDs.
Review these numbers on every CLI pin change. The launcher checks JUnit
counts and requires the selected profile identities. A skip cannot pass.

| Job | Cases | Runtime or input |
| --- | ---: | --- |
| `cli-cpu` | 4,065 | Unprivileged Linux x86-64, installed science wheels, CUDA hidden |
| `cli-sdist` | 1 | Root build tools with pytest 8.4.2 and packaging 24.2 or later. The CPU runtime pins packaging 24.1. |
| `cli-frozen-core` | 1 | Standalone A1 metadata and source bytes |
| `cuda-cli` | 6 | CUDA-only notebook, four resident solver checks and bounded resume. The job repeats five dual-backend cases on CUDA. |
| `cli-historical` | 47 | 41 historical launcher fixtures, four matrix combinations and two checkpoint cases. Set `MATRIX_NATIVE_APP` to the verified historical launcher. Enforce Linux memory and swap limits. |
| `cli-image` | 11 | Candidate CUDA test image with runtime provenance, both environments and an NVIDIA device |
| `cli-ownership` | 1 | Disposable root ownership fixture |
| `cli-systemd` | 2 | Linux systemd and delegated cgroups with `FLATTENING_SYSTEMD_TESTS=1` |
| `cli-lasagna` | 5 | `WINDING_LASAGNA_PYTHON` for the isolated upstream worker |
| `cli-w50` | 4 | `WF_GLOBAL_CONTROL`, `WINDING_NATIVE_PIECES_PROOF` and `WINDING_NATIVE_COUPLED_PROOF` |
| `cli-paris4` | 2 | Authorized live data, `WF_REMOTE_ZARR_LIVE=1`, `WF_REMOTE_ZARR_MESH=1` and `WF_PARIS4_ORIGINAL_NPY` |
| `cli-vc3d` | 1 | Independent reader with `VC3D_APPRUN` and `TIFXYZ_VC3D_CONTROL=1` |
| `cli-macos` | 1 | CLI refusal on macOS. The separate arm64 platform gate still applies. |

The full [campaign](qualification.md) runs the first four jobs directly.
For each of the other nine profiles, use a trusted runner with a clean
checkout of the same commit. Install matching Core, CLI and SDK wheels,
set `SCIENCE_PYTHON` and provision the indicated inputs. For example, with
the parent directory already present on the Lasagna worker, run

```sh
python -I tools/qualification/qualification.py cli-lasagna --plan
python -I tools/qualification/qualification.py cli-lasagna --output "$CLI_PROFILE_RESULTS/cli-lasagna"
```

Transfer each complete private result directory to the release host under
`$CLI_PROFILE_RESULTS/<job>`. Use absolute paths. `make qualify` checks the
candidate, verifier, commands, log and XML hashes, case identities and results.
Hashes detect inconsistencies. They do not authenticate an untrusted runner.

## Compatibility and external inputs

- The [native C++ solver](../guides/surfaces/native-slim-cpu.md) and the
  [resident CUDA solver](slim.md) have separate tests. New Linux x86-64 CLI
  native exports select CUDA by default. The historical profile preserves
  old receipts. Two [operation controls](../../records/operation-checks.json)
  still require the installed checkpoint recipe for constant sheets.
- The [current adapter](../../studio/packages/adapters/studio_adapters/recipes.py)
  selects `qual-v2`. The [model registry](../../components/cli/src/winding_field/models.py)
  pins the Winding Surface checkpoint whose filename starts with `atlas_joint`.
  The [geometry check](operation-replay.md) verifies two external Helena scripts.
  These inputs exercise current routes. The four inspected wheels carry neither
  the model weights nor those two scripts.
- Preserve the pinned trees and previous-version comparisons. Retire a
  compatibility case with its supported operation or a reviewed contract change.
  A historical name alone does not identify a dead test.

## Browser timing regression

The pinned [global verification test](../../studio/apps/web/e2e/run-detail-style.spec.ts)
installs a running clock before navigation. On a busy host the first render
can miss the expected second. Two executions missed different exact values.
An isolated copy passed three consecutive runs with fixed dates and the
same assertions. Apply these two replacements in the Studio source when
updating the pin. Keep the intervening assertions unchanged.

```diff
-  await page.clock.install({ time: new Date(now * 1000) });
+  await page.clock.setFixedTime(new Date(now * 1000));
```

```diff
-  await page.clock.fastForward(2000);
+  await page.clock.setFixedTime(new Date((now + 2) * 1000));
```

This diagnostic leaves the pinned Studio source unchanged. It does not
turn the original failure into a passing result.

## Production checklist

- [x] Identify the engine, CLI, service and browser suites, their inputs and overlaps.
- [x] Verify both CPU comparison modes, the portable products, the installed 242-case replay and host routes on the integration revision.
- [ ] Run the complete CPU plan on the final clean candidate and review every log and JUnit report.
- [ ] Collect the nine environment-specific CLI profiles on the same revision.
- [ ] Resolve the Studio timing regression. Verify the live stack, visual baselines and authorized mesh fixture.
- [ ] Validate the images and matching Studio inventory, deployed OIDC, publication and recovery.
- [ ] Run both bounded historical checkpoints, labeled real-scroll checks and macOS arm64 checks.
- [ ] Run CUDA SLIM and cuDSS on hardware and the two-physical-GPU checkpoint and restart comparison.
- [ ] Check four deployed evidence categories for each of 60 operations. Resolve P01 and check remaining release phases.

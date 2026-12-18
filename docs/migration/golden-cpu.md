# P01 CLI CPU golden comparison

Use a clean Linux checkout with full Git history and a readable memory controller.
Export `SCIENCE_PYTHON` with the absolute path of the locked historical CPU interpreter.
Set `RUNNER_TEMP` to a private directory outside the checkout.
Use a new output directory for each invocation.

These comparisons apply to the retired Python CLI. The Bash launcher exports
the [historical harness](https://github.com/LimeGS/sprezzatura/tree/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/tools/qualification)
from Git into a private directory. The candidate in the CPU
receipt is that archived revision. The result cannot qualify the native CLI.
Use `bash tools/qualification/golden_cpu.sh --profile` for host preflight alone.
It requires Bash and jq and runs without Python or a full Git history.

The unit and integration checks use the [tests and probe helpers](https://github.com/LimeGS/sprezzatura/tree/b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd/tests)
at `b2fd36dc8a1ecc0592647b7349c203a0ff1da8dd`. The launcher reports both
revisions and runs each selected test suite in verbose mode.
`--test-portable` restores `tests/integration/portable_cpu.py` and uses
the digest encoder from the retired CLI. `--test-dependencies` restores
`tests/integration/installed_dependencies.py` and `tools/ci/check_slim_cuda.py`.
It checks dependency metadata and compares five installed files with the
retired CLI. The test mocks the historical CuPy solver and prohibits CuPy
imports. It supplies no GPU execution evidence.

| Mode | Scope | Required comparison |
| --- | --- | --- |
| Default | Three-way source comparison | A, A1 and candidate must agree on all nine hashes. |
| `--recorded` | [Linux reference replay](#replaying-the-211-reference) | All three must also match the reviewed recording. |
| `--portable` | [Target CPU](#portable-numerical-comparison) | Compare the candidate with the pinned products and UV fixtures under the stated bounds. |

Select one mode per invocation. The tool rejects combinations.
The [private Linux runner](#private-linux-ci) used `--ci` for the three-way comparison
with an additional set of exact checks for the CPU profile. Keep its evidence separate from release qualification.

## Three-way source comparison

```sh
bash tools/qualification/golden_cpu.sh --output "$RUNNER_TEMP/golden-cpu"
```

The command resolves the CLI and its pinned core directly from the P02
snapshot tree. It checks both tree IDs against `cli` and `cli_core` in
`provenance/sources.lock.json`, then checks the historical core files against
the frozen CLI's SHA-256 manifest. The original commit IDs in the receipt
identify the upstream pins. The monorepo supplies the tree objects, so
neither sibling clones nor synthetic commits are required. For A1 it also
checks the full upstream tree IDs in a disposable index, then exports the
unmodified 2.1.1 science inputs and checks the current CLI's own Core pin.
The receipt distinguishes the upstream and exported trees. The seven
hash-only upstream paths in `provenance/active.lock.json` cover author maps,
documentation and the external notebook with its test. They are outside the
CPU probe. The archived launcher and executable are removed from both
reference exports before any probe starts. The candidate wheel excludes
both assets. The candidate comes from the archived commit. The launcher
checks both active tree IDs against
`provenance/import.json`.

The runner checks `components/cli/tools/verify.py` from review #10
(`c800023`) against SHA-256
`6a902b7721ec4c85b761bb868bb63081fc1f8c4c282ddc846af1f052c3ebe83c`
before any probe starts. Each process uses a private copy of the
verified bytes. The P02 verifier invokes historical Flatboi and is excluded.
Review any change to the CPU probe before updating this pin.

Each side runs the same CLI golden probe in a fresh process with its own
exported sources, tests, home and work directory. The reference export is
removed before the candidate starts. Normal memory admission applies to
both LSCM scopes and the native sheet mean-value map.

The receipt records a single observation per side in `measurements`.
`wall_s` covers interpreter launch through probe exit, excluding Git export,
pin checks and receipt parsing. `peak_rss_bytes` is the per-child high-water
mark from `wait4`. Concurrent worker memory is not summed. `shared_runtime`
lists the host platform and installed distribution names and versions in the
common science environment. Each probe loads the source trees identified by
`source`. The package list does not reconstruct each original installation.
Only the product hashes enter the equality check. Use repeated paired runs
before drawing performance conclusions.

Keep `dependencies.json` beside the receipt. Its SHA-256, distribution count
and number of requirement entries are recorded in
`shared_runtime.dependency_graph`. The `declared` section uses the verified
CLI and Core exports for `baseline` (A), `current` (A1) and `candidate` (C).
Each component records its project name, version, manifest hash, build and
base requirements and optional groups. The `installed` section contains
the shared interpreter's distributions and sorted `Requires-Dist` metadata.
Markers and extras are retained even if inactive. Only the distribution
list identifies installed packages. Direct URLs are represented by SHA-256
to keep local paths and credentials out of the report. The parser uses
`packaging` from the existing CPU lock. Collection happens outside probe
timings and does not install or execute any additional product.

A successful `receipt.json` requires exactly the nine products defined in
`tools/qualification/cli_import.jq`, with identical SHA-256 digests across A, A1 and the candidate.
Resource denials, missing or additional products, and mismatches fail the
command. A source or probe error can abort before a receipt is written.
Only a zero exit and a matching PASS receipt establish this CPU comparison.
The launcher checks the product hashes and the dependency graph digest again
before it returns success.
The result covers neither CUDA SLIM nor the complete P01 campaign.

### Comparison of the archived scripts

We compared the Git blobs at `d8d9c6e` and `b2fd36d` with `git diff` and
`git show REV:PATH | sha256sum`. The table gives SHA-256 prefixes.

| Script | `d8d9c6e` | `b2fd36d` | Observed change |
| --- | --- | --- | --- |
| `tools/qualification/golden_cpu.py` | `78bb888e2a07` | `a9fc04fa82db` | The later script resolves archived Core via `core_tree`. Both expect the CLI in `HEAD`. |
| `tools/qualification/verify_cli_import.py` | `5cb1c4fac8e2` | `6ada69509fc7` | The later script loads `core_tree` from the source audit. |
| `tools/qualification/portable_cpu.py` | `1e9ecfb29d60` | `1e9ecfb29d60` | Identical bytes, including the UV threshold and topology checks. |
| `tools/repo/sources.py` | `2c6dabf88373` | `ea7e8a4fa236` | The later audit restores archived Core and reconstructs A1 from the pinned import tree. |
| `tools/ci/check_slim_cuda.py` | `5bf48a139078` | `f0403759ebde` | Only the path to `slim-cuda-observations.json` changed. |

Both unit scripts, both integration scripts, the CPU receipt and the UV
fixture were byte-identical across the two revisions. Only `d8d9c6e`
contains the CLI tree required to run the complete historical comparison.

## Replaying the 2.1.1 reference

On the locked Ubuntu 24.04 x86-64 job with Python 3.12.12, pass
`--recorded` to the command above. If you already ran the default comparison,
select a fresh output path.

```sh
bash tools/qualification/golden_cpu.sh --recorded --output "$RUNNER_TEMP/recorded-cpu"
```

The job requires the SHA-256 of
[the reviewed receipt](../../records/evidence/20261212-cpu.json), both upstream identities
and all nine prior product hashes. It fails even if the same discrepancy
affects A, A1 and the candidate. The launcher checks `recorded_receipt_sha256`
against `9df97bee2b4c51bfa50fbb999e11522eaafefb84c584e893090a5dfb29105dec`.
The receipt identifies the original
[hosted run](https://github.com/LimeGS/sprezzatura/actions/runs/48996171007).
The candidate commit may change. A new campaign, verifier or reference
requires separate review before the pin changes. Other platforms can run
the three-way comparison without claiming replay of the Linux reference.

### CPU dispatch and reproducibility

For recorded replay use a Linux x86-64 runner with AVX2, FMA and the
AVX-512 SKX extensions (F, CD, BW, DQ, VL). The runner selects the
`SkylakeX` OpenBLAS kernels inside all three isolated probes only if every
processor in `/proc/cpuinfo` advertises the required instructions. A runner
label and the wheel versions alone do not guarantee this profile. If CPU
information is missing or a processor lacks a required flag, the probe
keeps automatic dispatch and reports the missing capabilities. Forcing
unsupported kernels can terminate the process with an illegal instruction.
The same nine pinned hashes remain mandatory on every recorded run.

#### Private Linux CI

The historical [private runner](ci-runner.md) ran `--ci` and a separate `--portable` check.
The tool verifies the historical receipt, Python version and source identities before either exact comparison.

* On a CPU with the required SKX flags, CI requests SkylakeX.
  Require each probe to confirm that dispatch and match the nine historical hashes.
* Otherwise, leave OpenBLAS on automatic dispatch. Require every probe to report only Haswell kernels.
  Reject missing or mixed dispatch reports. Compare all nine products from each tree with the Haswell reference.
  The [three UV hashes](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/tools/qualification/golden_cpu.py) come from
  [the earlier Linux run](https://github.com/LimeGS/sprezzatura/actions/runs/49021877350/job/150785193554)
  and the independent experiment below. The six remaining hashes come from the historical receipt.

The Haswell receipt uses scope `ci-haswell-cpu` and records the complete expected set.
It cannot certify the historical replay. Run `--recorded` on the reference CPU for release qualification.
A mismatch fails its selected comparison. Do not retry with a different reference.

If a recorded product differs, inspect these fields before rerunning.

* `shared_runtime.recorded_profile` gives the model, missing flags and requested core.
* `shared_runtime.openblas_wheel_sha256` identifies the bundled OpenBLAS libraries.
* Each side's `measurements.*.openblas_cores` gives the dispatch names that OpenBLAS reported.

The unrecorded comparison and
the production runtime retain automatic dispatch.

On 2026-12-13, changing just the single-threaded OpenBLAS core on an AMD
EPYC 9V74 reproduced the three differing hashes from
[main](https://github.com/LimeGS/sprezzatura/actions/runs/49021877350/job/150785193554)
and the corresponding [PR 13 hashes](https://github.com/LimeGS/sprezzatura/actions/runs/49002900203/job/150723729891).
The same hash change occurred on Python 3.12.16 and on Python 3.12.12
in six isolated processes (A, A1 and C under each dispatch). All used
the hash-locked NumPy 2.4.6
(OpenBLAS 0.3.31.188.0), SciPy 1.18.1 (OpenBLAS 0.3.31.dev) and
libigl 2.6.3. The table gives SHA-256 prefixes and absolute differences
in the fixtures' UV units.

| Product | Haswell | SkylakeX | Max and index | RMS | p99 |
|---|---|---|---|---|---|
| legacy.parameterize | 4186388e32f | 6b1ca4f2c2a | 1.558e-9 (27, 1) | 3.746e-10 | 1.308e-9 |
| matrix.lscm.patches | e4091a8a45e | 90cfdd1ee54 | 3.553e-15 (51, 0) | 7.777e-16 | 1.776e-15 |
| native_sheet.mean_value_map | 056305f5f6d | f5b3530a726 | 3.553e-15 (19, 1) | 4.754e-16 | 2.780e-15 |

The diagnostic isolated the three numerical paths with the same
`curved_strip` and `geometry` inputs, 32 faces per patch and the reviewed
digest encoding. It compared the LSQR result, the uniform and mean-value
disk solves, and each libigl UV, least-squares orientation and packed map.
All seven libigl patch outputs were byte-identical. The least-squares
directions differed in patches 2 and 4 (zero-based). The inputs, topology,
parent and source-face correspondence were identical. Both profiles
produced finite UVs with zero inverted or collapsed faces. The diagnostic
host lacked a readable memory cgroup, so this kernel comparison cannot
qualify the full replay.

For a controlled reproduction with the original memory admission checks,
use a clean full checkout on the compatible host described above, the
recording's Python and the locked science environment. First run the
required `--recorded` command. To compare the two dispatches independently
on the frozen A source, run this diagnostic from a separate clean checkout of
`d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2`. Start at its root.
It never updates a pin or issues a qualification receipt.

```sh
test "$(git rev-parse HEAD)" = d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2 || exit 1
"$SCIENCE_PYTHON" -I -B - <<'PY'
import hashlib, runpy
from types import SimpleNamespace
golden = SimpleNamespace(**runpy.run_path("tools/qualification/golden_cpu.py"))
profile = golden.replay_profile()
if profile["openblas_coretype"] != "SkylakeX":
    raise SystemExit("This experiment requires AVX-512 SKX")
identity = golden.identities()
reference = golden.recorded_products(identity)
verifier = golden.VERIFIER.read_bytes()
if hashlib.sha256(verifier).hexdigest() != golden.VERIFIER_SHA256:
    raise SystemExit("Verifier digest changed")
for core in ("Haswell", "SkylakeX"):
    products, metrics, _ = golden.probe(
        identity["baseline"], verifier, reference=golden.LOCK,
        profile={**profile, "openblas_coretype": core},
    )
    if products.keys() != reference.keys():
        raise SystemExit("Incomplete CPU probe")
    print(core, metrics, {k: v for k, v in products.items() if v != reference[k]})
PY
```

## Portable numerical comparison

Run the candidate in its installed science environment on the target CPU.
The default BLAS dispatch stays enabled. The CLI, Core, source locks,
verifier and historical receipt retain their original identity checks.
This mode records the actual platform and Python version. The release also
requires the independent Linux `--recorded` replay with all nine exact hashes.
AVX-512 is a property of that reference environment.

```sh
bash tools/qualification/golden_cpu.sh --test-portable
bash tools/qualification/golden_cpu.sh --portable --output "$RUNNER_TEMP/portable-cpu"
```

The unmodified verifier hashes all nine candidate products. A second
isolated process reconstructs five small UV maps and reads both saved charts.
Their digests must match the actual probe. For each of these six products,
substituting just the [reviewed UV array](../../tests/fixtures/oracle/uv-2.1.1.json)
must reproduce the original pinned SHA-256. This binds the masks, XYZ,
indices, source correspondence, shapes and array order included in each
product. The strip has a separately pinned face digest. Disk cutting must
preserve its identity mapping.

These curved strip, two-island and native chart fixtures require finite
FP64 UV, strictly positive signed triangle area and at most `1e-8` absolute
error per coordinate in fixture UV units, with zero relative tolerance.
The receipt gives the largest error and its vertex and axis per product.
`native._lscm`, `native._pieces` and `field.solve.chunks` still require
the exact digests. Any denied admission fails. `scope: portable-cpu` never
certifies the historical replay. Production convergence criteria and CUDA
bounds are unchanged. Recalibrate for other geometries before extending
this allowance.

The UV fixture was recovered from the 2.1.1 probe inputs with the locked
SkylakeX libraries. Each original full digest was verified before extracting
the coordinates. The two native chart arrays are concatenated in sorted
archive order. Their boundaries and face correspondence are checked by
re-encoding the original archive members. Never replace the UV fixture
from a failing run.

A diagnostic on one AMD EPYC machine exercised SkylakeX, Haswell,
Sandybridge, Nehalem and Katmai kernels. The largest measured coordinate
difference was 1.659e-9. An unfused centroid projection also changed the
patch map from 111 vertices to 105. Deterministic partitioning restores
the reviewed cuts. A changed topology still fails regardless of UV error.
These kernel diagnostics cover neither separate physical CPU models nor ARM.

## Hosted evidence

Use `bash tools/qualification/golden_cpu.sh --test-dependencies` to replay
the installed dependency and adapter tests with the historical CLI wheel.
The historical Linux job required nonempty
`golden-cpu/receipt.json`, `golden-cpu/dependencies.json` and
`prepared-mesh.json`. The job retained partial evidence after a failure,
including available restart, CT and CLI results. The
artifact name includes the tested commit and workflow attempt. Check
the graph digest in the golden receipt before using it. The mesh receipt
comes from the installed CLI and SDK handoff fixture. The notebook uses
a separate analytic ramp. Neither fixture provides physical CT evidence.

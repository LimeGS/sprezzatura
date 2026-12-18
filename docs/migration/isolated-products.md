# P02 isolated product installs

Run from a clean repository root on Linux. Use Python 3.12 and the build
tools from the [migration workflow](../../.github/workflows/migration.yml).
Reuse the complete output directory of `make test-packages` if
already built for this revision. For a new build, choose an unused output path.

```sh
out="$(mktemp -d)/distributions"
make test-packages PYTHON=python OUT="$out"
PYTHON=python bash tools/qualification/isolated_products.sh "$out"
```

The default build exports only the SDK and Studio wheels from HEAD.
It does not require the historical Core Git objects.
The complete build writes `packages.json`, the native package under `native/`,
the SDK wheel list `science.txt`, the SDK and Studio wheel list `control.txt` and the frozen
`studio-reference-B/` files. The lists contain relative wheel paths with
SHA-256 pins. Resolve them from the distribution directory. They omit external
dependencies. A `bash tools/packaging/packages.sh --component` build omits the lists and
reference directory.

For a scientific comparison, use a full clone and a separate destination:

```sh
ref="$(mktemp -d)/comparison"
make reference-packages PYTHON=python OUT="$ref"
PYTHON=python bash tools/qualification/isolated_products.sh --with-reference "$ref"
```

Only this build adds the Core wheel and source distribution from
[pinned Git history](../../components/README.md). It also writes
`reference.txt` with the Core and SDK wheel hashes. The default installation
lists stay unchanged. The reference build leaves the checkout untouched.

The verifier checks each
wheel against its recorded tree, SHA-256, size and tracked file inventory. It
installs each selected product in a separate temporary environment
outside the checkout. The installs use the build interpreter's pip with no
package index, dependencies or cache. The temporary environments are removed
even on failure.

Each isolated interpreter verifies the installed distribution and version,
module origins and bytes, packaged resources and console launchers. A successful run
prints one JSON receipt with all selected results. Any missing product, stale
tree, installation failure or mismatch stops the command with a nonzero exit.

This check expects trusted local build artifacts. It does not execute console
scripts, resolve runtime dependencies or qualify the candidate demo, GPU or
release. Keep the [qualification campaign](qualification.md) separate.

## Scope of the measurements

The receipt identifies the candidate, platform, Python and pip versions.
Each wheel gets one exploratory sample from its own empty environment.
The run uses local artifacts. It supplies no network, resolver, warm-cache
or paired baseline measurements and cannot establish a speedup.

| Field | Measurement |
|---|---|
| `wheel_bytes` | Compressed wheel file size on disk |
| `installed_bytes` | Logical file sizes from the installed RECORD, including metadata and launchers, excluding the interpreter and environment bootstrap |
| `install_s` | Elapsed time from starting pip to its successful exit, excluding environment creation and verification |
| `metadata_startup_s` | Time from launching isolated Python through its first installed distribution version lookup |
| `metadata_peak_rss_bytes` | Process high-water RSS at that lookup, before loading the verification script |
| `dependencies.declared_requires_dist` | Installed wheel requirements including extras and environment markers |

The two installed dependency lists are empty only because the verifier
requires exactly one distribution, the product itself. A normal runtime
installation can have many direct and transitive dependencies. No product
module runs during the metadata measurement. Measure actual import and
command latency in a fully provisioned profile.

## Hosted CPU dependency cache

The separate installed-science job fingerprints the CPU lock, build
constraints and [installation script](../../tools/ci/locked_cpu.sh) together
with Python and its ABI, the compiler versions and target, native package
versions and build flags. The script pins uv and disables CUDA in the CT
reader. Unrelated workflow edits leave this key unchanged.

An exact cache hit still runs the hash-locked sync into a new environment.
On a miss the workflow saves the external uv cache before building any
candidate wheel. The candidate and pytest install use a separate cache.
There is no fallback key. Cache availability depends on GitHub's branch
scope and retention. Compare restore status and install durations on
matching runs on the same runner before attributing a speedup to this change.

# Private GPU checks

For the current engine, start with the
[single-GPU smoke test](../tutorials/native-gpu.md) and review the
[qualification scope](qualification.md#current-gpu-checks).
Keep the [historical CLI replay](#remaining-cpu-checks-on-a-host-with-memory-accounting)
in a separate CPU environment.

## Prerequisites

1. Obtain `REVIEWED_SHA` independently from the review. Use the full lowercase 40-digit commit hash.
2. Check out that commit in a clean, full clone on a trusted, disposable Linux x86-64 host.
3. Provide a readable memory controller, Bash, Git, GNU Make, coreutils and CMake 3.20 or later.
4. Install OpenSSL 3 development files, a C++20 compiler and a compatible CUDA toolkit with `nvcc`.
5. Reserve physical GPUs 0 and 1 for the full run. Expose them to CUDA and
   `nvidia-smi`. Export `SPREZZATURA_GPU_AUTHORIZATION="$REVIEWED_SHA:0,1"`
   after reservation. For `--single`, reserve GPU 0 and export
   `SPREZZATURA_GPU_AUTHORIZATION="$REVIEWED_SHA:0"`.

For cu128, the [preparation script](#fresh-cu128-host) builds the science environment.
For manual provisioning, use a dedicated Python 3.12 virtual environment
outside the checkout. Install the reference Core and SDK wheels from the reviewed commit.
Include the CLI test stack, CUDA-enabled PyTorch with device UUIDs, Triton
and cuDSS. Match the CUDA version that PyTorch reports, independently of
the host driver version.

* For CUDA 12.8 use both [CLI](../../tools/ci/locks/cli-cu128.txt) and
  [SLIM](../../tools/ci/locks/slim-cu128.txt) locks with hash checking.
  The launcher checks the GPU package versions
  from both files, including PyTorch, torchvision and Triton.
* For CUDA 12.9 use the [SLIM pins](../../tools/ci/locks/slim-cu129.toml). Do not overlay them on cu128.

Other PyTorch CUDA runtimes fail preflight. Keep the historical launcher
(`/opt/vc3d/AppRun`) off the host. The [qualification launcher](../../tools/ci/qualify_gpu.sh)
checks the installed payload and CUDA package versions. It does not install
software, provision a runner or change device visibility.

## Fresh cu128 host

Use an Ubuntu 24.04 CUDA 12.8 development image with a compatible driver.
Install [the Ubuntu development packages](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/tools/ubuntu-packages.txt),
`libssl-dev`, `ca-certificates` and `uv`. The runtime wheels alone do not
provide the full CUDA compiler. Keep a writable, executable temporary
directory available for the direct cuDSS probe. If the default mount forbids
execution, set `TMPDIR` to an executable location.
Ensure the process can read its cgroup memory limits, usage and CPU quota.
Provide at least one worker slot beyond the parent thread. Keep more than
the 8 GiB default reserve free on the temporary output filesystem, in
addition to space for the worktree, environments, data and build products.
Two matching physical cards, such as two L4s or two A100s, are recommended
for the exact cross-device comparisons. MIG slices cannot establish two
independent physical devices.

Set `WORK` to a new absolute directory outside the checkout under an existing private parent.
Use a canonical path without symlinks. For launcher paths, use only ASCII letters,
digits, underscores, dots, slashes, plus signs and hyphens.
Run from the repository root. Stop on the first failure.

```bash
bash tools/ci/prepare_gpu.sh "$REVIEWED_SHA" "$WORK"
export SCIENCE_PYTHON="$WORK/science/bin/python"
export OUT="$WORK/results"
bash tools/ci/qualify_gpu.sh "$REVIEWED_SHA"
```

Preparation checks the toolchain and memory controller before syncing
both hashed cu128 locks. It builds the reference Core and SDK wheels in
isolation, installs them offline into the new science environment and
checks the installed files. The two upstream archive dependencies require
GitHub access for a cold install. The standalone CLI application installer
pins its historical Core. Avoid running that installer over this environment.
The separate Lasagna inference environment is outside the fixture campaign.
Preparation alone produces no hardware qualification.

For one visible device, replace the last command with the following command.
Use a fresh `OUT`. This runs only `test-cuda`. It cannot qualify the two-device
case. The default launcher still requires both campaigns.

```bash
bash tools/ci/qualify_gpu.sh "$REVIEWED_SHA" --single
```

The launcher verifies the installed files, CUDA pins, device availability
and memory controller. For two devices it matches distinct physical UUIDs
using `nvidia-smi`. It derives `CUDAARCHS` from visible capabilities unless
the operator supplies it. It rejects checkout changes during the run.

## Remaining CPU checks on a host with memory accounting

For the historical CLI and SDK sheet export, use a separate clean checkout
of `d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2` with the memory controllers
mounted. Install its CPU wheels and pytest in an isolated environment.
Set `CPU_PYTHON` to its absolute interpreter path and `WORK` to a private
directory with unused output paths.

1. In that checkout, follow the [archived CPU procedure](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/docs/migration/gpu-runner.md#remaining-cpu-checks-on-a-host-with-memory-accounting)
   through the pytest invocation. Keep the CPU environment active for steps 2 and 3.
2. Set `RUNNER_TEMP="$WORK"` and export it. Run the [archived CI report check](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/.github/workflows/migration.yml#L428-L439)
   from that checkout's root in place of the guide's inline JUnit check.
   Require all 242 tests to pass with no skips.
3. Run the archived guide's SDK test with `--sheets`.
4. Return to the current checkout for the [portable comparison](golden-cpu.md#portable-numerical-comparison):

```bash
SCIENCE_PYTHON="${CPU_PYTHON:?Set the installed CPU interpreter}" \
  bash tools/qualification/golden_cpu.sh --portable --output "$WORK/portable"
```

## Historical solver checks

The `cuda-notebook` job runs the integrated notebook on analytical CT,
AFV and phase inputs. It checks the native CUDA field kernel and the digest
of the library built for this run. The SDK then exports a turn with resident
FP64 SLIM, checks the TIFXYZ product and resumes the export.
It compares per-turn receipt hashes in the same workspace. The published notebook
export remains a separate case in `cuda-cli`.

`test-cuda` includes the production CuPy SLIM checks and a separate
[iterative C++ cuDSS comparison](slim-direct.md). The latter builds a
temporary library against the installed CUDA 12 headers and libraries.
It checks a single step against an independent dense oracle and compares
CuPy with C++ on seven cases up to 18,432 faces. Inspect the energy histories,
UV errors, repeatability, memory samples and transfer counts in
`cuda-cudss-direct.log`. Production selection and full-sheet performance
qualification remain separate. The field checks also cover FP32 Jacobi
and the FP64 residual. Use two visible devices for the multi-GPU comparison.

## Before merge

Use a clean detached checkout of the reviewed branch commit on an authorized
GPU host. Obtain `REVIEWED_SHA` independently from the review. Set
`SCIENCE_PYTHON` to the absolute venv interpreter and `OUT` to a new absolute
directory outside the checkout with an existing private parent. Use paths
without spaces. No Actions runner is needed.

```bash
export SCIENCE_PYTHON OUT
bash tools/ci/qualify_gpu.sh "$REVIEWED_SHA"
```

## After merge

The repository owner must restrict the isolated `gpu-1` runner to trusted
workflows on main. Keep production credentials and data off the runner. Its
service environment must provide `SCIENCE_PYTHON` for the exact main revision.
Complete the [host setup and preflight](ci-runner.md) before enabling the full suites.
Use the `gpu-1` and `sprezzatura-ci` labels and set the repository variable
`SPREZZATURA_CI_READY` to `true` only after setup.

From Actions, select **Private GPU qualification**, choose `main` and enter
the full reviewed main SHA. The [workflow](../../.github/workflows/gpu-qualification.yml)
runs only on manual dispatch for private `LimeGS/sprezzatura` on `main` at
the matching revision. The job has a 120-minute timeout. A skipped job is unqualified.

Leave `multi_gpu` clear to run only `test-cuda` on GPU 0. This leaves GPU 1
available to the retrieval service. For both campaigns, reserve both cards
and pause other clients before you select `multi_gpu`. The
[dispatch script](../../tools/ci/ci_gpu.sh) checks each selected card with
`nvidia-smi`. It requires a physical UUID, zero utilization and no compute
clients. It sets `CUDA_VISIBLE_DEVICES` by UUID for the launcher only.
The check cannot prevent another process from starting later.
A single-device pass leaves the multi-GPU check open.
The native and extended profiles also run the [cell row check](../ref/field-cuda.md#cell-rows)
on the first selected card and keep `cell-rows.jsonl`.

For full qualification, review both [campaigns](qualification.md#hardware-and-services). Require a
passing job, two matching candidate SHAs, valid `SHA256` files and both
`result.json` statuses equal to `PASS`. The private artifact keeps these
receipts and selected measurements. Failed checks can yield partial evidence.
Raw CLI logs, test directories and CT inputs stay on the host. A passing
fixture campaign still requires separate [real crop and CT reconstruction
evidence](slim.md#replay-frozen-scroll-crops-without-the-historical-executable).

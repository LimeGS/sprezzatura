# Private GPU checks

Use a trusted, disposable Linux x86-64 host with two visible CUDA devices,
a readable memory controller, Bash, Git, GNU Make, coreutils, CMake 3.20 or
later, OpenSSL 3 development files, a C++20 compiler, a compatible CUDA
toolkit with nvcc and
`nvidia-smi` access to both physical GPUs. Provide a
dedicated Python 3.12 virtual environment outside the checkout. Install the
Core, CLI and SDK wheels built from the reviewed commit, the CLI test stack,
CUDA-enabled PyTorch with device UUIDs, Triton and cuDSS. Match the CUDA
version reported by PyTorch, independently of the host driver version.

* For CUDA 12.8 use both [CLI](../../components/cli/docker/cli-cu128.txt) and
  [SLIM](../../components/cli/docker/slim-cu128.txt) locks with hash checking,
  as in the CLI runtime installer. The launcher checks the GPU package versions
  from both files, including PyTorch, torchvision and Triton.
* For CUDA 12.9 use the exact CLI `cuda-slim` extra. Do not overlay it on cu128.

Other PyTorch runtimes fail preflight. Keep the historical launcher off the host. The launcher
checks the installed payload and CUDA package versions. It does not install
software, provision a runner or change device visibility.

## Fresh cu128 host

Use an Ubuntu 24.04 CUDA 12.8 development image with a compatible driver.
Install [the Ubuntu development packages](../../components/cli/tools/ubuntu-packages.txt),
`libssl-dev`, `ca-certificates` and `uv`. The runtime wheels alone do not
provide the full CUDA compiler. Keep a writable, executable temporary
directory available for the direct cuDSS probe. Set `TMPDIR` if needed.
Ensure the process can read its cgroup memory limits, usage and CPU quota.
Provide at least one worker slot beyond the parent thread. Keep more than
the 8 GiB default reserve free on the temporary output filesystem, in
addition to space for the worktree, environments, data and build products.
Two matching physical cards, such as two L4s or two A100s, are recommended
for the exact cross-device comparisons. MIG slices cannot establish two
independent physical devices.

Use a full clone at the reviewed revision. Set `WORK` to a new absolute
directory with an existing parent outside the checkout. Use a canonical
path without spaces. Run the following from the repository root.

```bash
bash tools/prepare_gpu.sh "$REVIEWED_SHA" "$WORK"
export SCIENCE_PYTHON="$WORK/science/bin/python"
export OUT="$WORK/results"
bash tools/qualify_gpu.sh "$REVIEWED_SHA"
```

Preparation checks the toolchain and memory controller before syncing
both hashed cu128 locks. It builds the local Core, CLI and SDK wheels in
isolation, installs them offline into the new science environment and
checks the installed files. The two upstream archive dependencies require
GitHub access for a cold install. The standalone CLI application installer
pins its historical Core. Avoid running that installer over this environment.
The separate Lasagna inference environment is outside the fixture campaign.
Preparation alone produces no hardware qualification.

For a single visible device, use the following **instead of** the last
command with a fresh `OUT`. This runs only `test-cuda`. It cannot qualify
the two-device case. The default launcher still requires both campaigns.

```bash
bash tools/qualify_gpu.sh "$REVIEWED_SHA" --single
```

The launcher verifies the installed files, CUDA pins, device availability
and memory controller. For two devices it matches distinct physical UUIDs
using `nvidia-smi`. It derives `CUDAARCHS` from visible capabilities unless
the operator supplies it. It rejects checkout changes during the run.

## Remaining CPU checks on a host with memory accounting

Repeat the installed 242-case CLI replay, the SDK sheet export and the
portable comparison with the actual controllers mounted. Use fresh output
directories and an isolated CPU installation of the same revision for
CPU-only evidence. Keep the GPU runtime separate for the hardware jobs.
The full CPU and release campaigns have additional gates.

```bash
(
  set -eu
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  cmake -S . -B "$WORK/cpu" -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF
  cmake --build "$WORK/cpu" --target wf_solver --parallel 2
  export WF_SOLVER_LIBRARY="$WORK/cpu/libwf_solver.so"
  export PATH="$(dirname "$SCIENCE_PYTHON"):$PATH"
  (
    cd components/cli
    "$SCIENCE_PYTHON" -I -m pytest -q -o pythonpath= --tb=short \
      @../../tests/cli-regressions.txt \
      tests/test_native_cli.py::test_new_cli_defaults_native_and_records_requested_controls \
      tests/test_native_cli.py::test_run_and_plan_resolve_flattening_only_at_new_cli_boundary \
      tests/test_field_cpu.py::test_pool_admission_reserves_parent_threads_and_memory \
      --junitxml="$WORK/cli-replay.xml"
  )
  "$SCIENCE_PYTHON" -I tests/scientific_sdk.py --sheets
  "$SCIENCE_PYTHON" -I tools/golden_cpu.py --portable --output "$WORK/portable"
)
```

## Solver checks

The `cuda-notebook` job runs the integrated notebook on analytical CT,
AFV and phase inputs. It checks the native CUDA field kernel and the digest
of the library built for this run. The SDK then exports a turn with resident
FP64 SLIM, checks the TIFXYZ product and resumes the export. It compares per-turn receipt hashes in the same workspace. The published notebook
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
bash tools/qualify_gpu.sh "$REVIEWED_SHA"
```

## After merge

The repository owner must restrict the isolated `gpu-1` runner to trusted
workflows on main. Keep production credentials and data off the runner. Its
service environment must provide `SCIENCE_PYTHON` for the exact main revision.
From Actions, select **Private GPU qualification**, choose `main` and enter
the full reviewed main SHA. The workflow runs only on manual dispatch for
that private repository and matching revision. A skipped job is unqualified.

Review both [campaigns](qualification.md#hardware-and-services). Require a
passing job, two matching candidate SHAs, valid `SHA256` files and both
`result.json` statuses equal to `PASS`. The private artifact keeps these
receipts and selected measurements. Failed checks can yield partial evidence.
Raw CLI logs, test directories and CT inputs stay on the host. A passing
fixture campaign still requires separate [real crop and CT reconstruction
evidence](slim.md#replay-frozen-scroll-crops-without-the-historical-executable).

# Private GPU checks

Use a trusted, disposable Linux x86-64 host with two visible CUDA devices,
a readable memory controller, Bash, Git, GNU Make, coreutils, CMake, a C++20
compiler, a compatible CUDA toolkit with nvcc and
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

## Solver checks

`test-cuda` includes the production CuPy SLIM checks and a separate
`cuda-cudss-direct` comparison. The latter compiles a temporary C++20
probe against the installed CUDA 12 headers and libraries. For a two-face
mesh it compares a single direct cuDSS step with the locked CuPy path and
an independent dense reference. Inspect matrix, RHS, UV and energy errors
in the log. Passing this experiment does not switch the production backend
or qualify full-sheet performance. The field checks also cover FP32 Jacobi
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

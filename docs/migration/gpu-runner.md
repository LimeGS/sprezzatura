# Private GPU checks

Use a trusted, disposable Linux x86-64 host with two visible CUDA devices,
a readable memory controller, Bash, Git, GNU Make, coreutils and
`nvidia-smi` access to both physical GPUs. Provide a
dedicated Python 3.12 virtual environment outside the checkout. Install the
Core, CLI and SDK wheels built from the reviewed commit, the CLI test stack,
CUDA-enabled PyTorch with device UUIDs, Triton and the CLI's exact `cuda-slim` extra
including cuDSS. Keep the historical launcher off the host. The launcher
checks the installed payload and CUDA package versions. It does not install
software, provision a runner or change device visibility.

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

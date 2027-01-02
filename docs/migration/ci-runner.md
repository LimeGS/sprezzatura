# Set up the self-hosted GPU runner

CPU CI, Lean proofs, and GitHub Pages run on GitHub-hosted `ubuntu-latest` runners.
Use one self-hosted repository runner named `gpu-1` on Debian 13 x86-64 only for maintainer-dispatched GPU qualification and preflight checks.
Keep CI disabled during setup. Give the runner its default labels and add
`gpu-1` and `sprezzatura-ci` in [runner settings](https://github.com/LimeGS/sprezzatura/settings/actions/runners).
Assign this label combination to one runner only. A runner name does not add a label.

Use a dedicated `github-runner` account. Keep it out of the `sudo` and `docker`
groups. Deny access to the system Docker socket, RAG data and production credentials.
Limit repository write access to trusted maintainers. A writer can change a workflow.
A label or a workflow condition cannot prevent this. Disable fork workflows on this host.

## Check the host

Run the administration commands as root, outside Actions.
Check free space **before** you start the service.

```bash
id github-runner
df -h /home/github-runner/actions-runner /tmp
stat -fc %T /sys/fs/cgroup
```

Expect `cgroup2fs`. Leave more than 30 GiB free. Each job checks for at least
30 GiB on both the checkout and runner temporary filesystems after checkout.
Allow extra space for persistent tools, Docker layers, and the next job.
This check does not reserve disk space. Monitor usage between runs.

Install host libraries for the native build, Python bootstrap, and Chromium.
Use the project's locked Playwright version to check browser dependencies
if the browser fails to start. The workflow installs Chromium as the runner user.

```bash
apt-get update
apt-get install --no-install-recommends \
  ca-certificates curl git zip unzip xz-utils zstd build-essential cmake ninja-build \
  jq ruby pkg-config python3 python3-venv libssl-dev libicu-dev libxml2-dev zlib1g-dev liblapack3 libblosc-dev \
  libzstd-dev liblz4-dev libsqlite3-dev libcurl4-openssl-dev nlohmann-json3-dev libboost-dev \
  libtiff-dev libpng-dev libjpeg-dev liblapack-dev liblapacke-dev libminizip-dev libseccomp2 \
  uidmap dbus-user-session slirp4netns \
  libasound2t64 libatk-bridge2.0-0t64 libatk1.0-0t64 libatspi2.0-0t64 \
  libcairo2 libcups2t64 libdbus-1-3 libdrm2 libgbm1 libglib2.0-0t64 \
  libnspr4 libnss3 libpango-1.0-0 libx11-6 libxcb1 libxcomposite1 \
  libxdamage1 libxext6 libxfixes3 libxkbcommon0 libxrandr2 libxshmfence1 \
  fonts-liberation fonts-noto-color-emoji doxygen
```

Only the [GPU workflow](gpu-runner.md) needs `nvidia-smi`, CUDA and a prepared
science environment. Keep the RAG service under a different account.

## Limit the runner and its containers together

Use [the GitHub runner service](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/configure-the-application)
for the registered account. Stop the interactive listener before installation.
On a fresh, verified installation only, run `./svc.sh install github-runner`
from `/home/github-runner/actions-runner` if the service is absent.
Never run a script from the runner account as root after it has processed jobs.

```bash
systemctl list-unit-files 'actions.runner.*.service'
```

Set `unit` to the exact service name from the list. Check that the unit runs as
`github-runner`. Apply the [resource limits](https://www.freedesktop.org/software/systemd/man/latest/systemd.resource-control.html)
to the entire account. The runner, the Docker daemon and container processes
share four CPUs of execution time and 8 GiB of RAM. They cannot use swap.

```bash
set -eu
unit=actions.runner.LimeGS-sprezzatura.gpu-1.service
test "$(systemctl show "$unit" -p User --value)" = github-runner
systemctl stop "$unit"
uid=$(id -u github-runner)
slice="user-${uid}.slice"
loginctl enable-linger github-runner
systemctl start "user@${uid}.service"
systemctl set-property "$slice" CPUQuota=400% MemoryMax=8G MemorySwapMax=0
install -d -m 0755 "/etc/systemd/system/$unit.d"
printf '[Service]\nSlice=%s\n' "$slice" > "/etc/systemd/system/$unit.d/ci-limits.conf"
systemctl daemon-reload
systemctl show "$slice" -p CPUQuotaPerSecUSec -p MemoryMax -p MemorySwapMax
```

Expect `4s`, `8589934592` and `0`. The limits persist across reboots.

## Prepare rootless Docker

The bare runtime and PostgreSQL restore checks require Docker.
Follow [Docker's rootless installation instructions](https://docs.docker.com/engine/security/rootless/).
Install the Docker CLI, rootless extras and daemon binaries, Buildx and Compose v2.
Make the CLI and both plugins available system-wide. The restore test uses a fresh
home directory. Do not change an existing system daemon or expose its socket.
Check for at least 65,536 non-overlapping subordinate IDs for the runner in
each file. Assign unused ranges if the entries are absent.

```bash
grep '^github-runner:' /etc/subuid /etc/subgid
```

Run the following in a **login session as github-runner**. Use the setup command
only on first installation. Use the user service inside the limited account.

```bash
dockerd-rootless-setuptool.sh install
systemctl --user enable --now docker.service
export DOCKER_HOST="unix:///run/user/$(id -u)/docker.sock"
docker info --format '{{json .SecurityOptions}}'
docker compose version
docker buildx version
```

Expect `name=rootless`. The [runner check](../../tools/ci/ci_runner.sh) verifies
the socket owner's UID and cgroup. It selects this socket for the job,
including the Studio restore test. In the bare runtime, Docker
[maps container UID 0](https://docs.docker.com/engine/security/rootless/uid-gid-mapping/)
to the unprivileged host account so it can write to the test directory.

Start the runner as root through systemd. Reuse the verified unit name.
Check that both services appear under the same user slice.

```bash
systemctl enable --now "$unit"
systemctl show "$unit" -p User -p Slice -p ActiveState
systemd-cgls --unit "$slice"
```

## Test the setup and enable CI

The repository variable `SPREZZATURA_CI_READY` gates only manual GPU runs in
[GPU qualification](../../.github/workflows/gpu-qualification.yml).
Leave `SPREZZATURA_CI_READY` unset during setup.
A skipped job supplies no evidence.
The manual `preflight` job in `migration.yml` can run before you set the variable.

1. Check [registered runners](https://github.com/LimeGS/sprezzatura/settings/actions/runners).
   Confirm that the service is idle and that the labels match. Remove unexpected registrations.
2. On a trusted administrator machine, start the preflight on `main`.
   Alternatively, open [Migration checks](https://github.com/LimeGS/sprezzatura/actions/workflows/migration.yml).
   Select **Run workflow**, **main**, then **preflight**.

   ```bash
   gh workflow run migration.yml -R LimeGS/sprezzatura --ref main -f target=preflight
   ```

3. Inspect the **preflight** job. Require a pass for the host checks, Python installation,
   package fingerprint, Compose version and CPU profile report.
   Review the CPU flags before you interpret a recorded comparison.
4. Enable manual GPU qualification runs in [repository variables](https://github.com/LimeGS/sprezzatura/settings/variables/actions).
   Setting `SPREZZATURA_CI_READY` to `true` enables only `gpu-qualification.yml` on `gpu-1`.
   It does not gate automatic Linux suites in `migration.yml`.
   Optionally start a manual Linux suite and proof run on `ubuntu-latest`.

   ```bash
   gh variable set SPREZZATURA_CI_READY -R LimeGS/sprezzatura --body true
   gh workflow run migration.yml -R LimeGS/sprezzatura --ref main -f target=linux
   gh workflow run lean-pilot.yml -R LimeGS/sprezzatura --ref main
   ```

5. Check the [job logs](https://github.com/LimeGS/sprezzatura/actions) for the same commit.
   Require all five Linux jobs (`cpp`, `native-sanitizers`, `pilot`, `studio-web`, `installed-science`)
   on `ubuntu-latest` with Python 3.12 only, plus `proofs-and-bridges` from `lean-pilot.yml`, to pass.
   Investigate an out-of-memory stop under the configured limit. Keep the acceptance criteria intact.

## Operation

The [fast checks](../../.github/workflows/ci-fast.yml) run on GitHub-hosted `ubuntu-latest` runners
for every pull request (from repository branches and from forks) and every push to `main`.
The fast workflow runs eight jobs (`plan`, `docs`, `native`, `workflow-cpp`, `python-lint`, `studio-web`, `studio-backend`, `fast`)
with job timeouts up to 30 minutes.
A pull request from a fork never reaches the self-hosted `gpu-1` runner.
The persistent `gpu-1` runner must never execute untrusted pull request code.
The `native` job tests the Release solver, CT sampler and CPU inference and reuses the solver for the rational oracle.
The Linux `installed-science` job in `migration.yml` runs the full Release suite on `ubuntu-latest`,
with the workflow CLI, SDK, extracted packages and parser regressions.
The five Linux suites in `migration.yml` (Studio, instrumented builds, packaging and installed science)
start nightly on `main` at 06:00 UTC on `ubuntu-latest` with Python 3.12 only.
Lean (`proofs-and-bridges` in `lean-pilot.yml`) starts at 06:30 UTC on `ubuntu-latest`.
Both long workflows also accept manual dispatch.
Keep write access restricted to trusted maintainers. Check repository policy before you add contributors.

Automatic CPU suites (`ci-fast.yml`, the five Linux jobs in `migration.yml`, and `lean-pilot.yml`)
run on GitHub-hosted `ubuntu-latest` runners.
The self-hosted `gpu-1` runner executes only manual `preflight` jobs from `migration.yml`
and manual `hardware` jobs from `gpu-qualification.yml`.
The single `gpu-1` service runs one job at a time across those manual queues.
Builds use up to four workers. CPU jobs hide CUDA devices.
Fast CI sets `SPREZZATURA_PARALLEL_CHECKS=1` to run four groups of independent
checks after compilation. The pilot records results in plan order through the
first failure. Local checks run serially by default.
The [manual GPU procedure](gpu-runner.md) selects idle GPU 0 by default.
Reserve a maintenance window before you request both GPUs. The CI checks do not stop RAG.
Device visibility controls cooperative software. It does not isolate workloads from a hostile process.

For Apple Silicon, provision a separate private Mac with `self-hosted`, `macOS`,
`ARM64` and `sprezzatura-ci` labels, CMake and Homebrew OpenSSL 3.
Set `SPREZZATURA_MACOS_READY` to `true` only for that runner.
Select **macos** in **Migration checks** on `main`. Linux cannot validate the macOS SDK.

To suspend manual GPU qualification runs in `gpu-qualification.yml`, set `SPREZZATURA_CI_READY` to `false`.
Cancel queued runs separately.
To pause automatic CPU suites on `ubuntu-latest`, cancel runs or disable the workflow in GitHub Actions.
Wait for any active `gpu-1` job to finish before you stop the service.
The manual `preflight` job remains available while the service runs.
Stop the service to block all work on `gpu-1`.

## Native field replay

Use **GPU qualification** on main. Enter the full current commit ID.
Select **native** to test the C++ solver on gpu-1. Reserve GPU 0. To test two
cards, reserve both cards and enable **multi_gpu**. Release the cards after the run.
The job refuses to run if it finds a compute client on a selected card.

This profile needs nvcc with SM 75 support. It builds the libraries from the
reviewed commit. Each precision uses two independent 32 × 24 × 16 blocks.
The test checks the six faces, a fresh residual, the analytic field and CPU
agreement. It compares three repeats byte for byte. With two cards it
also compares device hashes and solves the blocks concurrently.
The same job runs three Schwarz sweeps, checks CPU agreement and reopens
the checkpoint. With two GPUs it compares the parallel result to the
single-card result. The receipts include warm timings, hardware samples at 100 ms intervals
and field hashes. Samples can miss short memory peaks. Compare timings
only for these blocks. Use the default **science** profile for the installed
campaign. A native pass cannot qualify Triton, cuDSS or a full scroll.

The native profile also solves a manufactured 209,475-node field to
convergence. The test compares the sweep trajectory, the final field
and the residual with the CPU reference. It reports elapsed times
separately from the small block measurements.

## Extended GPU checks

Select **extended** with the same revision and reservation. Use **multi_gpu**
to include the two-card tests. This profile runs all native checks first.
It also runs the demo, a [real CT crop](../tutorials/native-real-crop.md), the CUDA
field oracle, cuDSS flattening and Triton kernels. With both cards, it
checks that a checkpoint rejects a change in device order and tests the
multi-device SDK. The crop uses a fixed number of sweeps for the split
case. Only the single-window case must reach convergence.

Allow public HTTPS downloads for the pinned crop and test wheels. The job
creates a Python 3.12 environment outside the checkout. The test harness
selects the CUDA 12.8 wheels and their hashes from the imported CLI locks.
The standalone C++ package does not include these dependencies.
Check the job conclusion and the individual results in the private receipts.
`NATIVE_FIELD_PASS` applies only to the first part of this profile.

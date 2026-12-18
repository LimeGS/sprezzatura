# Local Studio worker image

Build the CPU worker from the same committed revision as the API. Stage only tracked CMake, engine, worker and Dockerfile inputs. Staging checks the SDK wheel against its tree and pin. If supplied a comparison bundle, staging also checks the reference but excludes it from the build context. The C++ worker image contains no Python wheel.

```sh
make test-packages OUT=/tmp/sprezzatura-dist
bash tools/packaging/build_image.sh /tmp/sprezzatura-dist --stage-only /tmp/sprezzatura-context
bash tools/packaging/build_image.sh /tmp/sprezzatura-dist --variant cpu
```

Each output directory must be new. Staging returns `NOT_RUN`. The local build checks the executable digest against the builder output using the inspected image ID, with networking disabled. It does not push an image. Production still needs independent image provenance and qualification of the actual deployment.

Staging uses Bash, Git, jq, GNU command-line tools and `unzip` on Linux.
The [wheel check](../../tools/packaging/wheel_record.sh) compares the indexed
digest, distribution metadata and source files with the committed project.
Use the default distribution to stage without Core history. A comparison
distribution requires the [archived Core tree](../../components/README.md)
and a matching `reference.txt`. Keep `science.txt` limited to the SDK.

The builder runs the staged [shell verifier](../../deploy/native/verify_native.sh)
in the read-only worker. It compares the measured SHA-256 with the separate
`engine.sha256` receipt before running `sprezzatura --help`.

For the combined stack, follow [Studio](../../studio/README.md). The API and worker share the same binary digest and a directory owned by UID 10001. Use a private filesystem and retain the compatible worker image with each backup.

For the independent native package, see the [standalone CPU container](../guides/operations/native-package.md#standalone-cpu-container).

For host-side Studio mesh extraction from a chunked checkpoint, build
`wf_solver` beside `sprezzatura-mesh`. The local launcher sets
`WF_SOLVER_LIBRARY` to that build. If you launch the adapter directly, set
the variable to the absolute path of the matching host library.

## Verify a separate SDK image

Staging writes the wheel, pins and two verification scripts under `candidate/`,
outside the worker build context `src/`. `science.json` records both script
digests. Keep a trusted copy of the staged manifest for comparison.

The [SDK build fragment](../../deploy/native/build.Dockerfile) uses the staging
directory as its build context. Supply a Linux toolchain, `uv`, the Python
3.12 environment `/opt/winding-field` and `TORCH_VARIANT=cpu`. The fragment
installs the pinned SDK offline. It runs the [SDK check](../../python/sprezzatura/verify_runtime.py)
with isolated Python. The worker build does not run this fragment.

Before importing the SDK, the check compares the exact wheel name and hash in
`science.txt` with `science.json`. It verifies the script hashes, native files,
installed distribution and module origins. It rejects a shadowed package or
module. The CPU library probe uses two nodes. A separate three-node session
checks pause, restart, snapshot and agreement with the shared solver.
Compare the `PASS` receipt with the staged revision, native sources, wheel
digest and independently measured executable digest. The CUDA branch checks
library bytes without probing a device. Studio staging accepts only CPU.

## Build an integrated image

Build the native worker and control services together with `docker compose -f studio/docker-compose.yml build worker api preview`. The API image includes the digest of the worker built from the same source tree. The worker compares the executable digest before accepting each job.

## Capture the Studio contract

With the stack running, save the authenticated responses of `GET /v1/capabilities` and `GET /v1/operations` alongside the inspected image IDs and exact Git revision. Compare the binary SHA-256 to `sha256sum /usr/local/bin/sprezzatura` in the worker image. Keep those responses separate from the [historical capture](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/docs/migration/image.md#capture-the-studio-contract).

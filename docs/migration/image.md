# Local CLI image inputs

This procedure builds the integrated CLI image. It includes Python.
For the independent CPU image, use the [standalone C++ container](../guides/operations/native-package.md#standalone-cpu-container).

## Build an integrated image

Run from a clean, committed monorepo with the reviewed component trees in
`provenance/import.json`. Use the Python 3.12 packaging environment from the
root README. Choose a fresh absolute output directory, or reuse the verified
packages directory from the same component trees. Docker Buildx must support
Bake and loading a Linux x86-64 image. The CUDA profile additionally requires
the NVIDIA Container Toolkit and a compatible driver for device tests.

```sh
make test-packages PYTHON=python OUT=/tmp/sprezzatura-dist
python tools/packaging/build_image.py /tmp/sprezzatura-dist --variant cpu
python tools/packaging/build_image.py /tmp/sprezzatura-dist --variant cuda
```

The tool stages a temporary build context using Git objects from HEAD.
It checks Core and CLI wheel bytes, trees and local dependency pins
before invoking Buildx. Installation of the two project wheels
runs offline with dependency resolution disabled. System dependencies and
locked third-party environments still need network access at build time.
The installed image checks all payload members except the generated RECORD.
The verifier runs again in a network-disabled container identified by its
local image ID. The tool prints a JSON receipt with `variant`, `revision`,
`tag` and `local_image_id`. Save the output for each variant.
Registry promotion requires its own manifest digest and release checks.
Preserve the exact images and both receipts for rollback.

## Inspect without a build

For a host-only inspection, add `--stage-only /tmp/sprezzatura-context`.
This creates a new directory and reports build status NOT_RUN. To inspect an
already installed pair in a private environment run the following command
with that environment's Python.

```sh
python -I components/cli/docker/verify-science.py /tmp/sprezzatura-context/candidate/science.json
```

## Run the hardware check

Set `CLI_IMAGE_ID` to `local_image_id` from the verified CUDA build.
Run on a private host with access to the allocated GPUs. The runtime
check executes real kernels and a SLIM solve. Complete the [mesh comparisons](slim.md)
before using this candidate for scientific production.

```sh
docker run --rm --gpus all --entrypoint python "$CLI_IMAGE_ID" /opt/runtime-provenance/docker/verify-runtime.py --variant cu128 --gpu
```

## Capture the Studio contract

The historical CLI pin in [core.json](https://github.com/LimeGS/sprezzatura/blob/d8d9c6ea6a7e15a05f27f9eacf7d810c8432cbb2/components/cli/provenance/core.json)
describes the standalone reference. The integrated runtime records its identity at
`/opt/runtime-provenance/science.json`. For local Studio development, use
the tag returned by the CUDA build, verify it resolves to the reported ID,
and capture the actual candidate image contract. The installed host tests
alone leave container and GPU qualification open.

1. Provision Studio dependencies and Compose settings in the [Studio runbook](../../studio/docs/RUNBOOK.md#contract-drift).
2. Set `STUDIO_PYTHON` to the absolute path of the isolated Studio interpreter.
3. Set `PACKAGES` to the absolute distribution directory used for the image.
4. Export `WINDING_FIELD_CLI_IMAGE` with the verified build tag or qualified registry digest.
5. For a native variant, export the [matching SDK_PROFILE](#including-the-prepared-cpu-engine).
6. Archive any previous `studio/deploy/candidate` directory as a unit before a fresh capture.
7. From the repository root, run the following commands.

```sh
make -C studio freeze-contract PY="$STUDIO_PYTHON" PACKAGES="$PACKAGES"
make -C studio contract-check runtime-check PY="$STUDIO_PYTHON" PACKAGES="$PACKAGES"
```

For an existing capture, run only the second command. Keep the lock,
snapshot, coverage, inventory and runtime resources together.
If a check reports drift, compare the image ID, wheel digests and source revision.
Never edit the snapshot by hand. Production requires a qualified registry digest.

## Local host installation

On Linux x86-64 with Python 3.12, uv and the OS prerequisites in
`components/cli/tools/ubuntu-packages.txt`, the monorepo launcher can consume
the same verified payload without Docker. It creates private environments for
the selected profile under `components/cli/.runtime/`. The dependency sync
requires network access. Select the variant explicitly for reproducibility.

```sh
WF_DISTRIBUTIONS=/tmp/sprezzatura-dist WF_VARIANT=cpu components/cli/tools/wf native-install
components/cli/tools/wf doctor
```

The installer checks both environments, verifies the installed wheel payloads
and probes Lasagna. Existing default Lasagna installations are checked in place.
If absent, the installer links the default path to the new environment. Keep
that target when cleaning up old runs. The launcher selects the new runtime
only after the doctor command succeeds. Keep a copy of the old
`components/cli/.wf-runtime` and named environment to roll back.

## Including the prepared CPU engine

Set `RUN` to an existing private directory outside the checkout with unused
paths for the four outputs. Use the [minimal SDK prerequisites](qualification.md#minimal-sdk-profile).
Build the SDK and both candidate contexts on the same clean revision.
Put the compiled `sprezzatura-native` on PATH. A change in revision requires
a new SDK receipt. Without `--stage-only` the command builds the image and
checks the immutable local image ID.

```sh
make test-profiles PYTHON=python OUT="$RUN/profiles"
make test-packages PYTHON=python OUT="$RUN/distributions"
python tools/packaging/build_image.py "$RUN/distributions" --variant cpu --native-profile "$RUN/profiles" --stage-only "$RUN/cpu"
python tools/packaging/build_image.py "$RUN/distributions" --variant cuda --native-profile "$RUN/profiles" --stage-only "$RUN/cuda"
```

The examples stage only. For execution, omit `--stage-only` and its path on each image command.
The optional build compiles the CPU engine with CMake and OpenSSL development
files from the Ubuntu snapshot. The image tool verifies the SDK wheel,
entry points and executable. The shared CPU library probe uses two nodes.
A separate offline session solves and resumes a three-node problem with
one anchor. The checker compares the result against the shared solver. The engine built inside
the image has its own hash. A CPU host rehearsal cannot certify the image.

Studio accepts the CUDA native tag suffix `-native` or a matching immutable
registry digest for capture. `SDK_PROFILE` defaults to a directory named
`profiles` next to `distributions`. The preview checks the captured variant,
SDK and engine identity again during the build. Preview availability does
not enable native prepared jobs. They require separate recovery validation.

Both native image variants build the CPU sampler alongside the solver.
Use the installed `/opt/winding-field/lib/libwf_ct.so` with the
[SDK sampler](../guides/surfaces/native-ct.md). The runtime checks both library files
against the digests recorded during image assembly. In the CUDA variant,
it also checks `libwf_cuda.so` without a hardware probe. Regenerate image
contracts from the new build before selecting it for Studio.

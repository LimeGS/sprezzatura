# Local CLI image inputs

Build from a clean, committed monorepo with the reviewed component trees in
`provenance/import.json`. Use the Python 3.12 packaging environment from the
root README. Choose a fresh absolute output directory, or reuse the verified
packages directory from the same component trees. Docker Buildx must support
Bake and loading a Linux x86-64 image. The CUDA profile additionally requires
the NVIDIA Container Toolkit and a compatible driver for device tests.

```sh
make test-packages OUT=/tmp/sprezzatura-dist
python tools/build_image.py /tmp/sprezzatura-dist --variant cpu
python tools/build_image.py /tmp/sprezzatura-dist --variant cuda
```

The tool stages a temporary build context using Git objects from HEAD, checks
the core and CLI wheel bytes and source trees, verifies the local dependency
and hash pins, then invokes Buildx. Installation of the two project wheels
runs offline with dependency resolution disabled. System dependencies and
locked third-party environments still need network access at build time.
The installed image checks all payload members except the generated RECORD.
The verifier runs again in a network-disabled container identified by its
local image ID. The receipt identifies the tag and the local ID. Registry
promotion requires its own manifest digest and release checks. Preserve the
exact images and both receipt files for rollback.

For a host-only inspection, add `--stage-only /tmp/sprezzatura-context`.
This creates a new directory and reports build status NOT_RUN. To inspect an
already installed pair in a private environment run the following command
with that environment's Python.

```sh
python -I components/cli/docker/verify-science.py /tmp/sprezzatura-context/candidate/science.json
```

For GPU acceptance use the local ID reported by the CUDA build. The runtime
check executes real kernels and a SLIM solve. Complete the [mesh comparisons](slim.md)
before using this candidate for scientific production.

```sh
docker run --rm --gpus all --entrypoint python "$CLI_IMAGE_ID" /opt/runtime-provenance/docker/verify-runtime.py --variant cu128 --gpu
```

The historical CLI pin in `provenance/core.json` describes the standalone
reference. The integrated runtime identity lives at
`/opt/runtime-provenance/science.json`. For local Studio development, use
the tag returned by the CUDA build, verify it resolves to the reported ID,
and capture the actual candidate image contract. The installed host tests
alone leave container and GPU qualification open.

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

Build the SDK and both candidate contexts on the same clean code revision
with the compiled native executable on PATH. A change in revision requires
a new SDK receipt. Without `--stage-only` the command builds the image and
checks the immutable local image ID.

```sh
make test-profiles OUT="$RUN/profiles"
make test-packages OUT="$RUN/distributions"
python tools/build_image.py "$RUN/distributions" --variant cpu --native-profile "$RUN/profiles" --stage-only "$RUN/cpu"
python tools/build_image.py "$RUN/distributions" --variant cuda --native-profile "$RUN/profiles" --stage-only "$RUN/cuda"
```

The optional build compiles the CPU engine from tracked sources using
CMake and OpenSSL development files from the Ubuntu snapshot. The image
tool verifies the SDK wheel, entry points and the built executable, then
solves and resumes a three-node problem offline. The engine built inside
the image has its own hash. A CPU host rehearsal cannot certify the image.

Studio accepts the CUDA native tag suffix `-native` or a matching immutable
registry digest for capture. `SDK_PROFILE` defaults to a directory named
`profiles` next to `distributions`. The preview checks the captured variant,
SDK and engine identity again during the build. Preview availability does
not enable native prepared jobs. They require separate recovery validation.

Both native image variants build the CPU sampler alongside the solver.
Use the installed `/opt/winding-field/lib/libwf_ct.so` with the
[SDK sampler](../native-ct.md). The runtime checks both library files
against the digests recorded during image assembly. Regenerate image
contracts from the new build before selecting it for Studio.

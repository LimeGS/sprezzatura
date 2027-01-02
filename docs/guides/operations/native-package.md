# C++ source and binary archives

Use the Git checkout to create a source snapshot. On Linux the packaging
command needs Bash, Git, GNU coreutils, GNU tar, find, cmp, grep, sed and gzip.
Use a new destination. The script creates missing parent directories.

For these examples, start at the repository root and stop on the first error.
The archive omits the packaging script. To create another snapshot, return
to the full checkout.

```bash
bash tools/packaging/package-cpp.sh --output dist/source
(cd dist/source && sha256sum -c SHA256SUMS)
```

The snapshot uses the **Git index**. Stage the intended source changes
before packaging. Unstaged edits and untracked files stay out. The archive
contains the root CMake project, C++ and CUDA sources, the native CLI,
native tests and their fixtures, documentation and component notices.
It includes the SDK catalogue, linker exports and package template.

The archive runs native tests, including the C ABI test. The full checkout
also runs the Python binding test. It requires Python 3.12 for that test.
The packaging command itself runs from the checkout. Building from the
archive needs neither Git nor a Python interpreter.

## Build and check the source archive

Use a Linux C++20 compiler, CMake 3.20 or newer, OpenSSL 3 development
files and zlib development files. The Qual tests use LP64 LAPACK at runtime.
Install `liblapack3` on Debian or Ubuntu. Include the
[workflow test dependencies](../../tutorials/native-workflow.md#build-and-try-a-complete-run)
for the full CTest run. Use the same checkout where you created the package.

```bash
mkdir dist/check
tar -xzf dist/source/sprezzatura-cpp-source.tar.gz -C dist/check
cmake -S dist/check/sprezzatura-cpp-source -B dist/check/build \
  -DWF_WORKFLOW=ON -DWF_CT=ON -DCMAKE_BUILD_TYPE=Release
cmake --build dist/check/build --parallel 2
ctest --test-dir dist/check/build --output-on-failure --no-tests=error
```

## Include the CLI and SDK

Supply an existing, trusted build of the same snapshot with
`WF_WORKFLOW=ON`. Keep the index unchanged between the source and
binary packaging commands. The script stages the CLI, prepared solver,
SDK and configured plugins under a temporary prefix. It checks the installed public
headers and catalogue against the source snapshot. Keep a build record.
Agreement between headers cannot establish binary provenance.

Local archive builds do not produce SLSA build provenance attestations.
For automated CI releases and SLSA verification, see [releases and artifact verification](releases.md).

```bash
bash tools/packaging/package-cpp.sh --build dist/check/build --output dist/release
(cd dist/release && sha256sum -c SHA256SUMS)
cmp dist/{source,release}/sprezzatura-cpp-source.tar.gz
tar -xzf dist/release/sprezzatura-cpp.tar.gz -C dist/check
dist/check/sprezzatura-cpp/bin/sprezzatura doctor
```

Select the payload for the consumer. Each archive extracts into a directory
with the same name as the archive without the `.tar.gz` suffix.

| Binary archive | Payload |
| --- | --- |
| `sprezzatura-solver.tar.gz` | `bin/sprezzatura-native` for prepared WFROWS1 systems |
| `sprezzatura-reconstruction.tar.gz` | `bin/sprezzatura` for reconstruction from saved inputs, without an inference worker |
| `sprezzatura-nn.tar.gz` | `bin/sprezzatura-nn` when `WF_NN=ON`. Supply the checkpoint separately. |
| `sprezzatura-cuda.tar.gz` | `lib/libwf_cuda.so` when `WF_CUDA=ON`. Use the absolute path in `WF_CUDA_LIBRARY`. |
| `sprezzatura-cudss.tar.gz` | `lib/libwf_cudss.so` when `WF_CUDSS=ON`. Use the absolute path in `WF_SLIM_LIBRARY`. |
| `sprezzatura-cli.tar.gz` | `bin/sprezzatura` and, with `WF_NN=ON`, `bin/sprezzatura-nn` |
| `sprezzatura-sdk.tar.gz` | `lib/libsprezzatura.so`, both static libraries, headers under `include/wf` and `include/sprezzatura`, catalogue and CMake package |
| `sprezzatura-cpp.tar.gz` | Both payloads |

For live inference with the reconstruction archive, pass the absolute path
of the extracted model worker with `--provider`. Use the CLI archive for
automatic discovery. For the GPU plugins, supply the required NVIDIA
libraries and select the backend in the recipe. A packaged plugin gives
no evidence of device execution. Keep the [GPU checks](../../tutorials/native-gpu.md)
and the [cuDSS comparison](../../migration/slim-direct.md) separate.

Set `CMAKE_PREFIX_PATH` to the extracted SDK directory.
See the [SDK guide](../../ref/workflow-sdk.md) for the three CMake targets.

Use a host compatible with the build's architecture, system libraries
and C++ ABI. Additional GPU plugins and runtime dependencies are separate.
All archives keep documentation and component licenses. The root [MIT License](../../../LICENSE) covers repository code. Separate scan data and third-party tools keep their upstream terms.

### Verify the extracted SDK

Run the following check in the full Linux checkout with a C and C++ compiler.
Use the build of the extracted source archive from the preceding example.

```bash
bash tests/scripts/check-cpp-package.sh dist/check/build "$(command -v python3.12)"
```

The check extracts all archives, compares the separate and combined payloads
and configures the source archive with Python discovery disabled.
It reopens a prepared solve and compares the result with an uninterrupted solve.
It runs the synthetic reconstruction with the isolated CLI and checks the
resumed field and render. GPU archive checks use `nm` from binutils to verify
the exported ABI. The build records its targets in `cpp-components.txt`.
Reconfigure older build directories before packaging.

An external consumer resolves `find_package(Sprezzatura)` only in the extracted
SDK. It exercises the C ABI, the C++ interface and both static libraries.
It compares the loaded library digest and catalogue to the extracted files.
A separate interpreter runs the checkout's Python bindings against that library.
The test removes its temporary directory on exit.

A full Linux Git checkout with the workflow enabled also runs this check
as `workflow-sdk-package` in CTest. Stage the relevant sources before the test.

On Linux with glibc, install `jq` for the loader trace.
The check also records the SHA-256 and size of each
executable, the extracted payload size and the shared objects initialized
during the CPU probes. To repeat the measurement, extract the solver,
reconstruction and optional model archives into the same empty directory.

```bash
bash tools/qualification/native_profiles.sh /path/to/extracted
```

The probe uses the glibc loader trace with an empty command search path.
It sets `SPREZZATURA_NVML` to an empty value to disable GPU telemetry during CPU measurements.
The solver and reconstruction probes reject CUDA initialization, including late loads.

The count includes the loader and transitive libraries. It covers a small
prepared solve, a synthetic reconstruction, their verification and the
optional model self-test. Other codecs and devices can load more libraries.
Bash and `jq` process the traces outside the native processes.

The packager sorts archive paths and checksum entries. It writes zero
owner and group IDs. Supply `SOURCE_DATE_EPOCH` as a nonnegative decimal
integer in seconds. The default timestamp is zero.
These settings stabilize the archive for identical input files. Different
compilers, flags or build paths can still change binary contents.

## Standalone CPU container

Start in the root of a new unpacked source archive or its distribution branch.
The packager places `Dockerfile` at this root. Provide Docker access and a
writable directory for `jobs`. Select an unused `jobs/scan` for the demo.
The Dockerfile compiles the native sources, runs CTest, installs the
CLI and verifies a synthetic reconstruction as an unprivileged user.

The packager checks the staged native kernels, exact predicates and
numerical notice against the [container recipe](../../../apps/native/Dockerfile).
This [input check](../../../tests/scripts/check-native-image.sh) runs before archive creation.
It gives no evidence of a Docker build or execution. The CPU image carries
the numerical notices in `/usr/share/doc/sprezzatura/native-spiral.md`.

The final stage runs without Python. It includes CPU linear algebra,
SQLite, Blosc and Zstandard. Optional model providers, HTTPS staging
and CUDA are outside this profile.

```sh
docker build --build-arg JOBS=2 -t sprezzatura-cpu .
docker run --rm --network none sprezzatura-cpu doctor
mkdir -p jobs
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/jobs:/data" sprezzatura-cpu demo --output /data/scan
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/jobs:/data" sprezzatura-cpu verify --output /data/scan/run
```

Keep the same mount paths across restarts. For a local worker, follow
the [queue protocol](../../ref/native-worker.md) within its private writable mount.
The base image and Debian package updates must be pinned by the deployment
operator for reproducible image promotion. This development image is
independent of the integrated application's pinned worker image.

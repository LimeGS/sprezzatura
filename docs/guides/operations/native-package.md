# Private C++ source and binary archives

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
  -DWF_WORKFLOW=ON -DCMAKE_BUILD_TYPE=Release
cmake --build dist/check/build --parallel 2
ctest --test-dir dist/check/build --output-on-failure
```

## Include the CLI and SDK

Supply an existing, trusted build of the same snapshot with
`WF_WORKFLOW=ON`. Keep the index unchanged between the source and
binary packaging commands. The script stages CMake components `cpp`
and `cpp-sdk` under a temporary prefix. It checks the installed public
headers against the source snapshot. Matching headers alone cannot
establish binary provenance.

```bash
bash tools/packaging/package-cpp.sh --build dist/check/build --output dist/release
(cd dist/release && sha256sum -c SHA256SUMS)
cmp dist/{source,release}/sprezzatura-cpp-source.tar.gz
tar -xzf dist/release/sprezzatura-cpp.tar.gz -C dist/check
dist/check/sprezzatura-cpp/bin/sprezzatura doctor
```

The binary archive contains `bin/sprezzatura`, the public `include/wf`
headers and static archives `lib/libwf_workflow.a` and `lib/libwf_cpu.a`.
Use a host compatible with the build's architecture, system libraries
and C++ ABI. Additional GPU plugins and runtime dependencies are separate.
Both archives preserve documentation and component licenses. Keep the
archives private. No license is asserted for the combined project.

The packager sorts archive paths and checksum entries. It writes zero
owner and group IDs. Supply `SOURCE_DATE_EPOCH` as a nonnegative decimal
integer in seconds. The default timestamp is zero.
These settings stabilize the archive for identical input files. Different
compilers, flags or build paths can still change binary contents.

## Standalone CPU container

Start in the root of a fresh unpacked source archive or its distribution branch.
The packager places `Dockerfile` at this root. Provide Docker access and a
writable directory for `jobs`. Choose an unused `jobs/scan` for the demo.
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

# Private C++ source and binary archives

Use the Git checkout to create a source snapshot. On Linux the packaging
command needs Bash, Git, GNU coreutils, GNU tar, find, cmp and gzip.
The destination must be new. Its parent may already exist.

```bash
bash tools/package-cpp.sh --output dist/source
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
files and zlib development files. The Qual tests use LP64
LAPACK at runtime. Install `liblapack3` on Debian or Ubuntu. Run these
commands from the same checkout where the source package was created.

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
bash tools/package-cpp.sh --build dist/check/build --output dist/release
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

Archive paths and checksum entries are sorted. Owner and group IDs are
zero. Timestamps use `SOURCE_DATE_EPOCH` in seconds or zero by default.
These settings stabilize the archive for identical input files. Different
compilers, flags or build paths can still change binary contents.

## Standalone CPU container

Build from a fresh unpacked source archive or its distribution branch.
The Dockerfile compiles the native sources, runs CTest, installs the
CLI and verifies a synthetic reconstruction as an unprivileged user.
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
the [queue protocol](native-worker.md) within its private writable mount.
The base image and Debian package updates must be pinned by the deployment
operator for reproducible image promotion. This development image is
independent of the integrated application's pinned worker image.

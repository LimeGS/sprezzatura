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

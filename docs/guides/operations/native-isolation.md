# Independent CPU installation check

Run from the full Git checkout. Stage the intended source changes first.
The exported archives omit `tools/ci/test-cpp-isolated.sh`.
The [archive command](native-package.md) reads the Git index. The build,
test and installation run from the extracted archive in a separate Linux
filesystem. No legacy application directory is mounted.

## Reproduce

Use Debian x86-64 with GCC, GNU Make, GNU coreutils, util-linux, diffutils and findutils.
Install grep, sed, awk, Bash, Git, tar, gzip and Bubblewrap.
Install native CMake 3.20 or later with CTest. The toolchain must have glibc development files,
OpenSSL 3 and zlib development packages, and LP64 LAPACK with BLAS, SQLite 3,
Blosc and Zstandard runtime libraries. The script uses Debian multiarch
paths and checks for missing tools.

Use a host that supports unprivileged
Bubblewrap namespaces. Pass a new directory under an existing writable
parent with room for the system library copies, unpacked source and build.

```sh
bash tools/ci/test-cpp-isolated.sh --output /tmp/sprezzatura-isolated --jobs 2
```

If CMake on the host is a script, set `CMAKE` to the absolute path of the ELF executable.
Make sure the executable has its sibling `ctest` and the correct share directory.
For a toolchain preflight only, add `--configure-only`. A preflight does
not run CTest or create an installation verdict.

By default Bubblewrap creates a new network namespace. If the host denies
network namespaces, an explicit `WF_ALLOW_HOST_NETWORK=1` permits sharing
the host network. Record that choice in the test report. The HTTP backend
is disabled in both cases. Shared networking provides no network isolation.

## Diagnose a failure

* If Bubblewrap cannot create the required namespaces, use a host that permits them.
  The network override only changes network isolation.
* If the scan reports a Python artifact, examine the named path and its origin.
  Rebuild the toolchain or correct the selected source before you do the check again.
* On a build or test failure, keep the available transcript and checksums.
  After you correct the cause, run the test again in a new directory.

## What is checked

* The host creates the standalone source archive and checks its SHA-256.
  The tool assembles selected native build utilities and dependencies.
  GCC directories and system headers remain read-only. The filesystem
  check rejects Python executables, Python modules, notebooks and libpython
  in the toolchain and source trees before configuration.
* In the namespace, the script configures Release CPU with workflow and CT enabled.
  It builds the code and runs CTest. It installs the `cpp` and `cpp-sdk` components into a private prefix. It scans the installation for Python
  artifacts and records the dynamic loader's library list.
* The CLI smoke test addresses the absolute executable. The Python SDK
  installs `sprezzatura-sdk`. The only commands
  offered to the CLI via PATH are traps for `python`, `python3`,
  `winding-field` and `sprezzatura`. The test checks its own traps.

    It compares the digest from `doctor` with the executable digest.
    It checks that the CLI rejects bad options and an unsupported recipe.
    It resumes a stopped CPU solve and compares the field bytes and render receipts.
    It then verifies the replay through MCP over stdio.
* A completed run records the namespace transcript in `test.log`,
  the package checksums in `source/SHA256SUMS` and the installed
  executable digest in `binary.sha256`. The installed executable is
  `build/dist/bin/sprezzatura`. Examine the script exit status and keep
  these files with the source revision.

From the full checkout or unpacked source archive, you can run the trap test
alone against an existing trusted installation.

```sh
bash tests/scripts/native-isolation.sh /absolute/prefix/bin/sprezzatura /tmp
```

This standalone test detects command name collisions and changes in
observed output. Only the full filesystem check exercises a toolchain
without an installed interpreter. Use trusted sources and system files.
This workflow does not qualify a GPU, an AI provider or the Web UI.

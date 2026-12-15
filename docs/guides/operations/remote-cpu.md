# Verify the delivery on a private Linux host

## Before transfer

1. Use a trusted Linux x86-64 host authorized to process the full private repository, including Studio and history.
2. Configure the SSH alias and verify the host key independently.
3. Confirm the origin of the private ZIP. The SSH digest check covers transfer integrity only.
4. Use a writable, executable remote `TMPDIR` with an absolute path. The default is `/tmp`.
5. Allow space for the archive, source tree, validation data and virtual environment.

Use the delivery ZIP that supplies `CHECK.sh` for `--pilot`. For `--golden`,
the ZIP needs `SHA256SUMS` and `Sprezzatura.bundle` with branch
`migration/p05-recovery`. The [Actions CPU pilot tar](../../migration/private-cpu.md)
and the [C++ source archive](native-package.md) have different layouts.

The pilot uses Python 3.12 with venv, Git, Bash, Make, util-linux, unzip,
sha256sum and a compatible OpenSSL 3 Linux runtime. It installs the bundled
SDK offline in a temporary environment. For `--golden`, provide the pinned
historical CLI checkout and [reference interpreter](../../migration/qualification.md#environments)
on the remote host. Use absolute paths containing only ASCII letters, digits,
underscores, dots, slashes, plus signs and hyphens.

## Run and interpret the checks

Run the commands on the client from the unpacked distribution.
Replace the host alias, archive name and reference paths.
The repository copy of `PROBAR-SSH.sh` is [remote_cpu.sh](../../../tools/ci/remote_cpu.sh).

```bash
bash PROBAR-SSH.sh my-runner
bash PROBAR-SSH.sh my-runner --pilot ../Sprezzatura-CPU.zip
bash PROBAR-SSH.sh my-runner --golden ../Sprezzatura-CPU.zip /opt/reference/bin/python /srv/winding-field-cli > golden.log
```

The first command sends only a shell probe. It reports tool availability
and checks conventional memory controller mounts. A successful probe
cannot establish effective memory headroom. If the probe exits 2 with no
readable controller, inspect the host's cgroup mounts before running the suite.

The other commands upload the entire private ZIP via SSH, check its digest
and run in a fresh temporary directory. The client uses batch authentication
without forwarding agents, X11 or ports. It does not enroll host keys.
The script removes its directory on normal exit. Inspect the host for leftovers after interruption.
No sudo, Git push, service restart or remote dependency installation is needed.

The golden run prints the available source, receipt and assessment JSON.
It propagates the verifier exit unless a missing record causes exit 1.
Inspect all records and keep the output private. Neither mode qualifies
the release. Run `make verify` separately on a provisioned runner for the
full local CPU and Lean campaign.

# Verify the delivery on a private Linux host

Use a trusted Linux x86-64 host where you are authorized to process the full
private repository, including Studio and history. Configure its SSH alias
and verify the host key separately. Run these commands on the client from
the unpacked distribution. The repository copy is `tools/remote_cpu.sh`.

```bash
bash PROBAR-SSH.sh my-runner
bash PROBAR-SSH.sh my-runner --pilot ../Sprezzatura-CPU.zip
bash PROBAR-SSH.sh my-runner --golden ../Sprezzatura-CPU.zip /opt/reference/bin/python /srv/winding-field-cli > golden.log
```

The first command sends only a shell probe. It reports a conventional
memory controller mount and basic tool availability. A successful probe
cannot establish effective memory headroom. The last two commands upload
the entire private archive via SSH, check its digest and run from a fresh
temporary directory. Use an absolute, executable remote TMPDIR with space
for the archive, source tree, validation data and venv. The script removes
its directory on normal exit. Inspect the host for leftovers if interrupted.
It uses batch authentication without agent forwarding or host key enrollment.
No sudo, Git push, service restart or remote dependency installation is needed.

The pilot uses Python 3.12 with venv, Git, Bash, Make, util-linux, unzip,
sha256sum and a compatible OpenSSL 3 Linux runtime. It installs the bundled
SDK offline in a temporary environment. The golden check needs the pinned
historical CLI checkout and reference interpreter described in
[qualification](migration/qualification.md) on the remote host. Supply
absolute paths without spaces. It prints the reference and candidate receipts
and propagates the verifier exit. Treat the output as private. Neither
command qualifies the entire release. Run `make verify` separately on a
provisioned runner for the full CPU campaign.

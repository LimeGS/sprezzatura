# Security

Studio can launch scientific processes and access managed data. Run it only with
the privileges and filesystem access it needs.

## Deployment

- Quick-start installations are single-user, loopback-only development setups.
  Development identity headers are not an authentication boundary for remote access.
- Remote/multi-user use requires OIDC, HTTPS, reviewed proxy configuration and
  qualified runtimes. See the [runbook](https://limegs.github.io/sprezzatura/guides/studio/runbook/#production-deployment).
- Keep `.env`, `.studio-runtime.sh`, worker tokens and database credentials private.
  Do not put tokens in repository URLs or paste them into logs/issues.
- Do not mount the Docker socket, weaken executable allowlists, bypass runtime
  admission or disable CUDA driver checks to make an installation appear ready.
- Review downloaded installer scripts before execution. `tools/install.sh` builds
  the native C++ engine via CMake from the parent checkout without invoking a
  separate CLI installer or `sudo`.

## Reporting a vulnerability

Report a vulnerability through [GitHub Private Vulnerability Reporting](https://github.com/LimeGS/sprezzatura/security/advisories/new) on the repository security page. If that form is unavailable, open a minimal issue that asks for a private contact channel without details.

Do **not** open an issue containing an exploit, credentials, private dataset or unredacted logs. If a credential is exposed, revoke/rotate it through its provider and notify the appropriate administrator privately.

There is no separately maintained security-support release matrix yet. A successful install or test run is not a security certification.

# Security

Studio can launch scientific processes and access managed data. Run it only with
the privileges and filesystem access it needs.

## Deployment

- Quick-start installations are single-user, loopback-only development setups.
  Development identity headers are not an authentication boundary for remote access.
- Remote/multi-user use requires OIDC, HTTPS, reviewed proxy configuration and
  qualified runtimes. See the [runbook](docs/RUNBOOK.md#production-deployment).
- Keep `.env`, `.studio-runtime.sh`, worker tokens and database credentials private.
  Do not put tokens in repository URLs or paste them into logs/issues.
- Do not mount the Docker socket, weaken executable allowlists, bypass runtime
  admission or disable CUDA driver checks to make an installation appear ready.
- Review downloaded installer scripts before execution. The native installer calls
  the official CLI installer, which may use sudo for system dependencies.

## Reporting a vulnerability

A private vulnerability-reporting channel has **not been verified for this
repository**. No security contact email or response-time commitment is published.
Ask a maintainer through an existing trusted private collaborator channel to
establish a secure reporting route before sending sensitive details.

Do **not** open an issue containing an exploit, credentials, private dataset or
unredacted logs. If a credential is exposed, revoke/rotate it through its provider
and notify the appropriate administrator privately.

There is no separately maintained security-support release matrix yet. A successful
install or test run is not a security certification.

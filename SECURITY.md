# Security policy

## Report a vulnerability

Report a vulnerability privately through [GitHub Private Vulnerability Reporting](https://github.com/LimeGS/sprezzatura/security/advisories/new) on the repository's [security page](https://github.com/LimeGS/sprezzatura/security).
If that form is unavailable, open a minimal issue that asks for a private channel and contains no details.

Never put an exploit, a credential, a token or real scan data in an issue, a pull request or a commit.
If you find a committed secret, report it so that it can be rotated and removed.

## Scope

Sprezzatura is research software. Read the [deployment warning](README.md) before any use.

- **Inputs.** The engine reads local files and remote Zarr arrays that the caller declares.
  Treat recipes, archives and checkpoints from other people as untrusted input.
- **Local services.** The worker and the [MCP tools](https://limegs.github.io/sprezzatura/ref/native-mcp/) are for the local machine.
  Do not expose them on a network.
- **Studio.** The web service has its own [security policy](studio/SECURITY.md).
- **Components.** [Core](components/core/SECURITY.md) keeps its own policy.
- **Data.** Scan data, labels and model weights never belong in Git. See the [data terms](components/core/DATA.md).

There is no bug bounty and no response-time guarantee.

## Verify a release

Verify downloaded GitHub Release assets before installation or execution.
Run `sha256sum --check --strict SHA256SUMS` to verify asset digests.
Run `gh attestation verify <asset> --repo LimeGS/sprezzatura` to verify SLSA build provenance.
See the [release guide](https://limegs.github.io/sprezzatura/guides/operations/releases/) for full verification steps and failure handling.

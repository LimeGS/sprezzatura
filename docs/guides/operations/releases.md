# Releases and artifact verification

This guide covers the automated [release workflow](../../../.github/workflows/release.yml) for `LimeGS/sprezzatura`.
It documents release triggers, packaging jobs, publication gates and downstream verification commands.
For local C++ archive builds outside CI, see [C++ source and binary archives](native-package.md).

## Triggers and version validation

The workflow runs on GitHub-hosted `ubuntu-latest` runners for `LimeGS/sprezzatura` only.
Two events start the pipeline:

- A `push` event for a Git tag that matches `v*` (for example, `v0.1.0`).
- A manual `workflow_dispatch` event on `main` for a dry-run rehearsal.

The concurrency group `sprezzatura-release-${{ github.ref }}` queues runs per ref and sets `cancel-in-progress: false`.

The `validate` job reads `[project].version` from `python/sprezzatura/pyproject.toml` with Python 3.12 (`tomllib`).

- On a `v*` tag push, `validate` compares the tag name with `v<version>`. If the values differ, the job fails and stops the workflow.
- On `workflow_dispatch` on `main`, `validate` sets `tag=v<version>` for the rehearsal and records that publication will not run.

## Packaging jobs and checksum manifest

After `validate` passes, three packaging jobs run in parallel. The `verify-manifest` job then assembles one release bundle.

| Job | Inputs and lock files | Outputs |
| --- | --- | --- |
| `package-cpp` | Git checkout and `tools/packaging/package-cpp.sh` | Deterministic C++ source and binary `.tar.gz` archives (`release-cpp-<sha>-<attempt>`) |
| `package-sdk` | `tools/ci/locks/ci-build.txt` and `tools/packaging/packages.sh --component sdk` | Python SDK `.whl` and `.tar.gz` distributions (`release-sdk-<sha>-<attempt>`) |
| `package-cpu-pilot` | `tools/ci/locks/ci-build.txt`, CMake `-DWF_CT=ON`, `make test-profiles` and `tools/packaging/package_cpu.sh` | Linux CPU pilot `.tar` archive and `recovery.json` (`release-cpu-pilot-<sha>-<attempt>`) |
| `verify-manifest` | Outputs of all three packaging jobs | Combined release directory with `SHA256SUMS` (`release-bundle-<sha>-<attempt>`) |

Each packaging job performs its own build checks before it uploads artifacts with a 3-day retention period:

- `package-cpp` builds the source archive, checks `SHA256SUMS`, compiles Release with `-DWF_WORKFLOW=ON -DWF_CT=ON -DWF_CURL=ON` and runs `ctest`.
  It then packages the binary archives, confirms byte-for-byte identity of `sprezzatura-cpp-source.tar.gz` with `cmp` and rejects Python files or `libpython`.
  Finally, it runs `demo`, `verify`, `verify-tifxyz`, `plan` and `run` under `env -i PATH=/nonexistent`.
- `package-sdk` installs hash-pinned build tools from `tools/ci/locks/ci-build.txt` with `pip install --require-hashes`.
  It builds the SDK wheel and source distribution and confirms a non-empty `packages.json`.
- `package-cpu-pilot` installs `tools/ci/locks/ci-build.txt`, builds Release with `-DWF_CT=ON`, hashes `libwf_ct.so` and runs `ctest -R 'grid'`.
  It then runs `make test-profiles` with `BARE_RUNTIME=1`, packages the pilot tarball with `tools/packaging/package_cpu.sh` and confirms a non-empty `recovery.json`.

The `verify-manifest` job downloads all three artifact sets into one directory and rejects duplicate asset names.
It confirms that `sprezzatura-cpp.tar.gz`, `sprezzatura-cpp-source.tar.gz`, `recovery.json`, one `sprezzatura-*.whl` and one `sprezzatura-cpu-pilot-*.tar` exist.
It generates `SHA256SUMS` under `LC_ALL=C`, runs `sha256sum --check --strict SHA256SUMS` and uploads the verified bundle.

## Publication gates and SLSA provenance

The `publish` job creates the GitHub Release and Supply-chain Levels for Software Artifacts (SLSA) build provenance attestations.
It runs only when all four conditions hold:

1. The repository is `LimeGS/sprezzatura`.
2. The event is `push`.
3. The ref starts with `refs/tags/v`.
4. The repository variable `vars.SPREZZATURA_RELEASE_READY` equals `'true'`.

The job targets the `github-release` GitHub Actions environment with `contents: write`, `id-token: write` and `attestations: write` permissions.
Configure required reviewers or deployment rules on the `github-release` environment to gate final publication.

When `publish` runs, it performs three steps on the downloaded `release-bundle` directory:

1. Re-verify `SHA256SUMS` with `sha256sum --check --strict SHA256SUMS`.
2. Generate SLSA build provenance attestations for all release files with `actions/attest-build-provenance`.
3. Publish the release with `gh release create` with `--verify-tag` and `--generate-notes`.

## Rehearse a release

Before you tag a release, rehearse the packaging scripts locally or run a dry-run workflow on `main`.

### Local packaging rehearsal

Use Python 3.12 in a clean virtual environment and supply unused output directories.

```bash
python3.12 -m pip install --require-hashes -r tools/ci/locks/ci-build.txt
bash tools/packaging/package-cpp.sh --output /tmp/sprezzatura-cpp-rehearsal
PYTHON=python3.12 bash tools/packaging/packages.sh --component sdk /tmp/sprezzatura-sdk-rehearsal
```

Confirm that both commands exit with status `0` and that each output directory contains its archives and metadata.

### Dry-run CI rehearsal on `main`

1. Open the **Actions** tab in `LimeGS/sprezzatura`.
2. Select **Release**.
3. Select **Run workflow** on branch `main`.
4. Wait for `validate`, `package-cpp`, `package-sdk`, `package-cpu-pilot` and `verify-manifest` to complete.
5. Confirm that `publish` stays skipped and inspect the uploaded `release-bundle` artifact.

## Publish a tagged release

Prerequisite: finish the required [qualification checks](../../migration/qualification.md) and confirm that `main` passes CI.

1. Set `[project].version` in `python/sprezzatura/pyproject.toml` to the target release version on `main`.
2. Confirm that repository variable `SPREZZATURA_RELEASE_READY` equals `true` and that the `github-release` environment rules match your release policy.
3. Create and push the matching `v<version>` tag on the target commit on `main`.
4. Approve the `github-release` deployment if required reviewers are active on the environment.
5. Wait for `publish` to finish and confirm that the GitHub Release lists every asset and `SHA256SUMS`.

## Verify downloaded release assets

Downstream users verify both file integrity and cryptographic build provenance before installation or execution.
Install `sha256sum` (GNU coreutils) and the GitHub CLI (`gh`) with attestation support.

1. Download the release assets and `SHA256SUMS` from the GitHub Release into an empty local directory.
2. Verify all asset digests against `SHA256SUMS`.

```bash
sha256sum --check --strict SHA256SUMS
```

3. Verify the SLSA build provenance attestation for each downloaded asset against `LimeGS/sprezzatura`.
   Replace `ASSET` with the exact archive or wheel filename (for example, `sprezzatura-cpp.tar.gz`).

```bash
ASSET=sprezzatura-cpp.tar.gz
gh attestation verify "$ASSET" --repo LimeGS/sprezzatura
```

4. Confirm that `sha256sum` reports `OK` for every entry and that `gh attestation verify` reports a valid attestation from `LimeGS/sprezzatura`.

If either command fails, stop immediately. Discard the downloaded files without extraction or installation.
Re-download the files from the official GitHub Release or report a mismatch through the [security policy](../../../SECURITY.md).

## Failure and recovery

- **Tag mismatch in `validate`**: Compare the tag name with `[project].version` in `python/sprezzatura/pyproject.toml`. Fix the version or tag and run the workflow again.
- **`publish` skipped on a `v*` tag**: Confirm that `vars.SPREZZATURA_RELEASE_READY` equals `true` in repository variables and that the tag pushed to `LimeGS/sprezzatura`.
- **Duplicate asset name in `verify-manifest`**: Inspect the packaging job outputs for filename collisions before you retry.
- **Failed `SHA256SUMS` or `gh attestation verify` check**: Discard the local files. Do not bypass `--strict` or skip attestation verification.

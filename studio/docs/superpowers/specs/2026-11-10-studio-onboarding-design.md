# Studio onboarding and two installation paths

## Intent

Make a first-time user understand what Studio does, choose Docker or native quick install, open the complete application, and know where data lives and how to stop it. The user asked for an open-source-style README and a native installer that invokes winding-field-cli's installer first, then installs Studio. They delegated unspecified choices to recommended defaults. This document and its implementation plan are planning deliverables, not a claim that either installation path is fully qualified today.

## Defaults chosen

- Recommend Docker Compose; offer native quick install for Ubuntu24.04 x86_64 with Bash. Other host platforms remain unsupported by the quick installer until tested. Docker means Linux/amd64 images, not a claim of Apple Silicon/native ARM support.
- Native prerequisites: Git authentication for the private Studio repository, Bash, curl, sudo access when nonroot, and Node.js22/npm for building the frontend. Document these before the command. Reuse CLI-owned Python/system dependency installation; do not introduce a second Node/Python system installer or silently change Node installations.
- Local single-user installation only by default: listen on127.0.0.1, use SQLite on the host and the existing PostgreSQL Compose service for Docker. No automatic remote exposure, systemd service, driver changes or production cutover.
- Installation does not automatically start background services. Provide an explicit start command, the browser URL, health checks, and stop/status/log commands immediately afterwards.
- Source-build installation initially: there is no published Studio container/release artifact to pull. Do not invent a registry name or release tag. Continue using the official CLI base pinned by digest.

## Repository responsibilities

`winding-field` owns the numerical core. `winding-field-cli` owns scientific workflows, dependency/backend selection, its installer, Lasagna environment and runtime diagnostics. Studio owns the application, frontend, user configuration and control-plane services. Host Studio uses its own `.venv`, calling the sibling CLI's `.venv/bin/winding-field` and `.venv/bin/python` explicitly. Docker retains `/opt/studio`, `/opt/winding-field` and `/opt/lasagna`. Never install Studio into the scientific environment or duplicate CLI installation internals.

## README information architecture

1. Name and one-sentence value proposition, then a short feature list. Avoid internal vocabulary such as “frozen checkout” in the opening sentence.
2. A visible status/compatibility note: repository currently private, install/runtime maturity, required CLI compatibility, CPU/GPU limits. Link to detailed status instead of burying blockers.
3. Installation chooser: Docker (recommended) and Ubuntu quick install, with prerequisites and a small supported-platform table.
4. Two complete copyable workflows: acquire source, configure, install/build, start, open URL, verify, stop. Neither relies on Factory directories, sibling core checkouts or editable scientific installs.
5. A safe first use: open Studio, run the tiny offline demo in an isolated output location, inspect its results; no full-scroll inference as a smoke test.
6. Configuration/data/backup essentials, links to troubleshooting and the runbook.
7. Development/testing and a short architecture explanation with the three repository boundaries.
8. Contribution/support/security links, plus truthful licensing/access status. No invented badge, test count, version, coverage percentage or license grant.

Keep detailed operation inventories, parser digests, deployment history and developer internals out of the README's main path. Update existing documentation rather than maintaining contradictory installation instructions.

## Path1: Docker

- Clone Studio using the user's existing Git authentication. Configure local secrets before starting, without printing them.
- Build the backend and existing frontend through Compose; no host CLI installer and no Docker socket mount.
- Bind the published web/API ports to127.0.0.1 by default. Document the web URL as `http://127.0.0.1:8080`.
- Preserve named database/data volumes. Explain `docker compose down` preserves data and do not recommend `down -v` as ordinary cleanup.
- Document an explicit qualified CLI digest override and optional GPU prerequisites separately; do not change drivers, bypass NVIDIA checks or silently fall back to host processes.
- Existing default CLIv1.5.2 does not satisfy Studio's required SLIM/protected-streaming workflows. Keep this warning visible, retain runtime admission, and block release acceptance of an unrestricted “ready to use” claim until a compatible published CLI passes qualification.

## Path2: Ubuntu native quick install

The initial copyable bootstrap is an authenticated clone-and-run command, not anonymous raw GitHub download:

```bash
git clone https://github.com/LimeGS/winding-field-studio.git && bash winding-field-studio/tools/install.sh
```

The current private repository requires previously configured Git HTTPS credentials or an authenticated SSH equivalent. Never put a token in the URL, command, logs or generated configuration. Do not install GitHub CLI merely to run Studio. If the repository becomes public later, a reviewed download-and-run alternative may be documented then; it is not needed now.

Installer behavior, in order:

1. Resolve its own checkout and parent directory, independent of the caller's current directory. Validate supported platform, Node22/npm, destination safety, Git remote and prerequisites before modifying anything. The installation layout is sibling `winding-field-studio/` and `winding-field-cli/` under that parent.
2. Download the published CLI `tools/install.sh` from its official `main` URL to a temporary file with `curl -fsSL`; download failure must never execute an empty/partial script. Run it with `bash` in the shared parent directory, not `source` in the user's shell. Its own installer selects the backend, installs system packages, provisions CLI/Lasagna and runs doctor. Do not copy these operations into Studio. The upstream script currently resolves its checkout independently; fetching its bootstrap at a commit must not be described as pinning the installed CLI revision.
3. Stop on CLI installation failure, preserving its exit status. Do not build/install Studio or print success afterwards. Reuse the CLI installer's existing path/environment/dirty-checkout safeguards; add no `git pull`, resets or forced updates.
4. Use the resulting CLI's `uv` to create/reuse Studio's separate `.venv` and install the Studio application non-editably. Reject incomplete or unrelated environments instead of replacing them. Run `npm ci` and `npm run build` for the checked-out frontend. No CLI/core wheel installation into Studio and no Studio dependencies into CLI.
5. Create `.studio-runtime.sh` only when absent, mode0600, with safely shell-quoted absolute CLI paths, data/database/web paths, `STUDIO_CONTRACT_PATH=<checkout>/cli-contract.snapshot.json` and generated local worker/preview/internal secrets. This is a trusted generated shell fragment, not an arbitrary downloaded script. Preserve existing configuration on reruns and keep it out of Git/Docker context. No `.env` overwrite or rewriting existing tokens. Runtime data remains `<studio checkout>/studio-data` by default. The explicit contract path is required because installed package layout differs from source layout.
6. Check CLI doctor and load the installed Studio contract/configuration; separately report missing scientific capabilities. Installing the control plane is not proof that all scientific recipes work. No models, user data, demo outputs or inference during installation.
7. Print explicit `bash <checkout>/tools/local_stack.sh start`, browser URL `http://127.0.0.1:8000`, and stop/status/log commands. Rerunning uses `bash winding-field-studio/tools/install.sh` rather than cloning over an existing directory. It must not pull updates or run migrations against a live app during installation.

Use an executable Bash script, not shell activation tricks. Failures leave existing checkouts, configuration and data intact; successfully installed prerequisites may remain after failure, and this must be documented. Downloads are removed using narrowly owned temporary-file cleanup.

## Complete host application

The current host launcher only starts backend services and advertises `/v1`; that is insufficient for a user installer. Reuse `tools/local_stack.sh` rather than creating a second supervisor. Load the generated runtime fragment when present and preserve the existing development behavior when absent. Respect configured absolute data/database paths and explicitly use the scientific interpreter for scientific execution.

Add optional built-frontend serving to the existing API under `STUDIO_WEB_ROOT`. When unset, API behavior remains unchanged. When set, serve existing frontend files and SPA navigation from that directory after API routes. Unknown `/v1/*`, health/readiness endpoints and missing asset requests must keep their HTTP semantics, not become200 HTML. Reject traversal, including symlinks escaping the web root; do not expose repository files, environment files, SQLite or data roots. A configured missing build fails startup clearly instead of producing a broken “ready” UI. The API port stays8000 and preview8010.

## Open-source repository conventions without false claims

Add concise CONTRIBUTING and SECURITY guidance only for real supported workflows. Security reports must use a verified private GitHub reporting facility or another maintainer-approved private channel; never direct users to publish credentials or vulnerabilities in public issues. If private reporting is unavailable, document that limitation rather than inventing an email address. Preserve bundled font/dependency licenses. There is no root LICENSE today: state that reuse terms have not been specified and do not label Studio open source or choose MIT on the owner's behalf.

## Verification and release gates

- Installer subprocess tests: CLI-first order, download/CLI/npm failures, paths with spaces, reruns, dirty/unrelated checkouts, incomplete environments, preserved configuration/data, secret redaction and unsupported platforms.
- Host integration tests: installed packages, configured CLI identity, UI root/deep links/assets, API404s, traversal/symlink denial, missing build, all four backend roles, owned process cleanup and no Docker probing/fallback.
- Docker checks: loopback-only published ports, preserved volumes, isolated scientific packages, full frontend/API/PostgreSQL/scheduler/preview/worker smoke and shutdown of owned containers.
- Fresh Ubuntu24.04 qualification of the actual documented commands with authenticated private source access, without user datasets, driver changes, systemwide Node replacement or model downloads. Record interpreter versions and CLI commit/image identity.
- `make verify`, browser smoke for both install paths and a reviewer checking every README command against implementation. Full scientific compatibility is a separate gate; do not turn installation success into GPU/protected-streaming qualification.

## Out of scope

No production cutover, package/image publication, automatic upgrades, hardware-specific tuning, Windows/macOS host installer, service manager, new numerical features or changes to saved scientific settings. Commit/push only when separately requested for this increment. Preserve existing development tooling and user data.

# Studio fast4 Migration Implementation Plan

> **For agentic workers:** Use executing-plans inline. No commits/pushes or source deletion; preserve all unrelated dirty work.

**Goal:** Move the complete active Studio installation and its runtime/cache dependencies onto fast4 without breaking saved paths or losing data.
**Architecture:** Quiesced verified copies plus three compatibility bind mounts. Existing absolute paths remain valid while physical backing becomes fast4; existing CUDA runtime/data already there remain untouched.
**Tech Stack:** Linux bind mounts/fstab, rsync, SQLite backup/checks, existing native service launchers, verified HTTPS and Studio MCP.
**Spec:** `docs/superpowers/specs/2026-11-12-studio-fast4-design.md`.

## Global Constraints
- No unrelated bulk projects, source deletion, broad permission changes, algorithm/driver/Docker changes, baseline rebinding or authentication changes.
- All scientific actions via MCP; no active writers during final copy/mount, and no duplicate scientific run.
- Preserve exact GPU UUID GPU-838d3361-1ab1-68b0-7043-6fb0ef3afb7b and original ownership/secret permissions.
- Confirm proposed scoped persistent bind-mount approach before production filesystem cutover.

## Review Focus
- SQLite WAL consistency and open writers: require terminal scientific attempts and quiesce services; check destination database integrity and history.
- Path/identity preservation: no symlink workaround or path rewriting; verify original and destination mount backing devices.
- Filesystem configuration isolation: back up fstab, add only three known entries with dependency ordering, validate and remove only own entries on rollback.
- Data loss on rollback: retain originals and account for post-cutover writes before switching back.
- Exact runtime/GPU and secret preservation: compare saved environments, scientific metadata and restricted modes; verify through actual MCP.

## Task1: Preflight and copy
- [x] Stop trial via MCP and confirm STOPPED, attempt EXITED/exit0.
- [x] Inventory source sizes, dependencies, free space, service identities and existing fstab.
- [ ] Confirm migration design with user; create exclusive destination folders and durable source/copy manifests.
- [ ] Audit absolute/symlink/editable/open-file dependencies and autostart/shared Python/cache consumers. Expected: all Studio slow paths covered, no unrelated cache writers; unexpected paths or unsafe shared writers block cutover. Require non-world-writable destination ancestors.
- [ ] Build operational migration script with fail-closed ownership/idle/device/capacity assertions, bounded copies and rollback.
- [ ] Precopy with rsync preserving ownership/modes/links; no source deletion. Quiesce all five owned services, children and discovered autostarts; final sync uses destination-only reconciliation limited to exclusive staging roots, including stale SQLite sidecars. Checksum-compare before opening copied DBs, then SQLite integrity/history. Expected: copies match and no writers remain.

## Task2: Cutover and verify
- [ ] Back up fstab/startup/runtime config, mount only installation/Python/cache destinations over their original paths and persist scoped entries. Expected: findmnt/stat for all operational paths shows fast4 device, no symlink aliases.
- [ ] Guard the supported startup helper (both retained and copied) and any discovered autostart unit against missing/wrong fast4 UUID or any missing bind. Expected: a non-mutating guard self-test rejects an incomplete mount inventory and accepts only all three correctly backed binds. Do not simulate failure by unmounting active storage.
- [ ] Start services with original environment/commands and GPU binding; compare DB/catalog/history and verify authenticated HTTPS/MCP. Expected: no lost resources, no unexpected active runs, CUDA remains usable.
- [ ] Verify new journal/log/temp/cache writes physically land on fast4 and preserve rollback copies. Record paths, mount entries, manifests, process tokens and limitations.
- [ ] Rollback before new writes may restore original mounts/config/services. After any new writes, failures must stop Studio and retain authoritative fast4 data/mounts for forward repair; do not automatically reverse-copy or restart stale originals. Expected: operational script tracks this boundary and refuses stale-data fallback.
- [ ] Through MCP inspect the stopped trial's resumability and continue only the agreed bounded field test; report actual terminal result and artifacts, not inferred progress.
- [ ] Execution refinement: prioritize active tree, excluding only historical backups and uv installer cache; retain protected temporary original-source bind. After active cutover, resume field through MCP while copying/verifying cold directories without deleting or overwriting new files. Remove temporary view and declare full migration only after cold-copy verification.

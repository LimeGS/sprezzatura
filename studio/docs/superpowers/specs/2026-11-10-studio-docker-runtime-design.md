# Studio: published-image-only CLI runtime

## User request
Update the deployment so Studio uses only the latest published winding-field-cli Docker image, not the host CLI virtual environment. Use SSH alias `self-hosted Linux runner` for subsequent operations.

## Preservation requirements
- Preserve authentication, SQLite data, artifacts, absolute managed paths, caches and saved run identities.
- No host CLI fallback, CLI source overlays, runtime-source rebuilds or silent scientific-default changes.
- Keep the explicitly requested native SLIM workflow; do not substitute default/original flattening.
- Preserve bounded native CT/Lasagna transport, mixed channel scales, coverage/identity validation and cancellation.
- Use the verified immutable registry digest. Do not assume a `latest` tag exists.
- No driver updates/reboot, Docker permission changes, unrelated-container stops or user-run retries.
- Qualify tiny isolated workloads before a reversible switch. GPU availability must be measured inside the image; CPU Docker operation does not establish GPU readiness.

## Deployment approach proposed for approval
Keep the existing Studio multi-service architecture, with its backend image based on the published CLI image. Install Studio's control plane into a separate environment inside that container so its dependencies cannot replace the image's scientific libraries. API, scheduler, preview and worker use the same pinned image and configured CLI interpreter. Keep Caddy authentication/endpoints and existing storage bindings; do not migrate databases or delete host environments needed for rollback.

## Verified admission blockers, November 10
The Docker Hub tags API reports v1.5.2 as the newest published release, digest `sha256:82daf9a2bbfad719531d3f10051e8b077c80ec5dfd475f024dbcc0a10a5e2a22`. Its installed CLI rejects Studio's `--flattening-method slim` with exit2 and allows only default/original. Its Lasagna Python3.14 identity probe succeeds. Streaming exists under the older `winding_field.lasagna_stream.LasagnaInput` API, not the module/version marker currently checked by Studio; functional compatibility still needs qualification, not an automatic guard bypass. GPU startup fails its CUDA>=12.8 condition on driver550.163.01.

Production has not been switched. A newly published compatible CLI image, or an explicit user decision to change the scientific requirements, is needed before rollout.

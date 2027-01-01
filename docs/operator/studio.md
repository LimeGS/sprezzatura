# Run and reopen a Studio job

Import a small CT in the native Web UI. Queue a reconstruction. Examine the result from the worker.
This walkthrough uses the synthetic session from the [CPU exercise](first-sheet.md).

## Before you start

Select an isolated evaluation project. You need permission to import resources and start jobs.
The administrator can use the [Studio runbook](../guides/studio/runbook.md) to start the local services.
If you cannot find **C++ engine**, ask the administrator about the deployment.
Historical workflow screens have a different contract.

![Studio schematic showing the imported file, the filename and revision binding, and the attempt history after resumption.](studio.svg)

*Control guide for the synthetic session. The example resource name is arbitrary. The recipe filename is exact.*

## Import the volume

1. Open **C++ engine**.
2. Select **Import a resource**.
3. In the simple view, expand **Import assets**. The expert view shows **Ingest** directly.
4. Set **Mode** to **Upload bytes**.
5. Set **Name** to a unique label, for example **Planar test**.
6. Under **File**, select `scan/ct.npy` from the CPU exercise.
7. Set **Kind hint** to `ct`.
8. Select **Upload and import**.
9. Examine **Import history** or **Import jobs** until the import completes.

If the connection fails, select the same file in the same browser tab.
Look for a completed import before you retry. A second import creates another resource.
If you are unsure of the source identity, use **Verify revision** in the resource detail panel.

## Bind the recipe to the revision

Return to **C++ engine**. On **Run a C++ workflow**, select the operation before you fill the other fields.
Changing the operation resets the form inputs.

1. Select `run` under **Operation**.
2. Set the first filename under **Project inputs** to `ct.npy`.
3. Select the new resource and version in the adjacent revision list.
4. Select **Load synthetic CT example**.
5. Make sure that **Recipe JSON** contains `"ct": "ct.npy"`.
6. Leave **Stop after stage** at **Full workflow**.
7. Enter `0` under **Absolute iteration or sweep budget (optional)**.
8. Select **Queue native run** once.

The filename belongs to the worker's private workspace. A path on your computer will not resolve there.
Only available resources with a latest revision appear in the list. Examine the version before submission.

## Resume and inspect

1. Save the **Native run** link and the engine SHA-256 value.
2. Wait for `PAUSED`. The zero budget deliberately pauses this example.
3. Leave the budget empty to use the recipe target.
4. Select **Resume**.
5. Wait for `SUCCEEDED`.
6. Make sure that the result contains `"last_stage": "render"`.
7. Expand **Attempt history**.
8. Select the first `run` attempt to see its `PAUSED` result and `run.end` event.
9. If **Verify** is available, select it. Make sure that the verification attempt succeeds.

For later jobs, **Request stop** asks the worker to pause a supported operation.
Wait for the worker response. A queued request can outlive the browser session.
Use **Native runs** (`/runs`) or **Project runs** on the engine page to reopen a job by its run ID.
Simple mode offers a guided launcher on **C++ engine** with live monitoring and inline retry actions on failed requests.
The native worker runs jobs inside isolated workspaces under `STUDIO_DATA_ROOT`.
Containerized workers restrict host mounts to explicitly allowlisted roots (`STUDIO_DATA_ROOT`, `WINDING_CT_ROOTS`, and `STUDIO_WORKER_CONTAINER_MOUNTS`).
Use **Next page** for older runs and **Next events** for more events.

## Retrieve a product

In **Products**, select a filename to download that product. Use **Next products** for additional entries.
If `mesh.obj` is available, expand **Mesh viewer** for a 3D view.
The preview alone cannot establish physical sheet identity.
A partial result belongs to a paused workflow. Keep its attempt ID.

For a complete surface review, obtain the [full TIFXYZ package](review.md) and the registered CT through the authorized project workflow.
A single downloaded TIFF lacks the coordinate and mask files.

If a product fails its download check, keep the diagnostic. Before you try again, reopen the run.
For `RECONCILIATION_REQUIRED`, contact the operator of the queue before another submission.

For other workflows, use **New native run**. Use **Add input** for each additional distinct filename.
Select only operations offered by this deployment. See the [native browser scenario](../../studio/apps/web/e2e-native/engine.spec.ts) for the reference sequence.

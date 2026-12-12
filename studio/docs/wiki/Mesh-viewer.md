# Mesh viewer

Sidebar → **Mesh viewer** (`/viewer`). Shows the 3D and flattened meshes saved by a run, with their existing CT
textures. Viewing never starts processing.

1. Pick a run with meshes (Mesh extractor, Mesh flattener or a CT run that reached the mesh stage).
2. Pick a model (level) and a part. 3D meshes and flattened sheets are listed separately.
3. Orbit, zoom and pan. Textures are shown only where the run rendered them.

API: `GET /v1/projects/{project_id}/runs/{run_id}/mesh-models` and
`…/mesh-models/{model_id}/components/{part}` (MCP `list_mesh_models`, `mesh_model_component`).

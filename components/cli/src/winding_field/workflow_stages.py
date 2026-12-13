"""Resolve pipeline stages for each supported product."""

STAGES = ["prepare", "fibres", "field", "mesh", "flatten"]
RECEIPTS = ["PREPARED.json", "FIBRES.json", "FIELD.json", "MESHES.json", "FLAT.json"]


def stage_path(config):
    legacy = tuple(zip(STAGES, RECEIPTS))
    if config.get("flattening_method") == "original":
        return legacy[:4] + (("original", "ORIGINAL.json"),)
    if config.get("surface_output") == "native":
        return legacy[:3] + (("surfaces", "SURFACES.json"),)
    return (
        legacy[:3] + (("tifxyz", "tifxyz/TIFXYZ.json"),)
        if config.get("surface_output", "atlas") == "tifxyz"
        else legacy
    )

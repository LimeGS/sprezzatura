"""Installed wheel checks and the OME group shared by the CT differentials."""

import base64
import hashlib
import json
import sysconfig
from importlib import import_module, metadata
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

SRC = Path(__file__).resolve().parents[1] / "src"


def installed_module(name: str) -> ModuleType:
    dist = metadata.distribution("sprezzatura")
    if not dist.read_text("WHEEL"):
        raise ImportError("expected an installed sprezzatura wheel")
    relative = f"sprezzatura/{name}.py"
    entry = next((f for f in dist.files or () if str(f) == relative), None)
    path = Path(sysconfig.get_path("purelib")).resolve() / relative
    spec = find_spec(f"sprezzatura.{name}")
    if (
        entry is None
        or Path(entry.locate()).resolve() != path
        or spec is None
        or spec.origin != str(path)
    ):
        raise ImportError(f"expected installed SDK module at {path}")
    digest = hashlib.sha256(path.read_bytes()).digest()
    if (
        digest != hashlib.sha256((SRC / relative).read_bytes()).digest()
        or not entry.hash
        or entry.hash.mode != "sha256"
        or entry.hash.value != base64.urlsafe_b64encode(digest).decode().rstrip("=")
    ):
        raise ImportError(f"SDK wheel or checkout digest mismatch: {relative}")
    module = import_module(spec.name)
    if module.__file__ != str(path):
        raise ImportError(f"unexpected SDK import: {module.__file__}")
    return module


def ome_level(folder: Path) -> Path:
    layer = folder / "0"
    layer.mkdir(parents=True)
    metadata = {
        "multiscales": [
            {
                "version": "0.4",
                "axes": [
                    {"name": axis, "unit": "micrometer", "type": "space"}
                    for axis in "zyx"
                ],
                "datasets": [
                    {
                        "path": "0",
                        "coordinateTransformations": [
                            {"type": "scale", "scale": [4.0, 4.0, 4.0]},
                            {"type": "translation", "translation": [80.0, 40.0, 20.0]},
                        ],
                    }
                ],
            }
        ]
    }
    (folder / ".zattrs").write_text(json.dumps(metadata))
    (folder / ".zgroup").write_text('{"zarr_format":2}')
    return layer

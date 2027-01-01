"""Read existing CLI mesh publications for display; never sample CT or generate geometry.

Runs only in the science service inside the CLI image.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import sqlite3
import stat
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import ScienceError
from .files import secure_join

ENCODED = 256 << 20
WORKING = 512 << 20
MAX_DESCRIBE_BATCH = 100


def read(path: Path, expected: str | None = None, *, limit: int = ENCODED) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_size > limit:
            raise ValueError("Display file exceeds its byte budget")
        raw = stream.read(limit + 1)
        after = os.fstat(stream.fileno())

    def signature(s):
        return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)

    if len(raw) > limit or signature(before) != signature(after) or signature(after) != signature(path.lstat()):
        raise ValueError("Display source changed")
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Published display file checksum differs")
    return raw


def document(path: Path) -> dict:
    value = json.loads(read(path, limit=4 << 20))
    if not isinstance(value, dict):
        raise ValueError("Expected publication object")
    return value


def member(root: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("Invalid publication member")
    return secure_join(root, name, must_exist=True)


def arrays(path: Path, *, expected: str | None = None, limit: int = WORKING) -> dict:
    raw = read(path, expected, limit=min(ENCODED, limit))
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        entries = archive.infolist()
        total = sum(e.file_size for e in entries)
        if len(entries) > 32 or total + len(raw) > limit or len({e.filename for e in entries}) != len(entries):
            raise ValueError("Array archive exceeds display budget")
        result = {}
        for entry in entries:
            if "/" in entry.filename or not entry.filename.endswith(".npy"):
                raise ValueError("Unexpected array member")
            with archive.open(entry) as stream:
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                elif version == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                else:
                    raise ValueError("Unsupported array header")
                if (
                    dtype.hasobject
                    or dtype.kind not in "bifu"
                    or len(shape) > 3
                    or math.prod(shape) * dtype.itemsize > min(entry.file_size, limit)
                ):
                    raise ValueError("Unsafe array dtype/shape")
            with archive.open(entry) as stream:
                result[entry.filename[:-4]] = np.lib.format.read_array(stream, allow_pickle=False)
        return result


def admit_publication(paths: list[Path]) -> None:
    """Charge overlapping encoded, decoded, conversion and output allocations."""
    encoded = expanded = pixels = 0
    for path in set(paths):
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_size > ENCODED:
                raise ValueError("Display file exceeds its byte budget")
            encoded += info.st_size
            if path.suffix == ".npz":
                with zipfile.ZipFile(stream) as archive:
                    entries = archive.infolist()
                    if len(entries) > 32:
                        raise ValueError("Too many array archive members")
                    expanded += sum(entry.file_size for entry in entries)
            elif path.suffix == ".png":
                with Image.open(stream) as image:
                    if image.format != "PNG" or max(image.size) > 4096:
                        raise ValueError("Texture exceeds 4096×4096")
                    pixels += image.width * image.height
        if encoded * 2 + expanded * 6 + pixels * 10 > WORKING:
            raise ValueError("Publication display working set exceeds 512MiB")


def png_bytes(path: Path, expected: str | None = None) -> bytes:
    raw = read(path, expected, limit=80 << 20)
    try:
        with Image.open(io.BytesIO(raw)) as image:
            if image.format != "PNG" or max(image.size) > 4096 or min(image.size) < 1:
                raise ValueError("Texture exceeds 4096×4096 or is not PNG")
    except Image.DecompressionBombError:
        raise ValueError("Texture exceeds the image budget") from None
    return raw


def picture(path: Path, expected: str | None = None) -> Image.Image:
    try:
        with Image.open(io.BytesIO(read(path, expected, limit=80 << 20))) as image:
            if image.format != "PNG" or max(image.size) > 4096 or min(image.size) < 1:
                raise ValueError("Texture exceeds 4096×4096 or is not PNG")
            return image.convert("RGBA")
    except Image.DecompressionBombError:
        raise ValueError("Texture exceeds the image budget") from None


def _open_journal(path: Path) -> sqlite3.Connection:
    for suffix in ("-wal", "-journal", "-shm"):
        if Path(str(path) + suffix).exists():
            raise ValueError("Publication journal is live")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Publication catalog missing")
    db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        db.set_progress_handler(lambda: 1, 500_000)
    except BaseException:
        db.close()
        raise
    return db


class _BatchContext:
    """Caches read-only catalog SQLite connections and shared directory manifests within one batch."""

    def __init__(self) -> None:
        self._connections: dict[Path, sqlite3.Connection] = {}
        self._documents: dict[Path, dict] = {}

    def query(self, path: Path, sql: str, parameters=()) -> list:
        db = self._connections.get(path)
        if db is None:
            db = _open_journal(path)
            self._connections[path] = db
        return db.execute(sql, parameters).fetchmany(10_001)

    def document(self, path: Path) -> dict:
        cached = self._documents.get(path)
        if cached is not None:
            return cached
        loaded = document(path)
        self._documents[path] = loaded
        return loaded

    def close(self) -> None:
        for db in self._connections.values():
            db.close()
        self._connections.clear()
        self._documents.clear()

    def __enter__(self) -> _BatchContext:
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def journal(path: Path, query: str, parameters=(), *, batch: _BatchContext | None = None) -> list:
    if batch is not None:
        return batch.query(path, query, parameters)
    db = _open_journal(path)
    try:
        return db.execute(query, parameters).fetchmany(10_001)
    finally:
        db.close()


def geometry(values: dict, position_key: str, uv_key: str = "uv") -> dict:
    positions, indices = values[position_key], values["faces"]
    if (
        positions.ndim != 2
        or positions.shape[1] != 3
        or not np.isfinite(positions).all()
        or indices.ndim != 2
        or indices.shape[1] != 3
        or indices.dtype.kind not in "iu"
        or not len(indices)
        or indices.min() < 0
        or indices.max() >= len(positions)
    ):
        raise ValueError("Invalid indexed geometry")
    result = dict(positions=positions, indices=indices)
    if uv_key in values:
        uv = values[uv_key]
        if uv.shape != (len(positions), 2) or not np.isfinite(uv).all():
            raise ValueError("Invalid saved UV correspondence")
        result["flat"] = uv
    return result


_FACE_V_VT = re.compile(rb"\d+/\d+[ \t]+\d+/\d+[ \t]+\d+/\d+(?:\n\d+/\d+[ \t]+\d+/\d+[ \t]+\d+/\d+)*\Z")
_FACE_V = re.compile(rb"\d+[ \t]+\d+[ \t]+\d+(?:\n\d+[ \t]+\d+[ \t]+\d+)*\Z")
_FACE_V_VT_VN = re.compile(
    rb"\d+/\d+/\d+[ \t]+\d+/\d+/\d+[ \t]+\d+/\d+/\d+(?:\n\d+/\d+/\d+[ \t]+\d+/\d+/\d+[ \t]+\d+/\d+/\d+)*\Z"
)
_FACE_V_VN = re.compile(rb"\d+//\d+[ \t]+\d+//\d+[ \t]+\d+//\d+(?:\n\d+//\d+[ \t]+\d+//\d+[ \t]+\d+//\d+)*\Z")


def _verify_coords(lines: list[bytes], expected: np.ndarray) -> None:
    if not lines:
        return
    try:
        actual = np.loadtxt(io.BytesIO(b"\n".join(lines)), dtype=np.float64, comments=None, ndmin=2)
    except ValueError:
        raise ValueError("OBJ and saved coordinates differ") from None
    if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-10, rtol=5e-12):
        raise ValueError("OBJ and saved coordinates differ")


def _verify_faces_fallback(f_lines: list[bytes], expected: np.ndarray) -> None:
    for row, body in enumerate(f_lines):
        tokens = body.split()
        exp = expected[row]
        actual = [int(p.split(b"/")[0]) for p in tokens]
        if actual != exp.tolist():
            raise ValueError("OBJ and saved topology differ")
        for value, vertex in zip(tokens, exp):
            fields = value.split(b"/")
            if len(fields) > 1 and fields[1] and int(fields[1]) != vertex:
                raise ValueError("OBJ and saved UV indices differ")


def verify_obj(raw: bytes, model: dict) -> None:
    v_lines: list[bytes] = []
    vt_lines: list[bytes] = []
    f_lines: list[bytes] = []
    for line in raw.splitlines():
        pieces = line.split(None, 1)
        if not pieces:
            continue
        tag = pieces[0]
        if tag == b"v":
            if len(pieces) < 2:
                raise ValueError("OBJ and saved coordinates differ")
            v_lines.append(pieces[1])
        elif tag == b"vt":
            if len(pieces) < 2:
                raise ValueError("OBJ and saved coordinates differ")
            vt_lines.append(pieces[1])
        elif tag == b"f":
            if len(pieces) < 2:
                raise ValueError("OBJ and saved topology differ")
            f_lines.append(pieces[1].strip())

    positions = model["positions"]
    indices = model["indices"]
    if len(v_lines) != len(positions) or len(f_lines) != len(indices):
        raise ValueError("Incomplete OBJ correspondence")
    if len(vt_lines) not in (0, len(positions)):
        raise ValueError("Incomplete OBJ texture coordinates")

    _verify_coords(v_lines, positions)
    if vt_lines:
        if "flat" not in model:
            raise ValueError("Incomplete OBJ texture coordinates")
        _verify_coords(vt_lines, model["flat"])

    if not f_lines:
        return
    expected = np.asarray(indices, dtype=np.int64) + 1
    f_bytes = b"\n".join(f_lines)
    if _FACE_V_VT.match(f_bytes):
        parsed = np.fromstring(f_bytes.replace(b"/", b" ").decode("ascii"), sep=" ", dtype=np.int64).reshape(-1, 6)
        if not np.array_equal(parsed[:, 0::2], expected):
            raise ValueError("OBJ and saved topology differ")
        if not np.array_equal(parsed[:, 1::2], expected):
            raise ValueError("OBJ and saved UV indices differ")
    elif _FACE_V.match(f_bytes):
        parsed = np.fromstring(f_bytes.decode("ascii"), sep=" ", dtype=np.int64).reshape(-1, 3)
        if not np.array_equal(parsed, expected):
            raise ValueError("OBJ and saved topology differ")
    elif _FACE_V_VT_VN.match(f_bytes):
        parsed = np.fromstring(f_bytes.replace(b"/", b" ").decode("ascii"), sep=" ", dtype=np.int64).reshape(-1, 9)
        if not np.array_equal(parsed[:, 0::3], expected):
            raise ValueError("OBJ and saved topology differ")
        if not np.array_equal(parsed[:, 1::3], expected):
            raise ValueError("OBJ and saved UV indices differ")
    elif _FACE_V_VN.match(f_bytes):
        parsed = np.fromstring(f_bytes.replace(b"//", b" ").decode("ascii"), sep=" ", dtype=np.int64).reshape(-1, 6)
        if not np.array_equal(parsed[:, 0::2], expected):
            raise ValueError("OBJ and saved topology differ")
    else:
        _verify_faces_fallback(f_lines, expected)


def chart_record(path: Path, *, batch: _BatchContext | None = None) -> tuple[dict, dict]:
    directory, name = path.parent, path.stem
    identity_path = member(directory, "IDENTITY.json")
    identity = batch.document(identity_path) if batch is not None else document(identity_path)
    if identity.get("algorithm") != "lscm-linked-charts-v2":
        raise ValueError("Unsupported chart publication")
    rows = journal(
        member(directory, "atlas.sqlite"),
        "SELECT sha,faces,exports FROM charts WHERE name=?",
        (name,),
        batch=batch,
    )
    if len(rows) != 1:
        raise ValueError("Chart is not committed")
    return identity, dict(sha=rows[0][0], faces=rows[0][1], exports=json.loads(rows[0][2]))


def load_chart(root: Path, path: Path, *, with_texture=True, texture_size=None) -> dict:
    _, record = chart_record(path)
    directory, name = path.parent, path.stem
    needed = [member(directory, name + suffix) for suffix in (".npz", ".obj", "-flat.obj")]
    image_name = name + ".png"
    if with_texture and image_name in record["exports"]:
        needed.append(member(directory, image_name))
    admit_publication(needed)
    data = arrays(member(directory, name + ".npz"), expected=record["sha"])
    model = geometry(data, "vertices")
    for suffix in (".obj", "-flat.obj"):
        artifact = member(directory, name + suffix)
        raw = read(artifact, record["exports"][artifact.name])
        reference = (
            model
            if suffix == ".obj"
            else {**model, "positions": np.column_stack((model["flat"], np.zeros(len(model["flat"]))))}
        )
        verify_obj(raw, reference)
    if len(model["indices"]) != record["faces"]:
        raise ValueError("Chart face count differs")
    if image_name in record["exports"]:
        if with_texture:
            image = picture(member(directory, image_name), record["exports"][image_name])
            model["texture"] = image
            texture_size = image.size
        if texture_size:
            uv = model["flat"]
            scale = 253 / max(float(np.ptp(uv, axis=0).max()), 1e-12)
            model["texcoords"] = ((uv - uv.min(0)) * scale + 1.5) / np.array(texture_size)
    return model


def original_record(path: Path, *, batch: _BatchContext | None = None) -> dict:
    level = path.parent
    parent = level.parent
    record = document(member(level, "LEVEL.json"))
    sha = hashlib.sha256(read(level / "LEVEL.json", limit=4 << 20)).hexdigest()
    original_path = member(parent, "ORIGINAL.json")
    index = (batch.document(original_path) if batch is not None else document(original_path)).get(
        "level_receipt_sha256", {}
    )
    rows = journal(
        member(parent, "publications.sqlite"),
        "SELECT receipt_sha FROM levels WHERE name=?",
        (level.name,),
        batch=batch,
    )
    if index.get(level.name) != sha or rows != [(sha,)]:
        raise ValueError("Level publication is not committed")
    if not isinstance(record.get("identity"), dict) or not record["identity"].get("mesh_sha256"):
        raise ValueError("Level has no mesh identity")
    return record


def load_original(root: Path, path: Path, *, with_texture=True, texture_size=None) -> dict:
    record = original_record(path)
    needed = [path]
    if with_texture:
        needed += [member(path.parent, name) for name in ("image.png", "mask.png")]
    admit_publication(needed)
    data = arrays(path, expected=record["files"]["map.npz"])
    model = geometry(data, "world")
    canvas = record["rendering"]["canvas"]
    texture_size = (canvas["width"], canvas["height"])
    if with_texture:
        image = picture(member(path.parent, "image.png"), record["files"]["image.png"])
        mask = picture(member(path.parent, "mask.png"), record["files"]["mask.png"])
        if mask.size != image.size or image.size != texture_size:
            raise ValueError("CT mask/image/canvas dimensions differ")
        rgba = np.array(image)
        rgba[:, :, 3] = (np.asarray(mask)[:, :, 0] == 2) * 255
        model["texture"] = Image.fromarray(rgba)
    pitch = float(canvas["pitch"])
    if not math.isfinite(pitch) or pitch <= 0:
        raise ValueError("Invalid saved texture pitch")
    uv = model["flat"]
    columns = (uv[:, 0] - canvas.get("global_u0", canvas["u0"])) / pitch - canvas.get("column_offset", 0)
    rows = (canvas.get("global_v_top", canvas["v_top"]) - uv[:, 1]) / pitch - canvas.get("row_offset", 0)
    model["texcoords"] = (np.column_stack((columns, rows)) + 0.5) / np.array(texture_size)
    return model


def surface_record(path: Path) -> dict:
    record = document(member(path.parent, "receipt.json"))
    if record.get("schema") != "winding.surface-export.v1" or record.get("status") != "EXPORTED_UNCERTIFIED":
        raise ValueError("Surface export is not complete")
    return record


def load_surface(root: Path, path: Path, *, with_texture=True, texture_size=None) -> dict:
    record = surface_record(path)
    directory, files = path.parent, record["artifacts"]

    def expected(name):
        return files[name]["sha256"]

    needed = [path, member(directory, "surface.npz")]
    if record.get("projection", {}).get("status") == "PASS":
        needed.append(member(directory, "uv.npz"))
        if "ct_preview.png" in files and record.get("preview"):
            needed.append(member(directory, "grid.npz"))
            if with_texture:
                needed.append(member(directory, "ct_preview.png"))
    admit_publication(needed)
    model = geometry(arrays(member(directory, "surface.npz"), expected=expected("surface.npz")), "vertices_xyz")
    verify_obj(read(path, expected("surface.obj")), model)
    if record.get("projection", {}).get("status") != "PASS":
        return model
    uv = arrays(member(directory, "uv.npz"), expected=expected("uv.npz"))
    if not np.array_equal(uv["faces"], model["indices"]):
        raise ValueError("UV topology differs")
    model = geometry({**uv, "vertices_xyz": model["positions"]}, "vertices_xyz")
    if "ct_preview.png" in files and record.get("preview"):
        if with_texture:
            image = picture(member(directory, "ct_preview.png"), expected("ct_preview.png"))
            model["texture"] = image
            texture_size = image.size
        grid = arrays(member(directory, "grid.npz"), expected=expected("grid.npz"))
        origin = np.asarray(grid["uv_origin"])
        pitch = float(grid["pitch"])
        if origin.shape != (2,) or not np.isfinite(origin).all() or not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("Invalid raster transform")
        if texture_size and grid["valid"].shape != (texture_size[1], texture_size[0]):
            raise ValueError("Raster/texture dimensions differ")
        if texture_size:
            model["texcoords"] = ((model["flat"] - origin) / pitch + 0.5) / np.array(texture_size)
    return model


def pack(model: dict) -> bytes:
    positions = model["positions"]
    size = positions.size * 4 + model["indices"].size * 4
    size += sum(model[key].size * 4 for key in ("flat", "texcoords") if key in model)
    if size * 4 + sum(a.nbytes for a in model.values() if isinstance(a, np.ndarray)) > WORKING:
        raise ValueError("Display working set exceeds 512MiB")
    center = (positions.min(0) + positions.max(0)) / 2
    arrays_out = {
        "positions": np.asarray(positions - center, dtype="<f4"),
        "indices": np.asarray(model["indices"], dtype="<u4"),
    }
    header = dict(
        schema="studio-mesh-display-v1",
        vertices=len(positions),
        faces=len(model["indices"]),
        center_xyz=center.tolist(),
        arrays={},
    )
    if "flat" in model:
        flat = model["flat"]
        fc = (flat.min(0) + flat.max(0)) / 2
        arrays_out["flat"] = np.asarray(flat - fc, dtype="<f4")
        header["flat_center"] = fc.tolist()
    if "texcoords" in model:
        arrays_out["texcoords"] = np.asarray(model["texcoords"], dtype="<f4")
    size = 0
    for name, array in arrays_out.items():
        if not np.isfinite(array).all():
            raise ValueError("Display coordinates exceed float32")
        header["arrays"][name] = dict(
            offset=size, count=array.size, item_size=array.dtype.itemsize, dtype=array.dtype.str
        )
        size += array.nbytes
    if size * 4 + sum(a.nbytes for a in model.values() if isinstance(a, np.ndarray)) > WORKING:
        raise ValueError("Display working set exceeds 512MiB")
    raw = json.dumps(header, allow_nan=False).encode()
    raw += b" " * (-len(raw) % 4)
    return len(raw).to_bytes(4, "little") + raw + b"".join(a.tobytes() for a in arrays_out.values())


def original_notice(record: dict) -> str:
    mapping, coverage = record.get("mapping", {}), record.get("coverage", {})
    if not isinstance(mapping, dict) or not isinstance(coverage, dict):
        raise ValueError("Invalid saved mapping/coverage record")
    fields = {
        "Unmapped faces in chosen component": mapping.get("unmapped_source_faces"),
        "Source components": coverage.get("total_source_components"),
        "Unplaced other-component area (µm²)": coverage.get("unplaced_other_component_area_um2"),
        "Topological cut area (world²)": mapping.get("topology_masked_area_world2"),
        "Unplaced mapping piece area (world²)": mapping.get("unplaced_connected_piece_area_world2"),
    }
    notice = "Saved mapped subset; producer cuts are preserved."
    mapped = mapping.get("mapping_domain_faces")
    total = coverage.get("total_source_faces", mapping.get("source_faces"))
    if isinstance(mapped, int) and isinstance(total, int):
        notice += f" Mapped faces: {mapped} / {total}."
    for label, value in fields.items():
        if isinstance(value, int) and abs(value) < 1 << 63 or isinstance(value, float) and math.isfinite(value):
            notice += f" {label}: {value}."
    return notice


def _describe_one(root: Path, path: Path, uncommitted_ok: bool = False, *, batch: _BatchContext | None = None) -> dict:
    out = dict(
        format="obj",
        family="obj",
        files=[str(path)],
        flat=False,
        textured=False,
        texture_path=None,
        texture=None,
        error=None,
        texture_error=None,
        notice=None,
        faces=None,
    )
    files = [path]
    try:
        if path.parent.name == "flat" and path.name.startswith("chart-"):
            _, record = chart_record(path, batch=batch)
            files += [secure_join(path.parent, name) for name in record["exports"]]
            files += [
                member(path.parent, path.stem + ".npz"),
                path.parent / "IDENTITY.json",
                path.parent / "atlas.sqlite",
            ]
            out.update(format="packed", family="chart", faces=record["faces"], flat=True)
            out["textured"] = path.stem + ".png" in record["exports"]
            out["texture_path"] = str(path.with_suffix(".png")) if out["textured"] else None
        elif path.name == "surface.obj" and (path.parent / "receipt.json").is_file():
            record = surface_record(path)
            files += [secure_join(path.parent, name) for name in record["artifacts"]]
            files += [path.parent / "receipt.json"]
            out.update(format="packed", family="surface")
            out["flat"] = record.get("projection", {}).get("status") == "PASS"
            out["textured"] = out["flat"] and "ct_preview.png" in record["artifacts"] and bool(record.get("preview"))
            out["texture_path"] = str(path.parent / "ct_preview.png") if out["textured"] else None
        elif path.name == "map.npz":
            record = original_record(path, batch=batch)
            files += [secure_join(path.parent, name) for name in record["files"]]
            files += [
                path.parent / "LEVEL.json",
                path.parent.parent / "ORIGINAL.json",
                path.parent.parent / "publications.sqlite",
            ]
            out.update(format="packed", family="original", notice=original_notice(record), flat=True)
            out["textured"] = "image.png" in record["files"] and "mask.png" in record["files"]
            out["texture_path"] = str(path.parent / "image.png") if out["textured"] else None
        elif not uncommitted_ok:
            raise ValueError("Uncommitted mesh requires an exited, non-writing attempt")
        if path.stat().st_size > ENCODED:
            raise ValueError("Encoded mesh exceeds 256MiB")
    except (ValueError, OSError, KeyError, TypeError, IndexError, sqlite3.Error) as exc:
        out["error"] = str(exc)[:250]
    if out["textured"]:
        try:
            texture = secure_join(root, str(Path(out["texture_path"]).relative_to(root)), must_exist=True)
            with Image.open(texture) as image:
                if image.format != "PNG" or max(image.size) > 4096:
                    raise ValueError("Texture exceeds the 4096×4096 display budget")
                out["texture"] = dict(width=image.width, height=image.height)
        except (ValueError, OSError, Image.DecompressionBombError) as exc:
            out["texture_error"] = str(exc)[:250]
        except ScienceError as exc:
            if exc.status != 404:
                raise
            out["texture_error"] = "CT texture unavailable"
    out["files"] = [str(file) for file in sorted(set(files))]
    return out


def describe(root: str, path: str, uncommitted_ok: bool = False) -> dict:
    """Publication family, member files and display availability of one mesh candidate."""
    return _describe_one(Path(root), Path(path), uncommitted_ok)


def describe_batch(root: str, paths: list[str], uncommitted_ok: bool = False) -> list[dict | None]:
    """Describe up to 100 mesh candidates in input order, reusing per-directory catalog connections."""
    if not isinstance(paths, list):
        raise ValueError("paths must be a list")
    if len(paths) > MAX_DESCRIBE_BATCH:
        raise ValueError(f"Batch describe exceeds {MAX_DESCRIBE_BATCH} paths")
    if not paths:
        return []
    root_path = Path(root)
    results: list[dict | None] = []
    with _BatchContext() as batch:
        for raw_path in paths:
            try:
                results.append(_describe_one(root_path, Path(raw_path), uncommitted_ok, batch=batch))
            except (ScienceError, OSError, ValueError, KeyError, TypeError, IndexError, sqlite3.Error):
                results.append(None)
    return results


def load_chart_texture(root: Path, path: Path) -> bytes:
    _, record = chart_record(path)
    directory, name = path.parent, path.stem
    image_name = name + ".png"
    if image_name not in record["exports"]:
        raise ValueError("CT texture unavailable")
    image_path = member(directory, image_name)
    admit_publication([image_path])
    return png_bytes(image_path, record["exports"][image_name])


def load_original_texture(root: Path, path: Path) -> bytes:
    record = original_record(path)
    files = record["files"]
    if "image.png" not in files or "mask.png" not in files:
        raise ValueError("CT texture unavailable")
    image_path = member(path.parent, "image.png")
    mask_path = member(path.parent, "mask.png")
    admit_publication([image_path, mask_path])
    canvas = record["rendering"]["canvas"]
    texture_size = (canvas["width"], canvas["height"])
    image = picture(image_path, files["image.png"])
    mask = picture(mask_path, files["mask.png"])
    if mask.size != image.size or image.size != texture_size:
        raise ValueError("CT mask/image/canvas dimensions differ")
    rgba = np.array(image)
    rgba[:, :, 3] = (np.asarray(mask)[:, :, 0] == 2) * 255
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG")
    return buffer.getvalue()


def load_surface_texture(root: Path, path: Path) -> bytes:
    record = surface_record(path)
    directory, files = path.parent, record["artifacts"]
    if (
        record.get("projection", {}).get("status") != "PASS"
        or "ct_preview.png" not in files
        or not record.get("preview")
    ):
        raise ValueError("CT texture unavailable")
    image_path = member(directory, "ct_preview.png")
    admit_publication([image_path])
    return png_bytes(image_path, files["ct_preview.png"]["sha256"])


def render(root: str, path: str, family: str, part: str, texture_size: list | None = None) -> tuple[bytes, str]:
    """Packed display geometry or the CT texture PNG of one committed publication."""
    if part == "texture":
        texture_loader = {
            "chart": load_chart_texture,
            "surface": load_surface_texture,
            "original": load_original_texture,
        }[family]
        return texture_loader(Path(root), Path(path)), "image/png"
    if part == "geometry":
        loader = {"chart": load_chart, "surface": load_surface, "original": load_original}[family]
        loaded = loader(
            Path(root),
            Path(path),
            with_texture=False,
            texture_size=tuple(texture_size) if texture_size else None,
        )
        return pack(loaded), "application/octet-stream"
    raise ValueError("CT texture unavailable")

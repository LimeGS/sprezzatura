"""Exercise the SDK and its native engine inside the final offline runtime."""

import hashlib
import importlib.metadata
import json
import shutil
import sys
import tempfile
from importlib.machinery import PathFinder
from pathlib import Path


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_modules(root, files):
    # An installation can change a directory within one filesystem clock tick.
    PathFinder.invalidate_caches()
    # The installed SDK is a flat package. Reject residual packages or native
    # extensions that would take precedence over a matching module on disk.
    for item in files:
        if not item.startswith("sprezzatura/") or not item.endswith(".py"):
            continue
        path = root / item
        if path.name == "__init__.py" and path.parent == root / "sprezzatura":
            continue
        if path.parent != root / "sprezzatura":
            raise ValueError("unexpected nested SDK package")
        spec = PathFinder.find_spec(path.stem, [str(path.parent)])
        if (
            spec is None
            or not spec.origin
            or Path(spec.origin).resolve() != path.resolve()
        ):
            raise ValueError(f"shadowed SDK module: {item}")


def verify(provenance):
    prefix = Path(sys.prefix).resolve()
    binary = prefix / "bin/sprezzatura-native"
    digest = (provenance / "sprezzatura-native.sha256").read_text().split()[0]
    if (
        shutil.which(binary.name) != str(binary)
        or binary.is_symlink()
        or sha(binary) != digest
    ):
        raise ValueError("unexpected native executable")
    context = json.loads((provenance / "science.json").read_bytes())
    libraries = ["libwf_solver", "libwf_ct"]
    if context["variant"] == "cuda":
        libraries.append("libwf_cuda")
    for name in libraries:
        path = prefix / "lib" / f"{name}.so"
        expected = (provenance / f"{name}.sha256").read_text().split()[0]
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(prefix)
            or sha(path) != expected
        ):
            raise ValueError(f"unexpected native library: {name}")
    library = prefix / "lib/libwf_solver.so"
    record = context["sdk"]
    dist = importlib.metadata.distribution("sprezzatura")
    if (
        dist.version != record["version"]
        or "sprezzatura/__init__.py" not in record["files"]
    ):
        raise ValueError("wrong SDK distribution")
    for item, expected in record["files"].items():
        path = Path(dist.locate_file(item))
        if not path.resolve().is_relative_to(prefix) or sha(path) != expected:
            raise ValueError(f"wrong installed SDK payload: {item}")
    verify_modules(Path(dist.locate_file("")), record["files"])
    import sprezzatura as sp

    if (
        Path(sp.__file__).resolve()
        != Path(dist.locate_file("sprezzatura/__init__.py")).resolve()
    ):
        raise ValueError("SDK import origin differs")
    from sprezzatura.field import library_digest
    from sprezzatura.solver import solve_rows

    # library_digest probes two CPU nodes. The separate session below uses three.
    if library_digest("cpu") != sha(library):
        raise ValueError("unexpected CPU field solver")
    if context["variant"] == "cuda" and library_digest("cuda:0", probe=False) != sha(
        prefix / "lib/libwf_cuda.so"
    ):
        raise ValueError("unexpected CUDA field solver")

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        problem = root / "sample.rows"
        problem.write_text("WFROWS1 1 1 3 1 2\n0 1\n1 1 2 0 -1 1 1\n1 1 2 1 -1 2 1\n")
        session = sp.Session(problem, root / "state", backend="cpu")
        if session.solve(0).converged:
            raise ValueError("unexpected initial convergence")
        result = session.extend_budget(10)
        snap = session.snapshot()
        if (
            not result.converged
            or solve_rows(problem.read_bytes(), 10, library=library) != result
            or session.verify() != result
            or snap.field != result.field
            or any(abs(x - i) > 1e-11 for i, x in enumerate(result.field, 1))
        ):
            raise ValueError("native solve or restart failed")
    return {
        "binary_sha256": digest,
        "sdk_sha256": record["sha256"],
        "native_sources": context["native_sources"],
        "revision": context["revision"],
        "status": "PASS",
    }


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), sort_keys=True))

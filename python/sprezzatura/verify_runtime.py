"""Exercise the SDK and its native engine inside the final offline runtime."""

import hashlib
import importlib.metadata
import importlib.util
import json
import re
import subprocess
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
        path = root / item
        if path.parent != root / "sprezzatura":
            raise ValueError("unexpected nested SDK package")
        if path.name == "__init__.py":
            spec = importlib.util.find_spec("sprezzatura")
        else:
            spec = PathFinder.find_spec(path.stem, [str(path.parent)])
        if spec is None or not spec.origin or Path(spec.origin) != path:
            raise ValueError(f"shadowed SDK module: {item}")


def verify(provenance):
    prefix = Path(sys.prefix).resolve()
    context = json.loads((provenance / "science.json").read_bytes())
    record = context["sdk"]
    if (
        context["variant"] not in ("cpu", "cuda")
        or not re.fullmatch("[0-9a-f]{40}", context["revision"])
        or not context["native_sources"]
        or not all(
            re.fullmatch("[0-9a-f]{40}", tree)
            for tree in context["native_sources"].values()
        )
        or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
        or record["distribution"] != "sprezzatura"
    ):
        raise ValueError("invalid runtime provenance")
    wheel = f"sprezzatura-{record['version']}-py3-none-any.whl"
    expected = f"./sdk/{wheel} --hash=sha256:{record['sha256']}\n"
    pins = provenance / "science.txt"
    if (
        record["wheel"] != wheel
        or pins.is_symlink()
        or pins.read_bytes() != expected.encode()
    ):
        raise ValueError("SDK installation pin differs from runtime provenance")
    checker = provenance / "verify_native.sh"
    for path in (checker, Path(__file__)):
        if path.is_symlink() or sha(path) != context["verifiers"][path.name]:
            raise ValueError(f"unexpected runtime verifier: {path.name}")
    digest, solver, _, *cuda = subprocess.check_output(
        ["/bin/sh", checker, context["variant"], prefix, provenance], text=True
    ).splitlines()

    dist = importlib.metadata.distribution("sprezzatura")
    root = Path(dist.locate_file(""))
    modules = {
        p for p in record["files"] if p.startswith("sprezzatura/") and p.endswith(".py")
    }
    installed = {str(p.relative_to(root)) for p in (root / "sprezzatura").glob("*.py")}
    if (
        dist.version != record["version"]
        or "sprezzatura/__init__.py" not in modules
        or modules != installed
    ):
        raise ValueError("wrong SDK distribution")
    for item, expected in record["files"].items():
        path = Path(dist.locate_file(item))
        if (
            path.is_symlink()
            or not path.resolve().is_relative_to(prefix)
            or sha(path) != expected
        ):
            raise ValueError(f"wrong installed SDK payload: {item}")
    verify_modules(root, modules)
    # Ignore unverified bytecode, including a cache with a matching timestamp.
    sys.pycache_prefix = "/dev/null"
    import sprezzatura as sp

    if (
        Path(sp.__file__).resolve()
        != Path(dist.locate_file("sprezzatura/__init__.py")).resolve()
    ):
        raise ValueError("SDK import origin differs")
    from sprezzatura.field import library_digest
    from sprezzatura.solver import solve_rows

    # library_digest probes two CPU nodes. The separate session below uses three.
    library = prefix / "lib/libwf_solver.so"
    if library_digest("cpu") != solver:
        raise ValueError("unexpected CPU field solver")
    if context["variant"] == "cuda" and cuda != [library_digest("cuda:0", probe=False)]:
        raise ValueError("unexpected CUDA field solver")

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        problem = root / "sample.rows"
        problem.write_text("WFROWS1 1 1 3 1 2\n0 1\n1 1 2 0 -1 1 1\n1 1 2 1 -1 2 1\n")
        session = sp.Session(problem, root / "state", backend="cpu")
        if session.binary_sha256 != digest:
            raise ValueError("unexpected SDK executable")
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

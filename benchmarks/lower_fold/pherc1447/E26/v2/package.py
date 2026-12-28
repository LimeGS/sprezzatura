"""Build an immutable Linux transfer archive. Skip local kernels, caches and results."""

import gzip
import hashlib
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
code = ROOT / "code"
target = ROOT / "e26.tar.gz"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


files = sorted(
    [
        *code.glob("*.py"),
        code / "remote.sh",
        *code.glob("refs/*.npz"),
        *(
            p
            for p in (code / "kit-nativo").rglob("*")
            if p.is_file()
            and p.suffix not in {".pyc", ".so"}
            and not any(x.startswith(".") for x in p.relative_to(code).parts)
        ),
    ]
)
if any(f.is_symlink() for f in files):
    raise ValueError("unexpected symlinks")
manifest = code / "BUNDLE.sha256"
manifest.write_text("".join(f"{sha(f)}  {f.relative_to(code)}\n" for f in files))
with (
    target.open("xb") as blob,
    gzip.GzipFile(filename="", mode="wb", fileobj=blob, mtime=0) as gz,
    tarfile.open(fileobj=gz, mode="w") as archive,
):
    for path in [manifest, *files]:
        info = archive.gettarinfo(str(path), str(path.relative_to(code)))
        info.uid = info.gid = info.mtime = 0
        info.uname = info.gname = ""
        info.mode = 0o600
        with path.open("rb") as stream:
            archive.addfile(info, stream)
(ROOT / "e26.tar.gz.sha256").write_text(f"{sha(target)}  {target.name}\n")

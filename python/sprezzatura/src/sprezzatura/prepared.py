"""Bridge the scientific NPY recipe to the installed CPU solver.

Only the explicit prepared-data path imports scientific dependencies. Each
invocation reconstructs the operator from verified inputs and checks the
decoded field against the original, unexpanded stencil constraints.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from .problem import SPILL_MIB


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _byte_cap(spill):
    return (SPILL_MIB if spill else 24) << 20


def _array_header(src, size, label):
    import numpy as np

    version = np.lib.format.read_magic(src)
    if version not in ((1, 0), (2, 0)):
        raise ValueError(f"unsupported {label} header")
    # NumPy checks its header limit only after requesting the declared bytes.
    offset = src.tell()
    if int.from_bytes(src.read(2 * version[0]), "little") > 10000:
        raise ValueError(f"oversized {label} header")
    src.seek(offset)
    read = (
        np.lib.format.read_array_header_1_0
        if version == (1, 0)
        else np.lib.format.read_array_header_2_0
    )
    shape, fortran, dtype = read(src)
    if (
        dtype.kind not in "iuf"
        or any(type(n) is not int or n < 0 for n in shape)
        or src.tell() + math.prod(shape) * dtype.itemsize != size
    ):
        raise ValueError(f"invalid {label} array")
    return shape, fortran, dtype


@dataclass(frozen=True)
class PreparedRun:
    """Build, resume and verify resident or spilled sessions with libsprezzatura.

    Solver controls belong to the native recipe. Budgets are absolute.
    """

    config: str | Path
    workspace: str | Path

    def execute(
        self,
        action: str,
        iterations: int | None = None,
        *,
        until: str | None = None,
        chunk: int | None = None,
    ) -> dict:
        from . import commands
        from .science import _check_cursor, _confirm, _directory, _receipt

        if action not in ("build", "resume", "verify"):
            raise ValueError("unknown prepared action")
        if until is not None and (
            action != "resume"
            or until not in ("prepare", "field", "mesh", "flatten", "render")
        ):
            raise ValueError("until requires a valid resume stage")
        if chunk is not None and (
            action != "verify" or type(chunk) is not int or not 1 <= chunk <= 65536
        ):
            raise ValueError("chunk requires verification and a size in [1,65536]")
        if action == "verify" and iterations is not None:
            raise ValueError("verification takes no budget")
        if iterations is not None and (
            type(iterations) is not int or not 0 <= iterations <= 1_000_000
        ):
            raise ValueError("provide an absolute iteration budget in [0,1000000]")
        workspace = _directory(self.workspace)
        config = Path(self.config).expanduser().resolve(strict=True)
        if action != "build":
            plan = _confirm(config, workspace)
        elif iterations is not None:
            plan = _receipt(commands.plan(config=config))
        if iterations is not None and (plan["solver"] or {}).get("mode") != "session":
            raise ValueError("Absolute iteration budget requires a CPU session")
        if until is not None and until not in plan["stages"]:
            raise ValueError("Stage is not in the selected route")
        if action == "build":
            return _receipt(
                commands.prepared_build(
                    config=config, output=workspace, iterations=iterations
                )
            )
        if action == "resume":
            _check_cursor(workspace, iterations, until)
            return _receipt(
                commands.prepared_resume(
                    output=workspace, iterations=iterations, until=until
                )
            )
        return _receipt(commands.prepared_verify(output=workspace, chunk=chunk))

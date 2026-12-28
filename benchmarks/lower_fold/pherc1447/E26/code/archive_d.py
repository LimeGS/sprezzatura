"""D-only historical comparison. Excluded from the converged pilot."""

import os
import sys
from pathlib import Path

import campaign as c
import identity


def main(lab, archive):
    from fullrun import rel_hash_map

    root = lab / "d-diagnostic"
    cases = {}
    for coord, source in [((168, 9, 5), "real100"), ((169, 9, 5), "more")]:
        name = c.block(coord)
        folder = root / "pilot" / name
        folder.mkdir(parents=True, exist_ok=True)
        data = []
        for group, src in (("AB", source), ("CD", "diag")):
            path = lab / src / "pilot" / name / group
            d = c.read(path / name / "done.json")
            cfg = c.read(path / "settings.json")
            c.require(
                cfg["only"] == d["coord"] == list(coord)
                and cfg["paired_E24"] == (group == "CD"),
                name,
            )
            c.require(
                d["signature"] == c.digest(path / "settings.json")
                and rel_hash_map(path / name) == d["output_sha256"],
                name,
            )
            c.require(
                set(d["levels"]) == {"-90", "-91"}
                and all(x["status"] == "atlas" for x in d["levels"].values()),
                name,
            )
            data.append(d)
            cases[name + "/" + group] = c.read(path / "summary.json")["unconverged"]
            dst = folder / group
            if not dst.is_symlink():
                dst.symlink_to(os.path.relpath(path, folder))
            c.require(dst.resolve() == path.resolve(), name)
        c.require(
            all(
                data[0][k] == data[1][k]
                for k in ("ct_sha256", "field_sources", "ct_sources", "range")
            ),
            name,
        )
    c.save(root / "EXCLUDED.json", {"accepted": False, "nonconverged": cases})
    # All archived D anchors lie in the two cores, at least 18 CT voxels
    # inside their combined outer box. Only distances <= 2 enter classification.
    identity.PILOT = {(168, 9, 5), (169, 9, 5)}
    identity.audit(root, archive)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))

"""Score a frozen study arm and its BF16 shadow on all reserved S3 windows."""

import argparse
import json
from pathlib import Path

from .bench import Bench
from .data import Cohort
from .export import load, sha, write_json
from .train import Artifact, configure


def frozen(root, pin, label, cohort, bin_dir):
    doc = root / "summary.json"
    if sha(doc) != pin:
        raise ValueError("study SHA256 mismatch")
    study = json.loads(doc.read_text())
    if (
        study["schema"] != "fiber9q-study-v1"
        or study["test_opened"]
        or study["cohort"] != cohort.fingerprint
        or study["config"]["windows"] is not None
    ):
        raise ValueError("need a complete, matched study with the test set sealed")
    if label not in study["results"] or not label.isalnum():
        raise ValueError("unknown variant")
    row = study["results"][label]
    if label != "A" and (
        not row["passed_geometry"]
        or row["search_status"] != "candidate"
        or not row["against_A"]["passed"]
    ):
        raise ValueError("unvalidated or diagnostic profile cannot open the test set")
    bench = Bench(bin_dir, study["device"], study["config"])
    if study["worker"] != sha(bench.worker) or study["ridge"] != sha(bench.ridge):
        raise ValueError("worker differs from the frozen run")
    path = (root / row["ckpt"]).resolve()
    profile = root / label / "profile.json"
    if not path.is_relative_to(root.resolve()) or sha(profile) != row["profile_sha256"]:
        raise ValueError("profile or checkpoint path changed")
    _, state = load(path, row["checkpoint_sha256"])
    if (
        state["cohort"] != cohort.fingerprint
        or state["step"] != study["config"]["steps"]
        or state["training"] != study["config"]
    ):
        raise ValueError("wrong data or incomplete training")
    return (
        bench,
        Artifact(path, row["checkpoint_sha256"], state["seconds"], state["step"]),
        json.loads(profile.read_text()),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("study", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("variant")
    parser.add_argument("--bin", type=Path, default=Path("build/cpp"))
    args = parser.parse_args()
    cohort = Cohort(args.manifest)
    bench, artifact, layers = frozen(
        args.study, args.sha256, args.variant, cohort, args.bin
    )
    configure(bench.cfg["seed"])
    # One exclusive receipt per study. Record the choice before reading any patch.
    dest = args.study / "final"
    dest.mkdir(exist_ok=False)
    write_json(
        dest / "choice.json", {"study_sha256": args.sha256, "variant": args.variant}
    )
    batches = list(cohort.windows("test", bench.cfg["side"], final=True))
    write_json(dest / "windows.json", [b["window"] for b in batches])
    _, report = bench.measure(dest / args.variant, artifact, layers, batches)
    write_json(dest / "report.json", {**report, "qualified": False})


if __name__ == "__main__":
    main()

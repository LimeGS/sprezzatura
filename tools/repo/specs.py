"""Read the Markdown requirement tables. Never run commands from the input."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import re
import stat
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]
LOCK = "docs/specification.lock.json"
STANDARD = "docs/specification.md"
DECLARATION = (
    "The key words MUST, MUST NOT, SHOULD, SHOULD NOT and MAY are to be interpreted "
    "as described in BCP 14, RFC 2119 and RFC 8174, when they appear in uppercase."
)
FIELDS = (
    "Scope",
    "Inputs",
    "Preconditions",
    "Postconditions",
    "Invariants",
    "Failures",
    "Effects",
    "Implementation",
)
COLUMNS = ("ID", "Source", "Statement", "Acceptance", "Method", "Check")
RID = r"[A-Z][A-Z0-9]*-(?:(?!000)[0-9]{3}|[1-9][0-9]{3,})"
CID = rf"C-{RID}"
HEX = r"[0-9a-f]{64}"
METHODS = {"INSPECTION", "ANALYSIS", "DEMONSTRATION", "TEST"}
MODAL = re.compile(r"\b(?:MUST NOT|SHOULD NOT|MUST|SHOULD|MAY)\b")
PLACEHOLDER = re.compile(
    r"\b(?:tbd|todo|fixme|placeholder|tbc|xxx|lorem ipsum)\b|^(?:n/?a|none|null|unknown|pending|pass|fail|ok|example|test|true|false|works|as expected|valid|success|see above|see test|skipped|not[ _-]?(?:run|executed|tested)|no tests (?:ran|run)|0 tests|blocked|pass(?:ed)?|failed|unavailable|unsupported)[. ]*$|^\W*$",
    re.IGNORECASE,
)
VAGUE = re.compile(
    r"\b(?:as appropriate|whenever possible|if necessary|try to|make sure|properly|correctly|"
    r"efficiently|quickly|reasonable|robust|scalable|optimized|best practices|user-friendly|"
    r"high performance|sufficient|adequate|seamless|production-ready|etc)\b",
    re.IGNORECASE,
)
LOCKED = ("components/core/", "components/cli/", "studio/")
RECORDS = ("records/evidence/", "docs/adr/")
ADMIN = (
    "docs/migration/STATUS.md",
    "records/state.json",
    "records/status-history.md",
    "records/path-moves.csv",
    "docs/spec-audit.md",
)
RESULTS = "records/spec-reports/"
SAFE = r"[A-Za-z0-9_.@+-]+(?:/[A-Za-z0-9_.@+-]+)*"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encoded(data) -> bytes:
    return json.dumps(
        data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def unique(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate key {key!r}")
        obj[key] = value
    return obj


def invalid_number(token):
    raise ValueError(f"invalid number {token}")


def decode(raw):
    return json.loads(
        raw.decode("utf-8"),
        object_pairs_hook=unique,
        parse_constant=invalid_number,
        parse_float=invalid_number,
    )


def exact(obj, keys):
    require(
        type(obj) is dict and set(obj) == set(keys.split()), f"expected exactly {keys}"
    )
    return obj


def value(text, label):
    require(
        isinstance(text, str)
        and text == text.strip()
        and text.isprintable()
        and any(c.isalnum() for c in text)
        and not PLACEHOLDER.search(text.strip("`*_~[](){}!?.,:; \"'")),
        f"{label}: empty or placeholder value",
    )
    return text


def regular(root: Path, name: str, *, limit=None, attachment=False) -> bytes:
    """Allow only real descendants. The caller selects a trusted, stable directory."""
    require(
        type(name) is str
        and re.fullmatch(SAFE, name)
        and not {".", ".."}.intersection(name.split("/")),
        f"unsafe reference {name!r}",
    )
    path = root
    for part in name.split("/"):
        path /= part
        mode = path.lstat().st_mode
        require(not stat.S_ISLNK(mode), f"linked path {name}")
    meta = path.stat()
    require(
        stat.S_ISREG(mode) and (not attachment or meta.st_nlink == 1),
        f"not a private regular file {name}",
    )
    require(limit is None or meta.st_size <= limit, f"oversized input {name}")
    return path.read_bytes()


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args])


def tracked():
    return {os.fsdecode(p) for p in git("ls-files", "-z").split(b"\0") if p}


def reference(cell, paths):
    match = re.fullmatch(r"`([^`]+)`", cell)
    require(match and match[1] in paths, f"missing tracked reference {cell}")
    require(
        match[1] not in ADMIN and not match[1].startswith(RESULTS),
        f"volatile reference {cell}",
    )
    return match[1]


def cells(line):
    require(
        line.startswith("|") and line.endswith("|"), "expected a Markdown table row"
    )
    parts = tuple(p.strip() for p in line[1:-1].split("|"))
    require(len(parts) == len(COLUMNS), "wrong number of table columns")
    return parts


def plain(text):
    return re.sub(r"`[^`]*`|\]\([^)]+\)", " ", text)


def advice(label, text, limit):
    prose = plain(text)
    if len(prose.split()) > limit:
        yield f"{label}: review sentence length (target {limit})"
    if hit := VAGUE.search(prose):
        yield f"{label}: check observable meaning of {hit[0]!r}"


def masked(text):
    return re.sub(r"`[^`]+`", lambda m: "z" * len(m[0]), text)


def grammar(statement):
    statement = masked(statement)
    parts = MODAL.split(statement)
    require(
        len(parts) == 2
        and not re.search(
            r"\b(?:SHALL|REQUIRED|RECOMMENDED|OPTIONAL|MIGHT|CAN|MUSTN'T)\b", statement
        ),
        "expected one supported uppercase modality",
    )
    before, after = parts
    require(
        before.endswith(" ") and after.startswith(" ") and after.endswith("."),
        "malformed response or missing final period",
    )
    require(
        not re.match(r" (?:not|NOT|must|should|may|shall)\b", after, re.IGNORECASE),
        "invalid or repeated modality",
    )
    require(
        not re.search(r"\b(?:should|must|shall|may)\b", after, re.IGNORECASE),
        "extra modality in response",
    )
    require(
        len(re.findall(r"\b(?:WHEN|BEFORE|AFTER)\b", before)) <= 1,
        "multiple triggering events",
    )
    prefix = re.fullmatch(r"(?:(.+), (THEN )?the |The )(.+) ", before)
    require(prefix, "invalid condition or actor")
    trigger = re.compile(r"\b(WHERE|WHILE|WHEN|BEFORE|AFTER|IF|THEN)\b")
    if condition := prefix[1]:
        pieces = trigger.split(condition)
        tokens = " ".join(pieces[1::2])
        for part in pieces[2::2]:
            value(part.strip(" ,"), "trigger")
        require(
            not pieces[0]
            and all(
                part.strip(" ,") and (idx == len(pieces) - 1 or part.endswith(", "))
                for idx, part in enumerate(pieces)
                if idx and idx % 2 == 0
            ),
            "invalid trigger",
        )
        require(
            tokens == "IF"
            if prefix[2]
            else re.fullmatch(
                r"(?:WHERE )?(?:WHILE )?(?:(?:WHEN|BEFORE|AFTER) )?", tokens + " "
            ),
            "invalid trigger sequence",
        )
    require(not trigger.search(plain(prefix[3])), "unexpected trigger")
    value(prefix[3], "actor")
    if after not in (" fail.", " pass."):
        value(after[1:], "response")
    require(
        not re.search(
            r"\b(?:shall|must|should|may)\b", plain(prefix[3]), re.IGNORECASE
        ),
        "invalid actor modality",
    )
    return MODAL.search(statement)[0]


@dataclass
class Matrix:
    paths: set[str]
    requirements: dict = field(default_factory=dict)
    contracts: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    actions: dict = field(default_factory=dict)
    documents: set[str] = field(default_factory=set)

    def row(self, cid, fields):
        rid, source, statement, acceptance, method, check = fields
        require(
            re.fullmatch(RID, rid) and cid.split("-")[1] == rid.split("-")[0],
            f"invalid ID {rid!r} for {cid}",
        )
        require(rid not in self.requirements, f"duplicate requirement {rid}")
        require(method in METHODS, f"{rid}: invalid method")
        value(statement, "statement")
        value(acceptance, "acceptance")
        require(
            not MODAL.search(masked(acceptance)), f"{rid}: obligation in acceptance"
        )
        modal = grammar(statement)
        for text in (statement, acceptance):
            for part in re.split(r"(?<=[.!?])\s+", text):
                self.warnings.extend(advice(rid, part, 20 if text == statement else 25))
        keyword = MODAL.search(masked(statement))
        if re.search(
            r"\b(?:and|or|then)\b|;|\.\s+[A-Z]",
            plain(statement[keyword.end() :]),
            re.IGNORECASE,
        ):
            self.warnings.append(f"{rid}: check for independent responses")
        action = statement[: keyword.start()] + statement[keyword.end() :]
        key = tuple(
            part if part.startswith("`") else " ".join(part.casefold().split())
            for part in re.split(r"(`[^`]+`)", action)
        )
        if key in self.actions:
            other, previous = self.actions[key]
            require(
                previous.endswith(" NOT") == modal.endswith(" NOT"),
                f"{rid} contradicts {other}",
            )
            self.warnings.append(f"{rid}: review overlap with {other}")
        self.actions[key] = rid, modal
        self.requirements[rid] = {
            "contract": cid,
            "source": reference(source, self.paths),
            "statement": statement,
            "acceptance": acceptance,
            "method": method,
            "check": reference(check, self.paths),
            "modality": modal,
        }

    def parse(self, path, text):
        """The normative region begins at the first contract and has no free-form tail."""
        require(
            not re.search(r"^(?:    |\t| {0,3}(?:```|~~~|<))|<!--", text, re.MULTILINE),
            f"{path}: hidden or indented specification",
        )
        self.documents.add(path)
        lines = [
            (i, line.strip())
            for i, line in enumerate(text.splitlines(), 1)
            if line.strip()
        ]
        require(
            lines and lines[0][1].startswith("# ") and text.count(DECLARATION) == 1,
            f"{path}: title or BCP 14 declaration missing",
        )
        first = next(
            (n for n, (_, s) in enumerate(lines) if s.startswith("## ")), len(lines)
        )
        require(
            first < len(lines) and DECLARATION in [s for _, s in lines[:first]],
            f"{path}: no declared contracts",
        )
        for line_no, s in lines[:first]:
            if s != DECLARATION:
                require(
                    not s.startswith("|") and not MODAL.search(plain(s)),
                    f"{path}:{line_no}: obligation outside table",
                )
        i = first

        def take():
            nonlocal i
            require(i < len(lines), "incomplete contract")
            i += 1
            return lines[i - 1][1]

        try:
            while i < len(lines):
                title = re.fullmatch(rf"## ({CID}) (.+)", take())
                require(title, "malformed contract ID or heading")
                require(not MODAL.search(masked(title[2])), "obligation in title")
                cid = title[1]
                require(cid not in self.contracts, f"duplicate contract {cid}")
                record = {"document": path, "title": value(title[2], "title")}
                for name in FIELDS:
                    line = take()
                    token = f"**{name}** "
                    require(line.startswith(token), f"{cid}: expected {name}")
                    v = value(line[len(token) :], name)
                    if name == "Implementation":
                        record[name] = [reference(p, self.paths) for p in v.split(", ")]
                    else:
                        require(
                            not MODAL.search(plain(v)),
                            f"{cid}: move normative text to the table",
                        )
                        record[name] = v
                self.contracts[cid] = record
                header_idx = i
                require(
                    cells(take()) == COLUMNS
                    and all(re.fullmatch(r"-{3,}", x) for x in cells(take())),
                    f"{cid}: invalid table header",
                )
                count = 0
                while i < len(lines) and lines[i][1].startswith("|"):
                    self.row(cid, cells(take()))
                    count += 1
                require(count, f"{cid}: empty requirement set")
                require(
                    lines[i - 1][0] - lines[header_idx][0] == count + 1,
                    f"{cid}: separated table rows",
                )
        except ValueError as exc:
            line = lines[max(i - 1, 0)][0]
            raise ValueError(f"{path}:{line}: {exc}") from exc

    def lock(self):
        require(self.requirements, "empty requirement set")
        return {
            "schema": "sprezzatura-spec-1",
            "contracts": {cid: digest(encoded(c)) for cid, c in self.contracts.items()},
            "requirements": {
                rid: [r["modality"], digest(encoded(r))]
                for rid, r in self.requirements.items()
            },
        }

    def compare(self, previous, *, allow_additions=False):
        current = self.lock()
        exact(previous, "schema contracts requirements")
        require(previous["schema"] == current["schema"], "unsupported baseline")
        errors = []
        for name, pattern in (("contracts", CID), ("requirements", RID)):
            existing = previous[name]
            require(type(existing) is dict and existing, "empty baseline")
            for key, stamp in existing.items():
                require(re.fullmatch(pattern, key), f"malformed baseline ID {key}")
                if name == "requirements":
                    require(
                        type(stamp) is list
                        and len(stamp) == 2
                        and type(stamp[0]) is str
                        and MODAL.fullmatch(stamp[0]),
                        f"invalid baseline modality {key}",
                    )
                sha = stamp if name == "contracts" else stamp[1]
                require(
                    type(sha) is str and re.fullmatch(HEX, sha),
                    f"invalid baseline digest {key}",
                )
                actual = current[name].get(key)
                if actual is None:
                    errors.append(f"removed {key}")
                elif name == "requirements" and actual[0] != stamp[0]:
                    errors.append(f"{key}: modality {stamp[0]} -> {actual[0]}")
                elif actual != stamp:
                    errors.append(f"changed {key}")
            if not allow_additions:
                errors.extend(
                    f"unregistered {key}"
                    for key in sorted(current[name].keys() - existing.keys())
                )
        require(not errors, ", ".join(errors))

    def trace(self, states=None):
        states = states or {}
        reverse = {}
        entries = {}
        for rid, row in sorted(self.requirements.items()):
            contract = self.contracts[row["contract"]]
            for path in {
                contract["document"],
                row["source"],
                row["check"],
                *contract["Implementation"],
            }:
                reverse.setdefault(path, []).append(rid)
            entries[rid] = dict(
                row,
                verification="V-" + rid,
                **states.get(
                    rid,
                    {
                        "implementation": "UNKNOWN",
                        "verification_state": "NOT_RUN",
                        "disposition": "APPLY",
                    },
                ),
            )
        return {
            "requirements": entries,
            "contracts": self.contracts,
            "by_path": reverse,
        }


def links(paths):
    """Check direct local Markdown destinations outside examples in active documents."""
    active = sorted(
        p
        for p in paths
        if p.endswith(".md")
        and not p.startswith(LOCKED + RECORDS)
        and p not in {"docs/migration/STATUS.md", "records/status-history.md"}
    )
    directories = {str(a) for p in paths for a in Path(p).parents}
    found = {}
    for path in active:
        found[path] = set()
        fence = None
        for i, line in enumerate(regular(ROOT, path).decode().splitlines(), 1):
            if marker := re.match(r"\s*(`{3,}|~{3,})", line):
                if not fence:
                    fence = marker[1]
                elif marker[1].startswith(fence):
                    fence = None
                continue
            if fence:
                continue
            for match in re.finditer(
                r"\]\(\s*<?([^)> \t]*)", re.sub(r"`[^`]+`", "", line)
            ):
                href = unquote(match[1])
                if re.match(r"(?:https?://|mailto:)", href):
                    continue
                file, _, anchor = href.partition("#")
                directory = (
                    "" if path == "apps/native/README.md" else posixpath.dirname(path)
                )
                target = (
                    posixpath.normpath(posixpath.join(directory, file))
                    if file
                    else path
                )
                require(
                    href and (target in paths or target in directories),
                    f"{path}:{i}: broken destination {href!r}",
                )
                if anchor and target.endswith(".md"):
                    body = regular(ROOT, target).decode()
                    slugs = {
                        re.sub(r"[^\w -]", "", h.strip().lower()).replace(" ", "-")
                        for h in re.findall(r"^#+ (.+)", body, re.MULTILINE)
                    }
                    require(
                        anchor in slugs or f'id="{anchor}"' in body,
                        f"{path}:{i}: missing anchor {href}",
                    )
                found[path].add(target)
    return found


def collect(*, creating_lock=False):
    paths = tracked()
    docs = sorted(p for p in paths if p.startswith("docs/specs/") and p.endswith(".md"))
    require(docs, "no specification documents")
    require(
        set(docs)
        == {str(p.relative_to(ROOT)) for p in (ROOT / "docs/specs").rglob("*.md")},
        "stage all specification documents",
    )
    matrix = Matrix(paths)
    for path in docs:
        matrix.parse(path, regular(ROOT, path).decode())
    targets = links(paths | {LOCK} if creating_lock else paths)
    require(
        STANDARD in targets["README.md"] and STANDARD in targets["AGENTS.md"],
        "missing specification policy link",
    )
    for doc in docs + ["docs/glossary.md", "docs/imports.md", "docs/spec-audit.md"]:
        require(doc in targets[STANDARD], f"missing index entry for {doc}")
    visited = set()
    pending = ["AGENTS.md", "README.md"]
    while pending:
        doc = pending.pop()
        if doc not in visited:
            visited.add(doc)
            pending.extend(targets.get(doc, ()))
    for doc in sorted(targets.keys() - visited):
        matrix.warnings.append(f"{doc}: no direct Markdown route from the root guides")
    for entry in matrix.trace()["by_path"]:
        regular(ROOT, entry)
    return matrix


def snapshot(paths):
    return digest(
        encoded(
            {
                p: [bool((ROOT / p).lstat().st_mode & 0o111), digest(regular(ROOT, p))]
                for p in paths
                if p not in ADMIN and not p.startswith(RESULTS)
            }
        )
    )


def pins(matrix):
    return {
        "source_sha256": snapshot(matrix.paths),
        "specification_sha256": digest(
            encoded({p: digest(regular(ROOT, p)) for p in matrix.documents})
        ),
        "baseline_sha256": digest(regular(ROOT, LOCK)),
    }


def artifact(directory, rec, row, pins_expected):
    name = rec["evidence"]
    require(type(name) is str and name.endswith(".json"), "expected JSON result")
    raw = regular(directory, name, limit=2**20, attachment=True)
    require(rec["sha256"] == digest(raw), "wrong evidence digest")
    data = exact(
        decode(raw),
        "requirement verification check verification_state executed skipped failed observation source_sha256 specification_sha256 baseline_sha256 environment",
    )
    for key in ("requirement", "verification", "verification_state"):
        require(data[key] == rec[key], f"result mismatch: {key}")
    for key, val in pins_expected.items():
        require(data[key] == val, f"result mismatch: {key}")
    require(data["check"] == row["check"], "wrong verification reference")
    value(data["observation"], "observation")
    for k in ("executed", "skipped", "failed"):
        require(type(data[k]) is int and data[k] >= 0, f"invalid {k} count")
    require(
        data["executed"] > 0
        and data["skipped"] == 0
        and data["failed"] <= data["executed"],
        "incomplete result",
    )
    require(
        (data["failed"] == 0) == (rec["verification_state"] == "PASS"),
        "result disagrees with outcome",
    )


def evidence(raw, directory, matrix, current, expected):
    exact(expected, "source_sha256 specification_sha256 baseline_sha256 environment")
    value(expected["environment"], "environment")
    envelope = exact(
        decode(raw),
        "schema source_sha256 specification_sha256 baseline_sha256 environment records",
    )
    require(envelope["schema"] == "sprezzatura-evidence-1", "unknown evidence format")
    for key, val in expected.items():
        if key != "environment":
            require(
                type(val) is str and re.fullmatch(HEX, val) and current[key] == val,
                f"stale pin: {key}",
            )
        require(envelope[key] == val, f"unexpected {key}")
    result = {}
    records = envelope["records"]
    require(type(records) is list and records, "empty evidence")
    for rec in records:
        require(
            type(rec) is dict and type(rec.get("requirement")) is str, "invalid record"
        )
        rid = rec["requirement"]
        require(
            rid in matrix.requirements and rid not in result,
            f"unknown or duplicate requirement {rid}",
        )
        row = matrix.requirements[rid]
        keys = "requirement verification verification_state disposition implementation"
        state = rec.get("verification_state")
        ran = state in ("PASS", "FAIL")
        exact(rec, keys + (" evidence sha256" if ran else " reason"))
        require(rec["verification"] == "V-" + rid, "wrong verification ID")
        impl = rec["implementation"]
        how = rec["disposition"]
        require(
            impl in ("NOT_STARTED", "IN_PROGRESS", "IMPLEMENTED", "BLOCKED", "UNKNOWN"),
            "invalid implementation state",
        )
        require(
            state in ("NOT_RUN", "PASS", "FAIL", "BLOCKED", "UNKNOWN"),
            "invalid verification state",
        )
        if how != "APPLY":
            allowed = (
                "OMIT"
                if row["modality"] == "MAY"
                else "DEVIATE"
                if row["modality"].startswith("SHOULD")
                else None
            )
            require(
                allowed and how == allowed and state == "NOT_RUN",
                "invalid omission or deviation",
            )
            if how == "DEVIATE":
                require(
                    type(rec["reason"]) is str
                    and rec["reason"].count(" Impact: ") == 1,
                    "missing rationale or impact",
                )
                for part in rec["reason"].split(" Impact: "):
                    value(part, "justification")
        if ran:
            require(
                impl == "IMPLEMENTED" or (state == "FAIL" and impl != "NOT_STARTED"),
                "unsupported execution claim",
            )
            artifact(directory, rec, row, expected)
        else:
            value(rec["reason"], "reason")
        result[rid] = {
            key: v
            for key, v in rec.items()
            if key not in ("requirement", "verification")
        }
    require(
        any(rec["disposition"] == "APPLY" for rec in result.values()),
        "no applicable records",
    )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument(
        "operation",
        choices=(
            "check",
            "lint",
            "contracts",
            "compare",
            "trace",
            "pins",
            "freeze",
            "selftest",
        ),
    )
    cli.add_argument(
        "--base", help="independently selected full Git commit ID for compare"
    )
    cli.add_argument("--evidence", type=Path)
    for key in ("source", "specification", "baseline"):
        cli.add_argument("--" + key + "-sha256")
    cli.add_argument("--environment")
    args = cli.parse_args()
    op = args.operation
    expected = {
        k: v
        for k, v in vars(args).items()
        if k.endswith("_sha256") or k == "environment"
    }
    require(
        (op == "compare") == bool(args.base),
        "compare requires --base, other operations do not accept it",
    )
    if args.evidence is not None or any(v is not None for v in expected.values()):
        require(
            op == "trace" and args.evidence and all(expected.values()),
            "trace needs evidence and all four independent pins",
        )
    if op == "selftest":
        return subprocess.call(
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests/unit",
                "-p",
                "specs_test.py",
                "-v",
            ],
            cwd=ROOT,
        )
    matrix = collect(creating_lock=op == "freeze")
    if op in ("check", "lint"):
        for msg in matrix.warnings:
            print("warning:", msg, file=sys.stderr)
    if op == "freeze":
        print(json.dumps(matrix.lock(), indent=2, sort_keys=True))
        return 0
    if op not in ("contracts", "lint"):
        require(LOCK in matrix.paths, "stage the baseline")
        matrix.compare(decode(regular(ROOT, LOCK)))
    if op == "compare":
        require(re.fullmatch("[a-f0-9]{40}", args.base), "expected full Git commit ID")
        require(
            git("cat-file", "-t", args.base).strip() == b"commit",
            "base is not a commit",
        )
        matrix.compare(decode(git("show", f"{args.base}:{LOCK}")), allow_additions=True)
    if op in ("trace", "pins"):
        current = pins(matrix)
        if op == "pins":
            print(json.dumps(current, indent=2))
            return 0
        states = {}
        if args.evidence:
            base = args.evidence.parent
            states = evidence(
                regular(base, args.evidence.name, limit=2**20, attachment=True),
                base,
                matrix,
                current,
                expected,
            )
            current.update(
                environment=args.environment, evidence_index=str(args.evidence)
            )
        print(
            json.dumps(
                dict(**matrix.trace(states), **current),
                ensure_ascii=False,
                sort_keys=True,
                indent=2,
            )
        )
    else:
        print(
            f"{op}: {len(matrix.documents)} documents, {len(matrix.contracts)} contracts, {len(matrix.requirements)} requirements, {len(matrix.warnings)} advisory findings"
        )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError, RecursionError, subprocess.CalledProcessError) as exc:
        print(f"specs: {exc}", file=sys.stderr)
        sys.exit(1)

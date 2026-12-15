"""Keep the CLI on the public numerical API, including local and lazy imports."""

import ast
import re
import tomllib
import unittest
from pathlib import Path

COMPONENTS = Path(__file__).resolve().parents[1] / "components"
CORE = tomllib.loads((COMPONENTS / "core/pyproject.toml").read_text())["tool"][
    "setuptools"
]["py-modules"]
CORE_REFERENCE = re.compile(r"\b(?:" + "|".join(map(re.escape, CORE)) + r")\b")


def private_accesses(source):
    tree = ast.parse(source)
    aliases = set(CORE)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            aliases.update(
                name.asname or name.name for name in node.names if name.name in CORE
            )
        if isinstance(node, ast.ImportFrom) and not node.level and node.module in CORE:
            for name in node.names:
                if name.name.startswith("_") or name.name == "*":
                    yield node.lineno, f"{node.module}.{name.name}"
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr.startswith("_")
            and not node.attr.endswith("__")
        ):
            owner = node.value
            module = (
                owner.id
                if isinstance(owner, ast.Name)
                else getattr(owner, "attr", None)
            )
            if module in aliases:
                yield node.lineno, f"{module}.{node.attr}"


class CoreBoundary(unittest.TestCase):
    def test_detects_aliases_and_nested_access(self):
        self.assertEqual(
            list(
                private_accesses(
                    "import field_store as fs\nfs._decode\nreader.field_store._decode"
                )
            ),
            [(2, "fs._decode"), (3, "field_store._decode")],
        )
        self.assertEqual(
            list(private_accesses("from field_store import _decode as decode")),
            [(1, "field_store._decode")],
        )
        self.assertEqual(
            list(private_accesses("from field_store import *")), [(1, "field_store.*")]
        )
        self.assertEqual(
            list(
                private_accesses(
                    "import field_store\nfield_store.__file__\nfield_store.decode_chunk"
                )
            ),
            [],
        )

    def test_core_boundary(self):
        violations = []
        for folder in ("src", "tools", "tests", "examples"):
            for path in (COMPONENTS / "cli" / folder).rglob("*.py"):
                source = path.read_text()
                if CORE_REFERENCE.search(source):
                    violations.extend(
                        f"{path.relative_to(COMPONENTS)}:{line} {name}"
                        for line, name in private_accesses(source)
                    )
        self.assertFalse(violations, "\n".join(sorted(violations)))

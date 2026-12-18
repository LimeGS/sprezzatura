"""Emit lexical Python definition sites without importing any scanned module."""

import ast
import json
import os
import re
import sys
from pathlib import Path


class Definitions(ast.NodeVisitor):
    def __init__(self):
        self.path = []
        self.items = []
        self.current = None

    def visit_ClassDef(self, node):
        self.path.append(node.name)
        self.generic_visit(node)
        self.path.pop()

    def visit_FunctionDef(self, node):
        if isinstance(node, ast.Lambda):
            form = "lambda"
        elif any(
            (isinstance(d, ast.Name) and d.id == "overload")
            or (isinstance(d, ast.Attribute) and d.attr == "overload")
            for d in node.decorator_list
        ):
            form = "overload"
        else:
            form = "async" if isinstance(node, ast.AsyncFunctionDef) else "def"
        self.path.append("<lambda>" if form == "lambda" else node.name)
        outer = self.current
        self.current = []
        self.items.append(
            {
                "line": node.lineno,
                "column": node.col_offset,
                "definition": ".".join(self.path),
                "form": form,
                "nested": outer is not None,
                "references": self.current,
            }
        )
        self.generic_visit(node)
        self.current = outer
        self.path.pop()

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_Attribute(self, node):
        if self.current is not None:
            self.current.append(node.attr)
        self.generic_visit(node)

    def visit_Constant(self, node):
        # Python literals can contain lone surrogates that the JSON reader rejects.
        if (
            self.current is not None
            and isinstance(node.value, str)
            and re.fullmatch(r"wf_[a-z0-9_]+_v[0-9]+", node.value)
        ):
            self.current.append(node.value)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        source = Path(name).read_bytes()
        scan = Definitions()
        scan.visit(ast.parse(source, filename=name))
        # Return the exact bytes parsed so the inventory hashes the same snapshot.
        for part in (os.fsencode(name), source, json.dumps(scan.items).encode()):
            sys.stdout.buffer.write(part + b"\0")
    sys.stdout.buffer.write(b"\0")

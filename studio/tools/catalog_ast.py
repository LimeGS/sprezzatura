"""Report syntax facts from the requested Python files without importing them."""

import ast
import json
import sys
from pathlib import Path


def index(path: str) -> dict[str, list]:
    tree = ast.parse(Path(path).read_bytes(), filename=path)
    imports, calls, public, tests = [], [], [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            prefix = "." * node.level + (node.module or "") if isinstance(node, ast.ImportFrom) else ""
            for name in node.names:
                scope = "module" if node in tree.body else "nested"
                imports.append([node.lineno, prefix or name.name, name.name if prefix else "", scope])
        elif isinstance(node, ast.Call):
            func = ast.unparse(node.func)
            if func in {
                "__import__",
                "import_module",
                "importlib.import_module",
                "ctypes.CDLL",
                "ctypes.PyDLL",
                "os.system",
                "shutil.which",
                "entry_points",
                "importlib.metadata.entry_points",
            } or func.startswith("subprocess."):
                calls.append([node.lineno, func, ast.unparse(node.args[0])[:180] if node.args else ""])
            elif func.endswith(".add_parser") and node.args:
                calls.append([node.lineno, "add_parser", ast.unparse(node.args[0])])
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node in tree.body and not node.name.startswith("_"):
                public.append([node.lineno, node.name, type(node).__name__])
            if node.name.startswith("test_"):
                tests.append([node.lineno, node.name])
    return {"imports": sorted(imports), "calls": sorted(calls), "public": sorted(public), "tests": sorted(tests)}


if __name__ == "__main__":
    json.dump({path: index(path) for path in sys.argv[1:]}, sys.stdout)

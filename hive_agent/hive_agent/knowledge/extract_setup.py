"""setup.py -> entry.<package>.<script> = "<module>:<function>" facts (console_scripts), method ast.

The package is setup(name=...) when it is a string literal or a module-level name bound to one, else the folder
of setup.py (noted). An entry that is not a plain string literal (an f-string, a variable) is unresolved.
"""
import ast
from pathlib import PurePosixPath

from . import pyast
from .facts import make_fact, unresolved


def _module_constants(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            ok, value = pyast.literal(node.value)
            if ok and isinstance(value, str):
                out[node.targets[0].id] = value
    return out


def _setup_call(tree):
    return next((n for n in ast.walk(tree) if isinstance(n, ast.Call) and pyast.call_name(n) == "setup"), None)


def _package_name(call, constants, path):
    node = pyast.kwarg(call, "name")
    ok, value = pyast.literal(node) if node is not None else (False, None)
    if ok and isinstance(value, str):
        return value, None
    if isinstance(node, ast.Name) and node.id in constants:
        return constants[node.id], None
    folder = PurePosixPath(path).parent.name or "root"
    return folder, f"setup(name=...) is not a literal; the package is named after its folder {folder!r}"


def extract_setup_py(text, path, tree=None):
    tree = tree if tree is not None else pyast.parse(text, path)
    call = _setup_call(tree)
    if call is None:
        return []
    pkg, name_note = _package_name(call, _module_constants(tree), path)
    entry_points = pyast.kwarg(call, "entry_points")
    if not isinstance(entry_points, ast.Dict):
        return []
    facts = []
    for key, value in zip(entry_points.keys, entry_points.values):
        ok, group = pyast.literal(key) if key is not None else (False, None)
        if not (ok and group == "console_scripts" and isinstance(value, (ast.List, ast.Tuple))):
            continue
        for item in value.elts:
            span = pyast.lines(item)
            ok, entry = pyast.literal(item)
            if not (ok and isinstance(entry, str) and "=" in entry):
                facts.append(unresolved(f"entry.{pkg}.@{span[0]}", path, span, "ast",
                                        f"console_scripts entry {pyast.text(item)} is not a string literal"))
                continue
            script, _, target = (part.strip() for part in entry.partition("="))
            facts.append(make_fact(f"entry.{pkg}.{script}", target, "declared", path, span, "ast", name_note))
    return facts

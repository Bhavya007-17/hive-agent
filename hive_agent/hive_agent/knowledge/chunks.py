"""Chunks of a car repo for BM25 search: one per function / method / class header, 60-line windows otherwise.

    Python          ast: each top-level function and each method (decorators included) is a "function" chunk,
                    a class's lines before its first method a "class" chunk; nested functions stay in their parent
    C / C++ / ino   brace matching on text whose comments and string contents are blanked (ctext.functions):
                    each function or method body is a "function" chunk
    the rest        the lines no chunk above covers, as runs of consecutive lines cut into 60-line "window" chunks;
                    a run of blank lines only is dropped. A file that does not parse is windows only.
A chunk: {"repo", "path", "line_start", "line_end", "kind": function|class|window, "symbol": str|None, "text"}.
Nothing is executed; binary (non UTF-8) files are skipped.
"""
import ast
import re
from pathlib import PurePosixPath

from . import ctext
from .extract import CPP_SUFFIXES, is_text_file, read_text, repo_files

WINDOW = 60
C_LIKE = CPP_SUFFIXES + (".ino",)


def _python_spans(text):
    """[(kind, symbol, start, end)] of the functions, methods and class headers of a Python file."""
    tree = ast.parse(text)
    spans = []

    def first_line(node):
        return min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])

    def visit_class(cls, prefix):
        name = f"{prefix}{cls.name}"
        children = [c for c in cls.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        header_end = first_line(children[0]) - 1 if children else cls.end_lineno
        spans.append(("class", name, first_line(cls), max(header_end, cls.lineno)))
        for child in children:
            if isinstance(child, ast.ClassDef):
                visit_class(child, f"{name}.")
            else:
                spans.append(("function", f"{name}.{child.name}", first_line(child), child.end_lineno))

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            spans.append(("function", node.name, first_line(node), node.end_lineno))
        elif isinstance(node, ast.ClassDef):
            visit_class(node, "")
    return spans


_ACCESS_RE = re.compile(r"(?:\s*\b(?:public|private|protected)\s*:(?!:))+\s*")


def _c_spans(text):
    """Function chunks of C / C++ / ino text; a method's chunk starts after a leading `public:` style label."""
    lines, code = ctext.Lines(text), ctext.blank(text, strings=True)
    out = []
    for name, start, _open, close in ctext.functions(text):
        label = _ACCESS_RE.match(code, start)
        out.append(("function", name, lines.of(label.end() if label else start), lines.of(close)))
    return out


def _windows(all_lines, covered):
    """60-line windows over the runs of lines not in `covered`; all-blank runs are dropped."""
    out, run = [], []

    def flush():
        if any(all_lines[n - 1].strip() for n in run):
            for i in range(0, len(run), WINDOW):
                part = run[i:i + WINDOW]
                out.append(("window", None, part[0], part[-1]))

    for n in range(1, len(all_lines) + 1):
        if n in covered:
            flush()
            run = []
        else:
            run.append(n)
    flush()
    return out


def chunk_file(path, text):
    """The chunks of one file (without "repo"), in line order."""
    all_lines = text.split("\n")
    if text.endswith("\n"):
        all_lines = all_lines[:-1]
    spans = []
    if path.endswith(".py"):
        try:
            spans = _python_spans(text)
        except (SyntaxError, ValueError):
            spans = []
    elif path.endswith(C_LIKE):
        spans = _c_spans(text)
    spans = [(k, s, a, min(b, len(all_lines))) for k, s, a, b in spans if a <= b and a <= len(all_lines)]
    covered = {n for _k, _s, a, b in spans for n in range(a, b + 1)}
    every = sorted(spans + _windows(all_lines, covered), key=lambda s: (s[2], s[3]))
    return [{"path": path, "line_start": a, "line_end": b, "kind": kind, "symbol": symbol,
             "text": "\n".join(all_lines[a - 1:b])} for kind, symbol, a, b in every]


def chunk_repo(root, repo, subdir=None):
    """The chunks of every UTF-8 text file of a checkout (only its `subdir` subtree when given), tagged with the repo
    name."""
    out = []
    for rel in repo_files(root, subdir):
        if not is_text_file(rel) or PurePosixPath(rel).name.startswith("."):
            continue
        text = read_text(root, rel)
        if text is None:
            continue
        out += [{"repo": repo, **c} for c in chunk_file(rel, text)]
    return out

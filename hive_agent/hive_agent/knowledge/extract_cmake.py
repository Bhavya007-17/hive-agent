"""CMakeLists.txt -> cmake.<project>.executable.<target> = [source files], method regex.

Comments (# to end of line, outside quotes) are removed first. Sources that are CMake variables (${...}) or
generator expressions are not resolved: they are named in the note, never expanded.
"""
import re

from .facts import make_fact

_PROJECT_RE = re.compile(r"\bproject\s*\(\s*([A-Za-z0-9_.+-]+)", re.IGNORECASE)
_EXEC_RE = re.compile(r"\badd_executable\s*\(\s*([A-Za-z0-9_.+-]+)([^)]*)\)", re.IGNORECASE)


def _strip_comments(text):
    out = []
    for line in text.split("\n"):
        in_quote, cut = False, len(line)
        for i, ch in enumerate(line):
            if ch == '"':
                in_quote = not in_quote
            elif ch == "#" and not in_quote:
                cut = i
                break
        out.append(line[:cut] + " " * (len(line) - cut))
    return "\n".join(out)


def extract_cmakelists(text, path):
    code = _strip_comments(text)
    project = _PROJECT_RE.search(code)
    name = project.group(1) if project else "unknown"
    facts = []
    for match in _EXEC_RE.finditer(code):
        tokens = match.group(2).split()
        files = [t for t in tokens if "$" not in t and t.upper() not in ("WIN32", "MACOSX_BUNDLE", "EXCLUDE_FROM_ALL")]
        variables = [t for t in tokens if "$" in t]
        start = code.count("\n", 0, match.start()) + 1
        end = code.count("\n", 0, match.end()) + 1
        note = (f"also {', '.join(variables)} (CMake variables, not expanded)" if variables else None)
        facts.append(make_fact(f"cmake.{name}.executable.{match.group(1)}", files, "declared", path, (start, end),
                               "regex", note))
    return facts

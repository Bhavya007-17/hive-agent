"""C / C++ / Arduino text helpers for the regex extractors and the chunker (no compiler, no preprocessor).

blank(text, strings=...) replaces comments (and, with strings=True, the contents of string and char literals) by
spaces, keeping every newline and every offset, so a regex over the result never matches inside a comment and line
numbers stay exact. functions(text) finds function definitions by brace matching on that blanked text.
"""
import bisect
import re

_CONTROL = {"if", "for", "while", "switch", "catch", "return", "sizeof", "else", "do", "case", "defined", "decltype",
            "alignof", "static_assert", "new", "delete", "throw", "operator"}
_SCOPES_RE = re.compile(r"\b(class|struct|union|namespace)\b|\bextern\s*\"[^\"\n]*\"")
_FUNC_RE = re.compile(
    r"(?s)^[\w\s\*&:<>,~\[\]]*?\b(?P<name>~?[A-Za-z_]\w*(?:\s*::\s*~?[A-Za-z_]\w*)*)\s*\((?P<params>.*)\)\s*"
    r"(?:const\b\s*)?(?:noexcept\b\s*)?(?:override\b\s*)?(?:final\b\s*)?(?:->\s*[\w:<>\s\*&]+?)?\s*(?::.*)?$")


def _blank_span(chars, start, end):
    for i in range(start, end):
        if chars[i] != "\n":
            chars[i] = " "


def blank(text, strings=False):
    """`text` with comments (and string / char literal contents when strings=True) replaced by spaces."""
    chars = list(text)
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "/" and text.startswith("//", i):
            end = text.find("\n", i)
            end = n if end < 0 else end
            _blank_span(chars, i, end)
            i = end
        elif c == "/" and text.startswith("/*", i):
            end = text.find("*/", i + 2)
            end = n if end < 0 else end + 2
            _blank_span(chars, i, end)
            i = end
        elif c == '"' and i > 0 and text[i - 1] == "R" and re.match(r'"([^()\\ ]{0,16})\(', text[i:]):
            delim = re.match(r'"([^()\\ ]{0,16})\(', text[i:]).group(1)
            close = text.find(f"){delim}\"", i)
            end = n if close < 0 else close + len(delim) + 2
            if strings:
                _blank_span(chars, i + 1, max(i + 1, end - 1))
            i = end
        elif c in "\"'":
            if c == "'" and i > 0 and (text[i - 1].isalnum() and not text[i - 1] in "uUL"):
                i += 1  # a digit separator (1'000'000), not a char literal
                continue
            j = i + 1
            while j < n and text[j] != c and text[j] != "\n":
                j += 2 if text[j] == "\\" else 1
            end = min(j, n)
            if strings:
                _blank_span(chars, i + 1, end)
            i = end + 1
        else:
            i += 1
    return "".join(chars)


class Lines:
    """Offset -> 1-based line number for one text."""

    def __init__(self, text):
        self._starts = [0] + [m.end() for m in re.finditer(r"\n", text)]

    def of(self, offset):
        return bisect.bisect_right(self._starts, offset)


def matching(text, open_at, open_ch="{", close_ch="}"):
    """Offset of the bracket closing the one at `open_at` in already-blanked text, or len(text) when unclosed."""
    depth = 0
    for i in range(open_at, len(text)):
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
    return len(text)


def split_args(text):
    """Top-level comma-separated parts of an argument list (no outer parentheses), with their offsets."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append((start, text[start:i]))
            start = i + 1
    parts.append((start, text[start:]))
    return [(off + len(p) - len(p.lstrip()), p.strip()) for off, p in parts if p.strip()]


def _header(text, start, end):
    """(offset of its first character, the declaration text) before a '{': preprocessor lines and blank space
    dropped. The offset is len(text) when nothing is left."""
    offset, kept, pos = None, [], start
    for line in text[start:end].split("\n"):
        if line.strip() and not line.lstrip().startswith("#"):
            if offset is None:
                offset = pos + len(line) - len(line.lstrip())
            kept.append(line)
        elif kept and not line.strip():
            kept.append(line)
        pos += len(line) + 1
    return (len(text) if offset is None else offset), "\n".join(kept).strip()


def functions(text):
    """[(name, header_offset, open_offset, close_offset)] of the function definitions in C / C++ / ino `text`.

    Works on blank(text, strings=True). A '{' whose header (the text since the last ';', '{' or '}') looks like
    `type name(params) [const] [: init-list]` opens a function; its body is skipped by brace matching (lambdas and
    blocks inside stay in it). class / struct / union / namespace / extern "C" bodies are scanned for methods; any
    other braces (initialisers, enums) are skipped."""
    code = blank(text, strings=True)
    found, boundary, i, n = [], 0, 0, len(code)
    while i < n:
        ch = code[i]
        if ch in ";}":
            boundary = i + 1
        elif ch == "{":
            offset, header = _header(code, boundary, i)
            match = _FUNC_RE.match(header) if header else None
            name = match.group("name").replace(" ", "") if match else None
            if match and name.split("::")[-1].lstrip("~") not in _CONTROL:
                close = matching(code, i)
                found.append((name.split("::")[-1], offset, i, close))
                i, boundary = close + 1, close + 1
                continue
            if not _SCOPES_RE.search(header):
                close = matching(code, i)
                i, boundary = close + 1, close + 1
                continue
            boundary = i + 1
        i += 1
    return found

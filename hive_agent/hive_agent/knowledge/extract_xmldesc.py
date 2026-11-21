"""Robot and world descriptions: Gazebo SDF (*.sdf, *.world) and URDF / xacro (*.urdf, *.xacro) -> sdf.* / urdf.*
facts, method xml.

Parsed with the stdlib expat parser (line of every element; comments are not elements, so a commented-out sensor
or joint is not a fact). Nothing is evaluated: a value holding a xacro expression (${...} or $(...)) is unresolved.

    key    the element path from the root: one segment per element, `<tag>` or `<tag>.<name attribute>`;
           an SDF file's root <sdf> is the prefix itself, a URDF's root <robot name="r"> is urdf.robot.r
    sdf.model.bot.link.base_link.sensor.lidar.update_rate     a leaf element's text (no child elements)
    sdf.model.bot.link.base_link.sensor.lidar@type            an attribute of an element (xmlns* skipped)
value: true / false -> bool, an integer literal -> int, a decimal literal -> float, else the text with whitespace
collapsed (a pose "0 0 0.10 0 0 0" stays a string). Lines: a leaf cites its start..end tag, an attribute its tag.
"""
import math
import re
import xml.parsers.expat

from .errors import ExtractError
from .facts import make_fact, unresolved

ROOTS = {"sdf": "sdf", "robot": "urdf"}
_INT_RE = re.compile(r"[+-]?\d+")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.\d*|\.\d+|\d+)([eE][+-]?\d+)?")
_EXPR_RE = re.compile(r"\$[{(]")


def typed(text):
    """The literal value of a description's text: bool, int, float or the text itself."""
    if text in ("true", "false"):
        return text == "true"
    if _INT_RE.fullmatch(text):
        return int(text)
    if _FLOAT_RE.fullmatch(text):
        value = float(text)
        return value if math.isfinite(value) else text
    return text


def _segment(tag, attrs):
    return f"{tag}.{attrs['name']}" if "name" in attrs else tag


def _fact(key, text, path, lines):
    value = " ".join(text.split())
    if _EXPR_RE.search(value):
        return unresolved(key, path, lines, "xml", f"xacro expression {value!r}, not evaluated")
    return make_fact(key, typed(value), "declared", path, lines, "xml")


def extract_robot_description(text, path):
    """Facts of one SDF or URDF / xacro file. Raises ExtractError when it does not parse or its root element is
    neither <sdf> nor <robot>."""
    parser = xml.parsers.expat.ParserCreate()
    stack, facts, root = [], [], []

    def start(tag, attrs):
        line = parser.CurrentLineNumber
        if not stack:
            if tag not in ROOTS:
                raise ExtractError(f"root element <{tag}> is neither <sdf> nor <robot>")
            root.append(ROOTS[tag])
            segments = [] if ROOTS[tag] == tag else [_segment(tag, attrs)]
        else:
            stack[-1]["children"] = True
            segments = stack[-1]["segments"] + [_segment(tag, attrs)]
        base = ".".join([root[0], *segments])
        facts.extend(_fact(f"{base}@{name}", value, path, (line, line)) for name, value in attrs.items()
                     if name != "xmlns" and not name.startswith("xmlns:"))
        stack.append({"segments": segments, "base": base, "line": line, "text": [], "children": False})

    def chars(data):
        if stack:
            stack[-1]["text"].append(data)

    def end(_tag):
        element = stack.pop()
        text = "".join(element["text"]).strip()
        if text and not element["children"]:
            facts.append(_fact(element["base"], text, path, (element["line"], parser.CurrentLineNumber)))

    parser.StartElementHandler, parser.CharacterDataHandler, parser.EndElementHandler = start, chars, end
    try:
        parser.Parse(text, True)
    except xml.parsers.expat.ExpatError as exc:
        raise ExtractError(f"XML does not parse: {exc}") from exc
    return facts

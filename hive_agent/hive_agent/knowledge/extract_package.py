"""package.xml (ROS package manifest) -> pkg.<name>.* facts, method xml.

Parsed with the stdlib expat parser, which reports the line of every element (CurrentLineNumber), so each fact cites
the exact line(s) of its element(s). Comments are not elements: a commented-out <depend> is not a dependency.

    pkg.<name>.name              <name>
    pkg.<name>.depends           every <depend>, in file order (list); lines first..last
    pkg.<name>.<tag>s            build_depends, exec_depends, buildtool_depends, build_export_depends,
                                 test_depends: the same for that tag
    pkg.<name>.build_type        <export><build_type>
"""
import xml.parsers.expat

from .errors import ExtractError
from .facts import make_fact

_LIST_TAGS = {"depend": "depends", "build_depend": "build_depends", "exec_depend": "exec_depends",
              "buildtool_depend": "buildtool_depends", "build_export_depend": "build_export_depends",
              "test_depend": "test_depends"}


def _elements(text):
    """[(path of tag names, text, line)] of every element whose text is not empty."""
    parser = xml.parsers.expat.ParserCreate()
    stack, out = [], []

    def start(name, _attrs):
        stack.append([name, [], parser.CurrentLineNumber])

    def chars(data):
        if stack:
            stack[-1][1].append(data)

    def end(_name):
        name, parts, line = stack.pop()
        value = "".join(parts).strip()
        if value:
            out.append((tuple(s[0] for s in stack) + (name,), value, line))

    parser.StartElementHandler, parser.CharacterDataHandler, parser.EndElementHandler = start, chars, end
    try:
        parser.Parse(text, True)
    except xml.parsers.expat.ExpatError as exc:
        raise ExtractError(f"XML does not parse: {exc}") from exc
    return out


def extract_package_xml(text, path):
    """Facts of one package.xml. Raises ExtractError when it does not parse or has no <package><name>."""
    elements = _elements(text)
    top = [(tags, value, line) for tags, value, line in elements if len(tags) == 2 and tags[0] == "package"]
    name = next(((value, line) for tags, value, line in top if tags[1] == "name"), None)
    if name is None:
        raise ExtractError("no <package><name> element")
    pkg, facts = name[0], [make_fact(f"pkg.{name[0]}.name", name[0], "declared", path, (name[1], name[1]), "xml")]
    for tag, label in _LIST_TAGS.items():
        found = [(value, line) for tags, value, line in top if tags[1] == tag]
        if found:
            facts.append(make_fact(f"pkg.{pkg}.{label}", [v for v, _ in found], "declared", path,
                                   (found[0][1], found[-1][1]), "xml"))
    build = [(value, line) for tags, value, line in elements if tags == ("package", "export", "build_type")]
    if build:
        facts.append(make_fact(f"pkg.{pkg}.build_type", build[0][0], "declared", path, (build[0][1], build[0][1]),
                               "xml"))
    return facts

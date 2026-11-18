"""ROS 2 Python launch files (*.launch.py, launch/*.py) -> launch.<file>.* facts, method ast (comments: regex).

    launch.<file>.config.<name>.default          LaunchConfiguration('<name>', default=...)
    launch.<file>.declare.<name>.default         DeclareLaunchArgument('<name>', default_value=...); a
                                                 LaunchConfiguration variable is followed to its default (inferred)
    launch.<file>.node.<id>.<kw>                 Node(package=, executable=, name=, namespace=, output=, prefix=,
                                                 exec_name=); .param.<k>, .remap.<from>, .arguments
    launch.<file>.include.<launch file>.package / .path / .arg.<k>    IncludeLaunchDescription(...)
    launch.<file>.<node|include>.<id>.launched   false (inferred): assigned to a variable that no
                                                 LaunchDescription(...) / add_action(...) refers to
    launch.<file>.<node|include>.<id>.disabled   true (regex): `# <variable>,` commented out inside the
                                                 LaunchDescription(...) call, the variable not listed

<id> is the node's name=, else its executable=, else its variable, else @<line>. A value that is a launch
configuration (set at launch time) or any other expression is unresolved: value null, the note says what it is.
"""
import ast
import re
from pathlib import PurePosixPath

from . import pyast
from .facts import make_fact, unresolved

_NODE_KWARGS = ("package", "executable", "name", "namespace", "output", "prefix", "exec_name")
_SOURCES = ("PythonLaunchDescriptionSource", "AnyLaunchDescriptionSource", "XMLLaunchDescriptionSource",
            "YAMLLaunchDescriptionSource", "FrontendLaunchDescriptionSource")
_SHARE = ("get_package_share_directory", "FindPackageShare", "get_package_prefix", "FindPackagePrefix")
_COMMENTED_RE = re.compile(r"^\s*#\s*([A-Za-z_]\w*)\s*,?\s*$")


class _File:
    """What one launch file binds: variables, launch configurations, the parent of each node."""

    def __init__(self, tree, path):
        self.path = path
        self.prefix = f"launch.{PurePosixPath(path).name}"
        self.fn = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)
                        and n.name == "generate_launch_description"), tree)
        self.binds, self.assigns = {}, {}
        for scope in (tree, self.fn):
            for node in ast.walk(scope):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    self.binds[node.targets[0].id] = node.value
                    self.assigns[id(node.value)] = (node.targets[0].id, node)
        self.configs = {}  # variable -> (configuration name, default node or None)
        for var, value in self.binds.items():
            if isinstance(value, ast.Call) and pyast.call_name(value) == "LaunchConfiguration":
                ok, name = pyast.literal(pyast.arg(value, 0, "variable_name"))
                if ok:
                    self.configs[var] = (name, pyast.kwarg(value, "default"))

    def config_of(self, node):
        """(name, default node) when `node` is a LaunchConfiguration (call or variable), else None."""
        if isinstance(node, ast.Name) and node.id in self.configs:
            return self.configs[node.id]
        if isinstance(node, ast.Call) and pyast.call_name(node) == "LaunchConfiguration":
            ok, name = pyast.literal(pyast.arg(node, 0, "variable_name"))
            return (name, pyast.kwarg(node, "default")) if ok else None
        return None

    def value_fact(self, key, node, want_str=True):
        """A declared fact for a literal, else an unresolved one saying what the expression is."""
        span = pyast.lines(node)
        ok, value = pyast.literal(node)
        if ok and (isinstance(value, str) or not want_str):
            return make_fact(key, value, "declared", self.path, span, "ast")
        config = self.config_of(node)
        if config is not None:
            name, default = config
            ok, dvalue = pyast.literal(default) if default is not None else (False, None)
            where = f" (default {dvalue!r} at line {default.lineno})" if ok else ""
            return unresolved(key, self.path, span, "ast",
                              f"LaunchConfiguration('{name}'){where}: the value is set at launch time")
        return unresolved(key, self.path, span, "ast", f"not a string literal: {pyast.text(node)}")


def _calls(scope, name):
    return [n for n in ast.walk(scope) if isinstance(n, ast.Call) and pyast.call_name(n) == name]


def _config_facts(f):
    facts = []
    for call in _calls(f.fn, "LaunchConfiguration"):
        ok, name = pyast.literal(pyast.arg(call, 0, "variable_name"))
        default = pyast.kwarg(call, "default")
        if ok and default is not None:
            facts.append(f.value_fact(f"{f.prefix}.config.{name}.default", default, want_str=False))
    return facts


def _declare_facts(f):
    facts = []
    for call in _calls(f.fn, "DeclareLaunchArgument"):
        ok, name = pyast.literal(pyast.arg(call, 0, "name"))
        default = pyast.kwarg(call, "default_value")
        if not ok or default is None:
            continue
        key = f"{f.prefix}.declare.{name}.default"
        config = f.config_of(default)
        if config is not None and config[1] is not None and pyast.literal(config[1])[0]:
            cname, cdefault = config
            value = pyast.literal(cdefault)[1]
            facts.append(make_fact(key, value, "inferred", f.path, pyast.lines(default), "ast",
                                   f"default_value is LaunchConfiguration('{cname}') whose default is {value!r} "
                                   f"(line {cdefault.lineno})"))
        else:
            facts.append(f.value_fact(key, default, want_str=False))
    return facts


def _node_id(f, call):
    for kw in ("name", "executable"):
        ok, value = pyast.literal(pyast.kwarg(call, kw)) if pyast.kwarg(call, kw) is not None else (False, None)
        if ok and isinstance(value, str):
            return value
    assigned = f.assigns.get(id(call))
    return assigned[0] if assigned else f"@{call.lineno}"


def _node_facts(f, call, nid):
    base, facts = f"{f.prefix}.node.{nid}", []
    for kw in _NODE_KWARGS:
        node = pyast.kwarg(call, kw)
        if node is not None:
            facts.append(f.value_fact(f"{base}.{kw}", node))
    params = pyast.kwarg(call, "parameters")
    for item in params.elts if isinstance(params, (ast.List, ast.Tuple)) else []:
        if isinstance(item, ast.Dict):
            for k, v in zip(item.keys, item.values):
                ok, name = pyast.literal(k) if k is not None else (False, None)
                if ok:
                    facts.append(f.value_fact(f"{base}.param.{name}", v, want_str=False))
        else:
            facts.append(unresolved(f"{base}.parameters@{item.lineno}", f.path, pyast.lines(item), "ast",
                                    f"parameter source {pyast.text(item)} (a file or substitution, not read)"))
    remaps = pyast.kwarg(call, "remappings")
    for item in remaps.elts if isinstance(remaps, (ast.List, ast.Tuple)) else []:
        pair = item.elts if isinstance(item, ast.Tuple) and len(item.elts) == 2 else None
        ok, src = pyast.literal(pair[0]) if pair else (False, None)
        if ok:
            facts.append(f.value_fact(f"{base}.remap.{src}", pair[1]))
        else:
            facts.append(unresolved(f"{base}.remap.@{item.lineno}", f.path, pyast.lines(item), "ast",
                                    f"remapping {pyast.text(item)} is not a pair of literals"))
    arguments = pyast.kwarg(call, "arguments")
    if arguments is not None:
        values = [pyast.literal(e) for e in getattr(arguments, "elts", [])]
        if isinstance(arguments, (ast.List, ast.Tuple)) and all(ok and isinstance(v, str) for ok, v in values):
            facts.append(make_fact(f"{base}.arguments", [v for _, v in values], "declared", f.path,
                                   pyast.lines(arguments), "ast"))
        else:
            facts.append(unresolved(f"{base}.arguments", f.path, pyast.lines(arguments), "ast",
                                    f"arguments {pyast.text(arguments)} are not all string literals"))
    return facts


def _path_parts(f, node, depth=0):
    """[(kind, value, node)] of a launch-file path expression: kind 'pkg' / 'part' / 'unknown'."""
    if isinstance(node, ast.Name) and node.id in f.binds and depth < 4:
        return _path_parts(f, f.binds[node.id], depth + 1)
    if isinstance(node, ast.Call):
        name = pyast.call_name(node)
        if name in _SHARE:
            ok, pkg = pyast.literal(pyast.arg(node, 0, "package"))
            return [("pkg", pkg, node.args[0] if node.args else node)] if ok else [("unknown", None, node)]
        if name == "join":
            return [p for a in node.args for p in _path_parts(f, a, depth)]
        if name == "PathJoinSubstitution" and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
            return [p for a in node.args[0].elts for p in _path_parts(f, a, depth)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _path_parts(f, node.left, depth) + _path_parts(f, node.right, depth)
    ok, value = pyast.literal(node)
    if ok and isinstance(value, str):
        return [("part", value.strip("/"), node)]
    return [("unknown", None, node)]


def _launch_arguments(node):
    """[(key node, value node)] of launch_arguments={...}.items() / {...} / [(k, v), ...]."""
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "items":
        node = node.func.value
    if isinstance(node, ast.Dict):
        return [(k, v) for k, v in zip(node.keys, node.values) if k is not None]
    if isinstance(node, (ast.List, ast.Tuple)):
        return [tuple(e.elts) for e in node.elts if isinstance(e, ast.Tuple) and len(e.elts) == 2]
    return []


def _include(f, call):
    """(id, facts) of one IncludeLaunchDescription call."""
    source = pyast.arg(call, 0, "launch_description_source")
    if isinstance(source, ast.Call) and pyast.call_name(source) in _SOURCES and source.args:
        source = source.args[0]
    parts = _path_parts(f, source) if source is not None else [("unknown", None, call)]
    tail = [p for p in parts if p[0] != "pkg"]
    files = [p for p in tail if p[0] == "part"]
    known = files and all(p[0] == "part" for p in tail)
    assigned = f.assigns.get(id(call))
    iid = PurePosixPath(files[-1][1]).name if known else (assigned[0] if assigned else f"@{call.lineno}")
    base, facts = f"{f.prefix}.include.{iid}", []
    pkgs = [p for p in parts if p[0] == "pkg"]
    if pkgs:
        facts.append(make_fact(f"{base}.package", pkgs[0][1], "declared", f.path, pyast.lines(pkgs[0][2]), "ast"))
    span = (min(p[2].lineno for p in tail), max(pyast.lines(p[2])[1] for p in tail)) if tail else pyast.lines(call)
    if known:
        facts.append(make_fact(f"{base}.path", "/".join(p[1] for p in files), "declared", f.path, span, "ast"))
    else:
        facts.append(unresolved(f"{base}.path", f.path, span, "ast",
                                f"launch file path {pyast.text(source) if source is not None else '?'} is not "
                                "made of literals"))
    for key, value in _launch_arguments(pyast.kwarg(call, "launch_arguments")):
        ok, name = pyast.literal(key)
        if ok:
            facts.append(f.value_fact(f"{base}.arg.{name}", value, want_str=False))
    return iid, facts


def _description_refs(f):
    """(variable names referred to by LaunchDescription(...) / add_action(...) calls, [(first, last) line spans of
    the LaunchDescription calls])."""
    names, spans = set(), []
    for call in _calls(f.fn, "LaunchDescription") + _calls(f.fn, "add_action"):
        for a in list(call.args) + [k.value for k in call.keywords]:
            names |= {n.id for n in ast.walk(a) if isinstance(n, ast.Name)}
        if pyast.call_name(call) == "LaunchDescription":
            spans.append(pyast.lines(call))
    return names, spans


def extract_launch_py(text, path, tree=None):
    tree = tree if tree is not None else pyast.parse(text, path)
    f = _File(tree, path)
    facts = _config_facts(f) + _declare_facts(f)
    entities = {}  # variable -> (kind, id, assign statement)
    for call in sorted(_calls(f.fn, "Node") + _calls(f.fn, "IncludeLaunchDescription"), key=lambda c: c.lineno):
        if pyast.call_name(call) == "Node":
            kind, eid = "node", _node_id(f, call)
            facts += _node_facts(f, call, eid)
        else:
            kind, (eid, found) = "include", _include(f, call)
            facts += found
        if id(call) in f.assigns:
            var, statement = f.assigns[id(call)]
            entities[var] = (kind, eid, statement)
    listed, spans = _description_refs(f)
    source_lines = text.split("\n")
    for var, (kind, eid, statement) in entities.items():
        if var in listed or not spans:
            continue
        a, b = pyast.lines(statement)
        where = ", ".join(f"{s}-{e}" for s, e in spans)
        facts.append(make_fact(f"{f.prefix}.{kind}.{eid}.launched", False, "inferred", path, (a, b), "ast",
                               f"absence: defined at lines {a}-{b} but no entry of the returned LaunchDescription "
                               f"(lines {where}) refers to {var}"))
        for start, end in spans:
            for line in range(start, end + 1):
                match = _COMMENTED_RE.match(source_lines[line - 1]) if line <= len(source_lines) else None
                if match and match.group(1) == var:
                    facts.append(make_fact(f"{f.prefix}.{kind}.{eid}.disabled", True, "declared", path, (line, line),
                                           "regex", f"commented out of the LaunchDescription list at line {line}"))
    return facts

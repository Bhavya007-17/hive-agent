"""Small Python-AST helpers shared by the setup.py, launch and node extractors (parsing only, nothing is run)."""
import ast


def parse(text, path):
    """ast of `text`; raises ExtractError naming the file when it does not parse."""
    from .errors import ExtractError

    try:
        return ast.parse(text, filename=path)
    except (SyntaxError, ValueError) as exc:
        raise ExtractError(f"Python does not parse: {exc}") from exc


def lines(node):
    return node.lineno, getattr(node, "end_lineno", None) or node.lineno


def literal(node):
    """(True, value) for a str / int / float / bool constant (also -<number>, bytes decoded), else (False, None)."""
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, bytes):
            try:
                return True, value.decode("utf-8")
            except UnicodeDecodeError:
                return False, None
        if isinstance(value, (str, int, float, bool)):
            return True, value
        return False, None
    if (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float)):
        value = node.operand.value
        return True, -value if isinstance(node.op, ast.USub) else value
    return False, None


def text(node):
    """Source-like text of an expression, for notes."""
    try:
        return ast.unparse(node)
    except Exception:  # noqa: BLE001 - only for a note
        return type(node).__name__


def dotted(node):
    """'a.b.c' for a Name / Attribute chain, else None."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        return ".".join([node.id] + list(reversed(parts)))
    return None


def call_name(call):
    """The last name of a call's function: Node for Node(...), launch_ros.actions.Node(...), self.create_x -> create_x."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return None


def imports(tree):
    """Local name -> dotted origin for every import in the module ('Twist' -> 'geometry_msgs.msg.Twist',
    'std_msgs' -> 'std_msgs' for `import std_msgs.msg`, 'm' -> 'std_msgs.msg' for `import std_msgs.msg as m`)."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and not node.level:
            for alias in node.names:
                out[alias.asname or alias.name] = f"{node.module}.{alias.name}"
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    out[alias.asname] = alias.name
                else:
                    out[alias.name.split(".")[0]] = alias.name.split(".")[0]
    return out


def resolve(node, imported):
    """The dotted origin of a Name / Attribute chain through the module's imports, else None."""
    chain = dotted(node)
    if chain is None:
        return None
    head, _, rest = chain.partition(".")
    if head not in imported:
        return None
    return imported[head] + (f".{rest}" if rest else "")


def interface_type(node, imported):
    """'pkg/msg/Type' (or srv / action) of a message class expression resolved through the imports, else None."""
    origin = resolve(node, imported)
    if origin is None:
        return None
    parts = origin.split(".")
    if len(parts) == 3 and parts[1] in ("msg", "srv", "action"):
        return "/".join(parts)
    return None


def kwarg(call, name):
    return next((k.value for k in call.keywords if k.arg == name), None)


def arg(call, index, name):
    """Positional argument `index` or keyword `name` of a call, else None."""
    if len(call.args) > index and not any(isinstance(a, ast.Starred) for a in call.args[: index + 1]):
        return call.args[index]
    return kwarg(call, name)

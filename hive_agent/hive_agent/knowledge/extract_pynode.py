"""Python ROS 2 nodes (rclpy) -> ros.<node>.* and serial.<node>.* facts, method ast.

A node is a class whose base is Node / LifecycleNode (any module path). <node> is the literal name passed to
super().__init__ / Node.__init__, else the class name (and ros.<class>.name is unresolved).

    ros.<n>.name
    ros.<n>.sub.<topic>.{topic, msg_type, qos_depth, callback}     create_subscription
    ros.<n>.pub.<topic>.{topic, msg_type, qos_depth}               create_publisher
    ros.<n>.srv.<name>.{name, srv_type, callback}                  create_service
    ros.<n>.client.<name>.{name, srv_type}                         create_client
    ros.<n>.action.<name>.{name, action_type, callback}            ActionServer(self, Type, 'name', cb)
    ros.<n>.timers                                                 count of create_timer / create_wall_timer;
                                                                   0 is an inferred absence
    ros.<n>.timer.<callback>.period_s
    ros.<n>.callback.<cb>.reads                                    msg.<field...> read in the callback (sorted)
    ros.<n>.callback.<cb>.const.<name>                             <name> = <literal> in the callback
    ros.<n>.callback.<cb>.scale.<target>.{divisor, multiplier, clamp}
                                                                   <target> = [min(]int(x / D * M)[, C)] (any of
                                                                   int/round/float/abs around the division)
    serial.<n>.{port, baud, timeout_s}                             serial.Serial(port, baudrate, timeout=)
    serial.<n>.write_format                                        the f-string written with <serial>.write(...):
                                                                   literal text with {expressions}

Message types are resolved through the module's imports to pkg/msg/Type; a topic, type or QoS that is not a literal
(or a QoSProfile(depth=<literal>)) is unresolved with a note. Topics are kept as written (relative 'cmd_vel').
"""
import ast

from . import pyast
from .facts import make_fact, unique_keys, unresolved

_NODE_BASES = ("Node", "LifecycleNode")
_TIMERS = ("create_timer", "create_wall_timer")
_WRAPPERS = ("int", "round", "float", "abs")


def _is_node_class(cls):
    return any((pyast.dotted(b) or "").split(".")[-1] in _NODE_BASES for b in cls.bases)


def _node_name(cls, path):
    """(name or None, fact) from super().__init__('name') / Node.__init__(self, 'name')."""
    for call in (n for n in ast.walk(cls) if isinstance(n, ast.Call)):
        func = call.func
        is_super = (isinstance(func, ast.Attribute) and func.attr == "__init__" and isinstance(func.value, ast.Call)
                    and pyast.call_name(func.value) == "super")
        is_base = (isinstance(func, ast.Attribute) and func.attr == "__init__"
                   and (pyast.dotted(func.value) or "").split(".")[-1] in _NODE_BASES)
        if not (is_super or is_base):
            continue
        node = pyast.arg(call, 1 if is_base else 0, "node_name")
        if node is None:
            continue
        ok, value = pyast.literal(node)
        if ok and isinstance(value, str):
            return value, make_fact(f"ros.{value}.name", value, "declared", path, pyast.lines(node), "ast")
        return None, unresolved(f"ros.{cls.name}.name", path, pyast.lines(node), "ast",
                                f"node name {pyast.text(node)} is not a string literal")
    return None, unresolved(f"ros.{cls.name}.name", path, pyast.lines(cls), "ast",
                            "no super().__init__('<name>') call found in the class")


def _qos(node):
    """(True, depth) for an int literal or QoSProfile(depth=<int>), else (False, note)."""
    ok, value = pyast.literal(node)
    if ok and isinstance(value, int) and not isinstance(value, bool):
        return True, value
    if isinstance(node, ast.Call) and pyast.call_name(node) == "QoSProfile":
        depth = pyast.kwarg(node, "depth")
        ok, value = pyast.literal(depth) if depth is not None else (False, None)
        if ok and isinstance(value, int) and not isinstance(value, bool):
            return True, value
    return False, f"QoS {pyast.text(node)} is not an integer literal or QoSProfile(depth=<int>)"


def _callback_name(node):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "self":
        return node.attr
    if isinstance(node, ast.Name):
        return node.id
    return None


class _Node:
    def __init__(self, cls, nid, path, imported):
        self.cls, self.nid, self.path, self.imported = cls, nid, path, imported
        self.facts, self.callbacks, self.serial_attrs = [], {}, set()

    def add(self, key, node, value=None, ok=None, note=None):
        """A declared fact for (ok, value), else an unresolved one with `note`."""
        span = pyast.lines(node)
        if ok:
            self.facts.append(make_fact(key, value, "declared", self.path, span, "ast"))
        else:
            self.facts.append(unresolved(key, self.path, span, "ast", note))

    def topic(self, kind, node, call):
        """The key segment of a topic / service name, adding its .topic / .name fact."""
        ok, value = pyast.literal(node) if node is not None else (False, None)
        if ok and isinstance(value, str):
            self.add(f"ros.{self.nid}.{kind}.{value}.{'topic' if kind in ('sub', 'pub') else 'name'}", node, value,
                     True)
            return value
        seg = f"@{call.lineno}"
        target = node if node is not None else call
        self.add(f"ros.{self.nid}.{kind}.{seg}.{'topic' if kind in ('sub', 'pub') else 'name'}", target,
                 note=f"name {pyast.text(target)} is not a string literal")
        return seg

    def iface(self, key, node, call, label):
        target = node if node is not None else call
        value = pyast.interface_type(node, self.imported) if node is not None else None
        self.add(key, target, value, value is not None,
                 f"{label} {pyast.text(target)} does not resolve through the imports to pkg/{label}/Type")

    def callback(self, key, node, call, role):
        target = node if node is not None else call
        name = _callback_name(node) if node is not None else None
        self.add(key, target, name, name is not None, f"callback {pyast.text(target)} is not a method or function name")
        if name:
            self.callbacks.setdefault(name, role)

    def on_call(self, call):
        name = pyast.call_name(call)
        base = f"ros.{self.nid}"
        if name == "create_subscription":
            seg = self.topic("sub", pyast.arg(call, 1, "topic"), call)
            self.iface(f"{base}.sub.{seg}.msg_type", pyast.arg(call, 0, "msg_type"), call, "msg")
            qos = pyast.arg(call, 3, "qos_profile")
            ok, value = _qos(qos) if qos is not None else (False, "no QoS argument")
            self.add(f"{base}.sub.{seg}.qos_depth", qos if qos is not None else call, value if ok else None, ok,
                     None if ok else value)
            self.callback(f"{base}.sub.{seg}.callback", pyast.arg(call, 2, "callback"), call, "sub")
        elif name == "create_publisher":
            seg = self.topic("pub", pyast.arg(call, 1, "topic"), call)
            self.iface(f"{base}.pub.{seg}.msg_type", pyast.arg(call, 0, "msg_type"), call, "msg")
            qos = pyast.arg(call, 2, "qos_profile")
            ok, value = _qos(qos) if qos is not None else (False, "no QoS argument")
            self.add(f"{base}.pub.{seg}.qos_depth", qos if qos is not None else call, value if ok else None, ok,
                     None if ok else value)
        elif name in ("create_service", "create_client"):
            kind = "srv" if name == "create_service" else "client"
            seg = self.topic(kind, pyast.arg(call, 1, "srv_name"), call)
            self.iface(f"{base}.{kind}.{seg}.srv_type", pyast.arg(call, 0, "srv_type"), call, "srv")
            if kind == "srv":
                self.callback(f"{base}.srv.{seg}.callback", pyast.arg(call, 2, "callback"), call, "srv")
        elif name in ("ActionServer", "ActionClient"):
            kind = "action" if name == "ActionServer" else "action_client"
            seg = self.topic(kind, pyast.arg(call, 2, "action_name"), call)
            self.iface(f"{base}.{kind}.{seg}.action_type", pyast.arg(call, 1, "action_type"), call, "action")
            if kind == "action":
                self.callback(f"{base}.action.{seg}.callback", pyast.arg(call, 3, "execute_callback"), call, "action")
        elif name in _TIMERS:
            cb = pyast.arg(call, 1, "callback")
            cb_name = _callback_name(cb) if cb is not None else None
            period = pyast.arg(call, 0, "timer_period_sec")
            ok, value = pyast.literal(period) if period is not None else (False, None)
            ok = ok and type(value) in (int, float)
            self.add(f"{base}.timer.{cb_name or '@' + str(call.lineno)}.period_s", period or call, value, ok,
                     f"timer period {pyast.text(period) if period is not None else '?'} is not a number literal")
            if cb_name:
                self.callbacks.setdefault(cb_name, "timer")

    def on_serial(self, call, target):
        if target is not None:
            self.serial_attrs.add(target)
        base = f"serial.{self.nid}"
        for key, index, kw in (("port", 0, "port"), ("baud", 1, "baudrate"), ("timeout_s", None, "timeout")):
            node = pyast.arg(call, index, kw) if index is not None else pyast.kwarg(call, kw)
            if node is None:
                self.facts.append(unresolved(f"{base}.{key}", self.path, pyast.lines(call), "ast",
                                             f"{kw} not given in {pyast.text(call.func)}(...): pyserial's default "
                                             "applies (not read from this repo)"))
                continue
            ok, value = pyast.literal(node)
            ok = ok and (isinstance(value, str) if key == "port" else type(value) in (int, float))
            self.add(f"{base}.{key}", node, value, ok, f"{kw} {pyast.text(node)} is not a literal")


def _scale(value):
    """(divisor, multiplier, clamp or None) for [min(]wrap(x / D * M)[, C)] / x * M / D, else None."""
    clamp = None
    if isinstance(value, ast.Call) and pyast.call_name(value) == "min" and len(value.args) == 2:
        for i in (0, 1):
            ok, c = pyast.literal(value.args[i])
            if ok and type(c) in (int, float):
                clamp, value = c, value.args[1 - i]
                break
        else:
            return None
    while isinstance(value, ast.Call) and pyast.call_name(value) in _WRAPPERS and len(value.args) == 1:
        value = value.args[0]
    if not (isinstance(value, ast.BinOp) and isinstance(value.left, ast.BinOp)):
        return None
    outer, inner = value, value.left
    ok_o, lit_o = pyast.literal(outer.right)
    ok_i, lit_i = pyast.literal(inner.right)
    if not (ok_o and ok_i and type(lit_o) in (int, float) and type(lit_i) in (int, float)):
        return None
    if isinstance(inner.op, ast.Div) and isinstance(outer.op, ast.Mult):
        return lit_i, lit_o, clamp
    if isinstance(inner.op, ast.Mult) and isinstance(outer.op, ast.Div):
        return lit_o, lit_i, clamp
    return None


def _render(joined):
    """The text of an f-string with each {expression} kept as written."""
    out = []
    for part in joined.values:
        if isinstance(part, ast.Constant):
            out.append(str(part.value))
        elif isinstance(part, ast.FormattedValue):
            spec = _render(part.format_spec) if isinstance(part.format_spec, ast.JoinedStr) else ""
            conv = f"!{chr(part.conversion)}" if part.conversion and part.conversion > 0 else ""
            out.append("{" + pyast.text(part.value) + conv + (f":{spec}" if spec else "") + "}")
    return "".join(out)


def _strip_encode(node):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "encode"):
        return node.func.value
    if isinstance(node, ast.Call) and pyast.call_name(node) == "bytes" and node.args:
        return node.args[0]
    return node


def _writes(n, method):
    """serial.<n>.write_format facts of one method: self.<serial>.write(<f-string or variable bound to one>)."""
    assigned = {}
    for stmt in ast.walk(method):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            assigned.setdefault(stmt.targets[0].id, []).append(stmt)
    for call in sorted((c for c in ast.walk(method) if isinstance(c, ast.Call)), key=lambda c: c.lineno):
        func = call.func
        if not (isinstance(func, ast.Attribute) and func.attr == "write" and call.args
                and isinstance(func.value, ast.Attribute) and isinstance(func.value.value, ast.Name)
                and func.value.value.id == "self" and func.value.attr in n.serial_attrs):
            continue
        expr, start = _strip_encode(call.args[0]), call.lineno
        if isinstance(expr, ast.Name):
            before = [s for s in assigned.get(expr.id, []) if s.lineno <= call.lineno]
            if before:
                start, expr = before[-1].lineno, before[-1].value
        span = (min(start, call.lineno), pyast.lines(call)[1])
        key = f"serial.{n.nid}.write_format"
        ok, value = pyast.literal(expr)
        if isinstance(expr, ast.JoinedStr):
            n.facts.append(make_fact(key, _render(expr), "declared", n.path, span, "ast"))
        elif ok and isinstance(value, str):
            n.facts.append(make_fact(key, value, "declared", n.path, span, "ast"))
        else:
            n.facts.append(unresolved(key, n.path, span, "ast", f"written value {pyast.text(expr)} is not an "
                                                                "f-string or string literal"))


def _callback_facts(n, method, role):
    base = f"ros.{n.nid}.callback.{method.name}"
    params = [a.arg for a in method.args.args]
    msg = params[1] if role == "sub" and len(params) > 1 and params[0] == "self" else None
    if msg:
        reads, spans = set(), []

        class Reads(ast.NodeVisitor):
            def visit_Attribute(self, node):
                chain = pyast.dotted(node)
                if chain and chain.split(".")[0] == msg:
                    reads.add(chain)
                    spans.append(node.lineno)
                    return
                self.generic_visit(node)

        Reads().visit(method)
        if reads:
            n.facts.append(make_fact(f"{base}.reads", sorted(reads), "declared", n.path, (min(spans), max(spans)),
                                     "ast"))
    for stmt in sorted((s for s in ast.walk(method) if isinstance(s, ast.Assign)), key=lambda s: s.lineno):
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        target, span = stmt.targets[0].id, pyast.lines(stmt)
        ok, value = pyast.literal(stmt.value)
        if ok:
            n.facts.append(make_fact(f"{base}.const.{target}", value, "declared", n.path, span, "ast"))
            continue
        scale = _scale(stmt.value)
        if scale:
            for label, number in zip(("divisor", "multiplier", "clamp"), scale):
                if number is not None:
                    n.facts.append(make_fact(f"{base}.scale.{target}.{label}", number, "declared", n.path, span,
                                             "ast"))


def _extract_class(cls, path, imported):
    name, name_fact = _node_name(cls, path)
    n = _Node(cls, name or cls.name, path, imported)
    n.facts.append(name_fact)
    calls = sorted((c for c in ast.walk(cls) if isinstance(c, ast.Call)), key=lambda c: (c.lineno, c.col_offset))
    parents = {id(child): parent for parent in ast.walk(cls) for child in ast.iter_child_nodes(parent)}
    for call in calls:
        if pyast.resolve(call.func, imported) == "serial.Serial":
            parent = parents.get(id(call))
            target = None
            if isinstance(parent, ast.Assign) and len(parent.targets) == 1:
                t = parent.targets[0]
                target = t.attr if isinstance(t, ast.Attribute) else None
            n.on_serial(call, target)
        else:
            n.on_call(call)
    timers = [c for c in calls if pyast.call_name(c) in _TIMERS]
    span = (min([cls.lineno] + [d.lineno for d in cls.decorator_list]), cls.end_lineno)
    if timers:
        n.facts.append(make_fact(f"ros.{n.nid}.timers", len(timers), "declared", path, span, "ast"))
    else:
        n.facts.append(make_fact(f"ros.{n.nid}.timers", 0, "inferred", path, span, "ast",
                                 f"absence: no create_timer / create_wall_timer call in class {cls.name} (lines "
                                 f"{span[0]}-{span[1]}): the node acts only when a callback runs"))
    methods = {m.name: m for m in cls.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))}
    for cb_name, role in n.callbacks.items():
        if cb_name in methods:
            _callback_facts(n, methods[cb_name], role)
    for method in methods.values():
        _writes(n, method)
    return n.facts


def extract_python_nodes(text, path, tree=None):
    tree = tree if tree is not None else pyast.parse(text, path)
    imported = pyast.imports(tree)
    facts = []
    for cls in (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and _is_node_class(n)):
        facts += _extract_class(cls, path, imported)
    return unique_keys(facts)

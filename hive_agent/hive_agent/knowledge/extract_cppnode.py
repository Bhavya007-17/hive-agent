"""C++ ROS 2 nodes (files that include rclcpp) -> ros.<node>.* facts, method regex over comment-blanked text.

    ros.<n>.name                                   Node("n") (also rclcpp::Node::make_shared("n"))
    ros.<n>.pub.<topic>.{topic, msg_type, qos_depth}             create_publisher<T>("topic", qos)
    ros.<n>.sub.<topic>.{topic, msg_type, qos_depth, callback}   create_subscription<T>("topic", qos, cb)
    ros.<n>.srv.<name>.{name, srv_type, callback}                create_service<T>("name", cb)
    ros.<n>.client.<name>.{name, srv_type}                       create_client<T>("name")
    ros.<n>.param.<name>.default                   declare_parameter<T>("name", default), typed by T
    ros.<n>.msg.<var>.<field>                      <var>->field[...] = <literal>;

Types a::msg::B become a/msg/B. QoS: an integer, rclcpp::QoS(N), rclcpp::QoS(rclcpp::KeepLast(N)) or KeepLast(N)
give depth N; a named profile (SensorDataQoS()...) is unresolved. Float infinities / NaN
(std::numeric_limits<T>::infinity() / quiet_NaN()) are stored as the strings "inf", "-inf", "nan" because JSON has no
such numbers; the note says so. Facts go to the nearest Node(...) declared before them in the file (else the first).
Comments never match: they are blanked before any regex runs.
"""
import re

from . import ctext
from .facts import make_fact, unique_keys, unresolved

_RCLCPP_RE = re.compile(r'#\s*include\s*[<"]rclcpp/')
_NODE_RES = [re.compile(r'(?<![\w:])(?:rclcpp::)?Node\s*\(\s*"([^"]*)"'),
             re.compile(r'Node::make_shared\s*\(\s*"([^"]*)"'),
             re.compile(r'make_shared\s*<\s*rclcpp::Node\s*>\s*\(\s*"([^"]*)"')]
_CREATE_RE = re.compile(r"\b(create_publisher|create_subscription|create_service|create_client)\s*<\s*([\w:]+)\s*>\s*\(")
_PARAM_RE = re.compile(r"\bdeclare_parameter\s*(?:<\s*([\w:]+)\s*>)?\s*\(")
_FIELD_RE = re.compile(r"\b([A-Za-z_]\w*)\s*->\s*([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*(?:\[[^\]\n]*\])?\s*=(?!=)\s*"
                       r"([^;]+);")
_STRING_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"$')
_INT_RE = re.compile(r"^[+-]?\d+[uUlL]*$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlL]?$")
_SPECIAL_RE = re.compile(r"^(-)?\s*std::numeric_limits\s*<\s*\w+\s*>\s*::\s*(infinity|quiet_NaN|signaling_NaN)\s*\(\s*\)$")
_QOS_RES = [re.compile(r"^(\d+)$"), re.compile(r"^(?:rclcpp::)?QoS\s*\(\s*(\d+)\s*\)$"),
            re.compile(r"^(?:rclcpp::)?QoS\s*\(\s*(?:rclcpp::)?KeepLast\s*\(\s*(\d+)\s*\)\s*\)$"),
            re.compile(r"^(?:rclcpp::)?KeepLast\s*\(\s*(\d+)\s*\)$")]
_BIND_RE = re.compile(r"^std::bind\s*\(\s*&\s*(?:[\w:]+::)?(\w+)")
_TYPES = {"std::string": "str", "string": "str", "bool": "bool", "int": "int", "int64_t": "int", "int32_t": "int",
          "long": "int", "unsigned": "int", "uint32_t": "int", "uint64_t": "int", "float": "float",
          "double": "float"}


def iface(cpp_type):
    """a::msg::B -> a/msg/B."""
    return "/".join(p for p in cpp_type.split("::") if p)


def literal(text, cpp_type=None):
    """(True, value, note) for a C++ literal (typed by cpp_type when given), else (False, None, None)."""
    text = text.strip()
    kind = _TYPES.get(cpp_type) if cpp_type else None
    string = _STRING_RE.match(text)
    if string and kind in (None, "str"):
        return True, bytes(string.group(1), "utf-8").decode("unicode_escape"), None
    if re.fullmatch(r"(?:std::)?string\s*\(\s*\)", text) and kind in (None, "str"):
        return True, "", "std::string() is the empty string"
    if text in ("true", "false") and kind in (None, "bool"):
        return True, text == "true", None
    special = _SPECIAL_RE.match(text)
    if special:
        value = "nan" if "NaN" in special.group(2) else ("-inf" if special.group(1) else "inf")
        return True, value, f"{text} stored as the string {value!r} (JSON has no infinity / NaN)"
    if _INT_RE.match(text) and kind in (None, "int", "float"):
        number = int(re.sub(r"[uUlL]+$", "", text))
        return True, (float(number) if kind == "float" else number), None
    if _FLOAT_RE.match(text) and kind in (None, "float"):
        return True, float(re.sub(r"[fFlL]$", "", text)), None
    return False, None, None


class _Src:
    def __init__(self, text, path):
        self.text, self.path = text, path
        self.code = ctext.blank(text)  # comments blanked, strings kept
        self.args_code = ctext.blank(text, strings=True)
        self.lines = ctext.Lines(text)
        self.nodes = sorted((m.start(), m.group(1), m.start(1)) for r in _NODE_RES for m in r.finditer(self.code))

    def node_at(self, offset):
        before = [n for n in self.nodes if n[0] <= offset]
        chosen = before[-1] if before else (self.nodes[0] if self.nodes else None)
        return chosen[1] if chosen else None

    def span(self, start, end):
        return self.lines.of(start), self.lines.of(max(start, end - 1))

    def call_args(self, open_paren):
        """[(offset, text)] of the arguments of the call whose '(' is at open_paren."""
        close = ctext.matching(self.args_code, open_paren, "(", ")")
        base = open_paren + 1
        # split on the string-blanked text (a comma inside a string is not a separator), read the kept text
        return [(base + off, self.code[base + off:base + off + len(part)])
                for off, part in ctext.split_args(self.args_code[base:close])]


def _qos(text):
    for regex in _QOS_RES:
        match = regex.match(text.strip())
        if match:
            return int(match.group(1))
    return None


def _callback(text):
    bound = _BIND_RE.match(text)
    if bound:
        return bound.group(1)
    return text if re.fullmatch(r"[A-Za-z_]\w*", text) else None


def _create_facts(s, match):
    kind_call, cpp_type = match.group(1), match.group(2)
    nid = s.node_at(match.start()) or "unknown"
    kind = {"create_publisher": "pub", "create_subscription": "sub", "create_service": "srv",
            "create_client": "client"}[kind_call]
    args = s.call_args(match.end() - 1)
    type_span = s.span(match.start(2), match.end(2))
    facts = []
    name_label = "topic" if kind in ("pub", "sub") else "name"
    if args and _STRING_RE.match(args[0][1]):
        seg = literal(args[0][1])[1]
        facts.append(make_fact(f"ros.{nid}.{kind}.{seg}.{name_label}", seg, "declared", s.path,
                               s.span(args[0][0], args[0][0] + len(args[0][1])), "regex"))
    else:
        seg = f"@{type_span[0]}"
        where = s.span(args[0][0], args[0][0] + len(args[0][1])) if args else type_span
        facts.append(unresolved(f"ros.{nid}.{kind}.{seg}.{name_label}", s.path, where, "regex",
                                f"{name_label} {args[0][1] if args else '(none)'} is not a string literal"))
    base = f"ros.{nid}.{kind}.{seg}"
    type_key = {"pub": "msg_type", "sub": "msg_type", "srv": "srv_type", "client": "srv_type"}[kind]
    facts.append(make_fact(f"{base}.{type_key}", iface(cpp_type), "declared", s.path, type_span, "regex"))
    if kind in ("pub", "sub") and len(args) > 1:
        off, text = args[1]
        depth, where = _qos(text), s.span(off, off + len(text))
        facts.append(make_fact(f"{base}.qos_depth", depth, "declared", s.path, where, "regex") if depth is not None
                     else unresolved(f"{base}.qos_depth", s.path, where, "regex",
                                     f"QoS {' '.join(text.split())} is a named profile or not an integer depth"))
    cb_index = {"sub": 2, "srv": 1}.get(kind)
    if cb_index is not None and len(args) > cb_index:
        off, text = args[cb_index]
        name, where = _callback(text), s.span(off, off + len(text))
        facts.append(make_fact(f"{base}.callback", name, "declared", s.path, where, "regex") if name
                     else unresolved(f"{base}.callback", s.path, where, "regex",
                                     f"callback {' '.join(text.split())[:80]} is not a function or std::bind(&method)"))
    return facts


def _param_facts(s, match):
    nid = s.node_at(match.start()) or "unknown"
    args = s.call_args(match.end() - 1)
    if not args or not _STRING_RE.match(args[0][1]):
        return []
    name = literal(args[0][1])[1]
    if len(args) < 2:
        return []
    off, text = args[1]
    where = s.span(off, off + len(text))
    ok, value, note = literal(text, match.group(1))
    key = f"ros.{nid}.param.{name}.default"
    if ok:
        return [make_fact(key, value, "declared", s.path, where, "regex", note)]
    return [unresolved(key, s.path, where, "regex", f"default {' '.join(text.split())} is not a literal")]


def _field_facts(s):
    facts = []
    for match in _FIELD_RE.finditer(s.code):
        ok, value, note = literal(match.group(3))
        if not ok:
            continue
        nid = s.node_at(match.start()) or "unknown"
        facts.append(make_fact(f"ros.{nid}.msg.{match.group(1)}.{match.group(2)}", value, "declared", s.path,
                               s.span(match.start(), match.end()), "regex", note))
    return facts


def extract_cpp_nodes(text, path):
    s = _Src(text, path)
    if not _RCLCPP_RE.search(s.code):
        return []
    found = []
    for start, name, name_at in s.nodes:
        found.append((start, make_fact(f"ros.{name}.name", name, "declared", path, s.span(name_at, name_at + 1),
                                       "regex")))
    for match in _CREATE_RE.finditer(s.code):
        found += [(match.start(), f) for f in _create_facts(s, match)]
    for match in _PARAM_RE.finditer(s.code):
        found += [(match.start(), f) for f in _param_facts(s, match)]
    found += [(0, f) for f in _field_facts(s)]
    ordered = sorted(found, key=lambda item: (item[1]["source"]["line_start"], item[0]))
    return unique_keys([f for _, f in ordered])

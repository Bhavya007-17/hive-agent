"""Arduino sketches (a folder holding a .ino; its .ino / .cpp / .c / .h / .hpp files) -> ino.<sketch>.*, method regex.

    ino.<s>.pin.<NAME>          const <int type> NAME = <n>; used as the pin of pinMode / digitalWrite / analogWrite /
                                digitalRead / analogRead / ledcAttachPin / attachInterrupt
    ino.<s>.const.<NAME>        the same constant when it is never used as a pin
    ino.<s>.serial.baud         Serial.begin(<n>) (serial1.baud for Serial1 ...); a sketch constant is followed
                                (inferred, the note cites it); anything else is unresolved
    ino.<s>.serial.format       the format string of sscanf(...)
    ino.<s>.loop.replies        string literals printed with Serial.print / println / write inside loop()
    ino.<s>.loop.time_based_stop
                                false (inferred, an absence) when neither loop() nor any sketch function it reaches
                                calls millis() / micros(), and no timer or watchdog API appears anywhere in the
                                sketch; otherwise unresolved (a time call exists; whether it stops the motors is not
                                decided statically). Lines: the loop() definition.

Comments are blanked before any regex runs, string contents before calls are looked for, so neither a commented-out
millis() nor a brace inside a string changes the result.
"""
import re
from pathlib import PurePosixPath

from . import ctext
from .extract_cppnode import literal
from .facts import make_fact, unique_keys, unresolved

SKETCH_SUFFIXES = (".ino", ".cpp", ".c", ".h", ".hpp")
_CONST_RE = re.compile(r"\bconst\s+(?:(?:unsigned|signed)\s+)?(?:int|long|short|byte|char|uint8_t|int8_t|uint16_t|"
                       r"int16_t|uint32_t|int32_t|size_t)\s+([A-Za-z_]\w*)\s*=\s*([-+]?\d+)[uUlL]*\s*;")
_DEFINE_RE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)[ \t]+([-+]?\d+)[ \t]*$", re.MULTILINE)
_PIN_USE_RE = re.compile(r"\b(?:pinMode|digitalWrite|digitalRead|analogWrite|analogRead|ledcAttachPin|"
                         r"attachInterrupt)\s*\(\s*(?:digitalPinToInterrupt\s*\(\s*)?([A-Za-z_]\w*)")
_BEGIN_RE = re.compile(r"\b(Serial\d?)\s*\.\s*begin\s*\(\s*([^,)]+?)\s*[,)]")
_SSCANF_RE = re.compile(r'\bsscanf\s*\(\s*[^,]+,\s*("(?:[^"\\\n]|\\.)*")')
_REPLY_RE = re.compile(r'\bSerial\d?\s*\.\s*(?:println|print|write)\s*\(\s*("(?:[^"\\\n]|\\.)*")\s*\)')
_CALL_RE = re.compile(r"\b([A-Za-z_]\w*)\s*\(")
_TIME_RE = re.compile(r"\b(millis|micros)\s*\(")
_TIMER_RE = re.compile(r"\b(timerBegin|timerAttachInterrupt|timerAlarmWrite|timerAlarmEnable|timerAlarm|hw_timer_t|"
                       r"esp_timer_\w+|xTimerCreate|Ticker|esp_task_wdt_\w+|wdt_enable|wdt_reset|TimerOne|Timer1|"
                       r"MsTimer2|FlexiTimer2)\b")


class _File:
    def __init__(self, path, text):
        self.path, self.text = path, text
        self.code = ctext.blank(text)  # comments blanked, strings kept
        self.bare = ctext.blank(text, strings=True)  # comments and string contents blanked
        self.lines = ctext.Lines(text)
        self.functions = {name: (start, open_at, close) for name, start, open_at, close in ctext.functions(text)}

    def line(self, offset):
        return self.lines.of(offset)


def sketch_name(paths):
    """The sketch's name: the .ino named like its folder, else the first .ino (sorted)."""
    inos = sorted(p for p in paths if p.endswith(".ino"))
    folder = PurePosixPath(inos[0]).parent.name
    same = [p for p in inos if PurePosixPath(p).stem == folder]
    return PurePosixPath((same or inos)[0]).stem


def _constants(files):
    out = {}
    for f in files:
        for regex in (_CONST_RE, _DEFINE_RE):
            for m in regex.finditer(f.code):
                out.setdefault(m.group(1), (int(m.group(2)), f, f.line(m.start(1))))
    return out


def _pin_facts(name, files, consts):
    used = {m.group(1) for f in files for m in _PIN_USE_RE.finditer(f.code)}
    return [make_fact(f"ino.{name}.{'pin' if const in used else 'const'}.{const}", value, "declared", f.path,
                      (line, line), "regex")
            for const, (value, f, line) in sorted(consts.items(), key=lambda kv: (kv[1][1].path, kv[1][2]))]


def _serial_facts(name, files, consts):
    facts = []
    for f in files:
        for m in _BEGIN_RE.finditer(f.code):
            port, arg = m.group(1).lower(), m.group(2).strip()
            line = f.line(m.start(2))
            key = f"ino.{name}.{port}.baud"
            ok, value, _ = literal(arg, "long")
            if ok:
                facts.append(make_fact(key, value, "declared", f.path, (line, line), "regex"))
            elif arg in consts:
                value, cf, cline = consts[arg]
                facts.append(make_fact(key, value, "inferred", f.path, (line, line), "regex",
                                       f"{m.group(1)}.begin({arg}): {arg} = {value} at {cf.path}:{cline}"))
            else:
                facts.append(unresolved(key, f.path, (line, line), "regex",
                                        f"{m.group(1)}.begin({arg}): {arg} is not an integer literal or a constant "
                                        "of the sketch"))
        for m in _SSCANF_RE.finditer(f.code):
            line = f.line(m.start(1))
            facts.append(make_fact(f"ino.{name}.serial.format", literal(m.group(1))[1], "declared", f.path,
                                   (line, line), "regex"))
    return facts


def _calls(f, fn):
    start, open_at, close = f.functions[fn]
    return {m.group(1) for m in _CALL_RE.finditer(f.bare, open_at, close)}


def _loop_facts(name, files):
    owner = next((f for f in files if f.path.endswith(".ino") and "loop" in f.functions), None)
    if owner is None:
        return []
    defined = {fn: f for f in files for fn in f.functions}
    start, open_at, close = owner.functions["loop"]
    span = (owner.line(start), owner.line(close))
    facts = []
    replies = [(literal(m.group(1))[1], owner.line(m.start(1))) for m in _REPLY_RE.finditer(owner.code, open_at, close)]
    if replies:
        facts.append(make_fact(f"ino.{name}.loop.replies", [v for v, _ in replies], "declared", owner.path,
                               (replies[0][1], replies[-1][1]), "regex"))
    reached, todo = set(), ["loop"]
    while todo:
        fn = todo.pop()
        if fn in reached:
            continue
        reached.add(fn)
        todo += sorted(c for c in _calls(defined[fn], fn) if c in defined and c not in reached)
    evidence = []
    for fn in sorted(reached):
        f = defined[fn]
        _s, fn_open, fn_close = f.functions[fn]
        evidence += [f"{fn}() calls {m.group(1)}() at {f.path}:{f.line(m.start())}"
                     for m in _TIME_RE.finditer(f.bare, fn_open, fn_close)]
    evidence += [f"{m.group(1)} at {f.path}:{f.line(m.start())}" for f in files for m in _TIMER_RE.finditer(f.bare)]
    key = f"ino.{name}.loop.time_based_stop"
    called = sorted(reached - {"loop"})
    if evidence:
        facts.append(unresolved(key, owner.path, span, "regex",
                                f"loop() ({owner.path}:{span[0]}-{span[1]}) reaches time or timer code: "
                                f"{'; '.join(evidence)}; whether it stops the motors when commands stop is not "
                                "decided statically"))
    else:
        facts.append(make_fact(key, False, "inferred", owner.path, span, "regex",
                               f"absence: no millis(), micros(), timer or watchdog in loop() ({owner.path}:{span[0]}-"
                               f"{span[1]}) or the functions it calls ({', '.join(called) or 'none'}), and no timer "
                               "or watchdog anywhere in the sketch: no time-based stop; the motor outputs keep the "
                               "last command until the next serial line is parsed"))
    return facts


def extract_sketch(files):
    """Facts of one sketch; `files` maps repo-relative paths of the sketch folder's source files to their text."""
    parsed = [_File(path, text) for path, text in sorted(files.items())]
    name = sketch_name(list(files))
    consts = _constants(parsed)
    return unique_keys(_pin_facts(name, parsed, consts) + _serial_facts(name, parsed, consts) +
                       _loop_facts(name, parsed))

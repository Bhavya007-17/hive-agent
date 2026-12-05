#!/usr/bin/env python3
"""The operator console of one robot (Phase A13, docs/CAMERA_CAR.md section 1): a request typed in plain words becomes
one option of a closed list, and each step of that option is one goal straight to the robot's instance. The Executive
and its planner are not involved.

    python3 scripts/a13_console.py <robot_id> [--no-llm]

Each turn reads the robot's fleet report (/<robot_id>/agent/control status: ready / code / reason per skill and the
areas list) and the arena's labels (perception.inspect_area.labels), then builds the options:
    search_<label>            search_object {label}
    approach_<label>          approach_object {label}
    find_approach_<label>     search_object {label}, then approach_object {label}
    inspect_<area>_<label>    inspect_area {area_id, object_query {label}}
    capture_<area>            capture_image {area_id}
    none                      nothing: the robot cannot do it
An option is listed only when the report serves its skills. An unready one stays listed with its code and is never
sent. The choice is LlmClient.choose (prompt "command") over the listed options, or, with no LLM or no valid answer,
the deterministic parser (fallback_choice). An id the table does not hold is never sent. `none` prints the body fact
that rules the request out (no gripper, localization none, no lidar). On the desktop profile an option that moves
prints `MOTION REQUEST: <robot> <option> v<=<v> m/s w<=<w> rad/s <bound> s` and runs only after the line "go".
Each step is scripts/skill_goal.py: a /hive/fleet_control reset opens the run, then one ExecuteSkill goal whose
timeout_s is the skill's worst-case elapsed bound (timeouts_check.skill_bound) + MARGIN_S. The console stops at the
first step that does not succeed. While a goal runs, the line "stop" (on a terminal) or Ctrl+C cancels it. At the
prompt, Ctrl+C, "quit" or the end of input ends the console. Every turn is one JSON line of
runs/console/<stamp>.jsonl. The caller sets the Hive environment as for skill_goal.py. Exit 0, or 2 for a usage error.
"""
import argparse
import dataclasses
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
if str(ROOT / "hive_agent") not in sys.path:  # the agent package is used from the checkout, not installed
    sys.path.insert(0, str(ROOT / "hive_agent"))
import fleet  # noqa: E402
import skill_goal  # noqa: E402
import timeouts_check as tc  # noqa: E402
from hive_agent.core.envelope import TIMEOUT_MAX_S  # noqa: E402
from hive_agent.core.instance import llm_chain  # noqa: E402
from hive_agent.llm import client as lc  # noqa: E402
from hive_agent.skills import base, seek  # noqa: E402

SEARCH, APPROACH, INSPECT, CAPTURE = seek.SEARCH, seek.APPROACH, "inspect_area", "capture_image"
MOVING = (SEARCH, APPROACH)
NONE = "none"
MARGIN_S = 10.0  # a goal's timeout_s over its skill's worst-case elapsed bound: the instance's own start-up and reply
POLL_S = 0.1  # a running step looks for "stop" this often
KILL_AFTER_S = 90.0  # skill_goal.py still running this long after timeout_s is killed (it waits timeout_s + 30 itself)
OPTION_ID = re.compile(r"^[a-z][a-z0-9_]{0,47}$")  # llm/client.py Option.option_id
DESCRIPTION_MAX = 300

# The deterministic parser (docs/CAMERA_CAR.md section 1), on the lower-cased request.
FIND = re.compile(r"\b(find|look for|where is)\b")
APPROACH_WORDS = re.compile(r"\b(drive up to|approach|go to it)\b")
INSPECT_WORDS = re.compile(r"\b(is there|check)\b")
CAPTURE_WORDS = re.compile(r"\b(picture|photo)s?\b")
# The body fact a request runs into. "drop-off" names a place, not a drop.
FACT_WORDS = (("gripper", re.compile(r"\b(pick|grab|place|drop)\b(?!-)")),
              ("localization", re.compile(r"\b(go to|navigate|drive to)\b")),
              ("lidar", re.compile(r"\b(map|scan)\b")))


class ConsoleError(Exception):
    """The turn cannot be judged (no fleet report): nothing is sent."""


@dataclasses.dataclass(frozen=True)
class ConsoleOption:
    option_id: str
    description: str
    steps: tuple = ()  # ((skill, params), ...): what is sent, in order
    ready: bool = True
    code: object = None
    reason: object = None
    label: object = None

    @property
    def moves(self):
        return any(skill in MOVING for skill, _ in self.steps)

    def as_llm(self):
        state = "ready" if self.ready else f"not ready: {self.code}: {self.reason or ''}"
        text = f"{self.description} [{state}]"
        return {"option_id": self.option_id, "description": text[:DESCRIPTION_MAX]}

    def as_log(self):
        return {"id": self.option_id, "ready": self.ready, "code": self.code}


@dataclasses.dataclass(frozen=True)
class Pick:
    option_id: str
    rationale: str


def _state(skills, names):
    for name in names:
        entry = skills.get(name) or {}
        if entry.get("ready") is not True:
            return False, entry.get("code") or "not_ready", entry.get("reason")
    return True, None, None


def build_options(caps, labels):
    """The options of one turn from a fleet report block (skills, areas) and the arena's labels. An option whose id
    is not a valid option id (a label or area with other characters, or too long) is left out; `none` is always
    last."""
    skills = caps.get("skills") if isinstance(caps, dict) else None
    skills = skills if isinstance(skills, dict) else {}
    areas = [a for a in (caps.get("areas") or []) if isinstance(a, str)] if isinstance(caps, dict) else []
    rows = []
    for label in labels:
        rows.append((f"search_{label}", f"turn in place until exactly one {label} is centred in the camera "
                                        f"(search_object; never a forward move)", ((SEARCH, {"label": label}),), label))
        rows.append((f"approach_{label}", f"drive up to the one {label} in view and stop at the taught stand-off "
                                          f"(approach_object)", ((APPROACH, {"label": label}),), label))
        rows.append((f"find_approach_{label}", f"find the {label}, then drive up to it (search_object, then "
                                               f"approach_object)",
                     ((SEARCH, {"label": label}), (APPROACH, {"label": label})), label))
    for area in areas:
        for label in labels:
            rows.append((f"inspect_{area}_{label}", f"look whether a {label} is in the taught area {area} "
                                                    f"(inspect_area; no motion)",
                         ((INSPECT, {"area_id": area, "object_query": {"label": label}}),), label))
    for area in areas:
        rows.append((f"capture_{area}", f"take a picture of the taught area {area} (capture_image; no motion)",
                     ((CAPTURE, {"area_id": area}),), None))
    options = []
    for option_id, description, steps, label in rows:
        names = tuple(dict.fromkeys(skill for skill, _ in steps))
        if not OPTION_ID.fullmatch(option_id) or any(name not in skills for name in names):
            continue
        ready, code, reason = _state(skills, names)
        options.append(ConsoleOption(option_id, description, steps, ready, code, reason, label))
    options.append(ConsoleOption(NONE, "this robot cannot do what was asked: nothing is sent"))
    return options


def _colour(label):
    return label.split("_")[0]


def _label_named(text, labels):
    """(label, why): the one label the request names by its colour word or its name; else (None, why)."""
    named = [label for label in labels
             if re.search(rf"\b{re.escape(_colour(label))}\b", text) or label.replace("_", " ") in text or label in text]
    if len(named) == 1:
        return named[0], f"'{_colour(named[0])}' names {named[0]}"
    if not named:
        return None, f"no profiled label ({', '.join(labels) or 'none'}) is named"
    return None, f"{len(named)} labels are named ({', '.join(named)}): not one"


def _area_named(text, areas):
    named = [area for area in areas
             if re.search(r"\b" + r"[\s_-]+".join(map(re.escape, area.split("_"))) + r"\b", text)]
    if len(named) == 1:
        return named[0], f"'{named[0].replace('_', ' ')}' names area {named[0]}"
    if not named:
        return None, f"no taught area ({', '.join(areas) or 'none'}) is named"
    return None, f"{len(named)} areas are named: not one"


def fallback_choice(request, options, last_label, labels=None):
    """The deterministic parser's Pick. labels: the arena's profiled labels (default: those the options name). Its id
    is always one of options: an id the rules compose that the table does not hold becomes `none`."""
    text = " ".join(request.lower().split())
    ids = {o.option_id for o in options}
    if labels is None:
        labels = list(dict.fromkeys(o.label for o in options if o.label is not None))
    labels = list(labels)
    areas = sorted({o.steps[0][1]["area_id"] for o in options if o.steps and o.steps[0][0] in (INSPECT, CAPTURE)})

    def choose(option_id, why):
        if option_id in ids:
            return Pick(option_id, f"fallback parser: {why}")
        return Pick(NONE, f"fallback parser: {why}, but {option_id} is not in this robot's option list")

    def label_or_it():
        label, why = _label_named(text, labels)
        if label is None and last_label is not None and re.search(r"\bit\b", text):
            return last_label, f"'it' is {last_label}, the last label found in this console"
        return label, why

    find, approach = FIND.search(text), APPROACH_WORDS.search(text)
    if find and approach:
        label, why = label_or_it()
        return choose(f"find_approach_{label}", f"'{find[0]}' and '{approach[0]}'; {why}") if label else \
            Pick(NONE, f"fallback parser: '{find[0]}' and '{approach[0]}', but {why}")
    if approach:
        label, why = label_or_it()
        if label is None and re.search(r"\bit\b", text) and last_label is None:
            why = "'it' names no label: nothing was found yet in this console"
        return choose(f"approach_{label}", f"'{approach[0]}'; {why}") if label else \
            Pick(NONE, f"fallback parser: '{approach[0]}', but {why}")
    if find:
        label, why = _label_named(text, labels)
        return choose(f"search_{label}", f"'{find[0]}'; {why}") if label else \
            Pick(NONE, f"fallback parser: '{find[0]}', but {why}")
    inspect = INSPECT_WORDS.search(text)
    if inspect:
        label, why = _label_named(text, labels)
        area, why_area = _area_named(text, areas)
        if label and area:
            return choose(f"inspect_{area}_{label}", f"'{inspect[0]}'; {why}; {why_area}")
        return Pick(NONE, f"fallback parser: '{inspect[0]}', but {why if not label else why_area}")
    capture = CAPTURE_WORDS.search(text)
    if capture:
        area, why_area = _area_named(text, areas)
        return choose(f"capture_{area}", f"'{capture[0]}'; {why_area}") if area else \
            Pick(NONE, f"fallback parser: '{capture[0]}', but {why_area}")
    return Pick(NONE, "fallback parser: no rule matches the request (find / drive up to / is there / picture)")


def body_facts(env):
    """What the body has, from its file: the facts a `none` reply names."""
    return {"gripper": "gripper_set" in env.body.primitives, "localization": env.body.localization,
            "lidar": env.sensor("lidar") is not None, "camera": env.sensor("camera") is not None}


def _fact_text(kind, facts, robot_id):
    if kind == "gripper":
        return f"{robot_id} has no gripper (its body offers no gripper_set primitive): it cannot pick, carry or place"
    if kind == "localization":
        return (f"{robot_id} has no pose (localization {facts['localization']}): there is no place it can be sent "
                f"to")
    return f"{robot_id} has no lidar sensor: it cannot map or scan"


def none_facts(request, facts, robot_id):
    """The body facts that rule a request out: those its words run into, else every fact the body lacks."""
    text = " ".join(request.lower().split())
    missing = [kind for kind in ("gripper", "localization", "lidar")
               if (facts[kind] == "none" if kind == "localization" else not facts[kind])]
    named = [kind for kind, words in FACT_WORDS if words.search(text)]
    hits = [kind for kind in named if kind in missing]
    if hits:
        return [_fact_text(kind, facts, robot_id) for kind in hits]
    if named:
        return [f"{robot_id}'s body has that, but this console's options are search, approach, inspect and capture "
                f"only"]
    return [_fact_text(kind, facts, robot_id) for kind in missing] or \
        ["no option of this console does that (search, approach, inspect, capture)"]


def step_timeout(env, view, skill):
    """(timeout_s, bound_s) of one goal of skill: its worst-case elapsed bound + MARGIN_S, rounded up. StepFailure
    when there is no bound or it does not fit an envelope."""
    bound, _ = tc.skill_bound(env, view, skill)
    timeout = math.ceil(bound + MARGIN_S)
    if timeout > TIMEOUT_MAX_S:
        raise base.StepFailure("not_ready", f"{skill}'s bound {bound:g} s + {MARGIN_S:g} s exceeds the envelope's "
                                            f"timeout_s limit {TIMEOUT_MAX_S:g} s")
    return float(timeout), bound


def motion_limits(env, view, option):
    """(v, w) the option's moving steps command at most: the floors seek steers with (v 0 for search)."""
    v = w = 0.0
    for skill, _ in option.steps:
        if skill in MOVING:
            setup = seek.setup_of(env, view, skill)
            v, w = max(v, setup.v if skill == APPROACH else 0.0), max(w, setup.w)
    return v, w


def _short(value, limit=300):
    text = json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


class Console:
    def __init__(self, robot_id, profile, env, *, report, runner, llm, lines, say, log_path, tty, view=None):
        self.robot_id, self._profile, self.env = robot_id, profile, env
        self._report, self._runner, self._llm, self._lines, self._say = report, runner, llm, lines, say
        self._log_path, self._tty = Path(log_path), tty
        self._view = view or env.view
        self.last_label = None

    def run(self):
        self._say(f"console for {self.robot_id} ({self._profile} profile): type a request, 'quit' to end")
        while True:
            try:
                line = self._lines.next()
            except KeyboardInterrupt:
                self._say("console: Ctrl+C at the prompt: bye")
                return
            if line is None:
                return
            text = line.strip()
            if not text:
                continue
            if text.lower() in ("quit", "exit"):
                return
            if text.lower() == "stop":
                self._say("nothing is running")
                continue
            self.turn(text)

    def turn(self, text):
        record = {"ts": time.time(), "robot_id": self.robot_id, "profile": self._profile, "request": text,
                  "options": [], "choice": None, "option": None, "source": None, "rationale": None, "facts": [],
                  "steps": [], "sent": False, "note": None}
        self._say(f"request: {text}")
        try:
            caps = self._report()
        except ConsoleError as exc:
            self._say(f"no fleet report: {exc}; nothing sent")
            self._log({**record, "note": f"no fleet report: {exc}"})
            return
        view = self._view()
        section = view.perception.inspect_area
        labels = tuple(section.labels) if section is not None else ()
        options = build_options(caps, labels)
        table = {o.option_id: o for o in options}
        facts = body_facts(self.env)
        pick = fallback_choice(text, options, self.last_label, labels)
        context = {"request": text, "robot_id": self.robot_id, "body": facts, "last_label_found": self.last_label}
        choice = self._llm.choose([o.as_llm() for o in options], context, fallback_id=pick.option_id,
                                  prompt="command")
        option = table.get(choice.option_id) or table[NONE]  # never an id the table does not hold
        source = choice.source if choice.option_id in table else "refused"
        rationale = choice.rationale if choice.source == "llm" else pick.rationale
        if choice.source != "llm" and getattr(self._llm, "configured", False) and choice.errors:
            rationale += f" (the LLM gave no valid answer: {choice.errors[-1][:160]})"
        if choice.option_id not in table:
            rationale = f"{choice.option_id!r} is not in the option list: none, nothing sent ({choice.rationale})"
        record.update(options=[o.as_log() for o in options], choice=choice.as_dict(), option=option.option_id,
                      source=source, rationale=rationale, parser=pick.option_id, prompt=lc.PROMPTS["command"][0])
        self._say(f"option: {option.option_id} ({source})")
        self._say(f"rationale: {rationale}")
        if option.option_id == NONE:
            record["facts"] = none_facts(text, facts, self.robot_id)
            for fact in record["facts"]:
                self._say(f"none: {fact}")
            self._say("nothing sent")
            self._log(record)
            return
        if not option.ready:
            self._say(f"not ready: {option.code}: {option.reason}")
            self._say("nothing sent")
            self._log({**record, "note": f"not ready: {option.code}"})
            return
        try:
            timeouts = [step_timeout(self.env, view, skill) for skill, _ in option.steps]
        except base.StepFailure as failure:
            skill = next(s for s, _ in option.steps if not self._bounded(view, s))
            note = f"no elapsed bound for {skill}: {failure.code}: {failure.message}"
            self._say(f"not sent: {note}")
            self._log({**record, "note": note})
            return
        if self._profile == "desktop" and option.moves:
            try:
                v, w = motion_limits(self.env, view, option)
            except base.StepFailure as failure:
                note = f"no motion limits: {failure.code}: {failure.message}"
                self._say(f"not sent: {note}")
                self._log({**record, "note": note})
                return
            bound = sum(b for _, b in timeouts)
            self._say(f"MOTION REQUEST: {self.robot_id} {option.option_id} v<={v:g} m/s w<={w:g} rad/s "
                      f"{bound:.1f} s")
            answer = self._lines.next()
            if answer is None or answer.strip().lower() != "go":
                self._say("no go: nothing sent")
                self._log({**record, "note": f"no go: {answer!r}"})
                return
        record["sent"] = True
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        for k, ((skill, params), (timeout, _)) in enumerate(zip(option.steps, timeouts), start=1):
            step_dir = self._log_path.parent / self._log_path.stem / f"{stamp}_{k}"
            should_cancel = self._lines.poll_stop if self._tty else (lambda: False)
            outcome = self._runner(skill, params, timeout, step_dir, should_cancel)
            record["steps"].append({"skill": skill, "params": params, "timeout_s": timeout, "outcome": outcome})
            status = outcome.get("status")
            line = f"step {k}/{len(option.steps)} {skill} {_short(params)}: {status}"
            if status != "succeeded":
                line += f" {outcome.get('error_code') or ''}: {outcome.get('error_message') or outcome.get('error')}"
            self._say(line)
            if outcome.get("result") is not None:
                self._say(f"  result: {_short(outcome['result'])}")
            if status != "succeeded":
                if k < len(option.steps):
                    self._say(f"stopped: step {k} did not succeed; the rest not sent")
                break
            if skill == SEARCH and isinstance(outcome.get("result"), dict) and outcome["result"].get("found") is True:
                self.last_label = params["label"]
        self._log(record)

    def _bounded(self, view, skill):
        try:
            step_timeout(self.env, view, skill)
            return True
        except base.StepFailure:
            return False

    def _log(self, record):
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")


# ------------------------------------------------------------------ the live pieces (ROS, stdin, skill_goal.py)


class StdinLines:
    """Lines of stdin read by one daemon thread. next() blocks for the next line (None at the end of input);
    poll_stop() never blocks: True when a "stop" line came, other lines stay queued for the prompt."""

    def __init__(self, stream=sys.stdin):
        self._queue, self._held = queue.Queue(), []
        threading.Thread(target=self._pump, args=(stream,), daemon=True).start()

    def _pump(self, stream):
        for line in stream:
            self._queue.put(line.rstrip("\n"))
        self._queue.put(None)

    def next(self):
        if self._held:
            return self._held.pop(0)
        return self._queue.get()

    def poll_stop(self):
        while True:
            try:
                line = self._queue.get_nowait()
            except queue.Empty:
                return False
            if line is not None and line.strip().lower() == "stop":
                return True
            self._held.append(line)


def read_report(robot_id, timeout_s=10.0):
    """The capabilities block of /<robot_id>/agent/control status. ConsoleError when it does not answer."""
    import rclpy
    from rclpy.signals import SignalHandlerOptions
    from hive_interfaces.srv import FleetControl

    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)  # Ctrl+C stays the console's
    node = rclpy.create_node(f"agent_console_{os.getpid()}")
    try:
        client = node.create_client(FleetControl, f"/{robot_id}/agent/control")
        if not client.wait_for_service(timeout_sec=timeout_s):
            raise ConsoleError(f"/{robot_id}/agent/control does not answer")
        future = client.call_async(FleetControl.Request(command="status", args_json="{}"))
        rclpy.spin_until_future_complete(node, future, timeout_sec=timeout_s)
        response = future.result() if future.done() else None
        if response is None or not response.ok:
            raise ConsoleError(f"/{robot_id}/agent/control status failed: "
                               f"{None if response is None else response.result_json}")
        caps = json.loads(response.result_json or "null").get("capabilities")
        if not isinstance(caps, dict) or not isinstance(caps.get("skills"), dict):
            raise ConsoleError(f"/{robot_id}/agent/control status has no capabilities block")
        return caps
    finally:
        node.destroy_node()
        rclpy.shutdown()


def goal_runner(robot_id, say):
    """A runner: one step as scripts/skill_goal.py --out --cancel-when, in its own session so Ctrl+C reaches only the
    console, which then asks for the cancel."""

    def run(skill, params, timeout_s, step_dir, should_cancel):
        step_dir.mkdir(parents=True, exist_ok=True)
        out, cancel, log = step_dir / "outcome.json", step_dir / "cancel", step_dir / "skill_goal.log"
        cmd = [sys.executable, str(HERE / "skill_goal.py"), robot_id, skill, json.dumps(params),
               "--timeout", f"{timeout_s:g}", "--out", str(out), "--cancel-when", str(cancel)]
        started = time.monotonic()
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
            while proc.poll() is None:
                try:
                    if should_cancel() and not cancel.exists():
                        cancel.touch()
                        say("cancel requested (stop)")
                    if time.monotonic() - started > timeout_s + KILL_AFTER_S:
                        proc.kill()
                        say(f"skill_goal.py ran {timeout_s + KILL_AFTER_S:g} s: killed")
                    time.sleep(POLL_S)
                except KeyboardInterrupt:
                    if not cancel.exists():
                        cancel.touch()
                        say("cancel requested (Ctrl+C)")
        if not out.is_file():
            return {"status": "no_answer", "error": f"skill_goal.py exit {proc.returncode} with no outcome "
                                                    f"(see {log})", "log": str(log)}
        outcome = json.loads(out.read_text(encoding="utf-8"))
        return {key: outcome.get(key) for key in ("status", "error_code", "error_message", "error", "result",
                                                  "observations", "seconds", "cancel", "rejection")
                if key in outcome} | {"log": str(log)}

    return run


def main(argv=None):
    parser = argparse.ArgumentParser(prog="a13_console.py", description=__doc__.splitlines()[0])
    parser.add_argument("robot_id")
    parser.add_argument("--no-llm", action="store_true", help="the deterministic parser only, even with an LLM set")
    args = parser.parse_args(argv)
    try:
        profile, robot = skill_goal._fleet_robot(args.robot_id)
        env = tc.env_of(ROOT, profile, args.robot_id)
        config = None if args.no_llm else llm_chain(os.environ, ROOT)
    except (fleet.FleetError, lc.LlmError, ValueError, OSError) as exc:
        print(f"a13_console.py: {exc}", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = ROOT / "runs" / "console" / f"{stamp}.jsonl"
    llm_log = log_path.with_suffix(".llm.jsonl")

    def llm_record(record):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with llm_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"ts": time.time(), **record}, sort_keys=True, default=str) + "\n")

    def say(line):
        print(line, flush=True)

    say(f"{skill_goal.evidence_label(robot)}: {args.robot_id}; LLM "
        f"{'configured (' + config.describe() + ')' if config else 'not used: the deterministic parser'}; log {log_path}")
    console = Console(args.robot_id, profile, env, report=lambda: read_report(args.robot_id),
                      runner=goal_runner(args.robot_id, say), llm=lc.LlmClient(config, log=llm_record),
                      lines=StdinLines(), say=say, log_path=log_path, tty=sys.stdin.isatty())
    console.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

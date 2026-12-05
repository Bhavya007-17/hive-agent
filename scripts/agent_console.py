#!/usr/bin/env python3
"""The agent console of one robot (Phase B4): a goal in words becomes the robot's goal, and the robot's agent loop
chooses every step itself (hive_agent/hive_agent/agent). The Executive and its planner are not involved.

    python3 scripts/agent_console.py <robot_id> [--stop-m M]

A line "find …", "look for …" or "where is …" becomes find_object {query} (the words after the verb, without
articles and punctuation; stop_m with --stop-m); any other line becomes pursue_goal {goal: the line}, the loop with
the text as its goal and the robot's tools as its only actions. On a real car (the desktop profile) one line

    MISSION REQUEST: <robot> <goal> v<=<v_max> w<=<w_max> <time budget> r<=<radius> — hand near the power switch
    (the cars have no cmd_vel timeout)

is printed and the goal runs only after the line "go" (anything else: not sent). Inside the mission nothing more is
asked: a due self-calibration (scripts/calibrate.py --if-due) runs first, as part of it. Emulated robots need no
request. Each goal is scripts/skill_goal.py (a /hive/fleet_control reset opens the run, then one ExecuteSkill goal
whose timeout_s is find_object.elapsed_bound + MARGIN_S); while it runs every step of the loop is printed live from
the attempt log (runs/<run_id>/<run_id>-a1.jsonl: tool, args, result, model or fallback), then the outcome. "stop"
(on a terminal) or Ctrl+C cancels the goal: the instance cancels the loop, which stops the car (behaviour cancel +
estop), then the instance's own safety stop. At the prompt, Ctrl+C, "quit" or the end of input ends the console.
Every turn is one JSON line of runs/console/<stamp>.jsonl. The caller sets the Hive environment as for
skill_goal.py. Exit 0, or 2 for a usage error.
"""
import argparse
import json
import os
import re
import subprocess
import sys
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
from a13_console import StdinLines  # noqa: E402
from hive_agent.core.envelope import TIMEOUT_MAX_S  # noqa: E402
from hive_agent.policy import load_policy, policy_path  # noqa: E402
from hive_agent.skills import find_object as fo  # noqa: E402

MARGIN_S = 10.0       # a goal's timeout_s over the skill's bound: the instance's own start-up and reply
POLL_S = 0.1          # the running goal looks for "stop" and new attempt-log lines this often
KILL_AFTER_S = 90.0   # skill_goal.py still running this long after timeout_s is killed (it waits timeout_s + 30)
FIND_VERB = re.compile(r"^\s*(?:please\s+)?(?:find|look\s+for|where\s+is|where's)\s+(?P<rest>.+)$", re.I)
ARTICLES = ("the", "a", "an", "my", "some", "any")
RUN_LINE = re.compile(r"^reset: run (\S+)")
SHOW_MAX = 220
SCENE_KEYS = ("scene", "scenes")   # a look's / scan's scene description: printed on lines of their own


class ConsoleError(Exception):
    pass


def goal_of(text, stop_m=None):
    """(skill, params) of one request line (module doc)."""
    m = FIND_VERB.match(text)
    if m:
        words = re.sub(r"[^A-Za-z -]+", " ", m.group("rest")).split()
        while words and words[0].lower() in ARTICLES:
            words = words[1:]
        query = " ".join(words).lower()
        params = {"query": query} | ({"stop_m": stop_m} if stop_m is not None else {})
        if fo.find_params_problem(params) is None:
            return fo.FIND, params
    return fo.PURSUE, {"goal": text.strip()[:fo.GOAL_MAX]}


def goal_text(skill, params):
    if skill == fo.FIND:
        return f"find_object {{query: {params['query']}" + (f", stop_m: {params['stop_m']}" if "stop_m" in params
                                                            else "") + "}"
    return f"pursue_goal {{goal: {params['goal']!r}}}"


def mission_request(robot_id, env, skill, params, due):
    """The one MISSION REQUEST line (rule 9): caps from the body (= policy speed_caps), budget and radius from policy
    (the agent's skills run agent.time_budget_s, any other mission.time_budget_s)."""
    pol = load_policy(policy_path(env.root))
    budget = pol.value("agent.time_budget_s" if skill in (fo.FIND, fo.PURSUE) else "mission.time_budget_s")
    caps = env.body.safety
    calib = "self-calibration, then " if due else ""
    return (f"MISSION REQUEST: {robot_id} {calib}{goal_text(skill, params)} v<={float(caps['v_max_mps']):g} m/s "
            f"w<={float(caps['w_max_radps']):g} rad/s {budget:g} s "
            f"r<={pol.value('mission.radius_m'):g} m — hand near the power switch (the cars have no cmd_vel timeout)")


def _short(value, limit=SHOW_MAX):
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)
    return text if len(text) <= limit else text[:limit - 3] + "..."


def scene_lines(result):
    """The scene of a look (scene) or a scan (scenes, one per heading), each on a line of its own, labelled: a vision
    model's words, not a measurement. Nothing for a step without one."""
    views = ([result["scene"]] if isinstance(result.get("scene"), dict) else []) + \
        [v for v in (result.get("scenes") or []) if isinstance(v, dict)]
    out = []
    for v in views:
        at = f" at {v['heading_deg']:g} deg" if isinstance(v.get("heading_deg"), (int, float)) else ""
        if v.get("text"):
            words = " ".join(str(v["text"]).split())
            out.append(f"\n       scene{at} (vision model {v.get('model')}, a description, not a measurement; frame "
                       f"{v.get('frame_stamp')}): {words}")
        elif v.get("absent"):
            out.append(f"\n       scene{at}: none ({_short(v['absent'], 120)})")
    return out


def step_line(rec):
    """One printed line of an attempt-log record the operator follows live; None for the others."""
    kind = rec.get("kind")
    if kind == "agent_setup":
        model = rec.get("model")   # B4.1: the endpoint chain, "name (model) > ..." in the order tried
        who = f"endpoints {model}" if model else "no model configured: the deterministic policy (fallback)"
        return f"  agent: {who}; tools {', '.join(rec.get('tools', []))}; goal: {rec.get('goal')}"
    if kind == "agent_step":
        result = rec.get("result") or {}
        if "refused" in result:
            shown = f"REFUSED {result['refused']}: {result.get('message', '')}"
        else:
            shown = _short({k: v for k, v in result.items() if k not in SCENE_KEYS})
        llm = rec.get("llm") or {}
        by = (f" {llm['endpoint']}: {llm.get('model')}" if rec["source"] == "model" and llm.get("endpoint") else "")
        return (f"  {rec['k']:>2} [{rec['source']}{by}] {rec['tool']} {_short(rec.get('args') or {}, 90)} -> "
                f"{_short(shown)}" + "".join(scene_lines(result)))
    if kind == "agent_switch":
        return f"  !! switched to {rec.get('to')} at step {rec.get('step')}: {rec.get('why')}"
    if kind == "agent_end":
        return (f"  end: {rec.get('status')} after {rec.get('steps')} steps, {rec.get('elapsed_s')} s "
                f"({rec.get('source')}; model {rec.get('model_steps')}, fallback {rec.get('fallback_steps')}): "
                f"{rec.get('reason')}")
    return None


class Tail:
    """Follow skill_goal.py's log for the run id, then the attempt log of that run; new_lines() returns what came."""

    def __init__(self, goal_log, runs_dir):
        self.goal_log, self.runs_dir = Path(goal_log), Path(runs_dir)
        self.run_id, self.offset = None, 0

    def new_lines(self):
        if self.run_id is None:
            if not self.goal_log.is_file():
                return []
            for line in self.goal_log.read_text(encoding="utf-8", errors="replace").splitlines():
                m = RUN_LINE.match(line)
                if m:
                    self.run_id = m.group(1)
                    break
            if self.run_id is None:
                return []
        path = self.runs_dir / self.run_id / f"{self.run_id}-a1.jsonl"
        if not path.is_file():
            return []
        with path.open("rb") as fh:
            fh.seek(self.offset)
            data = fh.read()
        end = data.rfind(b"\n")
        if end < 0:
            return []
        self.offset += end + 1
        out = []
        for raw in data[:end].decode("utf-8", errors="replace").splitlines():
            try:
                out.append(json.loads(raw))
            except ValueError:
                continue
        return out


def goal_runner(robot_id, say, runs_dir):
    """One goal as scripts/skill_goal.py --out --cancel-when, in its own session (Ctrl+C reaches only the console,
    which then asks for the cancel); the attempt log's agent lines are printed while it runs."""

    def run(skill, params, timeout_s, step_dir, should_cancel):
        step_dir.mkdir(parents=True, exist_ok=True)
        out, cancel, log = step_dir / "outcome.json", step_dir / "cancel", step_dir / "skill_goal.log"
        cmd = [sys.executable, str(HERE / "skill_goal.py"), robot_id, skill, json.dumps(params),
               "--timeout", f"{timeout_s:g}", "--out", str(out), "--cancel-when", str(cancel)]
        tail = Tail(log, runs_dir)
        started = time.monotonic()
        steps = []

        def follow():
            for rec in tail.new_lines():
                line = step_line(rec)
                if line is not None:
                    say(line)
                if rec.get("kind") == "agent_step":
                    steps.append({k: rec.get(k) for k in ("k", "source", "tool", "args", "result", "elapsed_s")})
        with log.open("w", encoding="utf-8") as fh:
            proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
            while proc.poll() is None:
                try:
                    follow()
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
        follow()
        if not out.is_file():
            return {"status": "no_answer", "error": f"skill_goal.py exit {proc.returncode} with no outcome "
                                                    f"(see {log})", "log": str(log), "steps": steps}
        outcome = json.loads(out.read_text(encoding="utf-8"))
        return {key: outcome.get(key) for key in ("status", "error_code", "error_message", "error", "result",
                                                  "observations", "seconds", "cancel", "rejection")
                if key in outcome} | {"log": str(log), "run_id": tail.run_id, "steps": steps}

    return run


def calibrate_if_due(robot_id, say, step_dir):
    """scripts/calibrate.py <robot> --if-due --approved inside the mission (its MISSION REQUEST named the calibration and
    had its go: no second request), with no stdin (the console's reader thread owns it); True when the calibration
    is good afterwards."""
    step_dir.mkdir(parents=True, exist_ok=True)
    log = step_dir / "calibrate.log"
    say(f"self-calibration (scripts/calibrate.py {robot_id} --if-due; log {log})")
    with log.open("w", encoding="utf-8") as fh:
        proc = subprocess.run([sys.executable, str(HERE / "calibrate.py"), robot_id, "--if-due", "--approved"],
                              stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT, check=False)
    last = [ln for ln in log.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()][-1:]
    say(f"  {last[0] if last else 'no output'} (exit {proc.returncode})")
    return proc.returncode == 0


class Console:
    def __init__(self, robot_id, profile, env, *, runner, lines, say, log_path, tty, stop_m=None, hardware=False,
                 due=None, calibrate=None):
        self.robot_id, self.profile, self.env = robot_id, profile, env
        self._runner, self._lines, self._say = runner, lines, say
        self._log_path, self._tty, self._stop_m, self._hardware = Path(log_path), tty, stop_m, hardware
        self._due = due or (lambda: None)
        self._calibrate = calibrate or (lambda step_dir: True)

    def run(self):
        self._say(f"agent console for {self.robot_id} ({self.profile} profile): type a goal, 'quit' to end")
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

    def _wait_go(self):
        try:
            answer = self._lines.next()
        except KeyboardInterrupt:
            return False
        return answer is not None and answer.strip().lower() == "go"

    def turn(self, text):
        skill, params = goal_of(text, self._stop_m)
        record = {"ts": time.time(), "robot_id": self.robot_id, "profile": self.profile, "request": text,
                  "skill": skill, "params": params, "mission_request": None, "go": None, "outcome": None}
        self._say(f"goal: {goal_text(skill, params)}")
        due = self._due()
        if self._hardware:
            line = mission_request(self.robot_id, self.env, skill, params, due)
            record["mission_request"] = line
            self._say(line)
            record["go"] = self._wait_go()
            if not record["go"]:
                self._say("no go: nothing sent")
                return self._log(record)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        step_dir = self._log_path.parent / self._log_path.stem / stamp
        if due is not None:
            self._say(f"calibration due: {due}")
            if not self._calibrate(step_dir):
                self._say("self-calibration failed: the goal is not sent")
                record["outcome"] = {"status": "not_sent", "error": "self-calibration failed"}
                return self._log(record)
        timeout_s = min(fo.elapsed_bound(self.env) + MARGIN_S, TIMEOUT_MAX_S)
        started = time.monotonic()
        outcome = self._runner(skill, params, timeout_s, step_dir,
                               self._lines.poll_stop if self._tty else (lambda: False))
        record["outcome"] = outcome
        record["seconds"] = round(time.monotonic() - started, 1)
        self._say(self._summary(skill, outcome, record["seconds"]))
        return self._log(record)

    @staticmethod
    def _summary(skill, outcome, seconds):
        status, result = outcome.get("status"), outcome.get("result") or {}
        steps, source = result.get("steps"), result.get("source")
        if status == "succeeded" and result.get("found"):
            obj = result.get("object") or {}
            return (f"FOUND {obj.get('label')} ({obj.get('query')}): {obj.get('range_m')} m at "
                    f"{obj.get('bearing_deg')} deg, xy_odom {obj.get('xy_odom')}; {steps} steps, {seconds} s, "
                    f"{source}; image {obj.get('image_ref')}")
        err = outcome.get("error")
        code = outcome.get("error_code") or (err.get("code") if isinstance(err, dict) else None)
        message = outcome.get("error_message") or (err.get("message") if isinstance(err, dict) else err)
        what = "NOT FOUND" if skill == fo.FIND else "ENDED"
        return f"{what}: {status} {code or ''} {_short(message or '', 200)}; {steps} steps, {seconds} s, {source}"

    def _log(self, record):
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        return record


def main(argv=None):
    parser = argparse.ArgumentParser(prog="agent_console.py", description=__doc__.splitlines()[0])
    parser.add_argument("robot_id")
    parser.add_argument("--stop-m", type=float, help="find_object's stop distance (default approach.stop_distance_m)")
    args = parser.parse_args(argv)
    try:
        profile, robot = skill_goal._fleet_robot(args.robot_id)
        env = tc.env_of(ROOT, profile, args.robot_id)
    except (fleet.FleetError, ValueError, OSError) as exc:
        print(f"agent_console.py: {exc}", file=sys.stderr)
        return 2
    from hive_agent.skills import registry
    if fo.FIND not in registry.capability_skills(env.body):
        print(f"agent_console.py: {args.robot_id} has no agent tools (camera + depth + drive + behaviour)",
              file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = ROOT / "runs" / "console" / f"agent-{stamp}.jsonl"

    def say(line):
        print(line, flush=True)

    def due():
        from hive_agent.calib.behavior import behavior_config
        cfg = behavior_config(ROOT, args.robot_id, profile)
        return None if cfg["calibrated"] else (cfg["due"] or "no calibration")

    label = skill_goal.evidence_label(robot)
    say(f"{label}: {args.robot_id}; the instance's agent decides (model from its .env, else fallback); log {log_path}")
    console = Console(args.robot_id, profile, env, runner=goal_runner(args.robot_id, say, ROOT / "runs"),
                      lines=StdinLines(), say=say, log_path=log_path, tty=sys.stdin.isatty(), stop_m=args.stop_m,
                      hardware=label == "HARDWARE", due=due,
                      calibrate=lambda step_dir: calibrate_if_due(args.robot_id, say, step_dir))
    console.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

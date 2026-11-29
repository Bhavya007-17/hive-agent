"""exec_e2e against a fake Executive (no HTTP, no emulator): the order of the calls, the labels, the approval with
the proposal hash, the fault started right before the approval, the refusals; and the A4 judges of a4_checks on
synthetic exports, each shown refusing a bad export before it passes a good one."""
import io
import json

import pytest

import a4_checks
import contract_diff as cd
import exec_e2e

ROBOT = "rover_l"
FLEET = {"schema": "hive_agent.fleet.v1", "kind": "hive_agent", "profile": "laptop", "evidence": "emulated",
         "agent_commit": "abc1234"}
PINNED_TERMINAL = frozenset({"completed", "blocked", "rejected", "canceled", "planner_error", "answered"})


def scan_export(status="succeeded", result_status="clear", world_status=None, observations=None, error=None,
                run_id="run-x"):
    obs = [{"kind": f"route_{result_status}", "entity_id": "pickup_corridor", "route_id": "pickup_corridor"}] \
        if observations is None else observations
    world = [] if world_status is None else [{"route_id": "pickup_corridor", "status": world_status, "fresh": True}]
    return {"run_id": run_id,
            "attempts": [{"attempt_id": "a1", "robot_id": ROBOT, "envelope": {"skill": "scan_route",
                                                                             "params": {"route_id": "pickup_corridor"}}}],
            "events": [{"attempt_id": "a1", "robot_id": ROBOT, "status": "accepted", "observations": []},
                       {"attempt_id": "a1", "robot_id": ROBOT, "status": status, "error": error,
                        "result": {"route_id": "pickup_corridor", "status": result_status}, "observations": obs}],
            "world": {"routes": world, "objects": [], "absences": [], "images": []}}


class FakeExec:
    """Answers exec_e2e.http like the Executive: one mission, revision 1 awaiting approval, then completed."""

    def __init__(self, final="completed", proposal_status="awaiting_approval", fleet=FLEET):
        self.calls, self.final, self.proposal_status, self.approved = [], final, proposal_status, False
        self.gateway = {"kind": "synapse", "fleet": fleet}

    def state(self):
        if not any(c[1].endswith("/missions") for c in self.calls):
            return {"run_id": "run-x", "gateway": self.gateway, "mission": None}
        status = self.final if self.approved else self.proposal_status
        rev = {"revision": 1, "kind": "initial", "status": "approved" if self.approved else "awaiting_approval",
               "proposal_hash": "h" * 16, "proposal": {"summary": "Observe the pickup corridor."},
               "planner": {"label": "Baseline (templates, not Qwen)"},
               "tasks": [{"task_id": "t1", "robot_id": ROBOT, "skill": "scan_route",
                          "action": {"skill": "scan_route", "route_id": "pickup_corridor"}}],
               "runtime": {"t1": {"state": "succeeded", "result": {"status": "clear"}, "error": None}}}
        return {"run_id": "run-x", "gateway": self.gateway,
                "mission": {"mission_id": "m1", "status": status, "outcome": {"ok": True}, "revisions": [rev]}}

    def __call__(self, method, url, payload=None, timeout=None):
        self.calls.append((method, url, payload))
        if url.endswith("/health"):
            return {"ok": True}
        if url.endswith("/approve"):
            assert payload == {"proposal_hash": "h" * 16}
            self.approved = True
        if url.endswith("/export"):
            return dict(scan_export(), mission=self.state()["mission"], gateway=self.gateway)
        return self.state()


@pytest.fixture
def fake(monkeypatch, tmp_path):
    ex, ops = FakeExec(), []
    monkeypatch.setattr(exec_e2e, "http", ex)
    monkeypatch.setattr(exec_e2e, "emu", lambda argv, root: ops.append(argv))
    monkeypatch.setattr(exec_e2e, "POLL_S", 0.0)
    monkeypatch.setattr(exec_e2e, "FLEET_WAIT_S", 0.05)
    monkeypatch.setattr(exec_e2e, "terminal_statuses", lambda: PINNED_TERMINAL)
    monkeypatch.setenv("HIVE_FLEET", "laptop")
    return ex, ops, tmp_path


def test_one_mission_end_to_end(fake):
    ex, ops, tmp = fake
    out = io.StringIO()
    code = exec_e2e.main(["--command", "check the corridor", "--out", str(tmp / "e.json"), "--root", str(tmp),
                          "--emu-reset", "--add-obstacle", '{"id": "box"}'], out=out)
    text = out.getvalue()
    assert code == 0, text
    assert text.splitlines()[0].startswith("EMULATED BASELINE | command 'check the corridor'")
    assert ops == [["reset"], ["add-obstacle", '{"id": "box"}']]
    posts = [(c[1].rsplit("/api/exec", 1)[1], c[2]) for c in ex.calls if c[0] == "POST"]
    assert posts == [("/reset", {"world": "fixed"}),
                     ("/missions", {"command": "check the corridor", "planner": "baseline"}),
                     ("/revisions/1/approve", {"proposal_hash": "h" * 16})]
    doc = json.loads((tmp / "e.json").read_text(encoding="utf-8"))
    assert doc["label"] == "EMULATED BASELINE" and doc["planner"] == "baseline" and doc["export"]["run_id"] == "run-x"
    assert doc["fleet"] == FLEET and doc["evidence"] == "emulated"
    assert "observation {" in text and "mission m1 completed" in text
    assert "evidence emulated" in text


def test_a_fleet_whose_evidence_is_not_the_profiles_is_refused_before_any_mission(fake):
    ex, ops, tmp = fake
    ex.gateway = {"kind": "synapse", "fleet": dict(FLEET, evidence="real")}
    out = io.StringIO()
    assert exec_e2e.main(["--command", "x", "--root", str(tmp), "--out", str(tmp / "e.json")], out=out) == 1
    assert "evidence real" in out.getvalue() and "refusing" in out.getvalue()
    assert not any(c[1].endswith("/missions") for c in ex.calls) and not (tmp / "e.json").exists()


@pytest.mark.parametrize("fleet, said", [(None, "no gateway.fleet"),
                                         ({"kind": "fake", "evidence": "emulated"}, "evidence simulated")])
def test_no_agent_fleet_report_is_refused(fake, fleet, said):
    ex, ops, tmp = fake
    ex.gateway = {"kind": "synapse", "fleet": fleet}
    out = io.StringIO()
    assert exec_e2e.main(["--command", "x", "--root", str(tmp)], out=out) == 1
    assert said in out.getvalue(), out.getvalue()
    assert not any(c[1].endswith("/missions") for c in ex.calls)


def test_an_answered_mission_is_terminal(fake):
    ex, ops, tmp = fake
    ex.proposal_status = "answered"
    out = io.StringIO()
    assert exec_e2e.main(["--command", "which robots can map", "--root", str(tmp), "--out", str(tmp / "e.json"),
                          "--timeout", "2"], out=out) == 0, out.getvalue()
    assert not any(c[1].endswith("/approve") for c in ex.calls) and "mission m1: answered" in out.getvalue()


def test_the_terminal_statuses_are_the_pinned_executives():
    statuses = exec_e2e.terminal_statuses()
    assert "answered" in statuses and statuses == PINNED_TERMINAL


def test_terminal_statuses_refuse_a_tree_without_them(tmp_path):
    exe = tmp_path / "backend" / "hive_exec" / "executive.py"
    exe.parent.mkdir(parents=True)
    exe.write_text("OTHER = {'completed'}\n", encoding="utf-8")
    with pytest.raises(exec_e2e.E2EError, match="TERMINAL_MISSION"):
        exec_e2e.terminal_statuses(cd.Source(str(tmp_path)))
    exe.write_text("TERMINAL_MISSION = {'completed', 'answered'}\n", encoding="utf-8")
    assert exec_e2e.terminal_statuses(cd.Source(str(tmp_path))) == {"completed", "answered"}


def test_the_fault_starts_right_before_the_approval(fake):
    ex, ops, tmp = fake
    exec_e2e.main(["--command", "check the corridor", "--out", str(tmp / "e.json"), "--root", str(tmp),
                   "--fault", "scan_stale", "--fault-car", ROBOT, "--clear-faults-after"], out=io.StringIO())
    assert ops == [["fault", "scan_stale", "--car", ROBOT, "--duration", "60"], ["clear-faults"]]
    doc = json.loads((tmp / "e.json").read_text(encoding="utf-8"))
    assert 0 <= doc["timing"]["approved"] - doc["timing"]["fault_active"] < 5


def test_the_desktop_is_real_and_refuses_emulator_scenes(fake, monkeypatch):
    ex, ops, tmp = fake
    monkeypatch.setenv("HIVE_FLEET", "desktop")
    out = io.StringIO()
    assert exec_e2e.main(["--command", "x", "--root", str(tmp), "--emu-reset"], out=out) == 1
    assert out.getvalue().startswith("REAL BASELINE") and "need the emulator" in out.getvalue() and ops == []


def test_no_llm_planner_and_timeouts_fail(fake, monkeypatch):
    ex, ops, tmp = fake
    with pytest.raises(SystemExit):
        exec_e2e.main(["--command", "x", "--planner", "qwen"], out=io.StringIO())
    ex.proposal_status = "planning"
    out = io.StringIO()
    assert exec_e2e.main(["--command", "x", "--root", str(tmp), "--timeout", "0.05"], out=out) == 1
    assert "timed out" in out.getvalue()


def test_http_errors_are_reported(monkeypatch):
    with pytest.raises(exec_e2e.E2EError, match="URLError|ConnectionRefused|OSError"):
        exec_e2e.http("GET", "http://127.0.0.1:9/api/exec/health", timeout=1)


# ------------------------------------------------------------------ the judges (bad export first)


def write(tmp_path, export, name="e.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"label": "EMULATED BASELINE", "profile": "laptop", "command": "c",
                                "export": export}), encoding="utf-8")
    return path


def test_route_judge(tmp_path, capsys):
    clear = write(tmp_path, scan_export(world_status="clear"))
    assert a4_checks.judge_route(clear, "blocked") == 1
    assert a4_checks.judge_route(write(tmp_path, scan_export(world_status=None), "n.json"), "clear") == 1
    assert a4_checks.judge_route(clear, "clear") == 0
    blocked = write(tmp_path, scan_export(result_status="blocked", world_status="blocked"), "b.json")
    assert a4_checks.judge_route(blocked, "clear") == 1 and a4_checks.judge_route(blocked, "blocked") == 0
    assert "ROUTE: PASS" in capsys.readouterr().out


def image_export(tmp_path, png=True, accepted=True):
    f = tmp_path / "img.png"
    f.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 10 if png else b"not a png")
    ref = f.resolve().as_uri()
    return {"run_id": "r", "attempts": [{"attempt_id": "a1", "robot_id": ROBOT,
                                         "envelope": {"skill": "capture_image", "params": {"area_id": "work_area"}}}],
            "events": [{"attempt_id": "a1", "robot_id": ROBOT, "status": "succeeded", "result": {"image_ref": ref},
                        "observations": [{"kind": "image", "entity_id": "image:work_area"}]}],
            "world": {"images": [{"image_ref": ref}] if accepted else []}}


def test_image_judge(tmp_path):
    assert a4_checks.judge_image(write(tmp_path, image_export(tmp_path, png=False))) == 1
    assert a4_checks.judge_image(write(tmp_path, image_export(tmp_path, accepted=False))) == 1
    assert a4_checks.judge_image(write(tmp_path, scan_export())) == 1
    assert a4_checks.judge_image(write(tmp_path, image_export(tmp_path))) == 0


def inspect_export(observations):
    return {"run_id": "r", "attempts": [{"attempt_id": "a1", "robot_id": ROBOT, "envelope": {
        "skill": "inspect_area", "params": {"area_id": "work_area", "object_query": {"label": "red_block"}}}}],
        "events": [{"attempt_id": "a1", "robot_id": ROBOT, "status": "succeeded", "result": {},
                    "observations": observations}], "world": {}}


def test_inspect_judge(tmp_path):
    seen = write(tmp_path, inspect_export([{"kind": "object_seen", "entity_id": "red_block_1",
                                            "location_id": "pickup_zone"}]))
    elsewhere = write(tmp_path, inspect_export([{"kind": "object_seen", "entity_id": "red_block_1",
                                                 "location_id": "work_area"}]), "w.json")
    absent = write(tmp_path, inspect_export([{"kind": "object_absent", "entity_id": "work_area:red_block"}]), "a.json")
    assert a4_checks.judge_inspect(seen, "absent") == 1
    assert a4_checks.judge_inspect(elsewhere, "seen", "red_block_1", "pickup_zone") == 1
    assert a4_checks.judge_inspect(seen, "seen", "red_block_1", "pickup_zone") == 0
    assert a4_checks.judge_inspect(absent, "seen", "red_block_1", "pickup_zone") == 1
    assert a4_checks.judge_inspect(absent, "absent") == 0


def stale_case(tmp_path, monkeypatch, source, code="SENSOR_STALE", options=("reread_after_1s", "report_failed"),
               model="m1", observations=()):
    monkeypatch.setattr(a4_checks, "ROOT", tmp_path)
    log = tmp_path / "runs" / "run-x" / "a1.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    lines = [{"kind": "options", "options": [{"option_id": o} for o in options]},
             {"kind": "choice", "source": source}]
    if source == "llm":
        lines.insert(1, {"kind": "llm_call", "model": model})
    log.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
    export = scan_export(status="failed", observations=list(observations), error={"code": code, "message": "m"})
    export["events"][-1]["result"] = {"recovery": {"source": source}}
    return write(tmp_path, export)


def test_stale_judge(tmp_path, monkeypatch):
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm"), "fallback") == 1
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm", code="COMMAND_EXPIRED"), "llm") == 1
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm", options=("drive",)), "llm") == 1
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm", model=None), "llm") == 1
    clear = [{"kind": "route_clear", "entity_id": "pickup_corridor", "route_id": "pickup_corridor"}]
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm", observations=clear), "llm") == 1
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "llm"), "llm") == 0
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "fallback"), "llm") == 1
    assert a4_checks.judge_stale(stale_case(tmp_path, monkeypatch, "fallback"), "fallback") == 0


# ------------------------------------------------------------------ --approve-stages (A11): continuations only


class StagedExec(FakeExec):
    """A two-stage mission: revision 1 (initial), then revision 2 of `second_kind` awaiting approval once 1 ran."""

    def __init__(self, second_kind="continuation", second_status="awaiting_approval"):
        super().__init__()
        self.second_kind, self.second_status, self.approvals = second_kind, second_status, []

    def state(self):
        base = super().state()
        if base["mission"] is None:
            return base
        rev1 = dict(base["mission"]["revisions"][0], status="finished" if 1 in self.approvals else "awaiting_approval")
        revisions = [rev1]
        if 1 in self.approvals:
            revisions.append({"revision": 2, "kind": self.second_kind, "proposal_hash": "k" * 16,
                              "status": "executing" if 2 in self.approvals else self.second_status,
                              "proposal": {"summary": "Drive to the pickup zone and pick."},
                              "planner": {"label": "Baseline (templates, not Qwen)"},
                              "tasks": [{"task_id": "t1", "robot_id": "gripper_x", "skill": "pick_object",
                                         "action": {"skill": "pick_object", "object_id": "red_block_1"}}],
                              "runtime": {}})
        status = self.final if 2 in self.approvals else "awaiting_approval"
        return dict(base, mission=dict(base["mission"], status=status, revisions=revisions))

    def __call__(self, method, url, payload=None, timeout=None):
        if url.endswith("/approve"):
            self.calls.append((method, url, payload))
            revision = int(url.rsplit("/revisions/", 1)[1].split("/")[0])
            latest = self.state()["mission"]["revisions"][-1]
            assert latest["revision"] == revision and payload == {"proposal_hash": latest["proposal_hash"]}
            self.approvals.append(revision)
            return self.state()
        return super().__call__(method, url, payload, timeout)


def staged(monkeypatch, fake, **kw):
    ex = StagedExec(**kw)
    monkeypatch.setattr(exec_e2e, "http", ex)
    return ex


def approvals_posted(ex):
    return [c[1].rsplit("/api/exec", 1)[1] for c in ex.calls if c[1].endswith("/approve")]


def test_without_approve_stages_a_continuation_waits_unapproved(fake, monkeypatch):
    ex, ops, tmp = fake
    ex = staged(monkeypatch, fake)
    out = io.StringIO()
    assert exec_e2e.main(["--command", "pick up the red block", "--root", str(tmp), "--out", str(tmp / "e.json"),
                          "--timeout", "2"], out=out) == 0, out.getvalue()
    assert approvals_posted(ex) == ["/revisions/1/approve"]
    assert "a continuation revision waits; not approved" in out.getvalue()
    doc = json.loads((tmp / "e.json").read_text(encoding="utf-8"))
    assert [a["revision"] for a in doc["approvals"]] == [1]


def test_approve_stages_approves_the_continuation_and_the_mission_completes(fake, monkeypatch):
    ex, ops, tmp = fake
    ex = staged(monkeypatch, fake)
    out = io.StringIO()
    assert exec_e2e.main(["--command", "pick up the red block", "--root", str(tmp), "--out", str(tmp / "e.json"),
                          "--timeout", "2", "--approve-stages"], out=out) == 0, out.getvalue()
    assert approvals_posted(ex) == ["/revisions/1/approve", "/revisions/2/approve"]
    text = out.getvalue()
    assert "approved rev 2 (continuation)" in text and "mission m1: completed" in text
    doc = json.loads((tmp / "e.json").read_text(encoding="utf-8"))
    assert doc["approvals"] == [{"revision": 1, "kind": "initial", "proposal_hash": "h" * 16},
                                {"revision": 2, "kind": "continuation", "proposal_hash": "k" * 16}]
    assert doc["approve_stages"] is True


@pytest.mark.parametrize("kind", ["recovery", "edit", "feedback", "clarification"])
def test_approve_stages_never_approves_a_recovery_or_any_other_kind(fake, monkeypatch, kind):
    ex, ops, tmp = fake
    ex = staged(monkeypatch, fake, second_kind=kind)
    out = io.StringIO()
    assert exec_e2e.main(["--command", "pick up the red block", "--root", str(tmp), "--out", str(tmp / "e.json"),
                          "--timeout", "2", "--approve-stages"], out=out) == 0, out.getvalue()
    assert approvals_posted(ex) == ["/revisions/1/approve"]
    assert f"a {kind} revision waits; not approved" in out.getvalue()
    assert [a["revision"] for a in json.loads((tmp / "e.json").read_text(encoding="utf-8"))["approvals"]] == [1]


def test_approve_stages_never_approves_an_invalid_continuation(fake, monkeypatch):
    ex, ops, tmp = fake
    ex = staged(monkeypatch, fake, second_status="invalid")
    out = io.StringIO()
    assert exec_e2e.main(["--command", "pick up the red block", "--root", str(tmp), "--out", str(tmp / "e.json"),
                          "--timeout", "2", "--approve-stages"], out=out) == 0, out.getvalue()
    assert approvals_posted(ex) == ["/revisions/1/approve"]
    assert "status invalid" in out.getvalue()

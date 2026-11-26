"""hive_agent.llm.client: choose(options, context) among options OUR code generated. JSON-schema output, pydantic
validation, one repair attempt, then the deterministic fallback. Never an option we did not generate; the key is
never logged. A fake transport stands in for the endpoint (no network)."""
import json

import pytest

from hive_agent.llm import client as lc

CFG = lc.LlmConfig(base_url="http://127.0.0.1:9/v1", model="test-model", api_key="sk-secret-123", extra_body={})
OPTIONS = [lc.Option(option_id="reread_after_1s", description="wait 1 s and read again"),
           lc.Option(option_id="report_failed", description="report failed SENSOR_STALE")]
CONTEXT = {"body": {"robot_id": "rover_a"}, "health": {"problems": []}, "knowledge": []}


def reply(content, model="test-model", usage=None):
    return {"model": model, "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 120, "completion_tokens": 15, "total_tokens": 135}}


class Fake:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies = []

    def __call__(self, cfg, path, body, timeout):
        self.bodies.append(body)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def choose(fake, cfg=CFG, fallback="reread_after_1s"):
    log = []
    choice = lc.LlmClient(cfg, transport=fake, log=log.append).choose(OPTIONS, CONTEXT, fallback_id=fallback)
    return choice, log


def test_valid_choice_is_taken_and_logged():
    fake = Fake(reply(json.dumps({"option_id": "report_failed", "rationale": "the scan stopped"})))
    choice, log = choose(fake)
    assert (choice.option_id, choice.source, choice.attempts) == ("report_failed", "llm", 1)
    assert choice.rationale == "the scan stopped"
    rec = log[-1]
    assert rec["model"] == "test-model" and rec["usage"]["prompt_tokens"] == 120
    assert len(rec["prompt_sha256"]) == 64 and rec["latency_ms"] >= 0
    schema = fake.bodies[0]["response_format"]["json_schema"]["schema"]
    assert schema["properties"]["option_id"]["enum"] == ["reread_after_1s", "report_failed"]


@pytest.mark.parametrize("bad", [
    json.dumps({"option_id": "drive_forward", "rationale": "x"}),   # not an option we generated
    "not json at all",
    json.dumps({"option_id": "report_failed"}),                     # missing rationale
    json.dumps({"option_id": "report_failed", "rationale": "x", "speed": 3}),
])
def test_one_repair_then_accept(bad):
    fake = Fake(reply(bad), reply(json.dumps({"option_id": "reread_after_1s", "rationale": "transient"})))
    choice, log = choose(fake)
    assert (choice.option_id, choice.source, choice.attempts) == ("reread_after_1s", "llm", 2)
    assert "invalid" in fake.bodies[1]["messages"][-1]["content"]
    assert choice.errors and log


def test_two_bad_replies_give_the_deterministic_fallback():
    fake = Fake(reply(json.dumps({"option_id": "drive_forward", "rationale": "x"})), reply("{}"))
    choice, _ = choose(fake, fallback="report_failed")
    assert (choice.option_id, choice.source, choice.attempts) == ("report_failed", "fallback", 2)
    assert "drive_forward" in " ".join(choice.errors)


class Clock:
    """A monotonic clock each transport call advances by its own `spent` seconds."""

    def __init__(self, *spent):
        self.now, self.spent = 100.0, list(spent)

    def __call__(self):
        return self.now


class TimedFake(Fake):
    def __init__(self, clock, *answers):
        super().__init__(*answers)
        self.clock, self.timeouts = clock, []

    def __call__(self, cfg, path, body, timeout):
        self.timeouts.append(timeout)
        self.clock.now += self.clock.spent.pop(0)
        return super().__call__(cfg, path, body, timeout)


def test_the_repair_attempt_gets_only_the_time_the_first_left():
    """One choice takes at most the client's timeout (the A4 elapsed bound counts one LLM timeout per choice)."""
    clock = Clock(25.0, 1.0)
    fake = TimedFake(clock, reply("not json"), reply(json.dumps({"option_id": "report_failed", "rationale": "x"})))
    choice = lc.LlmClient(CFG, transport=fake, timeout_s=30.0, clock=clock).choose(
        OPTIONS, CONTEXT, fallback_id="reread_after_1s")
    assert (choice.option_id, choice.source, choice.attempts) == ("report_failed", "llm", 2)
    assert fake.timeouts == [30.0, 5.0]


def test_no_repair_attempt_once_the_choice_time_is_spent():
    clock = Clock(30.0)
    fake = TimedFake(clock, reply("not json"))
    log = []
    choice = lc.LlmClient(CFG, transport=fake, timeout_s=30.0, clock=clock, log=log.append).choose(
        OPTIONS, CONTEXT, fallback_id="report_failed")
    assert (choice.option_id, choice.source, choice.attempts) == ("report_failed", "fallback", 1)
    assert len(fake.timeouts) == 1
    assert "30 s" in choice.errors[-1] and "attempt 2" in choice.errors[-1]
    assert [r["attempt"] for r in log] == [1]


def test_transport_error_gives_the_fallback_without_the_key():
    fake = Fake(lc.LlmError("POST /chat/completions returned HTTP 401: bad key sk-secret-123"))
    choice, log = choose(fake)
    assert (choice.option_id, choice.source) == ("reread_after_1s", "fallback")
    text = json.dumps(log) + " ".join(choice.errors)
    assert "sk-secret-123" not in text and "***" in text


def test_no_config_gives_the_fallback_without_a_call():
    fake = Fake()
    choice, log = choose(fake, cfg=None)
    assert choice.source == "fallback" and fake.bodies == [] and "not configured" in choice.errors[0]


def test_fallback_must_be_an_option():
    with pytest.raises(ValueError):
        choose(Fake(), fallback="fly_away")


@pytest.mark.parametrize("environ, expect", [
    ({}, None),
    ({lc.BASE_VAR: "http://h:1/v1"}, None),  # no model: not configured
    ({lc.BASE_VAR: "http://h:1/v1", lc.MODEL_VAR: "m"}, "m"),
    ({lc.BASE_VAR: "http://h:1/v1", lc.MODEL_VAR: "m", lc.KEY_VAR: ""}, "m"),
])
def test_config_from_environment(environ, expect):
    cfg = lc.load_config(environ, None)
    assert (cfg.model if cfg else None) == expect


def test_config_refuses_credentials_in_the_url_and_bad_keys():
    with pytest.raises(lc.LlmError):
        lc.load_config({lc.BASE_VAR: "http://u:p@h/v1", lc.MODEL_VAR: "m"}, None)
    with pytest.raises(lc.LlmError):
        lc.load_config({lc.BASE_VAR: "http://h/v1", lc.MODEL_VAR: "m", lc.KEY_VAR: "a b"}, None)


def test_config_from_env_file_environment_wins(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"{lc.BASE_VAR}=http://file/v1\n{lc.MODEL_VAR}='file-model'\n# c\n", encoding="utf-8")
    assert lc.load_config({}, env).model == "file-model"
    assert lc.load_config({lc.MODEL_VAR: "env-model"}, env).model == "env-model"


def test_extra_body_may_not_replace_owned_fields():
    with pytest.raises(lc.LlmError):
        lc.load_config({lc.BASE_VAR: "http://h/v1", lc.MODEL_VAR: "m", lc.EXTRA_VAR: '{"model": "x"}'}, None)
    cfg = lc.load_config({lc.BASE_VAR: "http://h/v1", lc.MODEL_VAR: "m", lc.EXTRA_VAR: '{"top_k": 1}'}, None)
    fake = Fake(reply(json.dumps({"option_id": "report_failed", "rationale": "r"})))
    lc.LlmClient(cfg, transport=fake).choose(OPTIONS, CONTEXT, fallback_id="report_failed")
    assert fake.bodies[0]["top_k"] == 1 and fake.bodies[0]["model"] == "m"


def test_options_must_be_distinct_and_well_formed():
    with pytest.raises(ValueError):
        lc.LlmClient(CFG, transport=Fake()).choose(OPTIONS + OPTIONS[:1], CONTEXT, fallback_id="report_failed")
    with pytest.raises(ValueError):
        lc.Option(option_id="Bad Id", description="x")


def test_the_explore_prompt_is_its_own_and_logged_by_version():
    fake = Fake(reply(json.dumps({"option_id": "report_failed", "rationale": "r"})),
                reply(json.dumps({"option_id": "report_failed", "rationale": "r"})))
    log = []
    client = lc.LlmClient(CFG, transport=fake, log=log.append)
    client.choose(OPTIONS, CONTEXT, fallback_id="report_failed", prompt="explore")
    client.choose(OPTIONS, CONTEXT, fallback_id="report_failed")
    explore, recovery = (body["messages"][0]["content"] for body in fake.bodies)
    assert explore == lc.PROMPTS["explore"][1] and recovery == lc.SYSTEM_PROMPT and explore != recovery
    assert [rec["prompt_version"] for rec in log] == ["hive-agent-explore-v1", lc.PROMPT_VERSION]
    assert "never declare" in explore.lower() or "do not declare" in explore.lower()


def test_an_unknown_prompt_is_refused_before_any_call():
    fake = Fake()
    with pytest.raises(ValueError, match="prompt"):
        lc.LlmClient(CFG, transport=fake).choose(OPTIONS, CONTEXT, fallback_id="report_failed", prompt="drive")
    assert fake.bodies == []

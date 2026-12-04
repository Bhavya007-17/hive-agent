"""B4: hive_agent.llm.client call_tools(messages, tools): OpenAI-compatible tool calling, temperature 0, exactly one
call of a listed tool with schema-valid arguments, one repair, then invalid. The key is never logged. A fake
transport stands in for the endpoint (no network)."""
import json

import pytest

from hive_agent.llm import client as lc

CFG = lc.LlmConfig(base_url="http://127.0.0.1:9/v1", model="test-model", api_key="sk-secret-123", extra_body={})
TOOLS = [
    {"name": "turn", "description": "turn in place", "parameters": {
        "type": "object", "properties": {"deg": {"type": "number", "minimum": -360, "maximum": 360}},
        "required": ["deg"], "additionalProperties": False}},
    {"name": "look", "description": "detect the query", "parameters": {
        "type": "object", "properties": {}, "required": [], "additionalProperties": False}},
]
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "{\"goal\": \"find the red box\"}"}]


def tool_reply(name, args, model="test-model", raw=False):
    return {"model": model, "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
            "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                {"id": "c1", "type": "function",
                 "function": {"name": name, "arguments": args if raw else json.dumps(args)}}]}}]}


class Fake:
    def __init__(self, *answers):
        self.answers = list(answers)
        self.bodies = []

    def __call__(self, cfg, path, body, timeout):
        self.bodies.append(json.loads(json.dumps(body)))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def call(fake, cfg=CFG, attempts=2):
    log = []
    out = lc.LlmClient(cfg, transport=fake, log=log.append).call_tools(MESSAGES, TOOLS, attempts)
    return out, log


def test_a_valid_call_is_taken_with_temperature_0_one_required_tool_and_logged_without_the_key():
    fake = Fake(tool_reply("turn", {"deg": 45}))
    out, log = call(fake)
    assert out.ok and (out.name, out.args, out.attempts, out.model) == ("turn", {"deg": 45}, 1, "test-model")
    body = fake.bodies[0]
    assert body["temperature"] == 0 and body["tool_choice"] == "required" and body["parallel_tool_calls"] is False
    assert [t["function"]["name"] for t in body["tools"]] == ["turn", "look"]
    assert log[0]["tool"] == "turn" and log[0]["prompt_version"] == lc.TOOLS_PROMPT_VERSION
    assert log[0]["prompt_sha256"] == out.prompt_sha256 and log[0]["latency_ms"] is not None
    assert "sk-secret-123" not in json.dumps(log)


@pytest.mark.parametrize("bad", [
    tool_reply("fly_to", {"x": 1}),                     # a tool outside the list
    tool_reply("turn", {"deg": 400}),                   # beyond the schema's maximum
    tool_reply("turn", {"deg": True}),                  # a bool is never a number
    tool_reply("turn", {"deg": 10, "speed": 1}),        # an argument the schema does not have
    tool_reply("turn", "{not json", raw=True),          # unparsable arguments
    {"model": "test-model", "choices": [{"message": {"content": "I will turn left"}}]},   # no tool call
])
def test_an_invalid_reply_is_refused_then_one_repair_is_taken(bad):
    fake = Fake(bad, tool_reply("look", {}))
    out, log = call(fake)
    assert out.ok and out.name == "look" and out.attempts == 2 and len(out.errors) == 1
    repair = fake.bodies[1]["messages"]
    assert repair[-1]["role"] == "user" and "Your reply was invalid" in repair[-1]["content"]
    assert log[0]["error"] and log[1]["tool"] == "look"


def test_two_parallel_calls_are_one_invalid_reply():
    two = tool_reply("look", {})
    two["choices"][0]["message"]["tool_calls"].append(two["choices"][0]["message"]["tool_calls"][0])
    out, _ = call(Fake(two, two))
    assert out.source == "invalid" and out.name is None and len(out.errors) == 2


def test_two_invalid_replies_give_invalid_and_the_caller_decides():
    out, log = call(Fake(tool_reply("fly_to", {}), tool_reply("turn", {"deg": "left"})))
    assert out.source == "invalid" and not out.ok and out.attempts == 2
    assert all(entry["tool"] is None for entry in log)


def test_no_configuration_makes_no_request():
    fake = Fake()
    out, log = call(fake, cfg=None)
    assert out.source == "unconfigured" and fake.bodies == [] and log == []


def test_a_transport_error_is_redacted():
    out, log = call(Fake(lc.LlmError("401 for key sk-secret-123"), lc.LlmError("again sk-secret-123")))
    assert out.source == "invalid"
    assert "sk-secret-123" not in json.dumps(out.as_dict()) and "sk-secret-123" not in json.dumps(log)


def test_tools_must_be_object_schemas_without_extra_properties():
    loose = [{"name": "turn", "description": "x", "parameters": {"type": "object", "properties": {}}}]
    with pytest.raises(ValueError):
        lc.LlmClient(CFG, transport=Fake()).call_tools(MESSAGES, loose)
    with pytest.raises(ValueError):
        lc.LlmClient(CFG, transport=Fake()).call_tools(MESSAGES, TOOLS + TOOLS[:1])


def test_schema_problem_checks():
    schema = TOOLS[0]["parameters"]
    assert lc.tool_schema_problem(schema, {"deg": 90}) is None
    assert lc.tool_schema_problem(schema, {}) and lc.tool_schema_problem(schema, {"deg": float("nan")})
    assert lc.tool_schema_problem(schema, {"deg": -361}) and lc.tool_schema_problem(schema, [])


# ------------------------------------------------------------------ B4 laptop gate: Groq's tokens-per-minute 429


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def limited(wait):
    return lc.RateLimited("POST /chat/completions returned HTTP 429: Rate limit reached ... tokens per minute", wait)


def timed_call(fake, attempts=2, timeout_s=30.0):
    log, clock = [], Clock()
    out = lc.LlmClient(CFG, transport=fake, log=log.append, timeout_s=timeout_s, clock=clock,
                       sleep=clock.sleep).call_tools(MESSAGES, TOOLS, attempts)
    return out, log, clock


def test_a_rate_limit_that_names_its_wait_is_waited_out_without_spending_an_attempt():
    out, log, clock = timed_call(Fake(limited(7.66), limited(2.0), tool_reply("look", {})))
    assert out.ok and out.source == "llm" and out.name == "look" and out.attempts == 1
    assert clock.slept == [7.66, 2.0]
    waits = [r["error"] for r in log if r.get("error")]
    assert len(waits) == 2 and all("rate limited; waiting" in w for w in waits)


def test_a_rate_limit_without_a_wait_or_past_the_calls_time_is_a_transport_error():
    out, _, clock = timed_call(Fake(limited(None), limited(None)))
    assert out.source == "invalid" and clock.slept == []
    out, _, clock = timed_call(Fake(limited(45.0), limited(45.0)))        # the call's 30 s would run out
    assert out.source == "invalid" and clock.slept == []


def test_rate_limit_waits_are_bounded_per_call():
    out, _, clock = timed_call(Fake(*[limited(0.0)] * (lc.RATE_WAITS_MAX + 2)), attempts=1, timeout_s=300.0)
    assert out.source == "invalid" and len(clock.slept) == lc.RATE_WAITS_MAX
    assert all(s >= lc.RATE_WAIT_MIN_S for s in clock.slept)             # a zero wait never hammers the endpoint


def test_choose_waits_out_a_rate_limit_too():
    clock = Clock()
    answer = {"model": "test-model", "choices": [{"message": {"content": json.dumps(
        {"option_id": "a", "rationale": "ok"})}, "finish_reason": "stop"}]}
    options = [{"option_id": "a", "description": "first"}, {"option_id": "b", "description": "second"}]
    choice = lc.LlmClient(CFG, transport=Fake(limited(3.0), answer), clock=clock, sleep=clock.sleep).choose(
        options, {"x": 1}, fallback_id="b")
    assert choice.source == "llm" and choice.option_id == "a" and clock.slept == [3.0]


@pytest.mark.parametrize("headers, text, wait", [
    ({"Retry-After": "7"}, "", 7.0),
    ({}, "Rate limit reached ... Please try again in 7.66s. Need more tokens?", 7.66),
    ({}, "Please try again in 1m2.5s.", 62.5),
    ({}, "Please try again in 450ms.", 0.45),
    ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, "try again in 2s", 2.0),
    ({}, "Rate limit reached", None),
])
def test_the_wait_comes_from_retry_after_or_the_message(headers, text, wait):
    got = lc.retry_after_s(headers, text)
    assert got == (None if wait is None else pytest.approx(wait))


def test_http_json_raises_rate_limited_with_the_wait_and_without_the_key(monkeypatch):
    import email.message
    import io
    import urllib.error
    import urllib.request

    class Opener:
        def open(self, request, timeout):
            hdrs = email.message.Message()
            hdrs["Retry-After"] = "3"
            raise urllib.error.HTTPError(request.full_url, 429, "Too Many Requests", hdrs,
                                         io.BytesIO(b'{"error": {"message": "limit for sk-secret-123"}}'))
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: Opener())
    with pytest.raises(lc.RateLimited) as caught:
        lc.http_json(CFG, "/chat/completions", {"x": 1}, 5.0)
    assert caught.value.retry_after_s == 3.0 and "sk-secret-123" not in str(caught.value)
    assert isinstance(caught.value, lc.LlmError)


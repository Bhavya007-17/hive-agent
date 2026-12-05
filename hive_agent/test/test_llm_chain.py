"""B4.1: the agent's model calls go to an ordered chain of OpenAI-compatible endpoints (HIVE_AGENT_LLM_ENDPOINTS).
A short 429 is waited out on the same endpoint; a long one, a 5xx, a timeout or a refused connection cools that
endpoint and moves the call to the next one at once; an invalid reply never moves (it is the model's answer). A fake
transport per endpoint stands in for the network."""
import asyncio
import email.message
import io
import json
import urllib.error
import urllib.request

import pytest

from hive_agent.llm import client as lc

KEYS = {"a": "sk-key-of-a-123", "b": "sk-key-of-b-456", "c": "sk-key-of-c-789"}
TOOLS = [
    {"name": "turn", "description": "turn in place", "parameters": {
        "type": "object", "properties": {"deg": {"type": "number", "minimum": -360, "maximum": 360}},
        "required": ["deg"], "additionalProperties": False}},
    {"name": "look", "description": "detect the query", "parameters": {
        "type": "object", "properties": {}, "required": [], "additionalProperties": False}},
]
MESSAGES = [{"role": "system", "content": "rules"}, {"role": "user", "content": "{\"goal\": \"find the red box\"}"}]
WAIT_MAX_S = 5.0


def endpoint(name, **kw):
    return lc.LlmConfig(base_url=f"http://{name}.invalid/v1", model=f"model-{name}", api_key=KEYS[name],
                        extra_body={}, name=name, **kw)


def chain(*names, wait_max_s=WAIT_MAX_S, **kw):
    return lc.LlmChain(tuple(endpoint(n, **kw) for n in names), wait_max_s=wait_max_s)


def tool_reply(name, args, model):
    return {"model": model, "usage": {"prompt_tokens": 900, "completion_tokens": 40, "total_tokens": 940},
            "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def text_reply(text, model):
    return {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": text}}]}


class Clock:
    def __init__(self):
        self.t = 0.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


class Endpoints:
    """The fake network: per endpoint name, its answers in order (a dict reply, an exception, or ("spend", s, x):
    the request takes s seconds of the clock, then x)."""

    def __init__(self, clock=None, **answers):
        self.answers = {name: list(a) for name, a in answers.items()}
        self.calls = []   # (endpoint name, body, timeout)
        self.clock = clock

    def __call__(self, cfg, path, body, timeout):
        self.calls.append((cfg.name, json.loads(json.dumps(body)), timeout))
        answer = self.answers[cfg.name].pop(0)
        if isinstance(answer, tuple) and answer[0] == "spend":
            self.clock.t += answer[1]
            answer = answer[2]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def names(self):
        return [c[0] for c in self.calls]


def client(ch, net, clock, timeout_s=180.0):
    log = []
    return lc.LlmClient(ch, transport=net, log=log.append, timeout_s=timeout_s, clock=clock, sleep=clock.sleep), log


def limited(wait):
    return lc.RateLimited("POST /chat/completions returned HTTP 429: rate limit", wait)


# ------------------------------------------------------------------ switching (the gate's unit tests)


def test_a_long_429_moves_to_the_next_endpoint_without_waiting():
    clock = Clock()
    ch = chain("a", "b")
    net = Endpoints(a=[limited(30.0)], b=[tool_reply("look", {}, "model-b"), tool_reply("turn", {"deg": 10}, "model-b")])
    model, log = client(ch, net, clock)
    out = model.call_tools(MESSAGES, TOOLS)
    assert out.ok and out.name == "look" and out.endpoint == "b" and out.model == "model-b"
    assert clock.slept == [] and net.names() == ["a", "b"]
    assert [r["endpoint"] for r in log] == ["a", "b"] and "cooling 30 s" in log[0]["error"]
    # the cooldown outlives the call: the next call (another client on the same chain) skips a at once
    model2, _ = client(ch, net, clock)
    again = model2.call_tools(MESSAGES, TOOLS)
    assert again.ok and again.endpoint == "b" and net.names() == ["a", "b", "b"]


def test_a_short_429_waits_on_the_same_endpoint():
    clock = Clock()
    net = Endpoints(a=[limited(3.0), tool_reply("look", {}, "model-a")], b=[])
    model, log = client(chain("a", "b"), net, clock)
    out = model.call_tools(MESSAGES, TOOLS)
    assert out.ok and out.endpoint == "a" and out.attempts == 1
    assert clock.slept == [3.0] and net.names() == ["a", "a"]
    assert "rate limited; waiting 3.00 s" in log[0]["error"] and log[0]["endpoint"] == "a"


def test_a_429_naming_no_wait_cools_the_endpoint_for_the_constant():
    clock = Clock()
    ch = chain("a", "b")
    net = Endpoints(a=[limited(None)], b=[tool_reply("look", {}, "model-b")])
    out = client(ch, net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.endpoint == "b" and clock.slept == []
    assert ch.cooling.until("a") == pytest.approx(lc.COOLDOWN_S)


@pytest.mark.parametrize("failure", [
    lc.Unavailable("POST /chat/completions returned HTTP 503: upstream down"),
    lc.Unavailable("POST /chat/completions: timed out"),
    lc.Unavailable("POST /chat/completions: URLError: [Errno 111] Connection refused"),
])
def test_a_5xx_a_timeout_or_a_refused_connection_moves(failure):
    clock = Clock()
    net = Endpoints(a=[failure], b=[tool_reply("turn", {"deg": 45}, "model-b")])
    out, log = client(chain("a", "b"), net, clock)[0].call_tools(MESSAGES, TOOLS), None
    assert out.ok and out.endpoint == "b" and out.attempts == 1 and net.names() == ["a", "b"]


def test_each_endpoint_still_to_try_gets_a_share_of_the_calls_time():
    """A hung first endpoint must leave the next one time: each request gets the call's remaining time divided by
    the endpoints still to try; the last one gets all that is left."""
    clock = Clock()
    net = Endpoints(clock, a=[("spend", 60.0, lc.Unavailable("POST /chat/completions: timed out"))],
                    b=[("spend", 60.0, lc.Unavailable("POST /chat/completions: timed out"))],
                    c=[tool_reply("look", {}, "model-c")])
    out = client(chain("a", "b", "c"), net, clock, timeout_s=180.0)[0].call_tools(MESSAGES, TOOLS)
    assert out.ok and out.endpoint == "c"
    assert [round(c[2], 6) for c in net.calls] == [60.0, 60.0, 60.0]


def test_an_invalid_reply_does_not_move():
    clock = Clock()
    net = Endpoints(a=[tool_reply("fly_to", {}, "model-a"), tool_reply("look", {}, "model-a")], b=[])
    out = client(chain("a", "b"), net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.ok and out.endpoint == "a" and out.attempts == 2 and net.names() == ["a", "a"]
    net = Endpoints(a=[text_reply("I will turn", "model-a"), tool_reply("turn", {"deg": 999}, "model-a")], b=[])
    out = client(chain("a", "b"), net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.source == "invalid" and out.endpoint == "a" and net.names() == ["a", "a"]


def test_a_repair_goes_to_the_endpoint_that_answered():
    clock = Clock()
    net = Endpoints(a=[lc.Unavailable("HTTP 502")], b=[tool_reply("fly_to", {}, "model-b"),
                                                        tool_reply("look", {}, "model-b")])
    out = client(chain("a", "b"), net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.ok and out.endpoint == "b" and out.attempts == 2 and net.names() == ["a", "b", "b"]


def test_a_chain_with_every_endpoint_cooling_ends_invalid():
    clock = Clock()
    ch = chain("a", "b")
    net = Endpoints(a=[lc.Unavailable("HTTP 500")], b=[limited(42.0)])
    out = client(ch, net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.source == "invalid" and not out.ok and clock.slept == [] and net.names() == ["a", "b"]
    assert "every endpoint" in out.errors[-1]
    # while they cool, a call sends nothing: invalid at once (the loop's fallback drives, the car is not parked)
    out = client(ch, net, clock)[0].call_tools(MESSAGES, TOOLS)
    assert out.source == "invalid" and net.names() == ["a", "b"] and "every endpoint" in out.errors[-1]
    choice = lc.LlmClient(ch, transport=net, clock=clock, sleep=clock.sleep).choose(
        [{"option_id": "x", "description": "x"}, {"option_id": "y", "description": "y"}], {}, fallback_id="y")
    assert choice.source == "fallback" and choice.option_id == "y" and net.names() == ["a", "b"]
    # a cooled-down endpoint is tried again
    clock.t += lc.COOLDOWN_S + 1
    net.answers["a"].append(tool_reply("look", {}, "model-a"))
    assert client(ch, net, clock)[0].call_tools(MESSAGES, TOOLS).endpoint == "a"


def test_choose_switches_too_and_names_its_endpoint():
    clock = Clock()
    answer = text_reply(json.dumps({"option_id": "x", "rationale": "ok"}), "model-b")
    net = Endpoints(a=[lc.Unavailable("HTTP 503")], b=[answer])
    log = []
    choice = lc.LlmClient(chain("a", "b"), transport=net, log=log.append, clock=clock, sleep=clock.sleep).choose(
        [{"option_id": "x", "description": "x"}, {"option_id": "y", "description": "y"}], {}, fallback_id="y")
    assert choice.source == "llm" and choice.endpoint == "b" and choice.model == "model-b"
    assert choice.as_dict()["endpoint"] == "b" and log[-1]["endpoint"] == "b"
    assert [c[1]["model"] for c in net.calls] == ["model-a", "model-b"]


def test_each_endpoint_gets_its_own_model_extra_body_and_tool_choice():
    clock = Clock()
    ch = lc.LlmChain((endpoint("a"), lc.LlmConfig("http://b.invalid/v1", "model-b", KEYS["b"],
                                                    {"reasoning_effort": "none"}, name="b", tool_choice="auto")),
                     wait_max_s=WAIT_MAX_S)
    net = Endpoints(a=[lc.Unavailable("HTTP 500")], b=[text_reply("no call", "model-b"),
                                                       tool_reply("look", {}, "model-b")])
    out = client(ch, net, clock)[0].call_tools(MESSAGES, TOOLS)
    (_, body_a, _), (_, body_b, _), _ = net.calls
    assert (body_a["model"], body_a["tool_choice"], "reasoning_effort" in body_a) == ("model-a", "required", False)
    assert (body_b["model"], body_b["tool_choice"], body_b["reasoning_effort"]) == ("model-b", "auto", "none")
    assert out.ok and out.attempts == 2   # "auto": a reply without exactly one listed call is still invalid


def test_keys_stay_out_of_every_log_line_and_result():
    clock = Clock()
    net = Endpoints(a=[lc.Unavailable(f"HTTP 503 echo {KEYS['a']}")], b=[lc.LlmError(f"HTTP 401 bad {KEYS['b']}"),
                                                                       lc.LlmError(f"HTTP 401 bad {KEYS['b']}")])
    model, log = client(chain("a", "b"), net, clock)
    out = model.call_tools(MESSAGES, TOOLS)
    text = json.dumps(log) + json.dumps(out.as_dict())
    assert out.source == "invalid" and not any(k in text for k in KEYS.values())


def test_the_agent_loop_step_meta_names_the_endpoint():
    import agent_fakes as af
    from hive_agent.agent.loop import AgentLoop

    class Model:
        configured = True

        def call_tools(self, messages, tools, attempts=2):
            return lc.ToolCall("look", {}, "llm", 1, "model-b", "sha", 5.0, {}, (), endpoint="b")

    loop = AgentLoop(goal="find the red box", query="red box", tools=af.tool_list(), runtime=None, verifier=None,
                     limits=af.limits(), body={}, model=Model())
    loop.t0 = loop.clock()
    name, _, source, meta = asyncio.run(loop._decide(af.snapshot(), 1))
    assert (name, source, meta["endpoint"], meta["model"]) == ("look", "model", "b", "model-b")


# ------------------------------------------------------------------ http_json: what moves and what does not


class _Opener:
    def __init__(self, exc):
        self.exc = exc

    def open(self, request, timeout):
        raise self.exc


def _http_error(code, body=b"{}"):
    return urllib.error.HTTPError("http://a.invalid/v1/chat/completions", code, "x", email.message.Message(),
                                  io.BytesIO(body))


@pytest.mark.parametrize("exc", [
    _http_error(503, b"upstream down sk-key-of-a-123"),
    _http_error(500),
    TimeoutError("timed out"),
    urllib.error.URLError(TimeoutError("timed out")),
    urllib.error.URLError(ConnectionRefusedError(111, "Connection refused")),
    ConnectionResetError(104, "Connection reset by peer"),
])
def test_http_json_raises_unavailable_for_5xx_timeouts_and_refused_connections(monkeypatch, exc):
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _Opener(exc))
    with pytest.raises(lc.Unavailable) as caught:
        lc.http_json(endpoint("a"), "/chat/completions", {"x": 1}, 5.0)
    assert KEYS["a"] not in str(caught.value) and isinstance(caught.value, lc.LlmError)


@pytest.mark.parametrize("code", [400, 401, 404, 413])
def test_http_json_other_4xx_is_not_unavailable(monkeypatch, code):
    monkeypatch.setattr(urllib.request, "build_opener", lambda *handlers: _Opener(_http_error(code)))
    with pytest.raises(lc.LlmError) as caught:
        lc.http_json(endpoint("a"), "/chat/completions", {"x": 1}, 5.0)
    assert not isinstance(caught.value, (lc.Unavailable, lc.RateLimited))


# ------------------------------------------------------------------ config


def chain_env(entries, **keys):
    return {lc.ENDPOINTS_VAR: json.dumps(entries), **keys}


ARC = {"name": "arc", "base_url": "https://llm-api.arc.vt.edu/api/v1", "model": "gpt-oss-120b",
       "key_env": "HIVE_LLM_KEY_ARC"}
GROQ = {"name": "groq", "base_url": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b",
        "key_env": "HIVE_LLM_KEY_GROQ"}
OLLAMA = {"name": "ollama", "base_url": "http://127.0.0.1:11434/v1", "model": "qwen3:8b", "key_env": "",
          "extra_body": {"reasoning_effort": "none"}, "tool_choice": "auto"}
ARC_KEY, GROQ_KEY = "sk-arc-secret-0001", "gsk_groq-secret-0002"


def test_the_chain_loads_in_order_with_each_key_from_its_variable():
    ch = lc.load_config(chain_env([ARC, GROQ, OLLAMA], HIVE_LLM_KEY_ARC=ARC_KEY, HIVE_LLM_KEY_GROQ=GROQ_KEY), None,
                        wait_max_s=5.0)
    assert [(e.name, e.model, e.api_key, e.tool_choice) for e in ch.endpoints] == [
        ("arc", "gpt-oss-120b", ARC_KEY, "required"), ("groq", "openai/gpt-oss-120b", GROQ_KEY, "required"),
        ("ollama", "qwen3:8b", "", "auto")]
    assert ch.endpoints[2].extra_body == {"reasoning_effort": "none"} and ch.wait_max_s == 5.0


def test_the_chain_and_its_keys_come_from_the_env_file_the_environment_first(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"{lc.ENDPOINTS_VAR}={json.dumps([ARC, GROQ])}\nHIVE_LLM_KEY_ARC={ARC_KEY}\n"
                   f"HIVE_LLM_KEY_GROQ='file-groq-key'\n", encoding="utf-8")
    ch = lc.load_config({"HIVE_LLM_KEY_GROQ": GROQ_KEY}, env)
    assert [e.api_key for e in ch.endpoints] == [ARC_KEY, GROQ_KEY]


def test_the_chain_wins_over_the_old_single_endpoint_settings():
    ch = lc.load_config({**chain_env([ARC], HIVE_LLM_KEY_ARC=ARC_KEY), lc.BASE_VAR: "http://old/v1",
                         lc.MODEL_VAR: "old-model"}, None)
    assert [e.name for e in ch.endpoints] == ["arc"]


def bad(entry_changes=None, drop=(), keys=None, entries=None):
    entry = {k: v for k, v in {**ARC, **(entry_changes or {})}.items() if k not in drop}
    env = chain_env(entries if entries is not None else [GROQ, entry],
                    **({"HIVE_LLM_KEY_ARC": ARC_KEY, "HIVE_LLM_KEY_GROQ": GROQ_KEY} if keys is None else keys))
    with pytest.raises(lc.LlmError) as caught:
        lc.load_config(env, None)
    return str(caught.value)


@pytest.mark.parametrize("changes, drop, keys, says", [
    ({"base_url": f"https://u:{ARC_KEY}@llm-api.arc.vt.edu/api/v1"}, (), None, "credentials"),
    ({"base_url": "ftp://llm-api.arc.vt.edu/api/v1"}, (), None, "http(s)"),
    ({}, ("model",), None, "model"),
    ({"model": ""}, (), None, "model"),
    ({"tool_choice": "none"}, (), None, "tool_choice"),
    ({"extra_body": {"model": "x"}}, (), None, "must not set model"),
    ({"extra_body": "fast"}, (), None, "extra_body"),
    ({"api_key": ARC_KEY}, (), None, "unknown field"),
    ({}, (), {"HIVE_LLM_KEY_GROQ": GROQ_KEY}, "HIVE_LLM_KEY_ARC is not set"),
    ({}, (), {"HIVE_LLM_KEY_GROQ": GROQ_KEY, "HIVE_LLM_KEY_ARC": ARC_KEY + " x"}, "bearer"),
    ({"key_env": "lower case"}, (), None, "key_env"),
])
def test_a_malformed_entry_refuses_the_chain_naming_the_entry_not_its_key(changes, drop, keys, says):
    text = bad(changes, drop, keys)
    assert "entry 1 (arc)" in text and says in text, text
    assert ARC_KEY not in text and GROQ_KEY not in text


def test_a_bad_name_is_not_echoed_and_names_must_be_distinct_and_the_list_non_empty():
    text = bad({"name": "Arc " + ARC_KEY})
    assert "entry 1" in text and "name" in text and ARC_KEY not in text
    assert "distinct" in bad(entries=[ARC, {**GROQ, "name": "arc"}])
    assert "at least one" in bad(entries=[])
    with pytest.raises(lc.LlmError, match="JSON"):
        lc.load_config({lc.ENDPOINTS_VAR: "[{not json"}, None)
    with pytest.raises(lc.LlmError, match="list"):
        lc.load_config({lc.ENDPOINTS_VAR: json.dumps(ARC)}, None)


def test_the_old_one_endpoint_env_still_loads_as_a_chain_named_default(tmp_path):
    env = tmp_path / ".env"
    env.write_text(f"HIVE_FLEET=laptop\n{lc.BASE_VAR}=https://api.groq.com/openai/v1\n"
                   f"{lc.MODEL_VAR}=openai/gpt-oss-120b\n{lc.KEY_VAR}={GROQ_KEY}\n"
                   f"{lc.EXTRA_VAR}={{\"top_k\": 1}}\n", encoding="utf-8")
    ch = lc.load_config({}, env)
    (only,) = ch.endpoints
    assert (only.name, only.base_url, only.model, only.api_key, only.extra_body, only.tool_choice) == (
        "default", "https://api.groq.com/openai/v1", "openai/gpt-oss-120b", GROQ_KEY, {"top_k": 1}, "required")
    assert ch.model == "openai/gpt-oss-120b"
    clock = Clock()
    net = Endpoints(default=[tool_reply("look", {}, "openai/gpt-oss-120b")])
    log = []
    out = lc.LlmClient(ch, transport=net, log=log.append, clock=clock, sleep=clock.sleep).call_tools(MESSAGES, TOOLS)
    assert out.endpoint == "default" and log[-1]["endpoint"] == "default"
    assert lc.load_config({}, None) is None    # nothing set: not configured, as before


def test_the_instance_chain_carries_the_policy_wait(tmp_path):
    from hive_agent.core import instance
    from hive_agent.policy import load_policy, policy_path
    import agent_fakes as af

    ch = instance.llm_chain(chain_env([ARC], HIVE_LLM_KEY_ARC=ARC_KEY), af.ROOT)
    assert ch.wait_max_s == load_policy(policy_path(af.ROOT)).value("agent.llm_wait_max_s") == 5.0


# ------------------------------------------------------------------ a dead address costs the connect bound, not the call
# B4.1 probe, 2026-12-05: llm-api.arc.vt.edu resolves IPv6 first and from the laptop's WSL that address never answers
# a SYN; urllib gave it the whole request timeout before the IPv4 address (connected in 0.00 s), so 3 of 10 calls
# took the timeout + 1.5 s and still succeeded: no switch, the car parked.


class _FakeSock:
    made = []

    def __init__(self, family, type_, proto):
        self.timeouts, self.closed, self.addr, self.tried = [], False, None, None
        _FakeSock.made.append(self)

    def settimeout(self, t):
        self.timeouts.append(t)

    def connect(self, addr):
        self.tried = addr
        if addr[0] == "dead":
            raise TimeoutError("timed out")
        self.addr = addr

    def bind(self, addr):
        pass

    def close(self):
        self.closed = True


def _addresses(*hosts):
    import socket
    return lambda host, port, *a, **k: [(socket.AF_INET6 if h == "dead" else socket.AF_INET, socket.SOCK_STREAM, 6,
                                         "", (h, port)) for h in hosts]


def test_a_dead_address_gets_only_the_connect_bound_then_the_next_address_is_tried(monkeypatch):
    _FakeSock.made = []
    monkeypatch.setattr(lc.socket, "getaddrinfo", _addresses("dead", "live"))
    monkeypatch.setattr(lc.socket, "socket", _FakeSock)
    sock = lc._connect(("llm-api.arc.vt.edu", 443), 90.0)
    dead, live = _FakeSock.made
    assert dead.timeouts == [lc.CONNECT_TIMEOUT_S] and dead.closed
    assert sock is live and live.addr == ("live", 443) and live.timeouts == [lc.CONNECT_TIMEOUT_S, 90.0]
    assert lc.CONNECT_TIMEOUT_S < 10.0


def test_every_address_dead_raises_the_last_error(monkeypatch):
    monkeypatch.setattr(lc.socket, "getaddrinfo", _addresses("dead", "dead"))
    monkeypatch.setattr(lc.socket, "socket", _FakeSock)
    with pytest.raises(TimeoutError):
        lc._connect(("llm-api.arc.vt.edu", 443), 90.0)


def test_the_client_transport_connects_through_the_bound():
    opener = lc._opener()
    https = [h for h in opener.handlers if isinstance(h, urllib.request.HTTPSHandler)]
    http_ = [h for h in opener.handlers if type(h).__name__ == "_HTTPHandler"]
    assert len(https) == 1 and type(https[0]).__name__ == "_HTTPSHandler" and len(http_) == 1
    assert lc._HTTPSConnection("llm-api.arc.vt.edu")._create_connection is lc._connect
    assert lc._HTTPConnection("127.0.0.1", 11434)._create_connection is lc._connect


# B4.1 desktop probe (bhavy-d3, 2026-12-05, on ef29627): the desktop drops about half the IPv6 SYNs to ARC, so with the
# connect bound alone every ARC call paid ~3 s (p50 3994 ms; 898 ms with IPv4 forced). The address that last connected
# is tried first, so a dropping address costs at most one more slow call before the working one leads.


def test_the_address_that_connected_last_is_tried_first(monkeypatch):
    monkeypatch.setattr(lc, "_PREFERRED", {})
    monkeypatch.setattr(lc.socket, "getaddrinfo", _addresses("dead", "live"))
    monkeypatch.setattr(lc.socket, "socket", _FakeSock)
    _FakeSock.made = []
    lc._connect(("llm-api.arc.vt.edu", 443), 90.0)
    assert [s.tried for s in _FakeSock.made] == [("dead", 443), ("live", 443)]     # the resolver's order, once
    _FakeSock.made = []
    lc._connect(("llm-api.arc.vt.edu", 443), 90.0)
    assert [s.tried for s in _FakeSock.made] == [("live", 443)]                    # no 3 s on the dropping address


def test_a_remembered_address_that_stops_answering_is_demoted_by_the_next_that_connects(monkeypatch):
    monkeypatch.setattr(lc, "_PREFERRED", {("llm-api.arc.vt.edu", 443): ("dead", 443)})
    monkeypatch.setattr(lc.socket, "getaddrinfo", _addresses("live", "dead"))
    monkeypatch.setattr(lc.socket, "socket", _FakeSock)
    _FakeSock.made = []
    sock = lc._connect(("llm-api.arc.vt.edu", 443), 90.0)
    assert [s.tried for s in _FakeSock.made] == [("dead", 443), ("live", 443)] and sock.addr == ("live", 443)
    assert lc._PREFERRED[("llm-api.arc.vt.edu", 443)] == ("live", 443)
    # a remembered address the resolver no longer gives is ignored: the resolver's order
    monkeypatch.setattr(lc, "_PREFERRED", {("llm-api.arc.vt.edu", 443): ("gone", 443)})
    _FakeSock.made = []
    lc._connect(("llm-api.arc.vt.edu", 443), 90.0)
    assert [s.tried for s in _FakeSock.made] == [("live", 443)]

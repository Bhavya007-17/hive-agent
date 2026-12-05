"""Tests for scripts/llm_probe.py.

Every network call goes to a local mock server (http.server on 127.0.0.1, ephemeral port)
started by the `mock_server` fixture. No real model endpoint is involved anywhere.

Every rejection test goes through `assert_rejected`, which also checks that no 8-character
fragment of the configured API key reaches stdout or stderr. `test_key_leak_sweep` goes further
and plants the key in the mock server's responses.
"""

from __future__ import annotations

import ast
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional, Union

import pytest

import llm_probe

MODEL = "mock-model-a"
KEY = "fake-test-key-not-a-secret-0123456789"  # made up for the mock server; never a real key
BASE_VAR = "HIVE_AGENT_LLM_BASE_URL"
MODEL_VAR = "HIVE_AGENT_LLM_MODEL"
KEY_VAR = "HIVE_AGENT_LLM_API_KEY"
EXTRA_VAR = "HIVE_AGENT_LLM_EXTRA_BODY"
PROXY_VARS = ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY")

# The schema from the spec, written out here independently of llm_probe.PROBE_SCHEMA.
EXPECTED_SCHEMA = {
    "type": "object",
    "properties": {"probe": {"type": "string", "enum": ["hive-agent"]}, "sum": {"type": "integer"}},
    "required": ["probe", "sum"],
    "additionalProperties": False,
}


# --------------------------------------------------------------------------- mock server
@dataclass
class Reply:
    status: int = 200
    body: Any = None  # str/bytes are sent raw, anything else as JSON
    delay: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)


@dataclass
class Recorded:
    method: str
    path: str
    headers: dict[str, str]  # names lower-cased
    body: Any


Route = Union[Reply, Callable[[Recorded], Reply]]


class MockServer:
    """OpenAI-shaped mock server with per-test routes; records every request it receives."""

    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Route] = {}
        self.requests: list[Recorded] = []
        self.stopping = threading.Event()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(self))
        self.httpd.handle_error = lambda request, client_address: None  # client gone after timeout
        self.base_url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        self.thread = threading.Thread(target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)

    def route(self, method: str, path: str, reply: Route) -> None:
        self.routes[(method, "/v1" + path)] = reply

    def sent(self, method: str, path: str) -> list[Recorded]:
        return [r for r in self.requests if r.method == method and r.path == "/v1" + path]


def _make_handler(server: MockServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # keep test output clean
            pass

        def _serve(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else None
            except ValueError:
                body = raw
            headers = {k.lower(): v for k, v in self.headers.items()}
            rec = Recorded(self.command, self.path, headers, body)
            server.requests.append(rec)
            route = server.routes.get((self.command, self.path), Reply(404, {"error": "no route"}))
            reply = route(rec) if callable(route) else route
            if reply.delay and server.stopping.wait(reply.delay):
                return
            if isinstance(reply.body, bytes):
                data = reply.body
            elif isinstance(reply.body, str):
                data = reply.body.encode("utf-8")
            else:
                data = json.dumps(reply.body).encode("utf-8")
            self.send_response(reply.status)
            for name, value in {"Content-Type": "application/json", **reply.headers}.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = _serve
        do_POST = _serve

    return Handler


def prompt_sum(rec: Recorded) -> int:
    """Sum of the integers in the user message: what a correct answer must contain."""
    user = [m["content"] for m in rec.body["messages"] if m["role"] == "user"]
    return sum(int(n) for n in re.findall(r"\d+", user[0]))


def chat_reply(content: Any, model: Optional[str] = MODEL, finish: str = "stop") -> Reply:
    choice = {"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}
    body: dict[str, Any] = {"id": "chatcmpl-mock", "object": "chat.completion", "choices": [choice]}
    return Reply(200, body if model is None else {**body, "model": model})


def answer(make: Callable[[int], Any]) -> Callable[[Recorded], Reply]:
    """Chat route whose content is json.dumps(make(sum of the integers in the prompt))."""
    return lambda rec: chat_reply(json.dumps(make(prompt_sum(rec))))


def models_reply(*ids: str) -> Reply:
    return Reply(200, {"object": "list", "data": [{"id": i, "object": "model"} for i in ids]})


GOOD_ANSWER = answer(lambda s: {"probe": "hive-agent", "sum": s})


# --------------------------------------------------------------------------- fixtures/helpers
@pytest.fixture(autouse=True)
def _no_proxies(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in PROXY_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def mock_server():
    server = MockServer()
    server.route("GET", "/models", models_reply(MODEL, "mock-model-b"))
    server.route("POST", "/chat/completions", GOOD_ANSWER)
    server.thread.start()
    yield server
    server.stopping.set()
    server.httpd.shutdown()
    server.httpd.server_close()


@dataclass
class Result:
    code: int
    out: str
    err: str

    @property
    def lines(self) -> list[str]:
        return self.out.splitlines()

    def line(self, prefix: str) -> str:
        found = [ln for ln in self.lines if ln.startswith(prefix)]
        assert len(found) == 1, f"expected one line starting {prefix!r} in:\n{self.out}"
        return found[0]


@pytest.fixture
def run(mock_server: MockServer, tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Run llm_probe.main against the mock server; `changes` maps a variable to a value or None."""

    def _run(changes: Optional[dict[str, Optional[str]]] = None, argv: tuple[str, ...] = (),
             env_file_text: str = "", start: Optional[dict[str, str]] = None) -> Result:
        base = {BASE_VAR: mock_server.base_url, MODEL_VAR: MODEL, KEY_VAR: KEY} if start is None else start
        env = {k: v for k, v in {**base, **(changes or {})}.items() if v is not None}
        env_file = tmp_path / "probe.env"
        env_file.write_text(env_file_text, encoding="utf-8")
        code = llm_probe.main(["--env-file", str(env_file), "--timeout", "5", *argv], environ=env)
        captured = capsys.readouterr()
        return Result(code, captured.out, captured.err)

    return _run


def assert_no_key(text: str, key: str = KEY) -> None:
    leaked = sorted({key[i:i + 8] for i in range(len(key) - 7)} & {
        text[i:i + 8] for i in range(max(len(text) - 7, 0))})
    assert not leaked, f"API key fragments leaked: {leaked}"


def assert_rejected(res: Result, reason: str) -> str:
    assert res.code == 1, res.out + res.err
    fails = [ln for ln in res.lines if ln.startswith("LLM PROBE: FAIL - ")]
    assert len(fails) == 1 and res.lines[-1] == fails[0], res.out
    assert reason in fails[0], fails[0]
    assert "LLM PROBE: PASS" not in res.out
    assert "Traceback" not in res.out + res.err
    assert_no_key(res.out + res.err)
    return fails[0]


# --------------------------------------------------------------------------- rejected: config
def test_rejects_missing_model(run, mock_server):
    res = run({MODEL_VAR: None})
    assert_rejected(res, MODEL_VAR)
    assert res.lines[0] == "LLM PROBE"
    assert mock_server.requests == []


def test_rejects_empty_model(run, mock_server):
    assert_rejected(run({MODEL_VAR: "   "}), MODEL_VAR)
    assert mock_server.requests == []


def test_rejects_missing_base_url(run, mock_server):
    assert_rejected(run({BASE_VAR: None}), BASE_VAR)
    assert mock_server.requests == []


def test_rejects_ftp_scheme(run, mock_server):
    line = assert_rejected(run({BASE_VAR: "ftp://127.0.0.1/v1"}), BASE_VAR)
    assert "http or https" in line
    assert mock_server.requests == []


def test_rejects_base_url_with_embedded_credentials(run, mock_server):
    url = mock_server.base_url.replace("http://", "http://probe:s3cr3tpw@")
    res = run({BASE_VAR: url})
    assert_rejected(res, "credentials")
    assert "s3cr3tpw" not in res.out + res.err
    assert mock_server.requests == []


@pytest.mark.parametrize("raw, reason", [("{not json", "not valid JSON"),
                                         ('["chat_template_kwargs"]', "JSON object")],
                         ids=["not-json", "json-list"])
def test_rejects_invalid_extra_body(run, mock_server, raw, reason):
    line = assert_rejected(run({EXTRA_VAR: raw}), reason)
    assert EXTRA_VAR in line
    assert mock_server.requests == []


@pytest.mark.parametrize("owned, value", [("model", "mock-other-model"), ("messages", []),
                                          ("response_format", {"type": "text"}), ("stream", True)],
                         ids=["model", "messages", "response_format", "stream"])
def test_rejects_extra_body_that_replaces_what_the_probe_tests(run, mock_server, owned, value):
    """Extra body may add fields or tune sampling. It may not swap the model or the constraint:
    the probe would then print one thing and test another."""
    line = assert_rejected(run({EXTRA_VAR: json.dumps({owned: value, "top_k": 1})}), owned)
    assert EXTRA_VAR in line
    assert mock_server.requests == []


def test_rejects_api_key_with_control_characters(run, mock_server):
    assert_rejected(run({KEY_VAR: f"{KEY}\nX-Injected: 1"}), KEY_VAR)
    assert mock_server.requests == []


def test_rejects_malformed_env_file_line(run, mock_server):
    res = run(start={}, env_file_text="# ok\nNOT_A_PAIR\n")
    assert_rejected(res, ":2: expected KEY=VALUE")


# --------------------------------------------------------------------------- rejected: /models
def test_rejects_models_401_and_redacts_echoed_key(run, mock_server):
    mock_server.route("GET", "/models", lambda rec: Reply(
        401, {"error": {"message": f"bad credentials, got: {rec.headers.get('authorization')}"}}))
    res = run()
    line = assert_rejected(res, "GET /models returned HTTP 401")
    assert "***" in line  # the echoed key was printed, redacted
    assert mock_server.sent("GET", "/models")[0].headers["authorization"] == f"Bearer {KEY}"
    assert mock_server.sent("POST", "/chat/completions") == []


def test_rejects_models_non_json(run, mock_server):
    mock_server.route("GET", "/models", Reply(200, "<html>a login page</html>"))
    line = assert_rejected(run(), "GET /models returned a non-JSON body")
    assert "a login page" in line


@pytest.mark.parametrize("body", [{"object": "list"}, {"data": {"id": MODEL}}, {"data": [{"name": MODEL}]},
                                  {"data": [{"id": 7}]}, [MODEL]],
                         ids=["no-data", "data-not-list", "item-without-id", "id-not-string", "top-list"])
def test_rejects_models_wrong_shape(run, mock_server, body):
    mock_server.route("GET", "/models", Reply(200, body))
    assert_rejected(run(), "unexpected shape")
    assert mock_server.sent("POST", "/chat/completions") == []


@pytest.mark.parametrize("ids", [("mock-model-b", MODEL + "-v2", MODEL.upper(), " " + MODEL), ()],
                         ids=["near-misses", "empty-list"])
def test_rejects_model_not_listed_and_sends_no_chat(run, mock_server, ids):
    mock_server.route("GET", "/models", models_reply(*ids))
    res = run()
    assert_rejected(res, f"configured model '{MODEL}' is not listed")
    assert res.line("configured model listed: ") == "configured model listed: no"
    if not ids:
        assert res.line("models listed: ") == "models listed: 0 -> (none)"
    assert mock_server.sent("POST", "/chat/completions") == []


def test_rejects_redirect_without_following_it(run, mock_server):
    mock_server.route("GET", "/models", Reply(302, "", headers={"Location": mock_server.base_url + "/elsewhere"}))
    mock_server.route("GET", "/elsewhere", models_reply(MODEL))
    assert_rejected(run(), "GET /models returned HTTP 302")
    assert mock_server.sent("GET", "/elsewhere") == []


def test_rejects_connection_refused(run):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    line = assert_rejected(run({BASE_VAR: f"http://127.0.0.1:{port}/v1"}), "GET /models")
    assert "refused" in line.lower()


SLOW = {
    "models": ("GET", "/models", "GET /models", Reply(200, {"data": [{"id": MODEL}]}, delay=3.0)),
    "chat": ("POST", "/chat/completions", "POST /chat/completions",
             lambda rec: replace(GOOD_ANSWER(rec), delay=3.0)),
}


@pytest.mark.parametrize("which", sorted(SLOW))
def test_rejects_server_slower_than_timeout(run, mock_server, which):
    method, path, label, reply = SLOW[which]
    mock_server.route(method, path, reply)
    t0 = time.monotonic()
    res = run(argv=("--timeout", "0.3"))
    assert time.monotonic() - t0 < 2.0
    assert_rejected(res, f"{label} timed out after 0.3s")


# --------------------------------------------------------------------------- rejected: chat
def test_rejects_chat_500(run, mock_server):
    mock_server.route("POST", "/chat/completions", Reply(500, {"error": "engine exploded"}))
    res = run()
    line = assert_rejected(res, "POST /chat/completions returned HTTP 500")
    assert "engine exploded" in line
    assert "latency_ms" not in res.out


def test_rejects_chat_error_body_is_capped_at_300_chars(run, mock_server):
    mock_server.route("POST", "/chat/completions", Reply(500, "E" * 1000))
    line = assert_rejected(run(), "HTTP 500")
    assert "E" * 300 in line and "E" * 301 not in line


def test_rejects_chat_body_non_json(run, mock_server):
    mock_server.route("POST", "/chat/completions", Reply(200, "upstream hiccup"))
    assert_rejected(run(), "POST /chat/completions returned a non-JSON body")


def test_rejects_content_fenced_json(run, mock_server):
    mock_server.route("POST", "/chat/completions", lambda rec: chat_reply(
        "```json\n" + json.dumps({"probe": "hive-agent", "sum": prompt_sum(rec)}) + "\n```"))
    res = run()
    line = assert_rejected(res, "content is not valid JSON")
    assert "```json" in line
    assert "parsed JSON" not in res.out


def test_rejects_non_json_content_shows_first_200_chars(run, mock_server):
    mock_server.route("POST", "/chat/completions", chat_reply("Sure! " + "z" * 500))
    line = assert_rejected(run(), "content is not valid JSON")
    assert "Sure! " + "z" * 194 in line and "z" * 195 not in line


@pytest.mark.parametrize("make", [
    lambda s: {"probe": "hive-agent", "sum": s, "note": "extra"},
    lambda s: {"probe": "hive-agent", "sum": str(s)},
    lambda s: {"probe": "hive-agent"},
    lambda s: {"probe": "other-agent", "sum": s},
    lambda s: [s],
], ids=["extra-property", "wrong-type", "missing-key", "wrong-enum", "not-an-object"])
def test_rejects_schema_violation(run, mock_server, make):
    mock_server.route("POST", "/chat/completions", answer(make))
    res = run()
    assert_rejected(res, "schema validation failed")
    assert res.line("schema valid: ") == "schema valid: no"
    assert "answer correct" not in res.out


def test_rejects_schema_valid_wrong_sum(run, mock_server):
    mock_server.route("POST", "/chat/completions", answer(lambda s: {"probe": "hive-agent", "sum": s + 1}))
    res = run()
    assert_rejected(res, "schema-valid but wrong answer")
    assert res.line("schema valid: ") == "schema valid: yes"
    assert res.line("answer correct: ") == "answer correct: no"


def test_rejects_empty_choices(run, mock_server):
    mock_server.route("POST", "/chat/completions", Reply(200, {"model": MODEL, "choices": []}))
    assert_rejected(run(), "no choices")


@pytest.mark.parametrize("message, reason", [
    ({"role": "assistant", "content": None}, "content is null"),
    ({"role": "assistant", "content": {"probe": "hive-agent", "sum": 1}}, "not a string"),
    (None, "no message"),
], ids=["content-null", "content-object", "message-missing"])
def test_rejects_unusable_message(run, mock_server, message, reason):
    choice = {"index": 0, "message": message, "finish_reason": "stop"}
    mock_server.route("POST", "/chat/completions", Reply(200, {"model": MODEL, "choices": [choice]}))
    assert_rejected(run(), reason)


def test_null_content_reports_finish_reason_length(run, mock_server):
    mock_server.route("POST", "/chat/completions", chat_reply(None, finish="length"))
    assert_rejected(run(), "finish_reason=length")


# --------------------------------------------------------------------------- key-leak sweep
LEAK_SCENARIOS: dict[str, tuple[str, str, Route]] = {
    "models-401-echo": ("GET", "/models", lambda rec: Reply(401, f"denied {rec.headers['authorization']}")),
    "models-non-json": ("GET", "/models", Reply(200, f"<html>key={KEY}</html>")),
    "model-id-is-key": ("GET", "/models", models_reply(KEY, "mock-model-b")),
    "chat-500-echoes-headers": ("POST", "/chat/completions", lambda rec: Reply(500, f"headers={rec.headers}")),
    "chat-body-non-json": ("POST", "/chat/completions", Reply(200, f"oops {KEY}")),
    "content-not-json": ("POST", "/chat/completions", chat_reply(f"```json\n{{\"k\": \"{KEY}\"}}\n```")),
    "content-extra-property": ("POST", "/chat/completions",
                               answer(lambda s: {"probe": "hive-agent", "sum": s, "leak": KEY})),
    "content-wrong-type": ("POST", "/chat/completions", answer(lambda s: {"probe": "hive-agent", "sum": KEY})),
    "content-wrong-enum": ("POST", "/chat/completions", answer(lambda s: {"probe": KEY, "sum": s})),
    "body-straddles-300-limit": ("POST", "/chat/completions", Reply(500, "x" * 290 + KEY + "y" * 100)),
    "content-straddles-200-limit": ("POST", "/chat/completions", chat_reply("z" * 190 + KEY + "z" * 50)),
}


@pytest.mark.parametrize("name", sorted(LEAK_SCENARIOS))
def test_key_leak_sweep(run, mock_server, name):
    method, path, reply = LEAK_SCENARIOS[name]
    mock_server.route(method, path, reply)
    res = run()
    assert_rejected(res, "")
    assert "***" in res.out, "scenario did not exercise redaction"


# --------------------------------------------------------------------------- accepted
def test_pass_against_well_behaved_mock_server(run, mock_server):
    res = run()
    assert res.code == 0, res.out
    assert res.err == ""
    chat = mock_server.sent("POST", "/chat/completions")
    assert len(mock_server.sent("GET", "/models")) == 1 and len(chat) == 1
    expected = prompt_sum(chat[0])
    assert len(res.lines) == 13, res.out
    assert re.fullmatch(r"latency_ms: \d+", res.lines[8]), res.lines[8]
    assert res.lines == [
        "LLM PROBE",
        f"endpoint: {mock_server.base_url}",
        "api key: set",
        f"configured model: {MODEL}",
        f"models listed: 2 -> {MODEL}, mock-model-b",
        "configured model listed: yes",
        "structured call: response_format json_schema (strict), extra body: none",
        f"response model id: {MODEL}",
        res.lines[8],
        f'parsed JSON: {{"probe":"hive-agent","sum":{expected}}}',
        "schema valid: yes",
        "answer correct: yes",
        "LLM PROBE: PASS",
    ]
    body = chat[0].body
    assert body["model"] == MODEL
    assert body["temperature"] == 0 and body["max_tokens"] == 200 and body["stream"] is False
    assert body["response_format"] == {"type": "json_schema", "json_schema": {
        "name": "hive_agent_probe", "strict": True, "schema": EXPECTED_SCHEMA}}
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    user = body["messages"][1]["content"]
    assert "hive-agent" in user and len(re.findall(r"\d+", user)) == 2
    for rec in mock_server.requests:
        assert rec.headers["authorization"] == f"Bearer {KEY}"
    assert chat[0].headers["content-type"] == "application/json"
    assert_no_key(res.out + res.err)


def test_run_probe_api_with_config_object(mock_server):
    cfg = llm_probe.Config(base_url=mock_server.base_url + "/", model=MODEL, api_key=KEY, extra_body={})
    buf = io.StringIO()
    assert llm_probe.run_probe(cfg, out=buf, timeout=5) == 0
    assert buf.getvalue().splitlines()[-1] == "LLM PROBE: PASS"
    assert [r.path for r in mock_server.requests] == ["/v1/models", "/v1/chat/completions"]


def test_latency_covers_the_chat_call_only(run, mock_server):
    mock_server.route("GET", "/models", replace(models_reply(MODEL), delay=0.6))
    mock_server.route("POST", "/chat/completions", lambda rec: replace(GOOD_ANSWER(rec), delay=0.2))
    res = run()
    assert res.code == 0, res.out
    latency = int(res.line("latency_ms: ").split(": ")[1])
    assert 200 <= latency < 600


def test_response_without_model_field_reports_absent(run, mock_server):
    mock_server.route("POST", "/chat/completions", lambda rec: chat_reply(
        json.dumps({"probe": "hive-agent", "sum": prompt_sum(rec)}), model=None))
    res = run()
    assert res.code == 0, res.out
    assert res.line("response model id: ") == "response model id: (absent)"


@pytest.mark.parametrize("key", ["", None], ids=["empty", "unset"])
def test_no_api_key_sends_no_authorization_header(run, mock_server, key):
    res = run({KEY_VAR: key})
    assert res.code == 0, res.out
    assert res.line("api key: ") == "api key: not set"
    assert len(mock_server.requests) == 2
    assert all("authorization" not in r.headers for r in mock_server.requests)
    assert "***" not in res.out


def test_extra_body_is_merged_on_top_and_keys_listed(run, mock_server):
    extra = {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 1, "max_tokens": 512}
    res = run({EXTRA_VAR: json.dumps(extra)})
    assert res.code == 0, res.out
    assert res.line("structured call: ") == (
        "structured call: response_format json_schema (strict), extra body keys: chat_template_kwargs, max_tokens, top_k")
    body = mock_server.sent("POST", "/chat/completions")[0].body
    assert body["chat_template_kwargs"] == {"enable_thinking": False} and body["top_k"] == 1
    assert body["max_tokens"] == 512  # merged on top, as specified
    assert body["response_format"]["json_schema"]["schema"] == EXPECTED_SCHEMA
    assert "extra_body" not in body


def test_models_line_caps_at_50_ids(run, mock_server):
    ids = [f"mock-model-{i:03d}" for i in range(60)]
    mock_server.route("GET", "/models", models_reply(*ids))
    res = run({MODEL_VAR: "mock-model-055"})
    assert res.code == 0, res.out
    assert res.line("models listed: ") == "models listed: 60 -> " + ", ".join(ids[:50]) + ", ... (10 omitted)"


# --------------------------------------------------------------------------- config sources
def test_process_env_wins_over_env_file(run, mock_server):
    text = f"{BASE_VAR}=http://127.0.0.1:9/v1\n{MODEL_VAR}=from-file-model\n{KEY_VAR}={KEY}\n"
    res = run(start={BASE_VAR: mock_server.base_url, MODEL_VAR: MODEL}, env_file_text=text)
    assert res.code == 0, res.out
    assert res.line("configured model: ") == f"configured model: {MODEL}"
    assert res.line("endpoint: ") == f"endpoint: {mock_server.base_url}"
    assert all(r.headers["authorization"] == f"Bearer {KEY}" for r in mock_server.requests)  # key from file


def test_env_var_set_but_empty_is_not_overridden_by_file(run):
    res = run({MODEL_VAR: ""}, env_file_text=f"{MODEL_VAR}={MODEL}\n")
    assert_rejected(res, MODEL_VAR)


def test_env_file_option_with_quoted_values(run, mock_server):
    text = (f"# agent LLM\n\n{BASE_VAR}=\"{mock_server.base_url}\"\n{MODEL_VAR}='{MODEL}'\n"
            f"  {KEY_VAR} = \"{KEY}\"  \n{EXTRA_VAR}='{{\"top_k\": 1}}'\nHIVE_FLEET=laptop\n")
    res = run(start={}, env_file_text=text)
    assert res.code == 0, res.out
    assert res.line("configured model: ") == f"configured model: {MODEL}"
    assert res.line("endpoint: ") == f"endpoint: {mock_server.base_url}"
    chat = mock_server.sent("POST", "/chat/completions")[0]
    assert chat.headers["authorization"] == f"Bearer {KEY}" and chat.body["top_k"] == 1


def test_process_environment_is_the_default_source(mock_server, tmp_path, capsys, monkeypatch):
    for var in (BASE_VAR, MODEL_VAR, KEY_VAR, EXTRA_VAR):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(BASE_VAR, mock_server.base_url)
    monkeypatch.setenv(MODEL_VAR, MODEL)
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    assert llm_probe.main(["--env-file", str(empty), "--timeout", "5"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "LLM PROBE: PASS"
    assert [r.path for r in mock_server.requests] == ["/v1/models", "/v1/chat/completions"]
    assert mock_server.requests[1].body["model"] == MODEL


def test_default_env_file_is_repo_root_dotenv():
    assert llm_probe.DEFAULT_ENV_FILE == Path(llm_probe.__file__).resolve().parent.parent / ".env"


def test_default_env_file_used_without_flag(mock_server, tmp_path, capsys, monkeypatch):
    env_file = tmp_path / "default.env"
    env_file.write_text(f"{BASE_VAR}={mock_server.base_url}\n{MODEL_VAR}={MODEL}\n", encoding="utf-8")
    monkeypatch.setattr(llm_probe, "DEFAULT_ENV_FILE", env_file)
    assert llm_probe.main(["--timeout", "5"], environ={}) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "LLM PROBE: PASS"
    assert [r.path for r in mock_server.requests] == ["/v1/models", "/v1/chat/completions"]
    assert mock_server.requests[1].body["model"] == MODEL


def test_absent_default_env_file_and_empty_env_fails(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(llm_probe, "DEFAULT_ENV_FILE", tmp_path / "absent.env")
    code = llm_probe.main([], environ={})
    res = Result(code, *capsys.readouterr())
    assert_rejected(res, BASE_VAR)


# --------------------------------------------------------------------------- usage errors
@pytest.mark.parametrize("argv", [["--bogus"], ["--timeout", "0"], ["--timeout", "-1"], ["--timeout", "abc"],
                                  ["--timeout", "nan"], ["--env-file", "/nonexistent/hive/probe.env"]],
                         ids=["unknown-flag", "timeout-zero", "timeout-negative", "timeout-text", "timeout-nan",
                              "missing-env-file"])
def test_usage_errors_exit_2(argv, capsys):
    assert llm_probe.main(argv, environ={}) == 2
    captured = capsys.readouterr()
    assert "usage:" in captured.err
    assert "LLM PROBE" not in captured.out


# --------------------------------------------------------------------------- static checks
def test_no_default_model_in_load_config():
    with pytest.raises(llm_probe.ProbeError, match=MODEL_VAR):
        llm_probe.load_config({BASE_VAR: "http://127.0.0.1:9/v1"}, None)


def test_source_names_no_model():
    source = Path(llm_probe.__file__).read_text(encoding="utf-8").lower()
    for name in ("gpt-", "qwen", "llama", "claude"):
        assert name not in source, name


def _imports(tree: ast.AST) -> set[str]:
    tops: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    return tops


def test_imports_only_stdlib_and_jsonschema():
    """B4.1: --chain imports the agent's own client, loop and fixtures, inside _agent() only."""
    tree = ast.parse(Path(llm_probe.__file__).read_text(encoding="utf-8"))
    chain_only = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_agent"]
    assert len(chain_only) == 1
    tree.body = [n for n in tree.body if n not in chain_only]
    tops = _imports(tree)
    assert "jsonschema" in tops
    assert tops - set(sys.stdlib_module_names) == {"jsonschema"}
    assert _imports(chain_only[0]) - set(sys.stdlib_module_names) == {"agent_fakes", "hive_agent"}


# --------------------------------------------------------------------------- real process
def run_script(tmp_path: Path, hive_env: dict[str, str], *argv: str) -> subprocess.CompletedProcess[str]:
    empty = tmp_path / "empty.env"
    empty.write_text("", encoding="utf-8")
    keep = {k: v for k, v in os.environ.items() if not k.startswith("HIVE_AGENT_LLM_") and k not in PROXY_VARS}
    cmd = [sys.executable, str(Path(llm_probe.__file__).resolve()), "--env-file", str(empty), "--timeout", "5", *argv]
    return subprocess.run(cmd, env={**keep, **hive_env}, capture_output=True, text=True, timeout=60)


def test_cli_process_pass(mock_server, tmp_path):
    proc = run_script(tmp_path, {BASE_VAR: mock_server.base_url, MODEL_VAR: MODEL, KEY_VAR: KEY})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.splitlines()[-1] == "LLM PROBE: PASS"
    assert [r.path for r in mock_server.requests] == ["/v1/models", "/v1/chat/completions"]
    assert mock_server.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert_no_key(proc.stdout + proc.stderr)


def test_cli_process_rejects_401_echo_without_leaking(mock_server, tmp_path):
    mock_server.route("GET", "/models", lambda rec: Reply(401, f"echo {rec.headers['authorization']}"))
    proc = run_script(tmp_path, {BASE_VAR: mock_server.base_url, MODEL_VAR: MODEL, KEY_VAR: KEY})
    assert_rejected(Result(proc.returncode, proc.stdout, proc.stderr), "HTTP 401")


def test_cli_process_without_config_fails(tmp_path):
    proc = run_script(tmp_path, {})
    assert_rejected(Result(proc.returncode, proc.stdout, proc.stderr), BASE_VAR)


def test_cli_process_usage_error_exits_2(tmp_path):
    assert run_script(tmp_path, {}, "--bogus").returncode == 2


# --------------------------------------------------------------------------- B4.1: --chain
KEY_B = "fake-second-key-not-a-secret-9876543210"
ENDPOINTS_VAR = "HIVE_AGENT_LLM_ENDPOINTS"


def tool_call_reply(rec: Recorded, model: str = MODEL, usage: Optional[dict[str, Any]] = None) -> Reply:
    """A valid reply to the agent loop's request: one call of its look tool (no arguments in find mode)."""
    assert "look" in [t["function"]["name"] for t in rec.body["tools"]]
    call = {"id": "c1", "type": "function", "function": {"name": "look", "arguments": "{}"}}
    return Reply(200, {"model": model, "choices": [{"index": 0, "finish_reason": "tool_calls",
                                                    "message": {"role": "assistant", "content": None,
                                                                "tool_calls": [call]}}],
                       "usage": usage or {"prompt_tokens": 2100, "completion_tokens": 150, "total_tokens": 2250,
                                          "prompt_tokens_details": {"cached_tokens": 1024}}})


@pytest.fixture
def second_server():
    server = MockServer()
    server.thread.start()
    yield server
    server.stopping.set()
    server.httpd.shutdown()
    server.httpd.server_close()


def chain_env(*servers: MockServer) -> dict[str, str]:
    names, keys = ("first", "second"), ("HIVE_LLM_KEY_FIRST", "HIVE_LLM_KEY_SECOND")
    entries = [{"name": n, "base_url": s.base_url, "model": MODEL, "key_env": k} for n, s, k in zip(names, servers, keys)]
    return {ENDPOINTS_VAR: json.dumps(entries), "HIVE_LLM_KEY_FIRST": KEY, "HIVE_LLM_KEY_SECOND": KEY_B}


def run_chain(tmp_path: Path, capsys: pytest.CaptureFixture[str], environ: dict[str, str], *argv: str) -> Result:
    env_file = tmp_path / "chain.env"
    env_file.write_text("", encoding="utf-8")
    code = llm_probe.main(["--chain", "--env-file", str(env_file), "--timeout", "5", *argv], environ=environ)
    captured = capsys.readouterr()
    return Result(code, captured.out, captured.err)


def row(res: Result, name: str) -> str:
    return res.line(f"{name} ")


def test_chain_probe_measures_each_endpoint_and_prints_one_row_each(mock_server, second_server, tmp_path, capsys):
    mock_server.route("GET", "/models", models_reply(MODEL, "mock-model-b"))
    mock_server.route("POST", "/chat/completions", tool_call_reply)
    second_server.route("GET", "/models", Reply(404, {"error": "no /models here"}))
    second_server.route("POST", "/chat/completions", Reply(503, {"error": f"down; your key {KEY_B}"}))
    res = run_chain(tmp_path, capsys, chain_env(mock_server, second_server), "--n", "3")
    assert res.line("first: GET /models: 2 ids: ") == f"first: GET /models: 2 ids: {MODEL}, mock-model-b (model listed: yes)"
    assert res.line("second: GET /models: ").startswith("second: GET /models: failed: ")
    first, second = row(res, "first"), row(res, "second")
    assert "3/3 valid" in first and "prompt 2100 completion 150 cached 1024" in first and "errors 0" in first
    assert re.search(r"latency p50 \d+ ms p90 \d+ ms", first)
    assert "0/3 valid" in second and "errors 3" in second and "HTTP 503" in second
    assert len(mock_server.sent("POST", "/chat/completions")) == 3 == len(second_server.sent("POST", "/chat/completions"))
    assert second_server.sent("POST", "/chat/completions")[0].headers["authorization"] == f"Bearer {KEY_B}"
    assert res.code == 1 and res.lines[-1].startswith("LLM CHAIN PROBE: FAIL")
    assert_no_key(res.out + res.err)
    assert_no_key(res.out + res.err, KEY_B)


def test_chain_probe_sends_the_agent_loops_own_prompt_and_camera_tools(mock_server, second_server, tmp_path, capsys):
    fixtures = str(Path(llm_probe.__file__).resolve().parents[1] / "hive_agent" / "test")
    if fixtures not in sys.path:
        sys.path.insert(0, fixtures)
    import agent_fakes as af
    from hive_agent.agent.loop import SYSTEM_RULES

    for server in (mock_server, second_server):
        server.route("POST", "/chat/completions", tool_call_reply)
    res = run_chain(tmp_path, capsys, chain_env(mock_server, second_server), "--n", "2")
    assert res.code == 0 and res.lines[-1] == "LLM CHAIN PROBE: PASS", res.out
    body = mock_server.sent("POST", "/chat/completions")[0].body
    system, user = body["messages"]
    assert system["role"] == "system" and system["content"].startswith(SYSTEM_RULES) and "Goal: find the" in system["content"]
    obs = json.loads(user["content"])
    assert obs["step"] == 1 and "free_space" in obs and "explore_leads" in obs
    assert [t["function"]["name"] for t in body["tools"]] == [t["name"] for t in af.tool_list()]
    assert body["tool_choice"] == "required" and body["model"] == MODEL
    assert "2/2 valid" in row(res, "first") and "2/2 valid" in row(res, "second")


def test_chain_probe_counts_an_invalid_reply_as_not_valid_without_an_error(mock_server, second_server, tmp_path, capsys):
    mock_server.route("POST", "/chat/completions", chat_reply("I would look around first"))
    second_server.route("POST", "/chat/completions", tool_call_reply)
    res = run_chain(tmp_path, capsys, chain_env(mock_server, second_server), "--n", "2")
    assert "0/2 valid" in row(res, "first") and "invalid 2" in row(res, "first") and res.code == 1


def test_chain_probe_refuses_a_malformed_chain_naming_the_entry_not_its_key(tmp_path, capsys):
    entries = [{"name": "arc", "base_url": f"https://u:{KEY}@llm-api.arc.vt.edu/api/v1", "model": "m",
                "key_env": "HIVE_LLM_KEY_ARC"}]
    res = run_chain(tmp_path, capsys, {ENDPOINTS_VAR: json.dumps(entries), "HIVE_LLM_KEY_ARC": KEY})
    assert res.code == 1 and res.lines[-1].startswith("LLM CHAIN PROBE: FAIL") and "entry 0 (arc)" in res.lines[-1]
    assert_no_key(res.out + res.err)


def test_chain_probe_without_any_endpoint_fails(tmp_path, capsys):
    res = run_chain(tmp_path, capsys, {})
    assert res.code == 1 and "no endpoint" in res.lines[-1]


def test_cli_process_chain(mock_server, second_server, tmp_path):
    for server in (mock_server, second_server):
        server.route("POST", "/chat/completions", tool_call_reply)
    proc = run_script(tmp_path, chain_env(mock_server, second_server), "--chain", "--n", "1")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout.splitlines()[-1] == "LLM CHAIN PROBE: PASS"
    assert_no_key(proc.stdout + proc.stderr)
    assert_no_key(proc.stdout + proc.stderr, KEY_B)


def test_chain_probe_row_names_which_rate_limit_refused(mock_server, second_server, tmp_path, capsys):
    """A 429's message says which limit (Groq: tokens per minute or per day); the row keeps it."""
    mock_server.route("POST", "/chat/completions", tool_call_reply)
    message = ("Rate limit reached for model `openai/gpt-oss-120b` in organization `org_0000000000000000000000` "
               "service tier `on_demand` on tokens per minute (TPM): Limit 8000, Used 7900, Requested 2100. "
               "Please try again in 9.5s.")
    second_server.route("POST", "/chat/completions", Reply(429, {"error": {"message": message}}))
    res = run_chain(tmp_path, capsys, chain_env(mock_server, second_server), "--n", "1")
    assert "errors 1" in row(res, "second") and "tokens per minute (TPM)" in row(res, "second"), res.out

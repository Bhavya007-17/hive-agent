#!/usr/bin/env python3
"""Prove the configured agent LLM endpoint is usable for JSON-schema-constrained chat calls.

Config: HIVE_AGENT_LLM_BASE_URL, HIVE_AGENT_LLM_MODEL (both required, no defaults),
HIVE_AGENT_LLM_API_KEY (optional), HIVE_AGENT_LLM_EXTRA_BODY (optional JSON object), read from
the process environment first, then from <repo root>/.env or --env-file.

Steps (stop at the first failure): GET {base}/models must list the configured model; one
POST {base}/chat/completions with response_format json_schema (strict) must return content that
parses with json.loads as-is, validates against PROBE_SCHEMA, and has the correct sum.
Exit 0 = PASS, 1 = FAIL, 2 = usage error. The API key is never printed.

--chain [--n 10] (B4.1): measure every endpoint of the agent's chain (HIVE_AGENT_LLM_ENDPOINTS, else the single
endpoint above) before it is trusted. Per endpoint: GET /models (its ids, so .env names the exact one), then n tool
calls through the agent's own client (hive_agent.llm.client.call_tools, one reply per call, no repair), each built
with the agent loop's system_prompt() and observation() on the test fixture world (hive_agent/test/agent_fakes) and
its camera tool list, so the prompt size and the tools are the real ones. One row per endpoint: valid replies / n,
latency p50 / p90, prompt / completion / cached tokens (p50), invalid replies, errors. PASS when every endpoint
answered n of n validly. No key is printed.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Sequence, TextIO

import jsonschema

DEFAULT_ENV_FILE = Path(__file__).resolve().parent.parent / ".env"
BASE_VAR, MODEL_VAR = "HIVE_AGENT_LLM_BASE_URL", "HIVE_AGENT_LLM_MODEL"
KEY_VAR, EXTRA_VAR = "HIVE_AGENT_LLM_API_KEY", "HIVE_AGENT_LLM_EXTRA_BODY"
DEFAULT_TIMEOUT = 60.0
PROBE_A, PROBE_B = 1234, 4321
EXPECTED_SUM = PROBE_A + PROBE_B
PROBE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"probe": {"type": "string", "enum": ["hive-agent"]}, "sum": {"type": "integer"}},
    "required": ["probe", "sum"],
    "additionalProperties": False,
}
MAX_LISTED_IDS, BODY_SNIPPET, CONTENT_SNIPPET = 50, 300, 200
# Request fields the probe is a statement about. The extra body may add fields or tune sampling
# (max_tokens, temperature, ...), but it may not replace these.
PROBE_OWNED_KEYS = ("model", "messages", "response_format", "stream")
# RFC 6750 bearer token syntax. Keeping the key to these characters means it can never be
# escaped differently in printed text (json.dumps, repr), so plain replacement always redacts it.
BEARER_TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")


@dataclass(frozen=True)
class Config:
    base_url: str
    model: str
    api_key: str = ""
    extra_body: Mapping[str, Any] = field(default_factory=dict)


class ProbeError(Exception):
    """A probe step failed; the message is the reason printed after 'LLM PROBE: FAIL - '."""


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Make 3xx an error: following it would forward the Authorization header to another URL."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def _snippet(text: str, limit: int, secret: str) -> str:
    """Redact first, then truncate (a key cut at the limit cannot leak); one quoted line."""
    return json.dumps(redact(text, secret)[:limit])


def parse_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for lineno, raw in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep or not name.strip():
            raise ProbeError(f"{path}:{lineno}: expected KEY=VALUE")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[name.strip()] = value
    return values


def load_config(environ: Mapping[str, str], env_file: Path | None) -> Config:
    """Process environment wins over the file (a variable set but empty still wins)."""
    file_values: dict[str, str] = {}
    if env_file is not None:
        try:
            file_values = parse_env_file(env_file)
        except (OSError, UnicodeDecodeError) as exc:
            raise ProbeError(f"cannot read env file {env_file}: {type(exc).__name__}") from None

    def get(name: str) -> str:
        return (environ[name] if name in environ else file_values.get(name, "")).strip()

    where = f"process environment, then {env_file}" if env_file else "process environment; no .env file"
    for name in (BASE_VAR, MODEL_VAR):
        if not get(name):
            raise ProbeError(f"{name} is not set or empty (looked in: {where})")
    base_url, api_key, extra_raw = get(BASE_VAR), get(KEY_VAR), get(EXTRA_VAR)
    try:
        parts = urllib.parse.urlsplit(base_url)
        host, has_userinfo = parts.hostname, "@" in parts.netloc
    except ValueError:
        raise ProbeError(f"{BASE_VAR} is not a valid URL") from None
    if parts.scheme not in ("http", "https"):
        raise ProbeError(f"{BASE_VAR} must use http or https, not {parts.scheme or 'no scheme'!r}")
    if not host:
        raise ProbeError(f"{BASE_VAR} has no host")
    if has_userinfo:
        raise ProbeError(f"{BASE_VAR} must not embed credentials; use {KEY_VAR}")
    if api_key and not BEARER_TOKEN.fullmatch(api_key):
        raise ProbeError(f"{KEY_VAR} contains characters not allowed in a bearer token")
    extra: Any = {}
    if extra_raw:
        try:
            extra = json.loads(extra_raw)
        except ValueError as exc:
            raise ProbeError(f"{EXTRA_VAR} is not valid JSON ({exc})") from None
        if not isinstance(extra, dict):
            raise ProbeError(f"{EXTRA_VAR} must be a JSON object, not {type(extra).__name__}")
        clash = sorted(set(extra) & set(PROBE_OWNED_KEYS))
        if clash:
            raise ProbeError(f"{EXTRA_VAR} must not set {', '.join(clash)}: the probe would test something "
                             f"other than what it prints")
    return Config(base_url, get(MODEL_VAR), api_key, extra)


def http_json(cfg: Config, method: str, path: str, timeout: float, payload: Mapping[str, Any] | None = None) -> Any:
    """One request to base_url + path; returns the parsed JSON body or raises ProbeError."""
    label = f"{method} {path}"
    headers = {"Accept": "application/json", "User-Agent": "hive-agent-llm-probe"}
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    request = urllib.request.Request(cfg.base_url.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as resp:
            status, raw, location = resp.status, resp.read(), None
    except urllib.error.HTTPError as exc:
        status, location = exc.code, exc.headers.get("Location") if exc.headers else None
        try:
            raw = exc.read()
        except (OSError, http.client.HTTPException):
            raw = b""
    except TimeoutError:
        raise ProbeError(f"{label} timed out after {timeout:g}s") from None
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise ProbeError(f"{label} timed out after {timeout:g}s") from None
        raise ProbeError(f"{label} network error: {exc.reason}") from None
    except (OSError, http.client.HTTPException, ValueError) as exc:
        raise ProbeError(f"{label} network error: {type(exc).__name__}: {exc}") from None
    text = raw.decode("utf-8", errors="replace")
    if status != 200:
        moved = f" (redirect to {location} not followed)" if location else ""
        raise ProbeError(f"{label} returned HTTP {status}{moved}: {_snippet(text, BODY_SNIPPET, cfg.api_key)}")
    try:
        return json.loads(text)
    except ValueError:
        raise ProbeError(f"{label} returned a non-JSON body: {_snippet(text, BODY_SNIPPET, cfg.api_key)}") from None


def build_chat_body(cfg: Config) -> dict[str, Any]:
    body = {
        "model": cfg.model,
        "temperature": 0,
        "max_tokens": 200,
        "stream": False,
        "messages": [
            {"role": "system", "content": "You are a connectivity probe. Reply with one JSON object and nothing else."},
            {"role": "user", "content": f'Return a JSON object with "probe" set to "hive-agent" and "sum" set '
                                        f"to the sum of {PROBE_A} and {PROBE_B}."},
        ],
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "hive_agent_probe", "strict": True, "schema": PROBE_SCHEMA}},
    }
    return {**body, **cfg.extra_body}


def _model_ids(listing: Any) -> list[str]:
    data = listing.get("data") if isinstance(listing, dict) else None
    if not isinstance(data, list) or not all(isinstance(m, dict) and isinstance(m.get("id"), str) for m in data):
        raise ProbeError('GET /models returned an unexpected shape (expected {"data": [{"id": "..."}, ...]})')
    return [m["id"] for m in data]


def _chat_content(reply: Any) -> tuple[str, str]:
    """Return (choices[0].message.content, finish-reason note) or raise ProbeError."""
    choices = reply.get("choices") if isinstance(reply, dict) else None
    if not isinstance(choices, list) or not choices:
        raise ProbeError("chat response has no choices")
    choice = choices[0] if isinstance(choices[0], dict) else {}
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ProbeError("chat response choices[0] has no message object")
    finish = choice.get("finish_reason")
    note = f" (finish_reason={finish})" if finish not in (None, "stop") else ""
    content = message.get("content")
    if content is None:
        raise ProbeError(f"choices[0].message.content is null{note}")
    if not isinstance(content, str):
        raise ProbeError(f"choices[0].message.content is {type(content).__name__}, not a string")
    return content, note


def _probe_steps(cfg: Config, emit: Callable[[str], None], timeout: float) -> None:
    emit(f"endpoint: {cfg.base_url}")
    emit(f"api key: {'set' if cfg.api_key else 'not set'}")
    emit(f"configured model: {cfg.model}")
    ids = _model_ids(http_json(cfg, "GET", "/models", timeout))
    omitted = f", ... ({len(ids) - MAX_LISTED_IDS} omitted)" if len(ids) > MAX_LISTED_IDS else ""
    emit(f"models listed: {len(ids)} -> {', '.join(ids[:MAX_LISTED_IDS]) or '(none)'}{omitted}")
    if cfg.model not in ids:
        emit("configured model listed: no")
        raise ProbeError(f"configured model {cfg.model!r} is not listed by GET /models")
    emit("configured model listed: yes")
    extra = f"extra body keys: {', '.join(sorted(cfg.extra_body))}" if cfg.extra_body else "extra body: none"
    emit(f"structured call: response_format json_schema (strict), {extra}")
    t0 = time.perf_counter()
    reply = http_json(cfg, "POST", "/chat/completions", timeout, build_chat_body(cfg))
    latency_ms = round((time.perf_counter() - t0) * 1000)
    model_id = reply.get("model") if isinstance(reply, dict) else None
    emit(f"response model id: {model_id if isinstance(model_id, str) else '(absent)'}")
    emit(f"latency_ms: {latency_ms}")
    content, note = _chat_content(reply)
    try:
        parsed = json.loads(content)
    except ValueError as exc:
        raise ProbeError(f"content is not valid JSON ({exc}){note}; first {CONTENT_SNIPPET} chars: "
                         f"{_snippet(content, CONTENT_SNIPPET, cfg.api_key)}") from None
    emit(f"parsed JSON: {json.dumps(parsed, sort_keys=True, separators=(',', ':'))}")
    errors = sorted(jsonschema.Draft202012Validator(PROBE_SCHEMA).iter_errors(parsed),
                    key=lambda e: ([str(p) for p in e.path], e.message))
    if errors:
        emit("schema valid: no")
        raise ProbeError("schema validation failed: " + "; ".join(
            f"{'/'.join(str(p) for p in e.path) or '(root)'}: {e.message}" for e in errors))
    emit("schema valid: yes")
    if parsed["sum"] != EXPECTED_SUM:
        emit("answer correct: no")
        raise ProbeError(f"schema-valid but wrong answer: sum={parsed['sum']}, expected {EXPECTED_SUM}")
    emit("answer correct: yes")


def run_probe(cfg: Config, out: TextIO | None = None, timeout: float = DEFAULT_TIMEOUT) -> int:
    stream = out if out is not None else sys.stdout

    def emit(line: str) -> None:
        stream.write(redact(line, cfg.api_key) + "\n")

    emit("LLM PROBE")
    try:
        _probe_steps(cfg, emit, timeout)
    except ProbeError as exc:
        emit(f"LLM PROBE: FAIL - {exc}")
        return 1
    except Exception as exc:  # last line of defence: a clean, redacted FAIL instead of a traceback
        emit(f"LLM PROBE: FAIL - unexpected error: {type(exc).__name__}: {exc}")
        return 1
    emit("LLM PROBE: PASS")
    return 0


# --------------------------------------------------------------------------- B4.1: --chain
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_N = 10
CHAIN_QUERY = "red box"     # the fixture world's object (agent_fakes), as an operator would name it
REASON_SNIPPET = 300        # the client's whole error text: a 429's message names its limit (per minute, per day)
_PREFIXES = re.compile(r"^(attempt \d+: )?(every endpoint of the chain is cooling or failed: )?")


def _agent():
    """The agent's own client, loop, policy and test fixtures, imported only for --chain: the single-endpoint probe
    keeps needing nothing beyond the standard library and jsonschema."""
    for path in (ROOT / "hive_agent", ROOT / "hive_agent" / "test"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    import agent_fakes
    from hive_agent.agent.loop import AgentLoop
    from hive_agent.llm import client
    from hive_agent.policy import load_policy, policy_path
    from hive_agent.skills import find_object
    return SimpleNamespace(af=agent_fakes, AgentLoop=AgentLoop, lc=client, find_object=find_object,
                           policy=load_policy(policy_path(ROOT)))


def agent_request(agent: Any) -> tuple[list[dict[str, str]], list[dict[str, Any]]]:
    """(messages, tools) of the agent loop's first decision on the fixture world: find_object's goal, its body brief
    and camera tool list, the loop's system_prompt() and observation() serialised as AgentLoop._decide does."""
    af = agent.af
    lim = af.limits()
    caps = {"camera", "depth", "drive"}
    tool_list = af.tool_list(lim)
    goal = f"find the {CHAIN_QUERY} and stop facing it, {lim.stop_m_default:g} m from it"   # find_object.run_agent
    body = agent.find_object._body_brief(SimpleNamespace(body=SimpleNamespace(primitives=("behavior",))), af.CFG,
                                         lim, caps)
    loop = agent.AgentLoop(goal=goal, query=CHAIN_QUERY, tools=tool_list, runtime=None, verifier=None, limits=lim,
                           body=body)
    loop.t0 = loop.clock()
    messages = [{"role": "system", "content": loop.system_prompt()},
                {"role": "user", "content": json.dumps(loop.observation(af.snapshot(), 1), sort_keys=True,
                                                       default=str)}]
    return messages, tool_list


def _rank(values: list[float], q: float) -> str:
    """Nearest-rank percentile, '-' with no values."""
    if not values:
        return "-"
    ordered = sorted(values)
    return f"{ordered[max(math.ceil(q * len(ordered)) - 1, 0)]:.0f}"


def _cached(usage: Any) -> Any:
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), (int, float)):
        return details["cached_tokens"]
    return usage.get("cached_tokens") if isinstance(usage, dict) else None


def _models_line(endpoint: Any, timeout: float) -> str:
    try:
        ids = _model_ids(http_json(Config(endpoint.base_url, endpoint.model, endpoint.api_key), "GET", "/models",
                                   timeout))
    except ProbeError as exc:
        return f"GET /models: failed: {exc}"
    omitted = f", ... ({len(ids) - MAX_LISTED_IDS} omitted)" if len(ids) > MAX_LISTED_IDS else ""
    listed = "yes" if endpoint.model in ids else "no"
    return (f"GET /models: {len(ids)} ids: {', '.join(ids[:MAX_LISTED_IDS]) or '(none)'}{omitted} "
            f"(model listed: {listed})")


def measure_endpoint(agent: Any, endpoint: Any, wait_max_s: float, messages: list, tools: list, n: int,
                     timeout: float) -> tuple[int, str]:
    """(valid replies, the row) of n calls to one endpoint. Each call gets a chain of this endpoint alone and fresh
    (a cooldown from one call does not skip the next), with the agent's 429 wait (agent.llm_wait_max_s)."""
    lc = agent.lc
    calls = [lc.LlmClient(lc.LlmChain((endpoint,), wait_max_s), timeout_s=timeout).call_tools(messages, tools, 1)
             for _ in range(n)]
    replied = [c for c in calls if c.latency_ms is not None]
    valid = sum(c.ok for c in calls)
    errors = [c for c in calls if c.latency_ms is None]
    usages = [c.usage for c in replied if isinstance(c.usage, dict)]

    def p50(key: Callable[[dict], Any]) -> str:
        return _rank([v for v in (key(u) for u in usages) if isinstance(v, (int, float))], 0.5)

    reasons = sorted({_PREFIXES.sub("", c.errors[-1])[:REASON_SNIPPET] for c in calls if not c.ok and c.errors})
    shown = f" ({reasons[0]}{f'; +{len(reasons) - 1} other' if len(reasons) > 1 else ''})" if reasons else ""
    latencies = [c.latency_ms for c in replied]
    return valid, (f"{endpoint.name:<8} {valid}/{n} valid  latency p50 {_rank(latencies, 0.5)} ms p90 "
                   f"{_rank(latencies, 0.9)} ms  tokens p50 prompt {p50(lambda u: u.get('prompt_tokens'))} "
                   f"completion {p50(lambda u: u.get('completion_tokens'))} cached {p50(_cached)}  "
                   f"invalid {len(replied) - valid}  errors {len(errors)}{shown}")


def run_chain_probe(environ: Mapping[str, str], env_file: Path | None, n: int, timeout: float,
                    out: TextIO | None = None) -> int:
    stream = out if out is not None else sys.stdout
    secrets: list[str] = []

    def emit(line: str) -> None:
        for secret in secrets:
            line = redact(line, secret)
        stream.write(line + "\n")

    emit("LLM CHAIN PROBE")
    try:
        agent = _agent()
        lc = agent.lc
        try:
            chain = lc.load_config(environ, env_file, wait_max_s=agent.policy.value("agent.llm_wait_max_s"))
        except lc.LlmError as exc:
            emit(f"LLM CHAIN PROBE: FAIL - {exc}")
            return 1
        if chain is None:
            emit(f"LLM CHAIN PROBE: FAIL - no endpoint configured ({lc.ENDPOINTS_VAR}, or {BASE_VAR} and {MODEL_VAR})")
            return 1
        secrets.extend(e.api_key for e in chain.endpoints if e.api_key)
        messages, tools = agent_request(agent)
        emit(f"chain: {chain.describe()}")
        emit(f"each endpoint: GET /models, then {n} tool calls of the agent loop's first decision (prompt "
             f"{sum(len(m['content']) for m in messages)} chars, {len(tools)} camera tools: "
             f"{', '.join(t['name'] for t in tools)}), one reply per call, no repair, {timeout:g} s per call, "
             f"429 waits up to {chain.wait_max_s:g} s")
        short = []
        rows = []
        for endpoint in chain.endpoints:
            emit(f"{endpoint.name}: {_models_line(endpoint, timeout)}")
            valid, row = measure_endpoint(agent, endpoint, chain.wait_max_s, messages, tools, n, timeout)
            rows.append(row)
            if valid < n:
                short.append(f"{endpoint.name} ({valid}/{n})")
        for row in rows:
            emit(row)
    except Exception as exc:  # last line of defence: a clean, redacted FAIL instead of a traceback
        emit(f"LLM CHAIN PROBE: FAIL - unexpected error: {type(exc).__name__}: {exc}")
        return 1
    if short:
        emit(f"LLM CHAIN PROBE: FAIL - not every reply valid: {', '.join(short)}")
        return 1
    emit("LLM CHAIN PROBE: PASS")
    return 0


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm_probe.py", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--env-file", type=Path, help=f"dotenv file (default: {DEFAULT_ENV_FILE}, if present)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="per-request timeout, seconds")
    parser.add_argument("--chain", action="store_true", help="measure every endpoint of the agent's chain (B4.1)")
    parser.add_argument("--n", type=int, help=f"--chain: tool calls per endpoint (default {DEFAULT_N})")
    try:
        args = parser.parse_args(argv)
        if not (math.isfinite(args.timeout) and args.timeout > 0):
            parser.error("--timeout must be a positive number of seconds")
        if args.env_file is not None and not args.env_file.is_file():
            parser.error(f"--env-file {args.env_file} is not a file")
        if args.n is not None and (not args.chain or args.n < 1):
            parser.error("--n is a positive number of calls and goes with --chain")
    except SystemExit as exc:  # argparse exits 2 on usage errors, 0 on --help
        return exc.code if isinstance(exc.code, int) else 2
    env_file = args.env_file if args.env_file is not None else (DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.is_file() else None)
    if args.chain:
        return run_chain_probe(os.environ if environ is None else environ, env_file, args.n or DEFAULT_N,
                               args.timeout)
    try:
        cfg = load_config(os.environ if environ is None else environ, env_file)
    except ProbeError as exc:
        print(f"LLM PROBE\nLLM PROBE: FAIL - {exc}")
        return 1
    return run_probe(cfg, timeout=args.timeout)


if __name__ == "__main__":
    sys.exit(main())

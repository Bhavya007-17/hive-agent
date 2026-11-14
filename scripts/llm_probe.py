#!/usr/bin/env python3
"""Prove the configured agent LLM endpoint is usable for JSON-schema-constrained chat calls.

Config: HIVE_AGENT_LLM_BASE_URL, HIVE_AGENT_LLM_MODEL (both required, no defaults),
HIVE_AGENT_LLM_API_KEY (optional), HIVE_AGENT_LLM_EXTRA_BODY (optional JSON object), read from
the process environment first, then from <repo root>/.env or --env-file.

Steps (stop at the first failure): GET {base}/models must list the configured model; one
POST {base}/chat/completions with response_format json_schema (strict) must return content that
parses with json.loads as-is, validates against PROBE_SCHEMA, and has the correct sum.
Exit 0 = PASS, 1 = FAIL, 2 = usage error. The API key is never printed.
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


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="llm_probe.py", description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--env-file", type=Path, help=f"dotenv file (default: {DEFAULT_ENV_FILE}, if present)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help="per-request timeout, seconds")
    try:
        args = parser.parse_args(argv)
        if not (math.isfinite(args.timeout) and args.timeout > 0):
            parser.error("--timeout must be a positive number of seconds")
        if args.env_file is not None and not args.env_file.is_file():
            parser.error(f"--env-file {args.env_file} is not a file")
    except SystemExit as exc:  # argparse exits 2 on usage errors, 0 on --help
        return exc.code if isinstance(exc.code, int) else 2
    env_file = args.env_file if args.env_file is not None else (DEFAULT_ENV_FILE if DEFAULT_ENV_FILE.is_file() else None)
    try:
        cfg = load_config(os.environ if environ is None else environ, env_file)
    except ProbeError as exc:
        print(f"LLM PROBE\nLLM PROBE: FAIL - {exc}")
        return 1
    return run_probe(cfg, timeout=args.timeout)


if __name__ == "__main__":
    sys.exit(main())

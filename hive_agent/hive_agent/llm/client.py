"""The agent's LLM client: provider-neutral (an OpenAI-compatible /chat/completions endpoint), two bounded uses.

    choose(options, context, fallback_id) -> Choice{option_id, rationale, source: llm | fallback, ...}
    call_tools(messages, tools) -> ToolCall{name, args, source: llm | invalid | unconfigured, ...}  (B4, see there)

The options are generated and validated by our code; the model only picks one. Its answer is constrained by a JSON
schema whose option_id is an enum of exactly those ids, then validated with pydantic (unknown keys refused). One
repair attempt (the validation error is sent back), then the deterministic fallback the caller names. A transport
error, a missing configuration or a second invalid answer all end in the fallback, labelled `fallback`, never as
an LLM choice. B4: an HTTP 429 that names its wait (Retry-After, or "try again in 7.66s" in its message) is waited
out and sent again within the call's time, at most RATE_WAITS_MAX times; it spends no attempt. Logged per call: model id (as the endpoint reports it), sha256 of the request messages, latency,
token counts. The API key is sent only in the Authorization header and redacted from every logged text.

Config (process environment first, then <repo>/.env): HIVE_AGENT_LLM_BASE_URL, HIVE_AGENT_LLM_MODEL (both needed,
else the client is not configured and every choice is the fallback), HIVE_AGENT_LLM_API_KEY (optional),
HIVE_AGENT_LLM_EXTRA_BODY (optional JSON object merged into each request; it may not set the fields we own)."""
import hashlib
import http.client
import json
import math
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError, create_model

BASE_VAR, MODEL_VAR = "HIVE_AGENT_LLM_BASE_URL", "HIVE_AGENT_LLM_MODEL"
KEY_VAR, EXTRA_VAR = "HIVE_AGENT_LLM_API_KEY", "HIVE_AGENT_LLM_EXTRA_BODY"
OWNED_KEYS = ("model", "messages", "response_format", "stream", "tools", "tool_choice", "parallel_tool_calls")
BEARER_TOKEN = re.compile(r"[A-Za-z0-9\-._~+/]+=*")
DEFAULT_TIMEOUT_S = 30.0
MAX_TOKENS = 300
PROMPT_VERSION = "hive-agent-choose-v1"
SYSTEM_PROMPT = (
    "You are the recovery chooser of a robot agent. The agent's code generated a closed list of options after a "
    "failure and validated each one. Pick exactly one option_id from that list and give a short rationale based on "
    "the context. You do not invent options, commands, topics, limits or objects, and you do not declare success. "
    "Reply with one JSON object and nothing else."
)
EXPLORE_PROMPT = (
    "You are the exploration chooser of a robot agent that maps an area. The agent's code found frontier candidates "
    "on the current map, validated each one (inside the area, clear of obstacles, a planned path) and measured it: "
    "est_gain is the unknown area cells its lidar can reach from there, path_len_m the planned path. Pick exactly one "
    "option_id from that list and give a short rationale from the context (coverage, elapsed time and budget, "
    "earlier failures, the body's limits). You do not invent options, poses, commands, topics or limits, and you do "
    "not declare the map complete: the agent's coverage check decides that. Reply with one JSON object and nothing "
    "else."
)
COMMAND_PROMPT = (
    "You are the command chooser of a robot's operator console. An operator typed a request in plain words. The "
    "agent's code built a closed list of options from the robot's fleet report and its taught data; each option is "
    "one or two skill goals, and its description says whether it is ready. Pick exactly one option_id from that list: "
    "the option that does what the request asks, or none when no option does it (the robot lacks the body for it, or "
    "the console has no such option). 'it' in the request means context.last_label_found when that is set. An option "
    "that is not ready may still be the right pick: the console reports why it cannot run. You do not invent options, "
    "skills, labels, areas, commands or limits, and you do not declare success: the robot's own check of a fresh "
    "image decides that. Reply with one JSON object and nothing else."
)
PROMPTS = {"choose": (PROMPT_VERSION, SYSTEM_PROMPT), "explore": ("hive-agent-explore-v1", EXPLORE_PROMPT),
           "command": ("hive-agent-command-v1", COMMAND_PROMPT)}


class LlmError(Exception):
    """A configuration or transport problem (its text never holds the key)."""


class RateLimited(LlmError):
    """HTTP 429. retry_after_s: the wait the endpoint named (Retry-After or its message), None when it named none."""

    def __init__(self, message, retry_after_s=None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


RATE_WAITS_MAX = 4      # B4: 429 waits per call (Groq's free tier: 8000 tokens per minute, ~2.3k per agent decision)
RATE_WAIT_MIN_S = 1.0   # a 429 that asks for no wait is still not sent again at once
_TRY_AGAIN = re.compile(r"try again in (?:(\d+)m)?(\d+(?:\.\d+)?)(ms|s)\b")


def retry_after_s(headers, text):
    """Seconds a 429 asks to wait: its Retry-After header (delta seconds), else "try again in [1m]2.5s|450ms" in
    its body; None when it names none."""
    value = headers.get("Retry-After") if headers is not None else None
    if value is not None:
        try:
            return max(0.0, float(value))
        except ValueError:
            pass   # an HTTP date: the message may still name the wait
    m = _TRY_AGAIN.search(text or "")
    if m is None:
        return None
    amount = float(m.group(2))
    return int(m.group(1) or 0) * 60 + (amount / 1000 if m.group(3) == "ms" else amount)


@dataclass(frozen=True)
class LlmConfig:
    base_url: str
    model: str
    api_key: str = ""
    extra_body: dict = field(default_factory=dict)


class Option(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    option_id: StrictStr = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    description: StrictStr = Field(min_length=1, max_length=300)


@dataclass(frozen=True)
class Choice:
    option_id: str
    rationale: str
    source: str  # llm | fallback
    attempts: int
    model: object = None
    prompt_sha256: object = None
    latency_ms: object = None
    usage: object = None
    errors: tuple = ()

    def as_dict(self):
        return {"option_id": self.option_id, "rationale": self.rationale, "source": self.source,
                "attempts": self.attempts, "model": self.model, "prompt_sha256": self.prompt_sha256,
                "latency_ms": self.latency_ms, "usage": self.usage, "errors": list(self.errors)}


def redact(text, secret):
    return text.replace(secret, "***") if secret else text


# ------------------------------------------------------------------ config


def parse_env_file(path):
    values = {}
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, value = line.partition("=")
        if not sep or not name.strip():
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        values[name.strip()] = value
    return values


def load_config(environ, env_file):
    """LlmConfig, or None when the base URL or the model is not set. LlmError for a malformed setting."""
    file_values = parse_env_file(env_file) if env_file is not None and Path(env_file).is_file() else {}

    def get(name):
        return (environ[name] if name in environ else file_values.get(name, "")).strip()

    base_url, model, key, extra_raw = get(BASE_VAR), get(MODEL_VAR), get(KEY_VAR), get(EXTRA_VAR)
    if not base_url or not model:
        return None
    try:
        parts = urllib.parse.urlsplit(base_url)
    except ValueError:
        raise LlmError(f"{BASE_VAR} is not a valid URL") from None
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise LlmError(f"{BASE_VAR} must be an http(s) URL with a host")
    if "@" in parts.netloc:
        raise LlmError(f"{BASE_VAR} must not embed credentials; use {KEY_VAR}")
    if key and not BEARER_TOKEN.fullmatch(key):
        raise LlmError(f"{KEY_VAR} contains characters not allowed in a bearer token")
    extra = {}
    if extra_raw:
        try:
            extra = json.loads(extra_raw)
        except ValueError:
            raise LlmError(f"{EXTRA_VAR} is not valid JSON") from None
        if not isinstance(extra, dict):
            raise LlmError(f"{EXTRA_VAR} must be a JSON object")
        clash = sorted(set(extra) & set(OWNED_KEYS))
        if clash:
            raise LlmError(f"{EXTRA_VAR} must not set {', '.join(clash)}")
    return LlmConfig(base_url, model, key, extra)


# ------------------------------------------------------------------ transport


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D401 - 3xx would forward the key
        return None


def http_json(cfg, path, payload, timeout):
    """POST payload to base_url + path; the parsed JSON body. LlmError (key redacted) on any failure."""
    headers = {"Accept": "application/json", "Content-Type": "application/json", "User-Agent": "hive-agent"}
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    request = urllib.request.Request(cfg.base_url.rstrip("/") + path, data=json.dumps(payload).encode("utf-8"),
                                     headers=headers, method="POST")
    try:
        with urllib.request.build_opener(_NoRedirect).open(request, timeout=timeout) as resp:
            status, raw, resp_headers = resp.status, resp.read(), resp.headers
    except urllib.error.HTTPError as exc:
        status, resp_headers = exc.code, exc.headers
        try:
            raw = exc.read()
        except (OSError, http.client.HTTPException):
            raw = b""
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError) as exc:
        reason = getattr(exc, "reason", exc)
        raise LlmError(redact(f"POST {path}: {type(exc).__name__}: {reason}", cfg.api_key)) from None
    text = raw.decode("utf-8", errors="replace")
    if status == 429:
        raise RateLimited(redact(f"POST {path} returned HTTP 429: {text[:200]}", cfg.api_key),
                          retry_after_s(resp_headers, text))
    if status != 200:
        raise LlmError(redact(f"POST {path} returned HTTP {status}: {text[:200]}", cfg.api_key))
    try:
        return json.loads(text)
    except ValueError:
        raise LlmError(redact(f"POST {path} returned a non-JSON body: {text[:200]}", cfg.api_key)) from None


# ------------------------------------------------------------------ choose


def _answer_model(ids):
    return create_model("Answer", __config__=ConfigDict(extra="forbid"),
                        option_id=(Literal[tuple(ids)], ...), rationale=(StrictStr, Field(min_length=1, max_length=400)))


def _schema(ids):
    return {"type": "object", "additionalProperties": False, "required": ["option_id", "rationale"],
            "properties": {"option_id": {"type": "string", "enum": list(ids)},
                           "rationale": {"type": "string", "maxLength": 400}}}


def _content(reply):
    choices = reply.get("choices") if isinstance(reply, dict) else None
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
        else None
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str):
        raise ValueError("the reply has no choices[0].message.content string")
    return content


class LlmClient:
    def __init__(self, config, *, transport=http_json, timeout_s=DEFAULT_TIMEOUT_S, log=None, clock=time.monotonic,
                 sleep=time.sleep):
        """timeout_s bounds one choice: its repair attempt gets only the time the first attempt left."""
        self.config = config
        self._transport = transport
        self._timeout = timeout_s
        self._log = log or (lambda record: None)
        self._clock = clock
        self._sleep = sleep

    def _send(self, body, deadline, note):
        """The endpoint's reply to body. A 429 naming its wait is waited out (at least RATE_WAIT_MIN_S) and sent
        again while the deadline leaves room, at most RATE_WAITS_MAX times, note(text) logging each wait; any other
        LlmError, a 429 naming no wait or a wait past the deadline raises."""
        waits = 0
        while True:
            try:
                return self._transport(self.config, "/chat/completions", body, deadline - self._clock())
            except RateLimited as exc:
                if exc.retry_after_s is None or waits >= RATE_WAITS_MAX:
                    raise
                wait = max(exc.retry_after_s, RATE_WAIT_MIN_S)
                if self._clock() + wait + RATE_WAIT_MIN_S >= deadline:
                    raise
                waits += 1
                note(f"rate limited; waiting {wait:.2f} s as the endpoint asked ({waits} of {RATE_WAITS_MAX}): "
                     f"{exc}")
                self._sleep(wait)

    @property
    def configured(self):
        return self.config is not None

    def choose(self, options, context, *, fallback_id, prompt="choose"):
        """The Choice among options (Option list, distinct ids). fallback_id: the option taken when the model gives
        no valid answer. prompt: a PROMPTS key (choose: failure recovery; explore: map_area's next frontier;
        command: the operator console's request, A13)."""
        if prompt not in PROMPTS:
            raise ValueError(f"prompt {prompt!r} is not one of {sorted(PROMPTS)}")
        version, system = PROMPTS[prompt]
        options = [o if isinstance(o, Option) else Option.model_validate(o) for o in options]
        ids = [o.option_id for o in options]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"options must be distinct and non-empty, got {ids}")
        if fallback_id not in ids:
            raise ValueError(f"fallback {fallback_id!r} is not one of the options {ids}")
        if self.config is None:
            return self._fallback(fallback_id, 0, [f"LLM not configured ({BASE_VAR} / {MODEL_VAR} empty): "
                                                   f"deterministic fallback"], None, None, None, None)
        secret = self.config.api_key
        answer_model = _answer_model(ids)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps({"context": context,
                                                            "options": [o.model_dump() for o in options]},
                                                           sort_keys=True, default=str)}]
        prompt_sha = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
        errors, model_id, usage, latency = [], None, None, None
        deadline = self._clock() + self._timeout
        for attempt in (1, 2):
            remaining = deadline - self._clock()
            if remaining <= 0:
                errors.append(f"the choice's {self._timeout:g} s ran out before attempt {attempt}")
                return self._fallback(fallback_id, attempt - 1, errors, model_id, prompt_sha, latency, usage)
            body = {"model": self.config.model, "temperature": 0, "max_tokens": MAX_TOKENS, "stream": False,
                    "messages": messages,
                    "response_format": {"type": "json_schema",
                                        "json_schema": {"name": "hive_agent_choice", "strict": True,
                                                        "schema": _schema(ids)}},
                    **self.config.extra_body}
            started = time.perf_counter()
            try:
                reply = self._send(body, deadline, lambda text: self._record(
                    version, attempt, prompt_sha, None, None, None, None, redact(f"attempt {attempt}: {text}", secret)))
            except LlmError as exc:
                errors.append(redact(str(exc), secret))
                self._record(version, attempt, prompt_sha, None, None,
                             round((time.perf_counter() - started) * 1000, 1), None, errors[-1])
                return self._fallback(fallback_id, attempt, errors, model_id, prompt_sha, latency, usage)
            latency = round((time.perf_counter() - started) * 1000, 1)
            model_id = reply.get("model") if isinstance(reply, dict) else None
            usage = reply.get("usage") if isinstance(reply, dict) else None
            content = None
            try:
                content = _content(reply)
                parsed = answer_model.model_validate(json.loads(content))
            except (ValueError, ValidationError) as exc:
                text = redact(f"attempt {attempt}: invalid answer {str(content)[:200]!r}: "
                              f"{' '.join(str(exc).split())[:300]}", secret)
                errors.append(text)
                self._record(version, attempt, prompt_sha, model_id, usage, latency, None, text)
                messages = messages + [{"role": "assistant", "content": str(content)[:1000]},
                                       {"role": "user", "content": f"Your reply was invalid: {text}. Reply again with "
                                                                   f"one JSON object: option_id one of {ids}, and a "
                                                                   f"rationale."}]
                continue
            self._record(version, attempt, prompt_sha, model_id, usage, latency, parsed.option_id, None)
            return Choice(parsed.option_id, redact(parsed.rationale, secret), "llm", attempt, model_id, prompt_sha,
                          latency, usage, tuple(errors))
        return self._fallback(fallback_id, 2, errors, model_id, prompt_sha, latency, usage)

    def _record(self, version, attempt, prompt_sha, model_id, usage, latency, option_id, error):
        self._log({"kind": "llm_call", "prompt_version": version, "attempt": attempt,
                   "endpoint_model": self.config.model if self.config else None, "model": model_id,
                   "prompt_sha256": prompt_sha, "latency_ms": latency, "usage": usage, "option_id": option_id,
                   "error": error})

    def _fallback(self, fallback_id, attempts, errors, model_id, prompt_sha, latency, usage):
        return Choice(fallback_id, f"deterministic fallback ({errors[-1] if errors else 'no valid answer'})"[:400],
                      "fallback", attempts, model_id, prompt_sha, latency, usage, tuple(errors))

    # -------------------------------------------------------------- call_tools (B4)
    def call_tools(self, messages, tools, attempts=2):
        """One tool call of the model (B4: the agent loop): OpenAI-compatible tool calling, temperature 0, exactly one
        call of one of `tools` ({name, description, parameters: a JSON object schema}), its arguments validated
        against that tool's schema (tool_schema_problem). One repair (the validation error is sent back), then
        ToolCall(source invalid). The caller decides what an invalid reply means (the loop: two invalid replies, then
        the deterministic policy, labelled fallback). No configuration: ToolCall(source unconfigured), no request.
        attempts: replies asked for in all (the first and its repairs; the loop passes agent.invalid_replies).
        timeout_s bounds the call: the repair attempt gets only the time the first attempt left."""
        tools = [_checked_tool(t) for t in tools]
        names = [t["name"] for t in tools]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"tools must be distinct and non-empty, got {names}")
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty list of chat messages")
        if self.config is None:
            return ToolCall(None, None, "unconfigured", 0,
                            errors=(f"LLM not configured ({BASE_VAR} / {MODEL_VAR} empty)",))
        secret = self.config.api_key
        by_name = {t["name"]: t for t in tools}
        wire_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                        "parameters": t["parameters"]}} for t in tools]
        prompt_sha = hashlib.sha256(json.dumps({"messages": messages, "tools": wire_tools},
                                               sort_keys=True).encode("utf-8")).hexdigest()
        errors, model_id, usage, latency = [], None, None, None
        deadline = self._clock() + self._timeout
        if not isinstance(attempts, int) or attempts < 1:
            raise ValueError(f"attempts must be a positive int, got {attempts!r}")
        for attempt in range(1, attempts + 1):
            remaining = deadline - self._clock()
            if remaining <= 0:
                errors.append(f"the call's {self._timeout:g} s ran out before attempt {attempt}")
                break
            body = {"model": self.config.model, "temperature": 0, "max_tokens": TOOL_MAX_TOKENS, "stream": False,
                    "messages": messages, "tools": wire_tools, "tool_choice": "required",
                    "parallel_tool_calls": False, **self.config.extra_body}
            started = time.perf_counter()
            try:
                reply = self._send(body, deadline, lambda text: self._record_tool(
                    attempt, prompt_sha, None, None, None, None, redact(f"attempt {attempt}: {text}", secret)))
            except LlmError as exc:
                errors.append(redact(f"attempt {attempt}: {exc}", secret))
                self._record_tool(attempt, prompt_sha, None, None,
                                  round((time.perf_counter() - started) * 1000, 1), None, errors[-1])
                continue
            latency = round((time.perf_counter() - started) * 1000, 1)
            model_id = reply.get("model") if isinstance(reply, dict) else None
            usage = reply.get("usage") if isinstance(reply, dict) else None
            shown = None
            try:
                name, args, shown = _one_tool_call(reply)
                tool = by_name.get(name)
                if tool is None:
                    raise ValueError(f"{name!r} is not one of the tools {names}")
                problem = tool_schema_problem(tool["parameters"], args)
                if problem:
                    raise ValueError(f"{name} arguments: {problem}")
            except ValueError as exc:
                text = redact(f"attempt {attempt}: invalid reply: {' '.join(str(exc).split())[:300]}", secret)
                errors.append(text)
                self._record_tool(attempt, prompt_sha, model_id, usage, latency, None, text)
                messages = messages + [{"role": "assistant", "content": redact(shown or "(no tool call)", secret)},
                                       {"role": "user", "content": f"Your reply was invalid: {text}. Call exactly one "
                                                                   f"of the tools {names} with arguments that match "
                                                                   f"its schema."}]
                continue
            self._record_tool(attempt, prompt_sha, model_id, usage, latency, name, None)
            return ToolCall(name, args, "llm", attempt, model_id, prompt_sha, latency, usage, tuple(errors))
        return ToolCall(None, None, "invalid", attempts, model_id, prompt_sha, latency, usage, tuple(errors))

    def _record_tool(self, attempt, prompt_sha, model_id, usage, latency, tool, error):
        self._log({"kind": "llm_call", "prompt_version": TOOLS_PROMPT_VERSION, "attempt": attempt,
                   "endpoint_model": self.config.model if self.config else None, "model": model_id,
                   "prompt_sha256": prompt_sha, "latency_ms": latency, "usage": usage, "tool": tool,
                   "error": error})


# ------------------------------------------------------------------ tool calling (B4)

TOOLS_PROMPT_VERSION = "hive-agent-tools-v1"
TOOL_MAX_TOKENS = 2000   # a reasoning model (gpt-oss) spends completion tokens on reasoning before its one call
TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")
_JSON_TYPES = {"number": (int, float), "integer": (int,), "string": (str,), "boolean": (bool,)}


@dataclass(frozen=True)
class ToolCall:
    """One tool call of the model: name and args (validated against the tool's schema) when source is llm; None
    when the reply was invalid twice (invalid) or no model is configured (unconfigured)."""

    name: object
    args: object
    source: str  # llm | invalid | unconfigured
    attempts: int
    model: object = None
    prompt_sha256: object = None
    latency_ms: object = None
    usage: object = None
    errors: tuple = ()

    @property
    def ok(self):
        return self.source == "llm"

    def as_dict(self):
        return {"name": self.name, "args": self.args, "source": self.source, "attempts": self.attempts,
                "model": self.model, "prompt_sha256": self.prompt_sha256, "latency_ms": self.latency_ms,
                "usage": self.usage, "errors": list(self.errors)}


def _checked_tool(tool):
    """A tool definition {name, description, parameters} as call_tools sends it; ValueError for a malformed one."""
    if not isinstance(tool, dict) or set(tool) != {"name", "description", "parameters"}:
        raise ValueError(f"a tool is exactly {{name, description, parameters}}, got {tool!r}"[:200])
    if not isinstance(tool["name"], str) or not TOOL_NAME.fullmatch(tool["name"]):
        raise ValueError(f"tool name {tool['name']!r} does not match {TOOL_NAME.pattern}")
    if not isinstance(tool["description"], str) or not tool["description"].strip():
        raise ValueError(f"tool {tool['name']} needs a description")
    params = tool["parameters"]
    if not isinstance(params, dict) or params.get("type") != "object" or params.get("additionalProperties") is not False \
            or not isinstance(params.get("properties"), dict):
        raise ValueError(f"tool {tool['name']}: parameters must be an object schema with properties and "
                         f"additionalProperties false")
    return tool


def tool_schema_problem(schema, args):
    """None when args satisfy schema (the subset the agent's tools use: an object with typed properties, required,
    additionalProperties false; number / integer minimum / maximum, string minLength / maxLength / enum), else the
    problem. A bool is never a number; a number must be finite."""
    if not isinstance(args, dict):
        return f"arguments must be a JSON object, got {type(args).__name__}"
    props = schema.get("properties", {})
    extra = sorted(set(args) - set(props))
    if extra:
        return f"unknown argument {extra[0]!r} (arguments are {sorted(props) or 'none'})"
    missing = [name for name in schema.get("required", ()) if name not in args]
    if missing:
        return f"missing argument {missing[0]!r}"
    for name, value in args.items():
        spec = props[name]
        kind = spec.get("type")
        types = _JSON_TYPES.get(kind)
        if types is None:
            return f"{name}: schema type {kind!r} is not supported"
        if (isinstance(value, bool) and kind != "boolean") or not isinstance(value, types):
            return f"{name} must be a {kind}, got {value!r}"[:160]
        if kind in ("number", "integer"):
            if not math.isfinite(value):
                return f"{name} must be finite, got {value!r}"
            if "minimum" in spec and value < spec["minimum"]:
                return f"{name} {value!r} is below its minimum {spec['minimum']}"
            if "maximum" in spec and value > spec["maximum"]:
                return f"{name} {value!r} is above its maximum {spec['maximum']}"
        if kind == "string":
            if len(value) < spec.get("minLength", 0):
                return f"{name} must hold at least {spec['minLength']} characters"
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                return f"{name} holds more than {spec['maxLength']} characters"
            if "enum" in spec and value not in spec["enum"]:
                return f"{name} {value!r} is not one of {spec['enum']}"[:160]
    return None


def _one_tool_call(reply):
    """(name, args, shown text) of the reply's one tool call; ValueError for none, several, or unparsable args."""
    choices = reply.get("choices") if isinstance(reply, dict) else None
    message = choices[0].get("message") if isinstance(choices, list) and choices and isinstance(choices[0], dict) \
        else None
    if not isinstance(message, dict):
        raise ValueError("the reply has no choices[0].message")
    calls = message.get("tool_calls") or []
    if not isinstance(calls, list) or not calls:
        content = message.get("content")
        raise ValueError(f"no tool call (text {str(content)[:160]!r}): one tool per reply")
    if len(calls) != 1:
        raise ValueError(f"{len(calls)} tool calls: exactly one tool per reply")
    function = calls[0].get("function") if isinstance(calls[0], dict) else None
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        raise ValueError("the tool call has no function name")
    raw = function.get("arguments")
    shown = f"called {function['name']} with {str(raw)[:300]}"
    if isinstance(raw, dict):
        args = raw
    elif raw is None or (isinstance(raw, str) and not raw.strip()):
        args = {}
    elif isinstance(raw, str):
        try:
            args = json.loads(raw)
        except ValueError:
            raise ValueError(f"{function['name']} arguments are not JSON: {raw[:160]!r}") from None
    else:
        raise ValueError(f"{function['name']} arguments are a {type(raw).__name__}, not a JSON object")
    return function["name"], args, shown

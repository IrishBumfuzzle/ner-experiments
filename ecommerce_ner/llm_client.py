"""Provider-agnostic LLM client for the Judge / synthetic-data stages.

Everything that talks to an LLM goes through the small :class:`LLMClient`
protocol, so the provider (local llama.cpp, vLLM, OpenAI, OpenRouter, ...) is a
configuration choice, not a code change:

``OpenAICompatibleClient``
    POSTs to an OpenAI-compatible ``/v1/chat/completions`` endpoint with the
    stdlib (``urllib``), JSON-schema constrained output, retry with exponential
    backoff, and cumulative token/cost accounting (:class:`LLMUsage`). Defaults
    follow the local llama.cpp convention used by ``scripts/llm_gold/annotate.py``
    (``cache_prompt``, ``chat_template_kwargs.enable_thinking=False``).

``MockLLMClient``
    Wraps a Python callable ``responder(messages, schema) -> dict | str``; used
    by the tests so nothing ever touches the network.

    client = OpenAICompatibleClient.from_env()          # LLM_BASE_URL / LLM_MODEL / LLM_API_KEY
    data = client.chat_json(messages, schema=SCHEMA, max_tokens=512)
    print(client.usage.to_dict())                       # tokens, requests, cost_usd
"""

import http.client
import json
import logging
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Union, runtime_checkable

logger = logging.getLogger(__name__)

Message = Dict[str, str]
JSONSchema = Dict[str, Any]
#: transport(url, body_bytes, headers, timeout) -> parsed JSON response body
Transport = Callable[[str, bytes, Dict[str, str], float], Dict[str, Any]]

DEFAULT_BASE_URL = "http://127.0.0.1:8090"
DEFAULT_MODEL = "qwen3.6-35b-a3b"
RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when an LLM call fails after all retries (or with a non-retryable error)."""


class _RetryableHTTPError(Exception):
    def __init__(self, code: int, message: str, retry_after: Optional[float] = None):
        super().__init__(f"HTTP {code}: {message}")
        self.code = code
        self.retry_after = retry_after


# --------------------------------------------------------------------------- usage


@dataclass
class LLMUsage:
    """Cumulative usage counters (thread-safe via :meth:`add`).

    Prices are USD per 1k tokens; leave them at 0 for a local server and report
    tokens instead (the plan's budget decision is open).
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    requests: int = 0
    failed_requests: int = 0
    retries: int = 0
    latency_s: float = 0.0
    price_prompt_per_1k: float = 0.0
    price_completion_per_1k: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self) -> float:
        return (self.prompt_tokens * self.price_prompt_per_1k
                + self.completion_tokens * self.price_completion_per_1k) / 1000.0

    def add(self, prompt_tokens: int = 0, completion_tokens: int = 0, cached_prompt_tokens: int = 0,
            requests: int = 0, failed_requests: int = 0, retries: int = 0, latency_s: float = 0.0) -> None:
        with self._lock:
            self.prompt_tokens += int(prompt_tokens or 0)
            self.completion_tokens += int(completion_tokens or 0)
            self.cached_prompt_tokens += int(cached_prompt_tokens or 0)
            self.requests += int(requests)
            self.failed_requests += int(failed_requests)
            self.retries += int(retries)
            self.latency_s += float(latency_s)

    def snapshot(self) -> "LLMUsage":
        with self._lock:
            return LLMUsage(self.prompt_tokens, self.completion_tokens, self.cached_prompt_tokens,
                            self.requests, self.failed_requests, self.retries, self.latency_s,
                            self.price_prompt_per_1k, self.price_completion_per_1k)

    def since(self, earlier: "LLMUsage") -> "LLMUsage":
        """Usage accrued after ``earlier`` (a :meth:`snapshot`); prices carried over."""
        now = self.snapshot()
        return LLMUsage(now.prompt_tokens - earlier.prompt_tokens,
                        now.completion_tokens - earlier.completion_tokens,
                        now.cached_prompt_tokens - earlier.cached_prompt_tokens,
                        now.requests - earlier.requests,
                        now.failed_requests - earlier.failed_requests,
                        now.retries - earlier.retries,
                        now.latency_s - earlier.latency_s,
                        now.price_prompt_per_1k, now.price_completion_per_1k)

    def to_dict(self) -> Dict[str, Any]:
        s = self.snapshot()
        return {
            "prompt_tokens": s.prompt_tokens,
            "completion_tokens": s.completion_tokens,
            "total_tokens": s.total_tokens,
            "cached_prompt_tokens": s.cached_prompt_tokens,
            "requests": s.requests,
            "failed_requests": s.failed_requests,
            "retries": s.retries,
            "latency_s": round(s.latency_s, 3),
            "price_prompt_per_1k": s.price_prompt_per_1k,
            "price_completion_per_1k": s.price_completion_per_1k,
            "cost_usd": round(s.cost_usd, 6),
        }


@dataclass
class LLMResponse:
    """One successful JSON completion."""

    data: Dict[str, Any]
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: Optional[str] = None
    latency_s: float = 0.0
    attempts: int = 1


@runtime_checkable
class LLMClient(Protocol):
    """What the Judge / generator need from an LLM provider."""

    model: str
    usage: LLMUsage

    def complete_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                      max_tokens: int = 1024, temperature: Optional[float] = None,
                      schema_name: str = "response") -> LLMResponse:
        ...

    def chat_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                  max_tokens: int = 1024, temperature: Optional[float] = None,
                  schema_name: str = "response") -> Dict[str, Any]:
        ...


# --------------------------------------------------------------------------- helpers

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_content(content: Union[str, Dict[str, Any], None]) -> Dict[str, Any]:
    """Parse a model's message content into a JSON object.

    Tolerates reasoning blocks (``<think>...</think>``), markdown code fences and
    leading/trailing prose around a top-level object: the first complete JSON
    object is returned and anything after it (prose with braces, a repeated
    object) is ignored. Raises ValueError.
    """
    if isinstance(content, dict):
        return content
    if content is None:
        raise ValueError("empty completion content")
    text = _THINK_RE.sub("", content).strip()
    text = _FENCE_RE.sub("", text).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        data = None
        start = text.find("{")
        while start >= 0:
            try:
                data, _ = decoder.raw_decode(text, start)
                break
            except json.JSONDecodeError:
                start = text.find("{", start + 1)
        if data is None:
            raise ValueError(f"no JSON object in completion: {content[:200]!r}")
    if not isinstance(data, dict):
        raise ValueError(f"completion JSON is not an object: {type(data).__name__}")
    return data


def estimate_tokens(text: str) -> int:
    """Crude ~4 chars/token estimate (used by the mock and when a server omits usage)."""
    return max(1, len(text) // 4) if text else 0


def _urllib_transport(url: str, body: bytes, headers: Dict[str, str], timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:500]
        except Exception:  # pragma: no cover - best effort
            pass
        if e.code in RETRYABLE_HTTP:
            ra = e.headers.get("Retry-After") if e.headers else None
            try:
                retry_after = float(ra) if ra is not None else None
            except ValueError:
                retry_after = None
            raise _RetryableHTTPError(e.code, detail or str(e.reason), retry_after) from e
        raise LLMError(f"HTTP {e.code} from {url}: {detail or e.reason}") from e


def chat_completions_url(base_url: str) -> str:
    """Accepts ``http://host:port``, ``.../v1`` or the full ``.../chat/completions`` URL."""
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


# --------------------------------------------------------------------------- clients


class OpenAICompatibleClient:
    """Stdlib client for any OpenAI-compatible chat-completions endpoint.

    Args:
        base_url: server root, ``.../v1`` or the full completions URL.
        model: model name sent in the request body.
        api_key: bearer token; if None it is read from ``api_key_env`` (may be unset
            for a local server).
        timeout: per-request timeout in seconds.
        retries: extra attempts after the first (network errors, 408/429/5xx,
            unparsable JSON content).
        backoff: base seconds for exponential backoff (``backoff * 2**attempt`` +
            jitter, capped at ``max_backoff``; ``Retry-After`` honoured).
        extra_body: merged into every request body (e.g. ``{"top_p": 0.9}``,
            ``{"seed": 1}``, provider routing options).
        llama_cpp: add the llama.cpp extras (``cache_prompt`` and
            ``chat_template_kwargs.enable_thinking=False``). Turn off for hosted APIs
            that reject unknown fields.
        response_format: ``"json_schema"`` (constrained decoding, default),
            ``"json_object"`` or ``None`` (rely on the prompt + tolerant parsing).
        price_prompt_per_1k / price_completion_per_1k: USD pricing for cost accounting.
        transport: injectable ``(url, body, headers, timeout) -> dict`` (tests).
    """

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        *,
        api_key_env: str = "LLM_API_KEY",
        timeout: float = 300.0,
        retries: int = 3,
        backoff: float = 1.0,
        max_backoff: float = 30.0,
        temperature: float = 0.0,
        extra_body: Optional[Mapping[str, Any]] = None,
        llama_cpp: bool = True,
        response_format: Optional[str] = "json_schema",
        price_prompt_per_1k: float = 0.0,
        price_completion_per_1k: float = 0.0,
        transport: Optional[Transport] = None,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if response_format not in ("json_schema", "json_object", None):
            raise ValueError(f"unknown response_format {response_format!r}")
        self.base_url = base_url
        self.url = chat_completions_url(base_url)
        self.model = model
        self.api_key = api_key if api_key is not None else (os.environ.get(api_key_env) or None)
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.backoff = backoff
        self.max_backoff = max_backoff
        self.temperature = temperature
        self.extra_body = dict(extra_body or {})
        self.llama_cpp = llama_cpp
        self.response_format = response_format
        self.usage = LLMUsage(price_prompt_per_1k=price_prompt_per_1k,
                              price_completion_per_1k=price_completion_per_1k)
        self._transport = transport or _urllib_transport
        self._sleep = sleep

    @classmethod
    def from_env(cls, prefix: str = "LLM_", **overrides: Any) -> "OpenAICompatibleClient":
        """Build from ``{prefix}BASE_URL``, ``MODEL``, ``API_KEY``, ``TIMEOUT``,
        ``RETRIES``, ``PRICE_PROMPT_PER_1K``, ``PRICE_COMPLETION_PER_1K``,
        ``LLAMA_CPP`` (0/1) and ``RESPONSE_FORMAT`` (json_schema|json_object|none).
        Keyword overrides win over the environment."""
        env = os.environ
        kw: Dict[str, Any] = {
            "base_url": env.get(prefix + "BASE_URL", DEFAULT_BASE_URL),
            "model": env.get(prefix + "MODEL", DEFAULT_MODEL),
            "api_key_env": prefix + "API_KEY",
            "timeout": float(env.get(prefix + "TIMEOUT", 300.0)),
            "retries": int(env.get(prefix + "RETRIES", 3)),
            "price_prompt_per_1k": float(env.get(prefix + "PRICE_PROMPT_PER_1K", 0.0)),
            "price_completion_per_1k": float(env.get(prefix + "PRICE_COMPLETION_PER_1K", 0.0)),
            "llama_cpp": env.get(prefix + "LLAMA_CPP", "1").strip().lower() not in ("0", "false", "no"),
        }
        rf = env.get(prefix + "RESPONSE_FORMAT")
        if rf is not None:
            kw["response_format"] = None if rf.strip().lower() in ("", "none") else rf.strip()
        kw.update(overrides)
        return cls(**kw)

    # -- request construction

    def build_body(self, messages: Sequence[Message], schema: Optional[JSONSchema], max_tokens: int,
                   temperature: Optional[float], schema_name: str) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature if temperature is None else temperature,
            "max_tokens": int(max_tokens),
        }
        if self.llama_cpp:
            body["cache_prompt"] = True
            body["chat_template_kwargs"] = {"enable_thinking": False}
        if self.response_format == "json_schema" and schema is not None:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": schema_name, "schema": schema}}
        elif self.response_format in ("json_object", "json_schema"):
            body["response_format"] = {"type": "json_object"}
        body.update(self.extra_body)
        return body

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _delay(self, attempt: int, retry_after: Optional[float]) -> float:
        if retry_after is not None:
            return min(max(retry_after, 0.0), self.max_backoff)
        return min(self.backoff * (2 ** attempt) + random.uniform(0, self.backoff * 0.25), self.max_backoff)

    # -- public API

    def complete_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                      max_tokens: int = 1024, temperature: Optional[float] = None,
                      schema_name: str = "response") -> LLMResponse:
        body = json.dumps(self.build_body(messages, schema, max_tokens, temperature, schema_name),
                          ensure_ascii=False).encode("utf-8")
        headers = self._headers()
        last_err: Optional[str] = None
        for attempt in range(self.retries + 1):
            t0 = time.time()
            retry_after: Optional[float] = None
            try:
                resp = self._transport(self.url, body, headers, self.timeout)
                latency = time.time() - t0
                usage = resp.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens") or 0)
                c_tok = int(usage.get("completion_tokens") or 0)
                cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
                # Tokens are billed even if the content turns out to be unusable.
                self.usage.add(prompt_tokens=p_tok, completion_tokens=c_tok, cached_prompt_tokens=cached,
                               requests=1, latency_s=latency)
                choice = resp["choices"][0]
                content = choice["message"].get("content")
                finish = choice.get("finish_reason")
                data = parse_json_content(content)
                return LLMResponse(data=data, content=content if isinstance(content, str) else json.dumps(content),
                                   model=resp.get("model") or self.model, prompt_tokens=p_tok,
                                   completion_tokens=c_tok, finish_reason=finish, latency_s=latency,
                                   attempts=attempt + 1)
            except LLMError:
                self.usage.add(failed_requests=1)
                raise
            except _RetryableHTTPError as e:
                last_err = str(e)
                retry_after = e.retry_after
                self.usage.add(requests=1, latency_s=time.time() - t0)
            except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError, KeyError,
                    IndexError, TypeError, AttributeError) as e:
                # HTTPException: e.g. IncompleteRead when the server drops the
                # connection mid-body (not an OSError). AttributeError: e.g.
                # ``"message": null``. Both are retried, then wrapped in LLMError.
                last_err = f"{type(e).__name__}: {e}"
            if attempt < self.retries:
                self.usage.add(retries=1)
                delay = self._delay(attempt, retry_after)
                logger.warning("LLM call failed (%s); retry %d/%d in %.1fs", last_err, attempt + 1,
                               self.retries, delay)
                self._sleep(delay)
        self.usage.add(failed_requests=1)
        raise LLMError(f"LLM call failed after {self.retries + 1} attempts: {last_err}")

    def chat_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                  max_tokens: int = 1024, temperature: Optional[float] = None,
                  schema_name: str = "response") -> Dict[str, Any]:
        return self.complete_json(messages, schema, max_tokens=max_tokens, temperature=temperature,
                                  schema_name=schema_name).data

    def __repr__(self) -> str:
        return f"OpenAICompatibleClient(url={self.url!r}, model={self.model!r})"


Responder = Callable[[List[Message], Optional[JSONSchema]], Union[Dict[str, Any], str]]


class MockLLMClient:
    """Offline client: ``responder(messages, schema)`` returns a dict or JSON string.

    Token usage is estimated at ~4 chars/token so cost reporting code paths are
    exercised. A responder that raises makes the call fail with :class:`LLMError`
    (after ``retries`` extra attempts). Every call is recorded in ``calls``.
    """

    def __init__(self, responder: Responder, model: str = "mock-llm", retries: int = 0,
                 price_prompt_per_1k: float = 0.0, price_completion_per_1k: float = 0.0):
        self.responder = responder
        self.model = model
        self.retries = retries
        self.usage = LLMUsage(price_prompt_per_1k=price_prompt_per_1k,
                              price_completion_per_1k=price_completion_per_1k)
        self.calls: List[Dict[str, Any]] = []
        self._lock = threading.Lock()

    def complete_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                      max_tokens: int = 1024, temperature: Optional[float] = None,
                      schema_name: str = "response") -> LLMResponse:
        msgs = [dict(m) for m in messages]
        with self._lock:
            self.calls.append({"messages": msgs, "schema": schema, "max_tokens": max_tokens,
                               "temperature": temperature, "schema_name": schema_name})
        p_tok = sum(estimate_tokens(m.get("content", "")) for m in msgs)
        last_err = None
        for attempt in range(self.retries + 1):
            try:
                out = self.responder(msgs, schema)
                content = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
                data = parse_json_content(out)
                c_tok = estimate_tokens(content)
                self.usage.add(prompt_tokens=p_tok, completion_tokens=c_tok, requests=1)
                return LLMResponse(data=data, content=content, model=self.model, prompt_tokens=p_tok,
                                   completion_tokens=c_tok, finish_reason="stop", attempts=attempt + 1)
            except Exception as e:  # noqa: BLE001 - mock surfaces any responder failure as LLMError
                last_err = f"{type(e).__name__}: {e}"
                self.usage.add(requests=1, prompt_tokens=p_tok)
                if attempt < self.retries:
                    self.usage.add(retries=1)
        self.usage.add(failed_requests=1)
        raise LLMError(f"mock LLM failed: {last_err}")

    def chat_json(self, messages: Sequence[Message], schema: Optional[JSONSchema] = None, *,
                  max_tokens: int = 1024, temperature: Optional[float] = None,
                  schema_name: str = "response") -> Dict[str, Any]:
        return self.complete_json(messages, schema, max_tokens=max_tokens, temperature=temperature,
                                  schema_name=schema_name).data

"""
OpenRouter client for captain decision-making.

Uses the OpenRouter API directly with httpx for tool/function calling. OpenRouter
(rather than a single vendor SDK) is deliberate: this project pits models from
different providers against each other in the same battle.
"""

import json
from contextlib import contextmanager
import os
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import httpx
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


# -----------------------------------------------------------------------------
# Model defaults
# -----------------------------------------------------------------------------
# Single source of truth. Every module that needs a fallback model imports from
# here rather than re-hardcoding an id, so the catalog only has to be updated in
# one place when models are retired.
DEFAULT_MODEL = "anthropic/claude-sonnet-5"
DEFAULT_ADMIRAL_MODEL = "anthropic/claude-opus-5"

# Output ceiling per request, thinking included. A ceiling, not a target: only
# what is written is billed. 8,192 was too little for a model thinking at high
# effort: Gemini spent all of it before its first order in 4 calls of one
# battle, two of them approach turns, which the autopilot then flew. The most a
# finished call has needed was 7,620. An answer that is cut off all the same is
# asked for again with twice the room (call_policy.reask_overrides).
DEFAULT_OUTPUT_TOKENS = 32768
# Seconds to wait for an answer: that many tokens at 55 a second. Giving up on a
# request that is still being answered pays for it and loses the orders.
DEFAULT_TIMEOUT_S = 600.0

# Retry policy for transient failures.
MAX_ATTEMPTS = 3
BACKOFF_BASE_S = 1.0
BACKOFF_MAX_S = 20.0

# Status codes that are worth retrying. Everything else is a caller/config error
# and will fail identically on the next attempt.
RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504, 529})
# Refused before any work was done: nothing is billed, the reservation goes back.
UNBILLED_STATUS = frozenset({402, 429, 503})

# HTTP 402 at OpenRouter: it holds the most every running call could cost, so a
# round of parallel calls can be refused with money still in the account
# (IN_FLIGHT). That one passes by itself; any other 402 needs a person to top
# up, and a client with credit_pause_s waits for that too.
IN_FLIGHT = "openrouter_in_flight_budget"
IN_FLIGHT_WAIT_S = 300.0
CREDIT_POLL_S = 20.0

# Service tier "flex": half the price at a lower priority, and OpenRouter never
# falls back to the full price by itself. This many tries, then the call is
# asked at the normal price.
FLEX_ATTEMPTS = 2
FLEX_BACKOFF_S = 5.0


class _BodyError(Exception):
    """An error OpenRouter reports in the body of an HTTP 200 answer."""

    def __init__(self, status: int, text: str):
        super().__init__(text)
        self.status = status


class LLMCallError(RuntimeError):
    """
    Raised when an API call fails and could not be recovered by retrying.

    This exists so that a failed call is never mistaken for a deliberate
    "the captain issued no orders" decision.
    """

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


@dataclass
class LLMResponse:
    """Response from LLM API call."""
    content: str
    tool_calls: List[Any]
    model: str
    usage: Dict[str, int]
    finish_reason: Optional[str] = None
    raw_response: Any = None


@dataclass
class ToolCall:
    """Represents a tool call from the LLM."""
    id: str
    name: str
    arguments: Dict[str, Any]


@dataclass
class CallStats:
    """
    Per-client counters so degraded runs are visible instead of silent.

    One client is shared by every agent of a battle and calls now run
    concurrently (parallel per-ship orders / captain decisions), so every
    read-modify-write goes through a lock: unsynchronized `+=` from worker
    threads silently loses increments.
    """
    calls: int = 0
    failures: int = 0
    retries: int = 0
    # OpenRouter credit: calls that had to wait for it, and how many wait now.
    credit_waits: int = 0
    waiting_for_credit: int = 0
    # Service tier flex: calls it answered, and calls asked again at full price.
    flex_calls: int = 0
    flex_fallbacks: int = 0
    _credit_said: float = field(default=float("-inf"), repr=False)
    truncated: int = 0
    malformed_arguments: int = 0
    cached_tokens: int = 0
    prompt_tokens: int = 0
    cache_discount: float = 0.0
    cost_usd: float = 0.0
    unpriced_calls: int = 0
    # Prompt-cache outcome per call, from usage.prompt_tokens_details: a HIT
    # read a cached prefix, a WRITE (miss) paid to store one, COLD did
    # neither. A battle whose calls are all WRITE pays the cache surcharge
    # and never collects it (CP-05) - these counters make that visible.
    cache_write_tokens: int = 0
    cache_hits: int = 0
    cache_writes: int = 0
    cache_cold: int = 0
    # Refusals (Anthropic stop_reason "refusal", HTTP 200): counted per model
    # and, through the replay audit, per side - a refused turn issues no
    # orders and is never silently re-run on another model.
    refusals: int = 0
    refusals_by_model: Dict[str, int] = field(default_factory=dict)
    refusals_by_side: Dict[str, int] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )

    @property
    def cache_hit_rate(self) -> float:
        """Fraction of prompt tokens served from cache across this client."""
        return (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens else 0.0

    def cache_summary(self) -> str:
        """One line for tickers/logs: did the prompt cache actually pay?"""
        with self._lock:
            calls = self.cache_hits + self.cache_writes + self.cache_cold
            if not calls:
                return "cache: no calls yet"
            rate = (self.cached_tokens / self.prompt_tokens) if self.prompt_tokens else 0.0
            return (f"cache: {self.cache_hits} hit / {self.cache_writes} write / "
                    f"{self.cache_cold} cold calls, {self.cached_tokens / 1000:.1f}k read + "
                    f"{self.cache_write_tokens / 1000:.1f}k written of "
                    f"{self.prompt_tokens / 1000:.1f}k prompt tokens ({rate:.0%} read)")

    def record_call(self) -> None:
        with self._lock:
            self.calls += 1

    def record_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def record_tier(self, tier: Optional[str]) -> None:
        if tier == "flex":
            with self._lock:
                self.flex_calls += 1

    def record_flex_fallback(self) -> None:
        with self._lock:
            self.flex_fallbacks += 1

    @contextmanager
    def credit_wait(self, first: bool, why: str):
        """Around one sleep of a call that OpenRouter refused for lack of credit."""
        with self._lock:
            self.credit_waits += first
            self.waiting_for_credit += 1
            say = time.monotonic() - self._credit_said >= 60.0
            if say:
                self._credit_said = time.monotonic()
        if say:
            print(f"[LLM CREDIT] waiting for OpenRouter credit ({why})", flush=True)
        try:
            yield
        finally:
            with self._lock:
                self.waiting_for_credit -= 1

    def record_truncated(self) -> None:
        with self._lock:
            self.truncated += 1

    def record_malformed(self) -> None:
        with self._lock:
            self.malformed_arguments += 1

    def record_refusal(self, model: str) -> None:
        with self._lock:
            self.refusals += 1
            self.refusals_by_model[model] = self.refusals_by_model.get(model, 0) + 1

    def record_refusal_side(self, side: str) -> None:
        with self._lock:
            self.refusals_by_side[side] = self.refusals_by_side.get(side, 0) + 1

    def record_usage(self, usage: Dict[str, Any]) -> None:
        """Record cache effectiveness from an OpenRouter usage block."""
        if not usage:
            return
        with self._lock:
            if usage.get('cost') is None:
                self.unpriced_calls += 1
            else:
                self.cost_usd += float(usage['cost'])
            self.prompt_tokens += usage.get("prompt_tokens", 0) or 0
            cached, written = cache_usage(usage)
            self.cached_tokens += cached
            self.cache_write_tokens += written
            if cached:
                self.cache_hits += 1
            elif written:
                self.cache_writes += 1
            else:
                self.cache_cold += 1
            discount = usage.get("cache_discount")
            if discount:
                self.cache_discount += discount

    def record_error(self, msg: str) -> None:
        with self._lock:
            self.failures += 1
            # Keep the log bounded; a wedged battle should not accumulate forever.
            if len(self.errors) < 50:
                self.errors.append(msg)


def cache_usage(usage: Optional[Dict[str, Any]]) -> "tuple[int, int]":
    """(cached_tokens read, cache_write_tokens) from an OpenRouter usage block."""
    details = (usage or {}).get("prompt_tokens_details") or {}
    try:
        cached = int(details.get("cached_tokens", 0) or 0)
        written = int(details.get("cache_write_tokens", 0) or 0)
    except (TypeError, ValueError):
        return 0, 0
    return cached, written


def _strip_prefix(model: str) -> str:
    """Strip the optional ``openrouter/`` routing prefix."""
    prefix = "openrouter/"
    return model[len(prefix):] if model.startswith(prefix) else model


# Providers that cache automatically on a prefix match (OpenAI, Grok, DeepSeek,
# Groq, Moonshot, Z.AI) need no markup. Anthropic, Qwen and Gemini require an
# explicit cache_control breakpoint or nothing is cached at all.
_EXPLICIT_CACHE_PREFIXES = ("anthropic/", "qwen/", "alibaba/", "google/")

# Approximate minimum cacheable prefix per model family (tokens). A prefix
# shorter than this silently will not cache.
_CACHE_MIN_TOKENS = {
    "anthropic/claude-opus-5": 512,
    "anthropic/claude-fable-5": 512,
    "anthropic/claude-sonnet-5": 1024,
    "anthropic/claude-sonnet-4.6": 1024,
    "anthropic/claude-opus-4.8": 1024,
    "anthropic/claude-haiku-4.5": 4096,
    "anthropic/claude-opus-4.6": 4096,
}


def needs_explicit_cache_breakpoint(model: str) -> bool:
    """True if this provider only caches when given an explicit breakpoint."""
    return _strip_prefix(model).startswith(_EXPLICIT_CACHE_PREFIXES)


def cache_minimum_tokens(model: str) -> int:
    """Approximate minimum cacheable prefix length for a model, in tokens."""
    return _CACHE_MIN_TOKENS.get(_strip_prefix(model), 1024)


# Cache lifetime per provider family (OpenRouter passes cache_control.ttl
# through to Anthropic). The default ephemeral entry lives 5 minutes, but the
# checkpoints of a real LLM battle are 7-17 minutes apart in wall-clock time:
# battle A's Sonnet captains wrote their 9.1k-token prefix on 87 of 95 calls
# and read it on 8, and its admiral wrote 381k cache tokens and read none -
# every write a 25% surcharge that was never collected (audit CP-05). A 1-hour
# entry costs 2x base input to write instead of 1.25x and is read at 0.1x, so
# it pays for itself on its first re-read and survives the gap. Families not
# listed keep the plain ephemeral marker (Gemini/Qwen manage their own TTL).
CACHE_TTL_BY_PREFIX: Dict[str, str] = {"anthropic/": "1h"}


def cache_ttl_for(model: str) -> Optional[str]:
    """The cache_control ttl to request for this model, or None for the default."""
    name = _strip_prefix(model)
    for prefix, ttl in CACHE_TTL_BY_PREFIX.items():
        if name.startswith(prefix):
            return ttl
    return None


def apply_cache_breakpoint(
    messages: List[Dict[str, Any]],
    model: str,
    ttl: Optional[str] = "auto",
) -> List[Dict[str, Any]]:
    """
    Mark the system prompt as a cache breakpoint for providers that need one.

    Anthropic renders the prefix as tools -> system -> messages, so a single
    breakpoint on the system message also covers the (stable) tool definitions.
    Providers that cache automatically are left untouched, since the markup is
    unnecessary there and can be rejected.

    ttl: "auto" picks the family lifetime (CACHE_TTL_BY_PREFIX - 1h for
    Anthropic); None forces the provider default; any other string is sent as
    cache_control.ttl. A system message already in block form gets the marker
    on its last text block.
    """
    if not messages or not needs_explicit_cache_breakpoint(model):
        return messages
    if ttl == "auto":
        ttl = cache_ttl_for(model)
    control: Dict[str, str] = {"type": "ephemeral"}
    if ttl:
        control["ttl"] = ttl

    patched = []
    marked = False
    for msg in messages:
        content = msg.get("content")
        if not marked and msg.get("role") == "system" and isinstance(content, str):
            patched.append({
                "role": "system",
                "content": [{"type": "text", "text": content, "cache_control": control}],
            })
            marked = True
        elif not marked and msg.get("role") == "system" and isinstance(content, list):
            blocks = [dict(b) if isinstance(b, dict) else b for b in content]
            for block in reversed(blocks):
                if isinstance(block, dict) and block.get("type") == "text":
                    block["cache_control"] = control
                    marked = True
                    break
            patched.append({**msg, "content": blocks})
        else:
            patched.append(msg)
    return patched


def forced_tool_use_conflicts(model: str, reasoning_effort: Optional[str]) -> bool:
    """
    True if a forced tool call ("required") may be rejected for this request.

    Claude rejects forced tool use while thinking is on when served from
    Amazon Bedrock (and on Fable 5.1 / Opus 5.5 everywhere), and OpenRouter
    may route any Claude request to Bedrock. Such calls ask with "auto"
    instead; callers that need a tool call (the draft) already re-prompt
    when none arrives.
    """
    return (reasoning_effort not in (None, "none")
            and _strip_prefix(model).startswith("anthropic/"))


class CaptainClient:
    """
    LLM client for captain decision-making using OpenRouter directly.

    Uses tool/function calling for structured command output.
    """

    BASE_URL = "https://openrouter.ai/api/v1/chat/completions"

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        api_key: Optional[str] = None,
        temperature: Optional[float] = 0.7,
        max_tokens: int = DEFAULT_OUTPUT_TOKENS,
        timeout: float = DEFAULT_TIMEOUT_S,
        session_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        service_tier: Optional[str] = None,
        credit_pause_s: float = 0.0,
    ):
        """
        Initialize the captain client.

        Args:
            model: Model ID (e.g., "anthropic/claude-sonnet-5")
            api_key: OpenRouter API key (defaults to OPENROUTER_API_KEY env var)
            temperature: Sampling temperature, or None to omit the parameter
                entirely (reasoning models reject an explicit temperature)
            max_tokens: Maximum response tokens. Needs to cover reasoning plus a
                full set of tool calls. 1024 truncated multi-tool turns; 4096 still
                truncated verbose reasoning models (Kimi K3 lost a whole turn to it
                mid-tool-call in testing), so the default is DEFAULT_OUTPUT_TOKENS.
            timeout: Per-request timeout in seconds.
            session_id: Sticky-routing key. OpenRouter otherwise derives one by
                hashing the first system and first non-system message; since our
                per-turn message changes every checkpoint, an explicit stable id
                keeps every checkpoint of a battle pinned to the same provider
                endpoint, which is what makes a warm cache reachable at all.
            service_tier: "flex" asks for the half-price tier first (FLEX_ATTEMPTS).
            credit_pause_s: how long a call waits for a top-up when the credit is
                gone, before it fails and closes the battle's budget. 0: fail at
                once (a refusal for calls in flight is always waited out).
        """
        self.model = _strip_prefix(model)
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        self.temperature = temperature
        self.max_tokens = max_tokens
        # {model id: the catalogue's max_completion_tokens}, where the caller read it.
        self.model_output_limits: Dict[str, int] = {}
        self.session_id = session_id
        self.reasoning_effort = reasoning_effort
        self.service_tier = service_tier
        self.credit_pause_s = credit_pause_s
        self.stats = CallStats()
        self._audit_local = threading.local()
        # Outcome of the calling thread's most recent request (finish_reason,
        # usage): calls run concurrently, so this is thread-local. Callers that
        # must tell a truncated answer from a deliberate empty one read it via
        # last_call_meta() - decide_with_tools() itself only returns tool calls.
        self._call_meta = threading.local()
        # Per-call prompt-cache line on stdout (AIC_LOG_CACHE=1); the running
        # totals are always in stats.cache_summary().
        self.log_cache = os.getenv("AIC_LOG_CACHE", "") not in ("", "0")
        self.budget = None

        if not self.api_key:
            raise ValueError(
                "OpenRouter API key required. Set OPENROUTER_API_KEY env var or pass api_key."
            )

        self._client = httpx.Client(timeout=httpx.Timeout(timeout, connect=min(timeout, 30.0)))

    # -------------------------------------------------------------------------
    # Internals
    # -------------------------------------------------------------------------

    @contextmanager
    def audit_scope(self, observer):
        previous = getattr(self._audit_local, 'observer', None)
        self._audit_local.observer = observer
        try:
            yield
        finally:
            self._audit_local.observer = previous

    def _audit_response(self, payload, data):
        observer = getattr(self._audit_local, 'observer', None)
        if observer:
            observer(payload, data)

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ai-commanders",
            "X-Title": "AI Commanders",
        }

    provider = "openrouter"

    def provenance(self, model: Optional[str] = None) -> Dict[str, Any]:
        """What serves `model` through this client (battle provenance)."""
        return {
            "provider": "openrouter",
            "model": _strip_prefix(model or self.model),
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "cache_ttl": cache_ttl_for(_strip_prefix(model or self.model)),
            **({"service_tier": self.service_tier} if self.service_tier else {}),
        }

    def last_call_meta(self) -> Dict[str, Any]:
        """
        finish_reason / usage of THIS thread's last completed request.

        {} before the first call. Keys: model, finish_reason, usage,
        reasoning_tokens, completion_tokens, max_tokens, effort, content_chars.
        """
        return dict(getattr(self._call_meta, "meta", None) or {})

    def output_limit(self, model: str, wanted: Optional[int] = None) -> int:
        """max_tokens for a request: what is wanted, at most what the model accepts."""
        limit = int(wanted or self.max_tokens)
        return min(limit, int(self.model_output_limits.get(model) or limit))

    def _note_call(self, request_model: str, data: Dict[str, Any], max_tokens: int,
                   effort: Optional[str] = None) -> None:
        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {}) or {}
        usage = data.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        self._call_meta.meta = {
            "model": request_model,
            "finish_reason": choice.get("finish_reason"),
            "usage": usage,
            "reasoning_tokens": details.get("reasoning_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "max_tokens": max_tokens,
            "effort": effort,
            "content_chars": len(message.get("content") or ""),
        }
        if self.log_cache and usage:
            cached, written = cache_usage(usage)
            outcome = "HIT" if cached else ("WRITE" if written else "cold")
            print(f"[LLM CACHE] {request_model}: {outcome} read {cached} / write {written} "
                  f"of {usage.get('prompt_tokens', 0)} prompt tokens", flush=True)

    def _post(self, payload: Dict[str, Any], what: str,
              reasoning_effort: Optional[str] = None) -> Dict[str, Any]:
        """
        POST with bounded retries on transient failures.

        reasoning_effort overrides the client's own effort for this request
        (e.g. a cheaper retry after a reasoning model ran out of tokens).

        Raises:
            LLMCallError: on a non-retryable error, or after exhausting retries.
        """
        effort = reasoning_effort or self.reasoning_effort
        if effort is not None:
            payload['reasoning'] = {'effort': effort}
        flex_left = FLEX_ATTEMPTS if self.service_tier == "flex" else 0
        if flex_left:
            payload["service_tier"] = "flex"
        last_error: Optional[str] = None
        last_status: Optional[int] = None
        waited: Optional[float] = None      # since when this call waits for credit
        attempt = 1

        while True:
            reservation = None
            refused = None
            try:
                reservation = self.budget.reserve(payload) if self.budget else None
                if waited is None:
                    self.stats.record_call()        # not once per look at the credit
                response = self._client.post(self.BASE_URL, headers=self._headers(), json=payload)
                refused = response
                response.raise_for_status()
                data = response.json()
                if isinstance(data.get("error"), dict) and not data.get("choices"):
                    code = data["error"].get("code")
                    raise _BodyError(code if isinstance(code, int) else 502, response.text)
                if self.budget:
                    self.budget.settle(reservation, data.get('usage', {}).get('cost'))
                self.stats.record_tier(data.get("service_tier"))
                self._audit_response(payload, data)
                return data

            except (httpx.HTTPStatusError, _BodyError) as e:
                last_status = e.status if isinstance(e, _BodyError) else e.response.status_code
                last_error = f"HTTP {last_status}: {(refused.text or '')[:400]}"
                if self.budget and last_status in UNBILLED_STATUS:
                    self.budget.settle(reservation, 0.0)
                if last_status == 402:
                    first = waited is None
                    waited = time.monotonic() if first else waited
                    with self.stats.credit_wait(first, last_error):
                        ready = self._wait_for_credit(refused, waited)
                    if ready:
                        continue        # not an attempt: the call was never made
                if last_status not in RETRYABLE_STATUS and not (flex_left and last_status != 402):
                    # Config errors (bad/retired model id, bad key) fail identically
                    # forever - surface immediately instead of burning the battle.
                    msg = f"{what} failed permanently ({last_error})"
                    self.stats.record_error(msg)
                    raise LLMCallError(msg, status_code=last_status, retryable=False) from e

            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_error = f"{type(e).__name__}: {e}"
                flex_left = min(flex_left, 1)       # never wait for flex twice

            except Exception as e:  # noqa: BLE001 - defensive, still surfaced below
                msg = f"{what} failed: {type(e).__name__}: {e}"
                self.stats.record_error(msg)
                raise LLMCallError(msg, retryable=False) from e

            if flex_left:
                # Flex tries come on top of the normal ones.
                flex_left -= 1
                delay = FLEX_BACKOFF_S if flex_left else 0.0
                if not flex_left:
                    payload.pop("service_tier", None)
                    self.stats.record_flex_fallback()
                tail = "" if flex_left else " at the normal price"
            elif attempt < MAX_ATTEMPTS:
                delay = min(BACKOFF_BASE_S * (2 ** (attempt - 1)), BACKOFF_MAX_S)
                attempt += 1
                tail = f" (attempt {attempt}/{MAX_ATTEMPTS})"
            else:
                break
            self.stats.record_retry()
            delay += random.uniform(0, delay * 0.25)  # jitter
            print(f"[LLM RETRY] {what}: {last_error} - retrying in {delay:.1f}s{tail}")
            time.sleep(delay)

        msg = f"{what} failed after {MAX_ATTEMPTS} attempts ({last_error})"
        self.stats.record_error(msg)
        raise LLMCallError(msg, status_code=last_status, retryable=True)

    def _wait_for_credit(self, response: httpx.Response, since: float) -> bool:
        """
        Sleep before a call refused with 402 is asked again; False when the wait
        is over. Then the credit is gone for good: the budget closes, so the
        battle stops with its replay saved instead of flying on without orders.
        """
        try:
            source = response.json()["error"]["metadata"]["limit_source"]
        except (ValueError, KeyError, TypeError):
            source = None
        limit = max(self.credit_pause_s, IN_FLIGHT_WAIT_S if source == IN_FLIGHT else 0.0)
        root = self.budget
        while root is not None and root.parent is not None:
            root = root.parent
        try:
            pause = float(response.headers.get("retry-after", CREDIT_POLL_S))
        except ValueError:
            pause = CREDIT_POLL_S
        # Never in step with the other calls of the round, never for ever.
        until = time.monotonic() + min(max(pause, 1.0), 60.0) * random.uniform(1.0, 1.25)
        while time.monotonic() - since < limit:
            if root is not None and root.stopped is not None:
                return False                            # Ctrl-C while waiting
            if time.monotonic() >= until:
                return True
            time.sleep(min(1.0, max(0.0, until - time.monotonic())))
        if root is not None and self.credit_pause_s and root.stopped is None:
            root.stop("OpenRouter credit used up")
        return False

    def last_finish_reason(self) -> Optional[str]:
        """
        finish_reason of this thread's most recent decide_with_tools reply.

        Lets a caller tell "the model chose to call nothing" from "the reply
        was cut off / errored before any tool call" (finish_reason 'length' /
        'error'), which decide_with_tools' plain list cannot express.
        """
        return getattr(self._audit_local, "last_finish_reason", None)

    def _parse_tool_calls(self, message: Dict[str, Any], finish_reason: Optional[str]) -> List[ToolCall]:
        self._audit_local.last_finish_reason = finish_reason
        tool_calls: List[ToolCall] = []
        for tc in message.get("tool_calls") or []:
            raw_args = tc.get("function", {}).get("arguments", "")
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError:
                # Truncated or malformed JSON. Do NOT silently substitute {} - an
                # empty argument dict is a valid-looking command that means
                # something entirely different from what the model intended.
                self.stats.record_malformed()
                print(f"[LLM WARN] Discarding tool call '{tc.get('function', {}).get('name')}' "
                      f"with unparseable arguments (finish_reason={finish_reason})")
                continue

            tool_calls.append(ToolCall(
                id=tc.get("id", ""),
                name=tc.get("function", {}).get("name", ""),
                arguments=args,
            ))
        return tool_calls

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def decide_with_tools(
        self,
        messages: List[Dict[str, str]],
        tools: List[Dict[str, Any]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        tool_choice: str = "auto",
        max_tokens: Optional[int] = None,
        reasoning_effort: Optional[str] = None,
    ) -> List[ToolCall]:
        """
        Make a decision using tool/function calling.

        Args:
            messages: Conversation messages (system, user, assistant)
            tools: Available tools in OpenAI function calling format
            model: Optional model to use (defaults to client's model)
            temperature: Optional per-call sampling temperature
            tool_choice: "auto" lets the model reply in prose instead of
                calling anything - right for captains, who may have nothing
                to say. Pass "required" where a tool call IS the answer (the
                draft phase): reasoning models otherwise burn their turn
                thinking out loud and the caller sees no call at all.
            max_tokens / reasoning_effort: per-call overrides of the client
                defaults (the admiral's retry after a truncated directive).
                The outcome (finish_reason, usage) is in last_call_meta().

        Returns:
            List of ToolCall objects representing the LLM's decisions. An empty
            list means the model genuinely called no tools.

        Raises:
            LLMCallError: if the API call itself failed.
        """
        request_model = _strip_prefix(model or self.model)
        effort = reasoning_effort or self.reasoning_effort
        if tool_choice == "required" and forced_tool_use_conflicts(request_model, effort):
            tool_choice = "auto"
        limit = self.output_limit(request_model, max_tokens)

        payload = {
            "model": request_model,
            "messages": apply_cache_breakpoint(messages, request_model),
            "tools": tools,
            "tool_choice": tool_choice,
            "max_tokens": limit,
            # Ask OpenRouter to report cache effectiveness so a silently cold
            # cache shows up as a number instead of an unnoticed cost.
            "usage": {"include": True},
        }
        # Omit the key entirely when unset: several reasoning models reject an
        # explicit temperature with a 400 rather than ignoring it.
        effective_temp = self.temperature if temperature is None else temperature
        if effective_temp is not None:
            payload["temperature"] = effective_temp
        if self.session_id:
            payload["session_id"] = self.session_id

        self._call_meta.meta = {}
        data = self._post(payload, f"decide_with_tools[{request_model}]",
                          reasoning_effort=reasoning_effort)

        self.stats.record_usage(data.get("usage") or {})
        self._note_call(request_model, data, limit, effort)

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {}) or {}
        finish_reason = choice.get("finish_reason")

        if finish_reason == "length":
            self.stats.record_truncated()
            print(f"[LLM WARN] Response truncated at max_tokens={limit} "
                  f"for {request_model}; some orders may be missing.")

        return self._parse_tool_calls(message, finish_reason)

    def complete(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        """
        Make a simple completion without tools.

        Args:
            messages: Conversation messages
            model: Optional model to use (defaults to client's model). Without
                this, a shared client answers as whichever model constructed it.
            temperature: Optional per-call sampling temperature

        Returns:
            LLMResponse with content

        Raises:
            LLMCallError: if the API call itself failed.
        """
        request_model = _strip_prefix(model or self.model)

        payload = {
            "model": request_model,
            "messages": apply_cache_breakpoint(messages, request_model),
            "max_tokens": self.output_limit(request_model),
            "usage": {"include": True},
        }
        # See decide_with_tools: omitted rather than sent as None.
        effective_temp = self.temperature if temperature is None else temperature
        if effective_temp is not None:
            payload["temperature"] = effective_temp
        if self.session_id:
            payload["session_id"] = self.session_id

        self._call_meta.meta = {}
        data = self._post(payload, f"complete[{request_model}]")

        self.stats.record_usage(data.get("usage") or {})
        self._note_call(request_model, data, payload["max_tokens"])

        choice = (data.get("choices") or [{}])[0]
        message = choice.get("message", {}) or {}

        return LLMResponse(
            content=message.get("content", "") or "",
            tool_calls=[],
            model=data.get("model", request_model),
            usage=data.get("usage", {}) or {},
            finish_reason=choice.get("finish_reason"),
            raw_response=data,
        )

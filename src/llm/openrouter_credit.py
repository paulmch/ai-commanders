"""
Will the OpenRouter credit last for this battle? Asked before the first paid call.

A 300-point battle was stopped at 480 of 600 s because the account ran dry: it
had been started on a guess of $15 and would have cost about $28 on OpenRouter.
Both questions here are free: what the key may still spend, and which models
have a half-price "flex" endpoint.
"""
import os
from typing import Any, Callable, Dict, Iterable, Optional, Set

import httpx

from .client import DEFAULT_OUTPUT_TOKENS

API = "https://openrouter.ai/api/v1"

# (prompt, output with thinking) tokens per call, from the longest-thinking model
# flown so far (Gemini 4 Neon at high effort, 320 calls of opus_vs_neon). No
# cache reads are assumed: only 13 % of that battle's input was cached.
CALL_TOKENS = {
    "directive": (13_200, 6_000),
    "order": (5_450, 1_720),
    "captain": (16_350, 2_960),
    "draft": (1_850, 10_300),
    "approach": (3_900, 19_200),
}
APPROACH_TURNS = 4
# Second tries, answers to captains' questions.
EXTRA_CALLS = 1.1


def _usd(pricing: Dict[str, Any], role: str, calls: float) -> float:
    prompt, output = CALL_TOKENS[role]
    return calls * (prompt * float(pricing["prompt"]) + output * float(pricing["completion"]))


def estimate_side_usd(admiral: Optional[Dict[str, Any]], captain: Optional[Dict[str, Any]],
                      ships: int, turns: int, approach: bool = True) -> float:
    """Expected cost of one side. A role's pricing is None when OpenRouter does not serve it."""
    usd = 0.0
    if admiral:
        usd += _usd(admiral, "draft", 1) + (_usd(admiral, "approach", APPROACH_TURNS) if approach else 0.0)
        usd += EXTRA_CALLS * (_usd(admiral, "directive", turns) + _usd(admiral, "order", turns * ships))
    if captain:
        usd += EXTRA_CALLS * _usd(captain, "captain", turns * ships)
    return usd


def in_flight_usd(pricing: Optional[Dict[str, Any]], ships: int) -> float:
    """What OpenRouter holds back while a round's captains all think: their longest answers."""
    return ships * DEFAULT_OUTPUT_TOKENS * float(pricing["completion"]) if pricing else 0.0


def available_credit(api_key: Optional[str] = None, get: Optional[Callable[..., Any]] = None) -> Optional[float]:
    """Dollars this key may still spend: the smaller of the account's balance and the
    key's own limit. None when neither can be read."""
    get = get or httpx.get
    headers = {"Authorization": f"Bearer {api_key or os.getenv('OPENROUTER_API_KEY')}"}
    amounts = []
    for path in ("credits", "key"):
        try:
            response = get(f"{API}/{path}", headers=headers, timeout=30)
            data = response.json()["data"] if response.status_code == 200 else {}
            left = (float(data["total_credits"]) - float(data["total_usage"]) if path == "credits"
                    else float(data["limit_remaining"]))
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            continue        # /credits needs an owner's key; limit_remaining is null without a limit
        amounts.append(left)
    return min(amounts) if amounts else None


def flex_models(models: Iterable[str], get: Optional[Callable[..., Any]] = None) -> Set[str]:
    """The models OpenRouter offers at the half-price flex tier."""
    get = get or httpx.get
    out = set()
    for model in models:
        try:
            endpoints = get(f"{API}/models/{model}/endpoints", timeout=30).json()["data"]["endpoints"]
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            continue
        if any(str(e.get("tag", "")).endswith("/flex") for e in endpoints):
            out.add(model)
    return out

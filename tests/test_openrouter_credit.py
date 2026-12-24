"""OpenRouter credit and the flex tier: every answer here comes from a fake server."""
import json
from types import SimpleNamespace

import httpx
import pytest

from scripts import run_live_draft_battle as live
from src.llm import client as client_module
from src.llm import openrouter_credit as credit
from src.llm.client import CaptainClient, LLMCallError
from src.llm.spending import RequestBudget

NEON = "google/gemini-4-neon"
PRICE = {"prompt": "0.000003", "completion": "0.000015"}
OK = {"choices": [{"message": {"content": "Ready"}, "finish_reason": "stop"}], "usage": {"cost": 0.01}}


def refused(source, retry_after=None):
    body = {"error": {"code": 402, "message": "more credits", "metadata": {"limit_source": source}}}
    return httpx.Response(402, json=body, headers={"Retry-After": retry_after} if retry_after else {})


@pytest.fixture
def clock(monkeypatch):
    """time.sleep moves this clock instead of waiting."""
    now = SimpleNamespace(t=0.0)
    monkeypatch.setattr(client_module.time, "monotonic", lambda: now.t)
    monkeypatch.setattr(client_module.time, "sleep", lambda s: setattr(now, "t", now.t + max(s, 0.01)))
    return now


def make(answers, **options):
    """A client whose server gives these answers in turn (the last one for ever)."""
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        answer = answers[min(len(sent), len(answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)

    client = CaptainClient(NEON, api_key="test", temperature=None, **options)
    client._client = httpx.Client(transport=httpx.MockTransport(respond))
    client.budget = RequestBudget(10, {NEON: PRICE})
    return client, sent


def ask(client):
    return client.complete([{"role": "user", "content": "Ready?"}])


def test_a_refusal_for_calls_in_flight_is_waited_out(clock):
    """The real answer that cost Neon eight orders: money was there, tied up by its own round."""
    client, sent = make([refused(credit_source := client_module.IN_FLIGHT, "7")] * 5 + [OK])
    assert credit_source == "openrouter_in_flight_budget"
    assert ask(client).content == "Ready"
    assert len(sent) == 6 and 35 <= clock.t <= 60
    stats = client.stats
    assert (stats.failures, stats.credit_waits, stats.waiting_for_credit) == (0, 1, 0)
    assert client.budget.committed_usd == pytest.approx(0.01)        # refused calls hold nothing back


def test_empty_credit_fails_at_once_unless_a_pause_is_allowed(clock):
    client, sent = make([refused("openrouter_credits")])
    with pytest.raises(LLMCallError) as failed:
        ask(client)
    assert failed.value.status_code == 402 and len(sent) == 1 and client.budget.stopped is None

    client, sent = make([refused("openrouter_credits")] * 40 + [OK], credit_pause_s=3600)
    assert ask(client).content == "Ready"          # topped up in the meantime
    assert clock.t > 700 and client.stats.failures == 0


def test_when_the_pause_is_over_the_battle_stops_instead_of_flying_without_orders(clock):
    client, _ = make([refused("openrouter_credits")], credit_pause_s=600)
    whole = client.budget
    client.budget = whole.share(5, "OpenRouter")
    with pytest.raises(LLMCallError):
        ask(client)
    assert 600 <= clock.t < 700
    assert whole.stopped == "OpenRouter credit used up" and whole.committed_usd == pytest.approx(0)
    runner = SimpleNamespace(client=SimpleNamespace(budget=whole))
    with pytest.raises(RuntimeError, match="OpenRouter credit used up"):
        live.LiveDraftRunner.check_budget(runner)


def test_ctrl_c_ends_a_wait_for_credit(clock):
    client, sent = make([refused("openrouter_credits")], credit_pause_s=3600)
    client.budget.stop("Ctrl-C")
    with pytest.raises(LLMCallError):
        ask(client)
    assert not sent and clock.t < 5


FULL = httpx.Response(503, text="at capacity")


@pytest.mark.parametrize("answers, tiers", [
    ([{**OK, "service_tier": "flex"}], ["flex"]),
    ([FULL, {**OK, "service_tier": "flex"}], ["flex", "flex"]),
    ([FULL, FULL, OK], ["flex", "flex", None]),
    ([{"error": {"code": 429, "message": "evicted"}}, FULL, OK], ["flex", "flex", None]),
    ([httpx.ReadTimeout("slow"), OK], ["flex", None]),          # ten minutes are enough
    ([httpx.Response(404, text="no such tier"), FULL, OK], ["flex", "flex", None]),
])
def test_flex_is_asked_first_and_the_normal_price_last(clock, answers, tiers):
    client, sent = make(answers, service_tier="flex")
    assert ask(client).content == "Ready"
    assert [p.get("service_tier") for p in sent] == tiers
    assert client.stats.flex_fallbacks == (tiers[-1] is None)
    assert client.stats.flex_calls == (tiers[-1] == "flex")


def test_after_flex_the_normal_tries_are_all_there(clock):
    client, sent = make([FULL], service_tier="flex")
    with pytest.raises(LLMCallError):
        ask(client)
    assert [p.get("service_tier") for p in sent] == ["flex", "flex", None, None, None]
    client, sent = make([OK])
    ask(client)
    assert "service_tier" not in sent[0]


def test_the_estimate_is_what_the_measured_battle_cost():
    """opus_vs_neon: 16 turns, 8 ships, $22.18 on OpenRouter."""
    assert credit.estimate_side_usd(PRICE, PRICE, 8, 16) == pytest.approx(22.18, rel=0.05)
    captains_only = credit.estimate_side_usd(None, PRICE, 8, 16)
    assert 0 < captains_only < credit.estimate_side_usd(PRICE, PRICE, 8, 16)
    assert credit.estimate_side_usd(None, None, 8, 16) == credit.in_flight_usd(None, 8) == 0


def account(balance, key_left, tags=("google-vertex/global", "google-ai-studio/flex")):
    def get(url, **_):
        if url.endswith("/credits"):
            return httpx.Response(200 if balance is not None else 403, json={
                "data": {"total_credits": 100 + (balance or 0), "total_usage": 100}})
        if url.endswith("/key"):
            return httpx.Response(200, json={"data": {"limit_remaining": key_left}})
        return httpx.Response(200, json={"data": {"endpoints": [{"tag": t} for t in tags]}})
    return get


def test_credit_is_the_smaller_of_balance_and_key_limit():
    assert credit.available_credit("k", account(6.31, 14.46)) == pytest.approx(6.31)
    assert credit.available_credit("k", account(60, 14.46)) == pytest.approx(14.46)
    assert credit.available_credit("k", account(None, 5)) == 5
    assert credit.available_credit("k", account(None, None)) is None
    assert credit.flex_models([NEON], account(1, 1)) == {NEON}
    assert credit.flex_models([NEON], account(1, 1, tags=("google-vertex/global",))) == set()


def launch(**changes):
    return SimpleNamespace(**{**dict(
        alpha_model="claude-opus-5-6", beta_model=NEON, alpha_captain_model=None, beta_captain_model=None,
        flex=False, ignore_credit=False, max_ships=8, turns=20, approach=True, spend_limit=60,
        openrouter_limit=None), **changes})


@pytest.mark.parametrize("left, changes, starts", [
    (20, {}, False), (40, {}, True), (20, {"flex": True}, True), (20, {"ignore_credit": True}, True),
    (None, {}, True), (20, {"beta_model": "claude-sonnet-5-6"}, True), (6.31, {"turns": 1, "max_ships": 2}, True),
])
def test_a_battle_the_credit_does_not_cover_is_refused(monkeypatch, capsys, left, changes, starts):
    monkeypatch.setattr(live, "available_credit", lambda: left)
    monkeypatch.setattr(live, "flex_models", lambda models: set(models))
    args = launch(**changes)
    if starts:
        live.check_openrouter_credit(args, {NEON: PRICE})
    else:
        with pytest.raises(RuntimeError, match=r"credit \$20.00 does not cover"):
            live.check_openrouter_credit(args, {NEON: PRICE})
    assert "[CREDIT] this battle: about $" in capsys.readouterr().out


def test_a_cap_below_the_estimate_is_said_before_the_start(monkeypatch, capsys):
    monkeypatch.setattr(live, "available_credit", lambda: 100.0)
    live.check_openrouter_credit(launch(openrouter_limit=15), {NEON: PRICE})
    assert "cap of $15 is below that" in capsys.readouterr().out

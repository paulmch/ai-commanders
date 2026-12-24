"""The public copy of a paid recording: no prompts, no billing, no keys."""
import sys

import pytest

from scripts import publish_recording as pub
from src.recording_io import dump_recording, load_recording

RAW = {"battle_name": "raw", "assets": {"abc": "PROMPT TEXT"},
       "events": [{"event_id": "e1", "event_type": "model_call", "data": {"usage": {"cost": 1}}},
                  {"event_id": "e2", "event_type": "captain_log", "data": {"note": "closing"}},
                  {"event_id": "e3", "event_type": "captain_decision", "data": {
                      "model_call_event_id": "e1", "tool_call_id": "t", "parent_event_ids": ["e1", "e2"]}}],
       "provenance": {"seed": 1, "billing": {"usd": 9}, "llm": {}, "config": {}, "battle_id": "x"}}


def run(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["publish_recording.py", *map(str, args)])
    pub.main()


def test_public_copy_keeps_the_battle_and_drops_the_calls(tmp_path, monkeypatch):
    source, target = tmp_path / "raw.json.gz", tmp_path / "public.json.gz"
    dump_recording(RAW, source)
    run(monkeypatch, source, target, "--title", "A vs. B")
    out = load_recording(target)
    assert [e["event_type"] for e in out["events"]] == ["captain_log", "captain_decision"]
    assert out["events"][1]["data"] == {"parent_event_ids": ["e2"]}      # no link to a dropped call
    assert out["assets"] == {} and out["provenance"] == {"seed": 1}
    assert out["battle_name"] == "A vs. B"
    assert load_recording(source) == RAW
    with pytest.raises(SystemExit):          # never overwrites a published replay
        run(monkeypatch, source, target)


@pytest.mark.parametrize("note", ["sk-ant-api03-ABCDEFGHIJKLMNOP", "the value-of-a-private-token here"])
def test_a_key_in_the_recording_stops_the_copy(tmp_path, monkeypatch, capsys, note):
    monkeypatch.setenv("MY_API_KEY", "value-of-a-private-token")
    source, target = tmp_path / "raw.json.gz", tmp_path / "public.json.gz"
    dump_recording({**RAW, "events": [{"event_type": "captain_log", "data": {"note": note}}]}, source)
    with pytest.raises(SystemExit):
        run(monkeypatch, source, target)
    assert not target.exists() and note not in capsys.readouterr().err

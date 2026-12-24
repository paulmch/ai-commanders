#!/usr/bin/env python3
"""
Make the public copy of a paid battle's recording.

The live recording keeps every model call word for word (prompts, usage, cost)
and the run's billing block. The public replay needs none of it: this drops the
model_call events with the links to them, their stored prompt texts, the text of provider
errors and the run-private provenance,
and refuses to write a file that contains anything that looks like an API key.
Everything the viewer shows (orders, reports, logs, the approach) stays.

    uv run python scripts/publish_recording.py visualizer/public/recordings/NAME.json.gz \\
        data/recordings/NAME.json.gz --title "Sonnet vs. Gemini · Orbital Relay Alpha-7"
"""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.recording_io import dump_recording, load_recording

PRIVATE_EVENTS = {"model_call"}
CALL_LINKS = ("model_call_event_id", "tool_call_id", "tool_calls")
PRIVATE_PROVENANCE = ("battle_id", "config", "llm", "billing")
KEY_SHAPES = re.compile(r"sk-(?:ant|or)-[\w-]{12,}")
PROVIDER_BODY = re.compile(r"(\(HTTP \d+).*", re.S)
SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD", re.I)


def public_event(event, ids):
    """The event without links to what the public copy leaves out."""
    data = {k: v for k, v in event["data"].items() if k not in CALL_LINKS}
    if event["event_type"] == "model_error":      # the status is enough: the body talks about the account
        data["error"] = PROVIDER_BODY.sub(r"\1)", str(data.get("error", "")))
        data = {k: v for k, v in data.items() if k not in ("message_refs", "tools_ref")}
    if data.get("parent_event_ids"):
        data["parent_event_ids"] = [i for i in data["parent_event_ids"] if i in ids]
    return {**event, "data": data}


def public_copy(recording, title=None, stopped=None):
    out = dict(recording)
    kept = [e for e in recording["events"] if e["event_type"] not in PRIVATE_EVENTS]
    ids = {e.get("event_id") for e in kept}
    out["events"] = [public_event(e, ids) for e in kept]
    out["assets"] = {}
    out["provenance"] = {k: v for k, v in recording["provenance"].items()
                         if k not in PRIVATE_PROVENANCE}
    if title:
        out["battle_name"] = title
    if stopped:
        # A battle that was ended early keeps no winner; the reason is written for the viewer
        out["result_reason"] = stopped
        for event in out["events"]:
            if event["event_type"] == "battle_stopped":
                event["data"]["reason"] = stopped
        lost = {e.get("ship_id") for e in kept if e["event_type"] == "ship_destroyed"}
        for side in ("alpha", "beta"):
            ships = (recording.get(f"{side}_fleet") or {}).get("ships", [])
            out[f"{side}_ships_remaining"] = sum(ship["ship_id"] not in lost for ship in ships)
    return out


def leaked_secret(recording, environ=os.environ):
    """Name of the first secret found in the recording (never its value), or None."""
    text = json.dumps(recording, ensure_ascii=False)
    if KEY_SHAPES.search(text):
        return "an API key"
    return next((name for name, value in environ.items()
                 if SECRET_NAME.search(name) and len(value) >= 16 and value in text), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--title", default=None, help="battle name shown by the viewer")
    parser.add_argument("--stopped", default=None, metavar="REASON",
                        help="for a battle that was ended early: the reason the viewer shows")
    args = parser.parse_args()
    if args.target.exists():
        parser.error(f"{args.target} already exists: choose another name")
    out = public_copy(load_recording(args.source), args.title, args.stopped)
    leak = leaked_secret(out)
    if leak:
        parser.error(f"the recording contains {leak}: nothing written")
    dump_recording(out, args.target)
    print(f"{args.target}: {args.target.stat().st_size / 1e6:.1f} MB, {len(out['events'])} events")


if __name__ == "__main__":
    main()

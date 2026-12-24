"""
Torpedo and point-defence facts for commanders.

State, not tactics: how salvos fare against point defence, what each launch
profile costs and buys, and what the fleet datalink does with rounds whose
target is lost. Every number is either an engine constant (src/torpedo.py,
src/torpedo_link.py) or a measurement in torpedo_facts.json, which
scripts/torpedo_defence_facts.py writes; tests/test_doctrine_accuracy.py
binds both to the engine. Never type a measured number into a prompt.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

try:
    from ..torpedo import RESERVE_CRUISE_CLOSING_KPS, RESERVE_TERMINAL_WINDOW_S
    from ..torpedo_body import TUBE_STAGGER_S
except ImportError:  # pragma: no cover - script-style imports
    from torpedo import RESERVE_CRUISE_CLOSING_KPS, RESERVE_TERMINAL_WINDOW_S
    from torpedo_body import TUBE_STAGGER_S

MEASURED: Dict[str, Any] = json.loads(
    Path(__file__).with_name("torpedo_facts.json").read_text(encoding="utf-8"))

# One round from 500 km at a battlecruiser holding course from a launcher at
# rest / closing 3 km/s / opening 1 km/s, at a frigate running away at 3 g, and
# the gated, flown reach of a reassignment 200 km out; seeded rule-based
# battles (link on). Rounded from tests/fixtures/torpedo_link_facts.json.
FACTS = MEASURED["link"]

_S, _R, _B = FACTS["sprint"], FACTS["reserve"], FACTS["battles"]
_DIVERTED = _B["pct_diverted_hit_reserve"]   # None: too few diverted in those battles
_L = FACTS["launch"]

# One fact, no advice: how long a round's torch stays cold after launch
# (src/torpedo_launch.py; measured from a coasting launcher,
# scripts/launch_sequence_facts.py via scripts/torpedo_link_facts.py).
LAUNCH_FACT = (
    f"Launch sequence: a round leaves its rack or cell and drifts clear on its thrusters "
    f"with its torch cold; measured from a coasting launcher the torch lights "
    f"~{_L['ahead_s']} s after launch when the round needs at most a quarter turn onto its "
    f"target and ~{_L['half_round_s']} s when it must turn about first (a corvette rail "
    f"round fired astern, a torpedo-cruiser cell on the far side from the target); the "
    f"flight times quoted here include it. The rounds of a salvo light {TUBE_STAGGER_S:g} s "
    f"apart and keep that spacing to the target."
)

PROFILE_FACT = (
    f"Launch profile (default sprint). sprint: spends the tank early on closing speed. "
    f"reserve: cruises at {RESERVE_CRUISE_CLOSING_KPS:g} km/s closure and holds its "
    f"delta-v until the last {RESERVE_TERMINAL_WINDOW_S:.0f} s (longer if the held tank "
    f"needs longer to burn), then burns it. Measured from 500 km on a hull holding course: "
    f"launcher at rest - sprint ~{_S['tof_500_rest_s']} s ~{_S['gj_500_rest']} GJ, reserve "
    f"~{_R['tof_500_rest_s']} s ~{_R['gj_500_rest']} GJ; launcher closing 3 km/s - "
    f"~{_S['tof_500_closing3_s']} s vs ~{_R['tof_500_closing3_s']} s, "
    f"~{_S['gj_500_closing3']} GJ both; launcher opening 1 km/s - ~{_S['tof_500_opening1_s']} s "
    f"vs ~{_R['tof_500_opening1_s']} s, ~{_S['gj_500_opening1']} GJ both; on a 3 g hull "
    f"running away {_S['runner_ff_gj']} vs {_R['runner_ff_gj']} GJ. A round whose target is "
    f"lost 200 km out can still be swung ~{_S['reach_200_km']} km abeam (sprint) or "
    f"~{_R['reach_200_km']} km (reserve) from a launcher at rest, "
    f"~{_S['reach_200_closing3_km']} vs ~{_R['reach_200_closing3_km']} km from one closing "
    f"3 km/s (its tank is already burning). "
    f"Point defence blinded {_B['pct_pd_blinded_sprint']}% of the sprint rounds and "
    f"{_B['pct_pd_blinded_reserve']}% of the reserve rounds that rule-based torpedo fleets launched "
    f"from a standoff at eight-hull gun fleets."
)

LINK_FACT = (
    "Fleet datalink: rounds whose target dies, becomes a dying hulk or surrenders are "
    "reassigned as a "
    "group to the hulls that still need rounds (PD soak + rounds to kill + 1, minus what "
    "already arrives first), but only where a round's delta-v and burn time still reach; "
    "reserve-profile rounds beyond what their target needs are diverted before it dies, "
    "sprint rounds never. Measured in seeded rule-based battles (sprint): "
    f"{_B['pct_orphaned']}% of rounds lost their target in flight, {_B['pct_reassigned']}% "
    f"of those were reassigned, {_B['pct_reassigned_hit']}% of the reassigned hit"
    + ("." if _DIVERTED is None else f"; {_DIVERTED}% of diverted reserve rounds hit.")
)


# =============================================================================
# What stopped a round, in the words commanders read
# =============================================================================

# Why a round is gone: the cause of a TORPEDO_INTERCEPTED event. Any other
# cause is a reactor blast or a drive plume.
_LOST_TO = {"collision": "lost in a collision with another round",
            "fragments": "destroyed by a neighbour's explosion"}
ROUND_GONE = ("blown up by PD", "destroyed by blast", *_LOST_TO.values())


def round_stopped_by(event_name: str, data: Dict[str, Any]) -> Optional[str]:
    """The words for an engine event that blinds or destroys a round in flight
    (None: the event does neither). A blinded round flies on and may still hit."""
    if event_name == "PD_TORPEDO_DESTROYED":
        return "blown up by PD"
    if event_name == "TORPEDO_INTERCEPTED":
        return _LOST_TO.get(data.get("cause"), "destroyed by blast")
    if event_name == "PD_TORPEDO_DISABLED" or (
            event_name == "TORPEDO_DAMAGE" and data.get("what") == "guidance"):
        return "blinded"
    return None


# =============================================================================
# Salvos against point defence (measured)
# =============================================================================

def closing_table_text(pd: Dict[str, Any]) -> str:
    """'1 up to 15 km/s, 2 up to 19, ...': turrets that must bear on one round
    by its closing speed (prompts_shared.pd_doctrine_numbers)."""
    rows = [f"{r['turrets']} up to {int(r['closing_kps'])}" for r in pd["closing_table"]]
    return ", ".join([rows[0] + " km/s"] + rows[1:])


def salvo_fact(m: Dict[str, Any] = MEASURED) -> str:
    s = m["salvo"]
    return (f"4 together -> {s['together']}/{s['launched']} hit; the same 4 spaced "
            f"{s['spacing_s']:.0f} s -> {s['spaced']}/{s['launched']}")


def late_blind_fact(m: Dict[str, Any] = MEASURED) -> str:
    """How often a blinded round still hits, by how late it was blinded."""
    late = m["late_blind"]
    soon, far = sorted((k for k in late if k != "runs"), key=float)
    return (f"Measured on an evading battleship: {100 * late[soon] / late['runs']:.0f}% of rounds "
            f"blinded {soon} s before impact still hit, {100 * late[far] / late['runs']:.0f}% of "
            f"those blinded {far} s before.")


def escort_fact(m: Dict[str, Any] = MEASURED) -> str:
    e, runs = m["escorts"], m["runs"]
    n = 6 * runs

    def hits(key):
        return f"{e[key]['hits']}/{n}"
    return (f"launched from rest {hits('0|0')} hit it alone, {hits('0|4')} behind 4 destroyer "
            f"escorts; launched closing at 5 km/s {hits('5|0')} hit it alone (killed in "
            f"{e['5|0']['killed']} of {runs} runs), {hits('5|4')} behind 4 escorts, "
            f"{hits('5|8')} behind 8")


def ring_fact(m: Dict[str, Any] = MEASURED) -> str:
    r = m["rings"]
    kms = sorted((k for k in r if k != "launched"), key=float)
    return (f"4 escorts in a ring of {', '.join(kms[:-1])} or {kms[-1]} km let "
            f"{', '.join(str(r[k]) for k in kms[:-1])} or {r[kms[-1]]} of {r['launched']} rounds through")


def wall_break_fact(m: Dict[str, Any] = MEASURED) -> str:
    w, runs = m["walls"], m["runs"]
    return (f"behind 4 escorts, 12 rounds from one cruiser killed it in {w['4|12|0|1']} of {runs} "
            f"runs from rest, {w['4|12|5|1']} closing at 5 km/s, {w['4|12|10|1']} at 10 km/s; "
            f"behind 8, 24 rounds closing at 5 km/s killed it in {w['8|24|5|1']} from one cruiser, "
            f"{w['8|24|5|3']} from three launching together")


def attack_run_fact(m: Dict[str, Any] = MEASURED) -> str:
    """What the same magazine did fired while drifting and after burning in."""
    a = m["attack_run"]
    far, near, run = a["cruise_2000"], a["cruise_1200"], a["run_1200"]

    def killed(cell):
        return f"{cell['killed'] / a['runs']:.1f}"
    return (f"one torpedo cruiser emptied its magazine at {a['enemies']} evading dreadnoughts: "
            f"drifting in at {far['closing_kps']:.0f} km/s it killed {killed(far)} of them from "
            f"{far['fire_km']} km ({100 * far['blinded'] / far['launched']:.0f}% of the rounds blinded) "
            f"and {killed(near)} from {near['fire_km']} km; after burning in to "
            f"{run['closing_kps']:.0f} km/s, {killed(run)} from {run['fire_km']} km (means of {a['runs']} runs)")


def sizing(case: str, m: Dict[str, Any] = MEASURED) -> tuple:
    """(rounds that killed a lone destroyer, rounds that killed any larger hull) in every run."""
    row = m["sizing"][case]
    most = m["sizing_max"]

    def text(values) -> str:
        return f">{most}" if None in values else str(max(values))
    return text([row["destroyer"]]), text([v for k, v in row.items() if k != "destroyer"])


_FACE = {"nose": "nose", "lateral": "flank", "tail": "tail"}


def _faces(cell: Dict[str, Any]) -> str:
    """'on the tail and flank': the facings that took at least a fifth of the hits."""
    total = sum(cell["faces"].values())
    names = [_FACE.get(f, f) for f, n in cell["faces"].items() if n >= 0.2 * total]
    return "on the " + " and ".join(names) if names else ""


def _cell(cell: Dict[str, Any], energy: bool = True) -> str:
    text = f"{cell['hit_pct']}% hit"
    if cell["hit_pct"] and cell["faces"]:
        text += f" ({_faces(cell)}"
        text += f", ~{cell['kps']:.0f} km/s, ~{cell['gj']} GJ)" if energy else ")"
    text += f", {cell['lost']:g} of {cell['wall']} lost"
    return text


def fleet_defence_fact(m: Dict[str, Any] = MEASURED) -> str:
    """The admiral's TORPEDO DEFENCE, MEASURED lines (seeded fleet battles)."""
    w = m["wall_fleet"]
    far = w["1000|open"]
    first = f" (first at ~{far['first_loss_s']} s)" if far["first_loss_s"] else ""
    return (
        f"- start 500 km: nose-on PADLOCK - {_cell(w['500|static'])}; burning straight away - "
        f"{_cell(w['500|open'])}; the same burn with evade full - {_cell(w['500|open_full'], False)} "
        f"(the overlay keeps the burn and turns no nose round); charging (INTERCEPT) - "
        f"{_cell(w['500|charge'])}.\n"
        f"- start 1000 km: nose-on - {_cell(w['1000|static'], False)}; burning away - "
        f"{_cell(far, False)}{first}; charging - {_cell(w['1000|charge'], False)}. The wall killed "
        f"{w['1000|charge']['boats_lost']:g} boats per battle charging, "
        f"{w['1000|static']['boats_lost']:g} nose-on, {far['boats_lost']:g} burning away.")


def draft_defence_fact(m: Dict[str, Any] = MEASURED) -> str:
    """The same battles for the draft prompt, shorter, and what breaks a wall."""
    w, runs, breaks = m["wall_fleet"], m["runs"], m["walls"]
    return (f"From 500 km a nose-on wall: {_cell(w['500|static'], False)}; burning straight away: "
            f"{_cell(w['500|open'], False)}; charging: {_cell(w['500|charge'], False)}. From 1000 km: "
            f"nose-on lost {w['1000|static']['lost']:g} of {w['1000|static']['wall']}, burning away "
            f"{w['1000|open']['lost']:g}, charging {w['1000|charge']['lost']:g} (and killed "
            f"{w['1000|charge']['boats_lost']:g} boats).\n"
            f"- Those boats launched from a standoff. What breaks a wall is closing speed at launch "
            f"and more rounds at once than its turrets blind: a battleship behind 4 destroyers died "
            f"in {breaks['4|12|0|1']} of {runs} runs to 12 rounds launched from rest and in "
            f"{breaks['4|12|10|1']} to 12 launched closing at 10 km/s.")

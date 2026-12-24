#!/usr/bin/env python3
"""
Measured torpedo / point-defence numbers the commander prompts quote, written
to src/llm/torpedo_facts.json (read by src/llm/torpedo_doctrine.py, bound by
tests/test_doctrine_accuracy.py). Run it again after any change to point
defence, the torpedo body, torpedo guidance or evasion:

    uv run python scripts/torpedo_defence_facts.py --workers 2          # ~2 min

Sections:
- salvo:   4 rounds at an evading 4-turret dreadnought, together and spaced;
- late_blind: rounds that still hit when their guidance dies seconds before impact;
- escorts: 6 rounds at an evading battleship, alone and behind destroyers;
- rings:   the same salvo at 4 escorts close in and far out;
- walls:   what still kills a battleship behind its escorts;
- sizing:  the smallest salvo that killed a lone evading hull in every run;
- attack_run: one torpedo cruiser at five dreadnoughts, drifting in or burning in
  (scripts/torpedo_attack_run.py);
- wall_fleet / link: copied from the two slower fixtures of seeded fleet
  battles (tests/fixtures/admiral_doctrine_facts.json and
  torpedo_link_facts.json). Regenerate those first when they moved:

    OMP_NUM_THREADS=1 uv run python scripts/admiral_doctrine_facts.py torpedo \
        --seeds 1 2 3 --distances 500 1000 --jobs 2 --out OUT               # ~6 min
    uv run python scripts/torpedo_link_facts.py --seeds 3 --workers 2 \
        --fixture tests/fixtures/torpedo_link_facts.json                    # slow
    uv run python scripts/torpedo_defence_facts.py --workers 2 --wall OUT

--wall OUT puts that torpedo grid into the first fixture (its gun half stays).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.physics import Vector3D  # noqa: E402
from src.simulation import (  # noqa: E402
    CombatSimulation, Maneuver, ManeuverType, SimulationEventType, create_ship_from_fleet_data)
import torpedo_attack_run  # noqa: E402

OUT = ROOT / "src" / "llm" / "torpedo_facts.json"
WALL_FIXTURE = ROOT / "tests" / "fixtures" / "admiral_doctrine_facts.json"
LINK_FIXTURE = ROOT / "tests" / "fixtures" / "torpedo_link_facts.json"
FLEET = json.loads((ROOT / "data" / "fleet_ships.json").read_text())

SEEDS = (21, 22, 23)
SALVO_SEEDS = (1, 2, 3, 4, 5, 6)
SALVO_CLOSING = (0.0, 5.0, 12.0)
SPACING_S = 30.0
LATE_BLIND_S = (1.5, 5.0)
LATE_BLIND_RUNS = 60
ESCORT_CASES = [(1200.0, c, n) for c in (0.0, 5.0) for n in (0, 4, 8)]
RINGS_KM = (15.0, 60.0, 120.0)
RUN_SEEDS = tuple(range(1, 9))
# (escorts, rounds, closing km/s, cruisers launching)
WALL_CASES = [(4, 12, 0.0, 1), (4, 12, 5.0, 1), (4, 12, 10.0, 1), (8, 24, 5.0, 1), (8, 24, 5.0, 3)]
SIZING_CASES = [(450.0, 0.0), (1200.0, 5.0)]
SIZING_HULLS = ("destroyer", "cruiser", "battleship", "dreadnought")
SIZING_MAX = 16


def engage(target: str, range_km: float, closing_kps: float, rounds: int, seed: int,
           spacing_s: float = 0.0, escorts: int = 0, cruisers: int = 1, ring_km: float = 30.0) -> dict:
    """Torpedo cruisers launch ``rounds`` at one evading hull, as fast as the
    tubes allow or ``spacing_s`` apart; escort destroyers in a ring around it."""
    sim = CombatSimulation(seed=seed, time_step=0.5, decision_interval=1e9)
    sim.echo = False
    half = closing_kps * 500.0

    def add(ship_id, hull, faction, x, y, v, forward):
        ship = create_ship_from_fleet_data(
            ship_id, hull, faction, FLEET, position=Vector3D(x, y, 0),
            velocity=Vector3D(v, 0, 0), forward=Vector3D(forward, 0, 0))
        sim.add_ship(ship)
        return ship

    victim = add("victim", target, "alpha", 0, 0, half, 1)
    victim.current_maneuver = Maneuver(maneuver_type=ManeuverType.EVASIVE, start_time=0.0,
                                       duration=1e9, throttle=1.0)
    for i in range(escorts):
        a = 2 * math.pi * i / escorts
        add(f"esc{i}", "destroyer", "alpha", ring_km * 1e3 * math.cos(a),
            ring_km * 1e3 * math.sin(a), half, 1)
    for c in range(cruisers):
        add(f"att{c}", "cruiser_torpedo", "beta", range_km * 1e3, c * 15e3, -half, -1)
    launched = hits = 0
    next_s = 0.0
    while sim.current_time < 900.0:
        for c in range(cruisers):
            while (launched < rounds and sim.current_time >= next_s and sim.inject_command(
                    f"att{c}", {"type": "launch_torpedo", "target_id": "victim"})):
                launched += 1
                next_s = sim.current_time + spacing_s
        hits += sum(e.event_type == SimulationEventType.TORPEDO_IMPACT
                    and e.data.get("target_id", e.target_id) == "victim" for e in sim.step())
        if victim.is_destroyed or victim.is_dying or (launched >= rounds and not sim.torpedoes):
            break
    return {"hits": hits, "killed": int(victim.is_destroyed or victim.is_dying)}


def late_blind(seconds: float, seed: int) -> int:
    """One guided round from 500 km at an evading battleship without point
    defence; its guidance burns out ``seconds`` before impact. 1: it still hit."""
    sim = CombatSimulation(seed=seed, time_step=0.5, decision_interval=1e9)
    sim.echo = False
    victim = create_ship_from_fleet_data("victim", "battleship", "alpha", FLEET,
                                         position=Vector3D(0, 0, 0), forward=Vector3D(1, 0, 0))
    victim.point_defense = []
    victim.current_maneuver = Maneuver(maneuver_type=ManeuverType.EVASIVE, start_time=0.0,
                                       duration=1e9, throttle=1.0)
    sim.add_ship(victim)
    sim.add_ship(create_ship_from_fleet_data("att", "cruiser_torpedo", "beta", FLEET,
                                             position=Vector3D(500e3, 0, 0), forward=Vector3D(-1, 0, 0)))
    sim.inject_command("att", {"type": "launch_torpedo", "target_id": "victim"})
    while sim.current_time < 300.0:
        if any(e.event_type == SimulationEventType.TORPEDO_IMPACT for e in sim.step()):
            return 1
        if not sim.torpedoes:
            return 0
        flight = sim.torpedoes[0]
        torp = flight.torpedo
        off = victim.position - torp.position
        closing = (torp.velocity - victim.velocity).dot(off.normalized())
        if not flight.is_disabled and closing > 0 and off.magnitude / closing <= seconds:
            sim._torpedo_lose_guidance(flight, "burn_through")
    return 0


def _late(args: tuple) -> int:
    return late_blind(*args)


def _run(kwargs: dict) -> dict:
    return engage(**kwargs)


def _attack(case) -> dict:
    approach, seed = case
    return torpedo_attack_run.fly(approach, seed, dodge=True)


def attack_run(pool) -> dict:
    out = {"runs": len(RUN_SEEDS), "enemies": len(torpedo_attack_run.STATIONS)}
    for name, (_, _, fire_km) in torpedo_attack_run.APPROACHES.items():
        rows = list(pool.map(_attack, [(name, s) for s in RUN_SEEDS]))
        out[name] = {"fire_km": round(fire_km), **{k: sum(r[k] for r in rows)
                                                  for k in ("killed", "launched", "blinded")},
                     "closing_kps": round(sum(r["closing_kps"] for r in rows) / len(rows), 1)}
    return out


def measure(pool) -> dict:
    def total(cases, key):
        return sum(r[key] for r in pool.map(_run, cases))

    salvo = {}
    for name, spacing in (("together", 0.0), ("spaced", SPACING_S)):
        salvo[name] = total([dict(target="dreadnought", range_km=400.0, closing_kps=c, rounds=4,
                                  seed=s, spacing_s=spacing)
                             for c in SALVO_CLOSING for s in SALVO_SEEDS], "hits")
    salvo.update(launched=4 * len(SALVO_CLOSING) * len(SALVO_SEEDS), spacing_s=SPACING_S)

    late = {f"{t:g}": sum(pool.map(_late, [(t, s) for s in range(1, LATE_BLIND_RUNS + 1)]))
            for t in LATE_BLIND_S}
    late["runs"] = LATE_BLIND_RUNS

    escorts = {}
    for rng, c, n in ESCORT_CASES:
        rows = list(pool.map(_run, [dict(target="battleship", range_km=rng, closing_kps=c,
                                         rounds=6, seed=s, escorts=n) for s in SEEDS]))
        escorts[f"{c:g}|{n}"] = {k: sum(r[k] for r in rows) for k in ("hits", "killed")}

    rings = {f"{km:g}": total([dict(target="battleship", range_km=1200.0, closing_kps=c, rounds=6,
                                    seed=s, escorts=4, ring_km=km) for c in (0.0, 5.0) for s in SEEDS], "hits")
             for km in RINGS_KM}
    rings["launched"] = 6 * 2 * len(SEEDS)

    walls = {f"{n}|{k}|{c:g}|{a}": total([dict(target="battleship", range_km=1200.0, closing_kps=c,
                                               rounds=k, seed=s, escorts=n, cruisers=a)
                                          for s in SEEDS], "killed")
             for n, k, c, a in WALL_CASES}

    sizing = {}
    for rng, c in SIZING_CASES:
        row = {}
        for hull in SIZING_HULLS:
            for k in range(2, SIZING_MAX + 1):
                if total([dict(target=hull, range_km=rng, closing_kps=c, rounds=k, seed=s)
                          for s in SEEDS], "killed") == len(SEEDS):
                    row[hull] = k
                    break
            else:
                row[hull] = None
        sizing[f"{rng:g}|{c:g}"] = row
    return {"runs": len(SEEDS), "salvo": salvo, "late_blind": late, "escorts": escorts, "rings": rings,
            "walls": walls, "sizing": sizing, "sizing_max": SIZING_MAX, "attack_run": attack_run(pool)}


def patch_wall_fixture(out: Path) -> None:
    """Put a fresh torpedo grid into the admiral fixture, keep its gun half."""
    from scripts.admiral_doctrine_facts import FIXTURE_RERUNS
    fixture = json.loads(WALL_FIXTURE.read_text())
    grid = json.loads((out / "torpedo_summary.json").read_text())["modes"]
    keep = next(iter(fixture["torpedo"]["cells"].values())).keys()
    fixture["torpedo"]["cells"] = {k: {kk: v[kk] for kk in keep} for k, v in grid.items()}
    fixture["torpedo"]["battles"] = sum(v["battles"] for v in grid.values())
    for tag, kind in FIXTURE_RERUNS:
        if kind == "torpedo":
            r = json.loads((out / kind / f"{tag}.json").read_text())
            fixture["reruns"][tag] = {
                "winner": r["winner"], "bands": r["bands"], "dead": r["dead"],
                "torpedo": {k: r["torpedo"][k] for k in ("launched", "impacts", "impact_gj", "impact_loc")}}
    WALL_FIXTURE.write_text(json.dumps(fixture, indent=1))


def copied() -> dict:
    """The rounded numbers taken from the two fleet-battle fixtures."""
    cells = {}
    for key, c in json.loads(WALL_FIXTURE.read_text())["torpedo"]["cells"].items():
        attacker, dist, mode = key.split("|")
        if attacker != "torpedo_boats":
            continue
        n = c["impacts"]
        cells[f"{dist}|{mode}"] = {
            "hit_pct": round(100 * n / c["launched"]),
            "kps": round(c["impact_kps_median"], 1), "gj": round(c["impact_gj"] / n) if n else 0,
            "lost": round(c["wall_lost"] / c["battles"], 1), "wall": c["wall_total"] // c["battles"],
            "boats_lost": round(c["boats_lost"] / c["battles"], 1),
            "faces": dict(sorted(c["impact_loc"].items(), key=lambda kv: -kv[1])),
            "first_loss_s": c["median_first_loss_s"] and round(c["median_first_loss_s"])}
    link = json.loads(LINK_FIXTURE.read_text())
    return {"wall_fleet": cells,
            "link": {**{p: {k: round(v) for k, v in link["profiles"][p].items()} for p in link["profiles"]},
                     "launch": {k: round(link["launch"][k]) for k in ("ahead_s", "half_round_s")},
                     "battles": {k: v for k, v in link["battles"].items() if k.startswith("pct_")}}}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--wall", type=Path, help="OUT of admiral_doctrine_facts.py torpedo: update that fixture first")
    ap.add_argument("--copy-only", action="store_true", help="fly nothing, only re-read the two fixtures")
    args = ap.parse_args()
    if args.wall:
        patch_wall_fixture(args.wall)
    facts = json.loads(OUT.read_text()) if args.copy_only else {}
    if not args.copy_only:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            facts = measure(pool)
    facts.update(copied())
    facts = {"about": "Generated by scripts/torpedo_defence_facts.py - do not edit by hand.", **facts}
    OUT.write_text(json.dumps(facts, indent=1) + "\n")
    print(json.dumps({k: v for k, v in facts.items() if k not in ("wall_fleet", "link")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

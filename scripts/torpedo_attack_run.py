#!/usr/bin/env python3
"""
One torpedo cruiser against five unescorted dreadnoughts: is it enough to cruise?

The case behind docs/torpedo-balance.md: a torpedo cruiser that only drifted
toward five dreadnoughts and emptied its tubes killed four of them. The
dreadnoughts hold their nose on it with their guns cold, so only torpedoes,
point defence and evasion are measured.

    uv run python scripts/torpedo_attack_run.py --seeds 6 --jobs 4

Approaches (closing speed is what the launcher brings to the shot):
  cruise_2000  drifts in at 3.7 km/s, fires from 2000 km
  cruise_1200  the same, fires from 1200 km
  run_1200     burns all the way in, fires from 1200 km at ~7 km/s
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.physics import Vector3D  # noqa: E402
from src.simulation import (  # noqa: E402
    CombatSimulation, Maneuver, ManeuverType, SimulationEventType, create_ship_from_fleet_data,
)

# start distance km, burns toward the enemy, fires from km
APPROACHES = {
    "cruise_2000": (2000.0, False, 2000.0),
    "cruise_1200": (1300.0, False, 1200.0),
    "run_1200": (2400.0, True, 1200.0),
}
DREADNOUGHT_KPS, CRUISER_KPS = 1.9, 1.8
# The dreadnoughts' stations in the recorded match, km.
STATIONS = [(-83.5, -111.3, 0.0), (0.0, -107.5, 0.0), (0.0, 0.0, 0.0),
            (-5.0, -53.1, 44.6), (-5.0, -53.1, -44.6)]
TARGET_ORDER = (2, 3, 4, 5, 1)
ROUNDS_PER_TARGET = 12


def fly(approach: str, seed: int, dodge: bool = False) -> Dict[str, Any]:
    distance_km, burn, fire_km = APPROACHES[approach]
    fleet = json.loads((ROOT / "data" / "fleet_ships.json").read_text())
    sim = CombatSimulation(time_step=1.0, decision_interval=1e9, seed=seed)
    sim.echo = False
    for i, station in enumerate(STATIONS, 1):
        ship = create_ship_from_fleet_data(
            f"d{i}", "dreadnought", "alpha", fleet,
            position=Vector3D(*(c * 1000.0 for c in station)),
            velocity=Vector3D(DREADNOUGHT_KPS * 1000.0, 0, 0), forward=Vector3D(1, 0, 0))
        ship.weapons_free = False
        sim.add_ship(ship)
    cruiser = create_ship_from_fleet_data(
        "m", "cruiser_torpedo", "beta", fleet,
        position=Vector3D(distance_km * 1000.0, -50_000.0, 0),
        velocity=Vector3D(-CRUISER_KPS * 1000.0, 0, 0), forward=Vector3D(-1, 0, 0))
    sim.add_ship(cruiser)
    if burn:
        sim.inject_command("m", Maneuver(ManeuverType.HEADING, start_time=0, duration=1e9, throttle=1.0,
                                         heading_direction={"x": -1.0, "y": 0.0, "z": 0.0}))
    for i in range(1, 6):
        sim.inject_command(f"d{i}", Maneuver(ManeuverType.PADLOCK, start_time=0, duration=1e9, throttle=1.0,
                                             target_id="m", evade="dodge" if dodge else None))

    def alive(ship_id: str) -> bool:
        ship = sim.get_ship(ship_id)
        return not (ship.is_destroyed or ship.is_dying)

    ordered, closing_kps, speeds, blinded = 0, 0.0, [], set()
    for _ in range(1500):
        flagship = sim.get_ship("d3")
        range_km = (cruiser.position - flagship.position).magnitude / 1000.0
        targets = [f"d{i}" for i in TARGET_ORDER if alive(f"d{i}")]
        if not targets:
            break
        if 150.0 < range_km < fire_km:
            for _tube in range(4):
                target = targets[(ordered // ROUNDS_PER_TARGET) % len(targets)]
                if not sim.inject_command("m", {"type": "launch_torpedo", "target_id": target}):
                    break
                if not ordered:
                    closing_kps = (cruiser.velocity - flagship.velocity).magnitude / 1000.0
                ordered += 1
        for event in sim.step():
            if event.event_type == SimulationEventType.TORPEDO_IMPACT:
                speeds.append(event.data["impact_speed_kps"])
            elif event.event_type == SimulationEventType.PD_TORPEDO_DISABLED:
                blinded.add(event.data["torpedo_id"])
        launched = sim.metrics.total_torpedoes_launched
        if launched and (range_km < 30.0 or (launched >= 48 and not sim.torpedoes)):
            break
    return {"killed": sum(not alive(f"d{i}") for i in range(1, 6)), "launched": launched,
            "hits": len(speeds), "blinded": len(blinded), "closing_kps": closing_kps,
            "impact_kps": sum(speeds) / len(speeds) if speeds else 0.0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cells = [(a, s, d) for a in APPROACHES for d in (False, True) for s in range(1, args.seeds + 1)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(fly, *zip(*cells)))
    print(f"{'approach':>12} {'targets':>7} {'closing':>8} {'launched':>8} {'hits':>5} {'blinded':>7} "
          f"{'impact':>9} {'killed of 5':>11}   per seed")
    for approach in APPROACHES:
        for dodge in (False, True):
            got = [r for r, (a, _, d) in zip(rows, cells) if (a, d) == (approach, dodge)]

            def mean(key: str) -> float:
                return sum(r[key] for r in got) / len(got)
            print(f"{approach:>12} {'dodge' if dodge else 'coast':>7} {mean('closing_kps'):4.1f} km/s "
                  f"{mean('launched'):8.0f} {mean('hits'):5.1f} {mean('blinded'):7.1f} "
                  f"{mean('impact_kps'):4.1f} km/s {mean('killed'):11.1f}   {[r['killed'] for r in got]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

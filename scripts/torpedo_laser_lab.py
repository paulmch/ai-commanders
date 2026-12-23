#!/usr/bin/env python3
"""
What point-defence lasers do to one torpedo (src/torpedo_body.py), without a battle.

    uv run python scripts/torpedo_laser_lab.py

Prints the light each part takes, then flies a round past / at a group of turrets
and lists where it goes blind and what becomes of it. Use it when a constant marked
(balance) moves; what that does to battles: scripts/torpedo_attack_run.py and
scripts/draft_tournament.py.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import Counter
from pathlib import Path
from typing import List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import torpedo_body as body_model  # noqa: E402
from src.physics import Vector3D  # noqa: E402
from src.pointdefense import PDLaser  # noqa: E402
from src.torpedo import Torpedo, TorpedoSpecs  # noqa: E402

LASER = PDLaser()


def fly(turrets: int, closing_kps: float, aside_km: float, fuel_kg: float, seed: int
        ) -> Tuple[Optional[float], str]:
    """One round flying straight along +x at `closing_kps`; `turrets` stand
    `aside_km` off its line. Returns (range at which it went blind, what became of it)."""
    rng = random.Random(seed)
    torp = Torpedo(specs=TorpedoSpecs(), position=Vector3D(-LASER.range_km * 1000.0, 0.0, 0.0),
                   velocity=Vector3D(closing_kps * 1000.0, 0.0, 0.0), target_id="t")
    torp.lose_propellant(torp.propellant_kg - fuel_kg)
    body = body_model.TorpedoBody()
    body.point(Vector3D(1.0, 0.0, 0.0))
    blind_km, end = None, "nothing"
    while torp.position.x < 0.0:
        line = Vector3D(0.0, aside_km * 1000.0, 0.0) - torp.position
        km = line.magnitude / 1000.0
        if km <= LASER.range_km:
            beam = LASER.irradiance(km)
            aim = body.aims([("ship", line.normalized(), turrets * beam)], torp.propellant_kg)["ship"]
            for _ in range(turrets):
                body.light(line.normalized(), aim, beam, LASER.spot_radius_m(km))
        for fault in body.heat(1.0, torp, rng):
            if fault["what"] == "guidance":
                blind_km, end = km, "blind"
            elif fault["what"] == "leak":
                end = "leak"
            elif fault["what"] == "explosion":
                return blind_km if blind_km is not None else km, "explodes"
        torp.position = torp.position + Vector3D(closing_kps * 1000.0, 0.0, 0.0)
    return blind_km, end


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fuel", type=float, default=70.0,
                    help="fuel left (kg); 70 is typical at the end of a terminal burn, 2950 is full")
    ap.add_argument("--seeds", type=int, default=10)
    args = ap.parse_args()

    fresh = body_model.TorpedoBody()
    print("Light until something gives way, MJ per m2 across the beam (no losses):")
    print(f"  guidance, from ahead     {body_model.guidance_fluence() / 1e6:6.0f}")
    print(f"  guidance, from the side  {body_model.guidance_fluence(from_ahead=False) / 1e6:6.0f}")
    for name in body_model.TANKS:
        print(f"  {name}, from the side  {fresh.fluence_left(name, 0) / 1e6:6.0f}")
    print(f"One turret gives {LASER.irradiance(200.0) / 1e6:.1f} / {LASER.irradiance(100.0) / 1e6:.1f} / "
          f"{LASER.irradiance(50.0) / 1e6:.1f} MW per m2 at 200 / 100 / 50 km.")

    for aside_km, title in ((0.0, "Straight at the turrets"), (70.0, "Turrets 70 km beside its course")):
        print(f"\n{title}, {args.fuel:.0f} kg of fuel left: range at which it goes blind (km), and its end")
        print("  km/s  " + "".join(f"{n:>3} turrets        " for n in (1, 2, 4, 8)))
        for closing in (8.0, 12.0, 17.0, 26.0):
            cells: List[str] = []
            for turrets in (1, 2, 4, 8):
                got = [fly(turrets, closing, aside_km, args.fuel, s) for s in range(args.seeds)]
                blind = [km for km, _ in got if km is not None]
                mean = f"{sum(blind) / len(blind):4.0f}" if blind else "   -"
                cells.append(f"{mean} {Counter(end for _, end in got).most_common(1)[0][0]:<13}")
            print(f"  {closing:4.0f}  " + " ".join(cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

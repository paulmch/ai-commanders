#!/usr/bin/env python3
"""
Regenerate the free demo recordings of the replay viewer (no LLM calls).

    uv run python scripts/make_demo_recordings.py --list
    uv run python scripts/make_demo_recordings.py --out /tmp/demos          # look first
    uv run python scripts/make_demo_recordings.py --only torpedo_lasers_demo --seed 3 --out /tmp/demos
    uv run python scripts/make_demo_recordings.py                           # data/recordings

Seeds are fixed and the wall clock and the temporary folder are kept out of the
file, so the same checkout writes the same bytes every time. The relay
battles in data/recordings/ were paid for: this script refuses to write them.

After replacing a demo, its duration and ship count in
visualizer/src/ReplayGallery.js have to match (visualizer/tests/replay_gallery.test.js).
"""

import argparse
import contextlib
import math
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from generate_test_battle import (  # noqa: E402
    HudCommsRunner, ScriptedBattleRunner, ScriptedCaptain, gun_duel, launch_showcase, torpedo_strike)
from src.llm.battle_runner import BattleConfig, LLMBattleRunner, load_fleet_data  # noqa: E402
from src.llm.captain import LLMCaptainConfig  # noqa: E402
from src.llm.fleet_config import BattleFleetConfig  # noqa: E402
from src.llm.heuristic_captain import HEURISTIC_MODEL  # noqa: E402
from src.llm.prompts import CaptainPersonality  # noqa: E402
from src.recording_io import dump_recording, load_recording  # noqa: E402

PAID = ("opus_vs_sol_relay", "sonnet_vs_qwen_relay", "christmas_rematch_sonnet_vs_helium",
        "opus_vs_neon_relay")
RECORDED_AT = "2026-12-23T00:00:00"     # instead of the wall clock


def duel(scenario, seed, tmp, **overrides):
    """A scripted 1v1 of generate_test_battle.py."""
    config, alpha, beta, alpha_script, beta_script = scenario()
    for key, value in dict(seed=seed, recording_dir=tmp, verbose=False, **overrides).items():
        setattr(config, key, value)
    return ScriptedBattleRunner(config=config, alpha_config=alpha, beta_config=beta, client=None,
                                alpha_script=alpha_script, beta_script=beta_script)


def fleet(runner, title, alpha, beta, seed, tmp, *, distance_km, time_limit_s, max_checkpoints, doctrine=None):
    """A fleet battle without admirals; `alpha` / `beta` are lists of ship()."""
    common = dict(initial_distance_km=distance_km, time_limit_s=time_limit_s, personality_selection=False,
                  max_checkpoints=max_checkpoints, record_sim_trace=True, seed=seed)
    fleets = BattleFleetConfig.from_dict(
        dict(common, battle_name=title, alpha_fleet={"ships": alpha}, beta_fleet={"ships": beta}))
    config = BattleConfig(**common, record_predictions=True, recording_dir=tmp, verbose=False,
                          heuristic_doctrine={"alpha": doctrine, "beta": doctrine} if doctrine else {})
    unused = LLMCaptainConfig(name="-", ship_name="-", model=HEURISTIC_MODEL, personality=CaptainPersonality.BALANCED)
    return runner(config=config, alpha_config=unused, beta_config=unused, client=None, fleet_config=fleets)


def ship(ship_type, name, x, y, z=0.0, model=HEURISTIC_MODEL):
    return dict(ship_type=ship_type, ship_name=name, captain_name="Captain " + name.split(" ", 1)[1],
                model=model, position=dict(x=x, y=y, z=z))


def fleet_showcase(seed, tmp):
    """
    About 160 points a side at the prices of December 25, 2026: a siege
    dreadnought with two cruisers and two frigates against a battle line, flown
    by the tactical rule-based captains, with a scripted command net
    (HudCommsRunner). The rosters are written out here because draft prices
    follow the engine. Beta won with every one of seeds 1-21; this seed shows
    losses on both sides, spread over the battle.
    """
    alpha = [ship("battleship", "TIS Resolute", -150, -28, -6), ship("battlecruiser", "TIS Valiant", -158, -14),
             ship("battlecruiser", "TIS Vanguard", -150, 0, 6), ship("destroyer", "TIS Falchion", -158, 14, -6),
             ship("corvette", "TIS Dart", -150, 28)]
    beta = [ship("dreadnought_siege", "OCS Colossus", 150, -28, -6), ship("cruiser", "OCS Saber", 158, -14),
            ship("cruiser", "OCS Lancer", 150, 0, 6), ship("frigate", "OCS Ward-1", 158, 14, -6),
            ship("frigate", "OCS Ward-2", 150, 28)]
    return fleet(HudCommsRunner, "Fleet Showcase: Siege Dreadnought vs. Battle Line", alpha, beta, seed, tmp,
                 distance_km=300.0, time_limit_s=480.0, max_checkpoints=16, doctrine="tactical")


class ScriptedFleetRunner(LLMBattleRunner):
    """Fleet battle whose captains follow `scripts` ({ship name: Script})."""
    scripts = {}

    def _make_captain(self, captain_config, faction=None):
        return ScriptedCaptain(captain_config, self.scripts.get(captain_config.ship_name, {}))


def torpedo_lasers(seed, tmp):
    """
    Point defence against torpedoes from two sides: a torpedo cruiser fires
    spread salvos at a battleship, whose lasers meet them nose-on, while its
    escort stands off the approach line, well ahead, and burns into their flanks
    as they pass. Closer to the battleship an escort sees noses only.
    """
    range_km = 340.0            # cruiser to battleship at T+0
    closing_kps = 1.2           # the battleship group coasts toward the cruiser
    escorts = [("frigate", "OCS Ward", 70.0, 150.0)]    # hull, name, km to the side, km ahead of the battleship
    salvos = {                  # checkpoint (every 30 s from T+0): (target, rounds), 4 tubes in all
        1: [("beta_1", 4)],
        2: [("beta_1", 3), ("beta_2", 1)],
        3: [("beta_1", 4)]}
    time_limit_s = 150.0

    toward = {"x": 1.0, "y": 0.0, "z": 0.0}
    script = {cp: [("launch_torpedo", {"target_id": t, "count": n, "override_check": True}) for t, n in shots]
              for cp, shots in salvos.items()}
    script[1] = [("set_heading", {"direction": toward, "throttle": 0.1})] + script[1]
    x = range_km / 2
    alpha = [ship("cruiser_torpedo", "TIS Harpoon", -x, 0, model="scripted-torpedo")]
    beta = [ship("battleship", "OCS Sovereign", x, 0, model="scripted-defender")]
    beta += [ship(hull, name, x - ahead, side, model="scripted-defender") for hull, name, side, ahead in escorts]
    for s in beta:
        s["velocity"] = dict(x=-closing_kps, y=0.0, z=0.0)
    runner = fleet(ScriptedFleetRunner, "Torpedoes against lasers", alpha, beta, seed, tmp, distance_km=range_km,
                   time_limit_s=time_limit_s, max_checkpoints=math.ceil(time_limit_s / 30))
    runner.scripts = {"TIS Harpoon": script}
    return runner


def attack_run(seed, tmp):
    """
    How a torpedo cruiser is meant to be flown: already fast when it fires, one
    wave after the other at one dreadnought at a time. The rounds cross the
    lasers' whole range in about 12 s, so the 14 turrets blind two in three and
    the rest get through. The dreadnoughts' guns fire all the while.

    The outcome hangs on a few rounds, and the demo shows the cruiser's best
    day: of seeds 1-16 only this one kills everybody, six more kill one to three
    ships, and nine kill nobody (in two of those the cruiser dies).
    """
    range_km, aside_km = 1200.0, 90.0       # cruiser to the middle dreadnought at T+0, and its line past them
    run_kps, meet_kps = 6.5, 1.0
    waves = {                               # checkpoint: (target, rounds); 4 tubes, a volley every 12 s
        1: [("beta_1", 12)], 2: [("beta_2", 12)], 3: [("beta_3", 12)],
        4: [("beta_1", 4), ("beta_2", 4), ("beta_3", 4)]}
    said = {
        "TIS Harpoon": {1: "Harpoon to Colossus. This is your only warning: break formation.",
                        4: "Harpoon, last wave away. Keep your heads down."},
        "OCS Colossus": {1: "One cruiser? All ships, face the enemy, fire at will.",
                         3: "Colossus to all ships: rounds inbound, every laser on them!"}}
    time_limit_s = 210.0
    checkpoints = math.ceil(time_limit_s / 30)

    x = range_km / 2
    alpha = [ship("cruiser_torpedo", "TIS Harpoon", -x, aside_km, model="scripted-torpedo")]
    beta = [ship(hull, name, x + ahead, side, up, model="scripted-defender") for hull, name, ahead, side, up in (
        ("dreadnought", "OCS Colossus", 0, 0, 0), ("dreadnought", "OCS Bastion", 25, -60, 20),
        ("dreadnought", "OCS Leviathan", 25, 60, -20), ("frigate", "OCS Ward", -90, 30, 0))]
    for s, speed in [(alpha[0], run_kps)] + [(s, -meet_kps) for s in beta]:
        s["velocity"] = dict(x=speed, y=0.0, z=0.0)
    orders = {cp: [("launch_torpedo", {"target_id": t, "count": n, "override_check": True}) for t, n in shots]
              for cp, shots in waves.items()}
    orders[1].insert(0, ("set_heading", {"direction": {"x": 1.0, "y": 0.0, "z": 0.0}, "throttle": 1.0,
                                         "evade": "dodge"}))
    stand = [("set_maneuver", {"maneuver_type": "PADLOCK", "target_id": "alpha_1"}),
             ("set_weapons_order", {"spinal_mode": "FIRE_WHEN_OPTIMAL", "turret_mode": "FIRE_WHEN_OPTIMAL",
                                    "spinal_min_probability": 0.1, "turret_min_probability": 0.1})]
    scripts = {"TIS Harpoon": orders,
               **{s["ship_name"]: {cp: list(stand) for cp in range(1, checkpoints + 1)} for s in beta}}
    for name, lines in said.items():
        for cp, text in lines.items():
            scripts[name][cp].append(("send_message", {"message": text}))
    runner = fleet(ScriptedFleetRunner, "Attack run", alpha, beta, seed, tmp, distance_km=range_km,
                   time_limit_s=time_limit_s, max_checkpoints=checkpoints)
    runner.scripts = scripts
    return runner


# name: (seed, function(seed, recording folder) -> runner)
DEMOS = {
    "p5_launch_sequence_demo": (42, lambda *a: duel(torpedo_strike, *a)),
    "p5_plume2_launch_showcase": (11, lambda *a: duel(launch_showcase, *a)),
    "showcase_fleet_battle": (4, fleet_showcase),
    "showcase_gun_duel": (7, lambda *a: duel(gun_duel, *a)),
    # the strike script again, without the predicted paths: both ships are hit hard, the cruiser survives
    "terminal_burn_demo": (19, lambda *a: duel(torpedo_strike, *a, max_checkpoints=12, record_predictions=False)),
    "torpedo_attack_run_demo": (13, attack_run),
    "torpedo_lasers_demo": (3, torpedo_lasers),
}


def make(name, seed, out, verbose=False):
    """Fly one demo and write out/<name>.json.gz; returns the recording."""
    if name in PAID or name not in DEMOS:
        raise SystemExit(f"{name}: not a demo this script may write")
    with tempfile.TemporaryDirectory() as tmp, open(os.devnull, "w") as null:
        with contextlib.redirect_stdout(sys.stdout if verbose else null):
            result = DEMOS[name][1](seed, tmp).run_battle(load_fleet_data())
        rec = load_recording(result.recording_file)
    rec["recorded_at"] = RECORDED_AT
    rec["provenance"]["config"]["recording_dir"] = "data/recordings"
    dump_recording(rec, Path(out) / f"{name}.json.gz")
    return rec


def summary(rec):
    count = Counter(e["event_type"] for e in rec["events"])
    torps = {"launched": "torpedo_launched", "hit": "torpedo_impact", "blinded": "pd_torpedo_disabled",
             "destroyed": "pd_torpedo_destroyed"}
    ships = [s for side in ("alpha", "beta") for s in rec[f"{side}_fleet"].get("ships", [])]
    names = {s["ship_id"]: s["ship_name"] for s in ships} or {s: rec[f"{s}_ship"] for s in ("alpha", "beta")}
    lines = [f"  {rec['duration_s']:g} s, {len(names)} ships, "
             f"winner {rec['winner'] or 'none'} ({rec['result_reason']})",
             "  torpedoes: " + ", ".join(f"{count[event]} {word}" for word, event in torps.items())]
    # whatever else the engine records about them (blast kills, tank breaches, ...)
    other = {k: n for k, n in sorted(count.items())
             if "torpedo" in k and k not in torps.values() and k != "torpedo_ignition"}
    if other:
        lines.append("  also: " + ", ".join(f"{n} {k}" for k, n in other.items()))
    lines += [f"  T+{e['timestamp']:g} {e['event_type'][5:]}: {names.get(e['ship_id'], e['ship_id'])} ({e['ship_id']})"
              for e in rec["events"] if e["event_type"] in ("ship_dying", "ship_destroyed")]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", metavar="NAME", default=list(DEMOS), help="only these demos")
    parser.add_argument("--out", default=str(ROOT / "data/recordings"), help="folder (default data/recordings)")
    parser.add_argument("--seed", type=int, help="try another seed (then put it into DEMOS)")
    parser.add_argument("--list", action="store_true", help="list the demos and their seeds")
    parser.add_argument("-v", "--verbose", action="store_true", help="show the engine's combat log")
    args = parser.parse_args()
    if args.list:
        print("\n".join(f"{name}  seed {seed}" for name, (seed, _) in DEMOS.items()))
        return 0
    for name in args.only:
        if name in PAID:
            parser.error(f"{name} is a paid LLM battle and is never regenerated")
        if name not in DEMOS:
            parser.error(f"unknown demo {name} (see --list)")
    for name in args.only:
        seed = DEMOS[name][0] if args.seed is None else args.seed
        rec = make(name, seed, args.out, args.verbose)
        print(f"{name} (seed {seed})\n{summary(rec)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

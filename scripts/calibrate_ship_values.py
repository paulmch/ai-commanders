#!/usr/bin/env python3
"""
Measure what each gun hull is worth: every class fights every other class.

The draft price of a gun hull follows its data (src/llm/ship_value.py: how hard
it hits x how long it lives). This script measures what that formula misses.
For every pair of gun hulls it fights fleets of one class against fleets of the
other, at two head counts on either side of an even fight, both side
assignments, rule-based captains, no LLM. From how much of each fleet is left
(mean hull integrity, a lost ship counts 0 - no price enters) it fits one value
per class:

    left(A) - left(B) = tanh(slope x ln((n_A x value_A) / (n_B x value_B)))

and writes value / formula as the class's correction to
data/ship_value_calibration.json, which the price rule multiplies in. The
reference hull (the battleship) stays at 1.

    # fight (cached in --out, resumable) and print the fit
    uv run python scripts/calibrate_ship_values.py --seeds 3 --out values.jsonl
    # a second round at head counts that are even by the first one's fit
    uv run python scripts/calibrate_ship_values.py --seeds 5 --seed-start 101 --out values.jsonl --refine
    # write the corrections
    uv run python scripts/calibrate_ship_values.py --out values.jsonl --fit-only --write
    # do equal points give even fights at the prices in force? (fresh seeds; these
    # battles can then join the cache and sharpen the fit)
    uv run python scripts/calibrate_ship_values.py --check --seeds 3 --seed-start 501 --out check.jsonl

Run it again when tests/test_ship_value.py says a hull has moved too far from
the ship that was measured.
"""

from __future__ import annotations

import os
import sys

_PINNED_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
if __name__ == "__main__" and any(os.environ.get(k) != v for k, v in _PINNED_ENV.items()):
    os.environ.update(_PINNED_ENV)
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import json
import math
import multiprocessing as mp
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import draft_tournament as tourney  # noqa: E402  (battle plumbing)

ROOT = tourney.ROOT
MAX_SHIPS = 8
# Fleets this size (in points of the values used to match them) are what a side
# buys at the usual budgets.
FLEET_POINTS = (90.0, 260.0)
ODDS = 1.15                   # head counts on either side of an even fight


def head_counts(a: float, b: float, odds: float) -> Tuple[int, int]:
    """Ships of values a and b per side whose totals come closest to `odds` : 1."""
    best = None
    for m in range(1, MAX_SHIPS + 1):
        for n in range(1, MAX_SHIPS + 1):
            low, high = sorted((m * a, n * b))
            miss = abs(math.log(m * a / (n * b) / odds))
            outside = low < FLEET_POINTS[0] or high > FLEET_POINTS[1]
            key = (round(miss, 2) + (0.1 if outside else 0.0), m + n)
            if best is None or key < best[0]:
                best = (key, (m, n))
    return best[1]


def make_tasks(hulls: Sequence[str], values: Dict[str, float], args: argparse.Namespace,
               src: str) -> List[Dict[str, Any]]:
    tasks: Dict[str, Dict[str, Any]] = {}
    costs = tourney.calib.ENGINE["fleet_draft"].SHIP_POINT_COSTS
    for i, a in enumerate(hulls):
        for b in hulls[i + 1:]:
            counts = {head_counts(values[a], values[b], odds) for odds in args.odds}
            for m, n in sorted(counts):
                for seed in range(args.seed_start, args.seed_start + args.seeds):
                    for alpha, beta in (([a] * m, [b] * n), ([b] * n, [a] * m)):
                        key = tourney.battle_key(src, alpha, beta, seed, args, costs)
                        tasks[key] = dict(
                            key=key, src=src, budget=1000, seed=seed, alpha_roster=alpha, beta_roster=beta,
                            distance_km=args.distance, time_limit_s=args.time_limit,
                            max_checkpoints=args.max_checkpoints, battle_timeout=3600)
    return list(tasks.values())


def fight(tasks: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    done = tourney.calib.load_results(args.out)
    todo = [t for t in tasks if t["key"] not in done]
    print(f"{len(tasks)} battles, {len(tasks) - len(todo)} cached, {len(todo)} to fight", flush=True)
    todo.sort(key=lambda t: -(len(t["alpha_roster"]) + len(t["beta_roster"])))
    started = time.time()
    if not todo:
        return
    with open(args.out, "a") as fh, mp.get_context("fork").Pool(
            processes=min(args.workers, len(todo)), maxtasksperchild=1) as pool:
        for i, rec in enumerate(pool.imap_unordered(tourney.run_battle, todo), 1):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if rec.get("error"):
                print("ERROR", rec["error"], flush=True)
            if i % 40 == 0 or i == len(todo):
                print(f"[{i}/{len(todo)} {time.time() - started:.0f}s]", flush=True)


def rows_of(results: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    """One row per battle, seen from its first class in alphabetical order."""
    rows = []
    for r in results.values():
        if r.get("error") or "hull_left" not in r:
            continue
        fleets = {f: (r[f"{f}_roster"][0], len(r[f"{f}_roster"]),
                      sum(r["hull_left"][f]) / len(r[f"{f}_roster"])) for f in ("alpha", "beta")}
        x, y = sorted(fleets, key=lambda f: fleets[f][0])
        win = 0.5 if r["winner"] is None else float(r["winner"] == x)
        rows.append(dict(a=fleets[x][0], b=fleets[y][0], m=fleets[x][1], n=fleets[y][1],
                         margin=fleets[x][2] - fleets[y][2], win=win))
    return rows


def fit(rows: List[Dict[str, Any]], hulls: Sequence[str], reference: str) -> Tuple[Dict[str, float], float]:
    """Least squares over ln(value) of every hull but the reference, and the slope."""
    free = [h for h in hulls if h != reference]
    index = {h: i for i, h in enumerate(free)}
    x = np.zeros(len(free) + 1)
    x[-1] = 1.0
    log_count = np.array([math.log(r["m"] / r["n"]) for r in rows])
    margin = np.array([r["margin"] for r in rows])
    design = np.zeros((len(rows), len(free)))
    for k, r in enumerate(rows):
        for hull, sign in ((r["a"], 1.0), (r["b"], -1.0)):
            if hull in index:
                design[k, index[hull]] += sign
    for _ in range(200):
        edge = log_count + design @ x[:-1]
        model = np.tanh(x[-1] * edge)
        slope = 1.0 - model ** 2
        jacobian = np.column_stack([design * (slope * x[-1])[:, None], slope * edge])
        step = np.linalg.solve(jacobian.T @ jacobian + 1e-3 * np.eye(len(x)), jacobian.T @ (margin - model))
        x += np.clip(step, -0.2, 0.2)
        if np.abs(step).max() < 1e-6:
            break
    values = {h: math.exp(x[index[h]]) if h in index else 1.0 for h in hulls}
    return values, float(x[-1])


def spread(rows: List[Dict[str, Any]], hulls: Sequence[str], reference: str, draws: int = 200) -> Dict[str, float]:
    """Relative 1-sigma of every value, resampling whole matchups (they differ more than their seeds)."""
    cells: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((r["a"], r["b"], r["m"], r["n"]), []).append(r)
    rng, keys, logs = random.Random(1), sorted(cells), []
    for _ in range(draws):
        sample = [r for k in (rng.choice(keys) for _ in keys) for r in cells[k]]
        values, _ = fit(sample, hulls, reference)
        logs.append([math.log(values[h]) for h in hulls])
    return dict(zip(hulls, np.std(np.array(logs), axis=0)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="JSONL battle cache")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seed-start", type=int, default=1)
    ap.add_argument("--hulls", type=lambda s: s.split(","), default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--distance", type=float, default=500.0)
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--max-checkpoints", type=int, default=20)
    ap.add_argument("--refine", action="store_true", help="match head counts by the fit of the battles in --out")
    ap.add_argument("--check", action="store_true", help="equal points at the prices in force, no fit")
    ap.add_argument("--fit-only", action="store_true")
    ap.add_argument("--write", action="store_true", help="write data/ship_value_calibration.json")
    args = ap.parse_args()

    tourney.calib.load_engine(ROOT)
    from src.llm import ship_value
    fleet_draft, fleet_data = tourney.calib.ENGINE["fleet_draft"], tourney.calib.ENGINE["fleet_data"]
    reference = ship_value.REFERENCE_HULL
    hulls = args.hulls or [h for h in fleet_data["ships"] if ship_value.has_guns(h, fleet_data)]
    turrets = {h: sum(w.get("type") == "pd_laser" for w in fleet_data["ships"][h]["weapons"]) for h in hulls}
    formula = {h: ship_value.fight_value(h, fleet_data) for h in hulls}
    pd_points = {h: fleet_draft.PD_POINTS_PER_TURRET * turrets[h] for h in hulls}
    points = {h: fleet_draft.FIGHT_POINTS * formula[h] + pd_points[h] for h in hulls}
    reference_points = fleet_draft.FIGHT_POINTS + pd_points[reference]
    src = tourney.source_id(ROOT)

    args.odds = (1.0,) if args.check else (ODDS, 1.0 / ODDS)
    matched = {h: float(fleet_draft.SHIP_POINT_COSTS[h]) for h in hulls} if args.check else points
    if args.refine:
        values, _ = fit(rows_of(tourney.calib.load_results(args.out)), hulls, reference)
        matched = {h: reference_points * values[h] for h in hulls}
    if not args.fit_only:
        fight(make_tasks(hulls, matched, args, src), args)

    rows = rows_of(tourney.calib.load_results(args.out))
    if args.check:
        print("\nequal points at the prices in force: share of its battles each class wins / hull it has more left")
        price = fleet_draft.SHIP_POINT_COSTS
        for h in hulls:
            mine = [(r["win"], r["margin"]) if r["a"] == h else (1 - r["win"], -r["margin"])
                    for r in rows if h in (r["a"], r["b"])]
            print(f"  {h:18s} {price[h]:3d} pts  {np.mean([w for w, _ in mine]):4.0%}  "
                  f"{np.mean([m for _, m in mine]):+.2f}  ({len(mine)} battles)")
    else:
        values, slope = fit(rows, hulls, reference)
        sigma = spread(rows, hulls, reference)
        print(f"\n{len(rows)} battles, slope {slope:.2f}")
        table = {}
        for h in hulls:
            target = reference_points * values[h]
            correction = round((target - pd_points[h]) / (fleet_draft.FIGHT_POINTS * formula[h]), 2)
            table[h] = dict(formula=round(formula[h], 3), correction=correction, sigma=round(float(sigma[h]), 2),
                            battles=sum(h in (r["a"], r["b"]) for r in rows))
            print(f"  {h:18s} formula {points[h]:5.1f} pts   battles {target:5.1f} +-{100 * sigma[h]:.0f} %   "
                  f"correction {correction:.2f}")
        if args.write:
            data = {"description": "Measured correction of the gun hulls' fight value (src/llm/ship_value.py). "
                                   "Written by scripts/calibrate_ship_values.py; do not edit by hand.",
                    "reference": reference, "battles": len(rows), "slope": round(slope, 2), "hulls": table}
            ship_value.CALIBRATION_PATH.write_text(json.dumps(data, indent=2) + "\n")
            print("wrote", ship_value.CALIBRATION_PATH)

    pairs: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for r in rows:
        pairs.setdefault((r["a"], r["b"], r["m"], r["n"]), []).append(r)
    print("\nmatchups (first fleet's wins, hull it has more left)")
    for (a, b, m, n), group in sorted(pairs.items()):
        print(f"  {m} {a:18s} v {n} {b:18s} {np.mean([r['win'] for r in group]):4.0%} "
              f"{np.mean([r['margin'] for r in group]):+.2f}  ({len(group)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

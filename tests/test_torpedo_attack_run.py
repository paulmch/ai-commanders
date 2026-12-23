"""
The case behind docs/torpedo-balance.md: one torpedo cruiser that merely drifted
at five unescorted dreadnoughts killed four of them. Cruising must stay a poor
way to use torpedoes and an attack run a good one (scripts/torpedo_attack_run.py,
seeds 1-8: 0.9 and 3.6 of 5 killed on average, 5.0 and 5.0 before 2026-12-23).
"""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "torpedo_attack_run.py"


@pytest.fixture(scope="module")
def fly():
    spec = importlib.util.spec_from_file_location("torpedo_attack_run", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.fly


def test_cruising_wastes_the_magazine_and_an_attack_run_pays(fly):
    seeds = (1, 2, 4)
    cruise = [fly("cruise_1200", s) for s in seeds]
    run = [fly("run_1200", s) for s in seeds]
    assert all(r["launched"] == 48 for r in cruise + run)
    assert sum(r["killed"] for r in cruise) / len(seeds) <= 1.5, cruise
    assert all(r["killed"] >= 3 for r in run), run
    assert min(r["impact_kps"] for r in run) > max(r["impact_kps"] for r in cruise) + 2.0

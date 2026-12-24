"""Configuration, result dataclasses, and scoring helpers for LLMBattleRunner."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from .victory import BattleOutcome
from .fleet_config import validate_battle_options

def _thermal_trace_fields(ship: Any) -> Dict[str, Any]:
    """
    sim_trace heat telemetry (data contract, all optional):
      heat      stored heat / sink capacity (3 dp, may exceed 1.0)
      rad       physical radiator extension in [0, 1] (0 retracted, 0.5 partial,
                1 full extended, ramping linearly over RADIATOR_TRANSITION_TIME_S)
      heat_rate smoothed net change of stored heat, GW (signed, 3 dp)
      rad_out   GW the radiators actually rejected this frame (3 dp; 0 when
                fully retracted, when nothing is left to reject, or once the
                ship is dying/destroyed and its thermal plant has stopped)
    """
    thermal = getattr(ship, 'thermal_system', None)
    if thermal is None:
        return {}
    alive = not ship.is_destroyed and not getattr(ship, 'is_dying', False)
    ext = thermal.radiator_extension
    return {
        "heat": round(thermal.heat_fraction, 3),
        "rad": 0 if ext <= 0.0 else (1 if ext >= 1.0 else round(ext, 3)),
        "heat_rate": round(thermal.heat_rate_gw, 3) if alive else 0.0,
        "rad_out": round(thermal.rad_out_gw, 3) if (alive and thermal.rad_out_gw > 0.0) else 0.0,
    }



# Time-limit "tactical advantage" value of each hull class. Every hull in
# data/fleet_ships.json needs an entry: a missing one (the torpedo cruiser and
# the siege dreadnought were) silently scored as a destroyer, so losing a siege
# dreadnought cost its fleet 30 points instead of 105.
SHIP_CLASS_VALUES = {
    "corvette": 10,
    "frigate": 15,
    "destroyer": 20,
    "cruiser": 30,
    "cruiser_torpedo": 30,
    "battlecruiser": 40,
    "battleship": 50,
    "dreadnought": 70,
    "dreadnought_siege": 70,
}


# Time-limit tactical score of a SURVIVING ship that battle damage left
# combat-ineffective (src/battle_damage.py): its hull-remaining term is
# multiplied by these. A hull whose every gun mount and torpedo tube is
# wrecked, or that cannot burn, is worth less than an intact one even at full
# hull integrity. Magazines fired dry do not count: spending ammunition must
# not cost score.
DISARMED_SHIP_SCORE_FACTOR = 0.25
ADRIFT_SHIP_SCORE_FACTOR = 0.5


def surviving_ship_score_factor(ship) -> float:
    """Multiplier on a surviving ship's hull-remaining score."""
    from ..battle_damage import ship_disarmed_by_damage
    factor = 1.0
    if ship_disarmed_by_damage(ship):
        factor *= DISARMED_SHIP_SCORE_FACTOR
    engine = getattr(ship, "engine_effectiveness", 1.0)
    if isinstance(engine, (int, float)) and engine <= 0.0:
        factor *= ADRIFT_SHIP_SCORE_FACTOR
    return factor


def ship_class_value(ship_type: str) -> float:
    """
    Tactical-advantage value of a hull: its DRAFT PRICE (balance, pass 5).

    The time-limit verdict used to weigh hulls with SHIP_CLASS_VALUES alone,
    a hand-typed table unrelated to what a hull costs: a 7-point frigate
    scored 15 and a 55-point dreadnought 70, so at equal points a frigate
    screen out-scored a battle line by surviving. The verdict now reads the
    derived draft price (fleet_draft.SHIP_POINT_COSTS, from
    data/fleet_ships.json), so the draft and the scoreboard agree on what a
    hull is worth. SHIP_CLASS_VALUES stays as the fallback for a hull the
    price table does not know: its own entry, else its base hull's
    ("cruiser_x" -> cruiser), else the destroyer's.
    """
    key = (ship_type or "destroyer").lower()
    try:
        from .fleet_draft import SHIP_POINT_COSTS
        price = SHIP_POINT_COSTS.get(key)
    except Exception:           # pricing unavailable: the table decides
        price = None
    if price:
        return float(price)
    if key in SHIP_CLASS_VALUES:
        return SHIP_CLASS_VALUES[key]
    return SHIP_CLASS_VALUES.get(key.split("_")[0], SHIP_CLASS_VALUES["destroyer"])

@dataclass
class BattleConfig:
    """Configuration for an LLM battle."""
    # Scenario
    initial_distance_km: float = 500.0  # Start closer for faster engagement
    initial_offset_km: float = 1.0  # Y-axis offset
    time_limit_s: float = 1200.0  # 20 minutes
    decision_interval_s: float = 30.0
    max_checkpoints: int = 40  # More passes

    # Unlimited mode - fight until destruction, surrender, or mutual draw
    # When enabled, time_limit_s and max_checkpoints are ignored
    unlimited_mode: bool = False

    # Ship types
    alpha_ship_type: str = "destroyer"
    beta_ship_type: str = "destroyer"

    # Verbose output
    verbose: bool = True

    # Run independent LLM calls of a checkpoint concurrently: the two admirals'
    # decisions, each admiral's per-ship orders, and all captains' decisions.
    # Commands are only applied after every agent has decided, so concurrency
    # changes wall-clock, not semantics. Disable for strictly ordered output.
    parallel_llm: bool = True

    # Doctrine of the rule-based captains (model "heuristic") per faction:
    # "tactical" (default) or "legacy" (the pass-4 captain; see
    # src/llm/heuristic_captain.py). A missing faction gets the default.
    heuristic_doctrine: Dict[str, str] = field(default_factory=dict)

    # Personality selection - let LLMs choose their own personality before battle
    personality_selection: bool = True

    # Recording
    record_battle: bool = True
    recording_dir: str = "data/recordings"
    # Recording file format: gzip-compressed compact JSON (battle_*.json.gz,
    # 20-37x smaller) or plain indented JSON (battle_*.json). Every reader
    # takes both (src/recording_io.py).
    compress_recording: bool = True

    # Detailed sim trace - records every step (position, velocity for all objects)
    # WARNING: Generates large files (~1MB per 10 minutes of battle)
    record_sim_trace: bool = False
    # With the sim trace: record each ship's predicted path to the next
    # checkpoint (`plan`, src/trajectory_prediction.py). Movement-only look
    # ahead; never changes the battle, costs some wall time per frame.
    record_predictions: bool = True

    # Fleet configuration (for multi-ship battles with Admirals)
    # If provided, overrides alpha/beta ship types and enables fleet mode
    fleet_config_path: Optional[str] = None

    # RNG seed for the stochastic parts of combat resolution (src/simulation.py
    # uses the `random` module). Without this a battle cannot be re-run: even
    # with identical LLM decisions, hit rolls differ every time. None keeps the
    # previous behaviour (unseeded / non-reproducible).
    seed: Optional[int] = None
    use_notebooks: bool = False

    # --- Experiment plumbing: everything below is OFF by default ---------
    # Effort per side and role (src/llm/call_policy.py):
    # {"alpha": {"draft"|"directive"|"order"|"captain"|"trigger": level}, ...}.
    # "trigger" is the captain effort on turns with a trigger (torpedoes
    # inbound, merge warning, damage taken, order kind changed, first turn);
    # "captain" the effort of the other captain turns. A role without a
    # setting runs at the client's battle-wide effort: the request is
    # byte-identical to a battle without this field.
    effort_policy: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # Quiet-turn policy: an LLM captain whose turn has no trigger (see
    # call_policy.captain_triggers), no new FLEET NET traffic and an applied
    # admiral order identical to last checkpoint's is NOT called; its ship
    # keeps flying its current maneuver (renewed for the window) and a
    # captain_turn_skipped event records why. Saves calls, has risk: off.
    quiet_turns: bool = False
    # Long turns (call_policy.out_of_reach_for): while no weapon can touch
    # anybody for the next two or three decision intervals, whatever anyone
    # does, one checkpoint's orders fly all of them and nobody is called in
    # between. The commanders are told how long their orders fly; checkpoint
    # numbers count intervals, so they jump. Synchronous fleet loop only.
    long_turns: bool = False
    # Captain call order within one side (lane cmdcap): "sequential" - the
    # side's captains decide one after another, each shown what the captains
    # before it ordered THIS checkpoint (signals, target, launches, maneuver);
    # "parallel" - all at once on the same snapshot. None = auto: sequential
    # for a side without an LLM admiral, parallel for a side with one. Either
    # way every captain decides on the same start-of-checkpoint engine state
    # and all commands are applied together; the two sides run concurrently.
    captain_order: Optional[str] = None
    # Free-text note naming the experiment a run belongs to (--label); stored
    # in the recording's provenance. Never shown to a model.
    label: Optional[str] = None

    # Pre-battle reactive orbital approach phase (300 s admiral turns until
    # contact + Orbital Relay Objective). Off by default so existing battles are unchanged.
    enable_approach: bool = False
    approach_config: Optional[Any] = None

    def __post_init__(self) -> None:
        validate_battle_options(self)
        if self.captain_order in ("", "auto"):
            self.captain_order = None
        if self.captain_order not in (None, "sequential", "parallel"):
            raise ValueError("captain_order must be 'sequential', 'parallel' or None (auto)")
        from .call_policy import validate_effort_policy
        self.effort_policy = validate_effort_policy(self.effort_policy)

    @classmethod
    def from_fleet_config(cls, fleet: BattleFleetConfig, **overrides) -> 'BattleConfig':
        """Carry JSON battle settings into the runtime, then apply explicit overrides."""
        values = {name: getattr(fleet, name) for name in (
            "initial_distance_km", "time_limit_s", "decision_interval_s", "unlimited_mode",
            "record_battle", "record_sim_trace", "personality_selection", "use_notebooks",
            "max_checkpoints", "seed", "heuristic_doctrine",
        )}
        # Per-fleet "effort" blocks of the fleet JSON (experiment plumbing).
        efforts = {side: dict(getattr(f, "effort", None) or {}) for side, f in (
            ("alpha", fleet.alpha_fleet), ("beta", fleet.beta_fleet))}
        if any(efforts.values()):
            values["effort_policy"] = {k: v for k, v in efforts.items() if v}
        values.update(overrides)
        return cls(**values)


@dataclass
class BattleResult:
    """Result of an LLM battle."""
    outcome: BattleOutcome
    winner: Optional[str]
    reason: str
    duration_s: float
    checkpoints_used: int

    # Per-side stats (legacy 1v1 mode)
    alpha_stats: Dict[str, Any]
    beta_stats: Dict[str, Any]

    # Logs
    decision_log: List[Dict[str, Any]]
    messages: List[str]

    # Fields with defaults must come after fields without defaults
    # Recording file path (if recorded)
    recording_file: Optional[str] = None

    # Fleet stats (multi-ship mode) - per-ship stats by ship_id
    alpha_fleet_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    beta_fleet_stats: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Fleet mode flag
    is_fleet_battle: bool = False

    # RNG seed the battle actually ran with (None = unseeded, not reproducible).
    # Recorded so a run can be replayed.
    seed: Optional[int] = None

    # Pre-battle orbital approach summary and Orbital Relay Objective scores
    # when enable_approach=True.
    approach_result: Optional[Dict[str, Any]] = None
    objective_result: Optional[Dict[str, Any]] = None



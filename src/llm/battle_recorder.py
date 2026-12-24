"""
Battle Recorder - Records all battle events for replay functionality.

Captures:
- Ship states at each checkpoint
- All shots fired with probability, energy, angle
- All hits with damage, armor ablation, penetration
- All messages/shittalk between captains
- All maneuver and weapon commands
- Complete battle metadata
"""

import json
import hashlib
import threading
from src.replay_evidence import json_value
from src import recording_io
from dataclasses import dataclass, field, asdict, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional
from enum import Enum


class EventType(str, Enum):
    """Types of battle events."""
    # Battle lifecycle
    BATTLE_START = "battle_start"
    BATTLE_END = "battle_end"
    CHECKPOINT = "checkpoint"

    # Ship actions
    MANEUVER = "maneuver"
    WEAPONS_ORDER = "weapons_order"
    RADIATOR_CHANGE = "radiator_change"

    # Combat events
    SHOT_FIRED = "shot_fired"
    HIT = "hit"
    MISS = "miss"
    ARMOR_DAMAGE = "armor_damage"
    HULL_DAMAGE = "hull_damage"
    PENETRATION = "penetration"
    MODULE_DAMAGED = "module_damaged"
    MODULE_DESTROYED = "module_destroyed"

    # Torpedo lifecycle. Without these a recording of a torpedo duel showed
    # only the PD chatter: eight rounds flew and three modules died to them
    # while the event log contained no torpedo at all. Every transition a
    # torpedo can make now has an event, so a reader can reconstruct the whole
    # engagement from the recording alone (no --trace needed).
    TORPEDO_LAUNCHED = "torpedo_launched"
    TORPEDO_IMPACT = "torpedo_impact"
    TORPEDO_MISS = "torpedo_miss"
    TORPEDO_INTERCEPTED = "torpedo_intercepted"
    TORPEDO_FUEL_EXHAUSTED = "torpedo_fuel_exhausted"
    TORPEDO_RETARGETED = "torpedo_retargeted"
    TORPEDO_IN_FLIGHT_AT_END = "torpedo_in_flight_at_end"

    # Point defense events
    PD_FIRED = "pd_fired"
    PD_SLUG_DAMAGED = "pd_slug_damaged"
    PD_SLUG_DESTROYED = "pd_slug_destroyed"
    PD_TORPEDO_DISABLED = "pd_torpedo_disabled"
    PD_TORPEDO_DESTROYED = "pd_torpedo_destroyed"

    # Communication
    MESSAGE = "message"  # legacy: enemy-channel text (1v1 and fleet), sender/ship/message
    SURRENDER = "surrender"
    DRAW_PROPOSAL = "draw_proposal"

    # Fleet comms (src/llm/communication.py). Every message on every channel
    # is a comms_message; each recipient that actually got it (prompt or MCP
    # chat) a comms_delivered - a message with none was never delivered.
    # captain_report: a captain's report to its admiral with the engine's
    # ordered-vs-executed compliance line.
    COMMS_MESSAGE = "comms_message"
    COMMS_DELIVERED = "comms_delivered"
    CAPTAIN_REPORT = "captain_report"

    # Self-authored durable state (admiral standing plan, captain's log)
    ADMIRAL_PLAN = "admiral_plan"
    CAPTAIN_LOG = "captain_log"

    # Admiral/Captain interactions
    ADMIRAL_DIRECTIVE = "admiral_directive"
    ADMIRAL_ORDER = "admiral_order"
    CAPTAIN_DECISION = "captain_decision"
    CAPTAIN_ADMIRAL_DISCUSSION = "captain_admiral_discussion"

    # Ship status
    SHIP_STATE = "ship_state"
    THERMAL_WARNING = "thermal_warning"
    WEAPON_OVERHEAT = "weapon_overheat"
    HEAT_WARNING = "heat_warning"          # {level: 0.9|1.0|1.25, heat}
    REACTOR_MELTDOWN = "reactor_meltdown"  # {heat}; ship_destroyed follows


# Optional per-ship sim_trace fields passed through verbatim when present.
_TRACE_OPTIONAL_SHIP_KEYS = ("acc", "omega", "alpha", "turn", "evade", "swing", "tgt", "plan",
                             # heat telemetry (battle_runner._thermal_trace_fields)
                             "heat", "rad", "heat_rate", "rad_out",
                             # weapon arcs (CombatSimulation.arcs_trace_fields):
                             # hull up vector and per-mount [az, el, state]
                             "up", "tur",
                             # sectioned multi-sided lateral armor panels (cm)
                             "armor_panels", "surrendered")


def _interval_s(config: Any) -> Optional[float]:
    """A config's decision_interval_s when it is a real number, else None."""
    value = getattr(config, 'decision_interval_s', None)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _float_json(value: float) -> str:
    """A float as json.dumps writes it (allow_nan=True)."""
    if value != value:
        return 'NaN'
    if value == _INFINITY:
        return 'Infinity'
    if value == -_INFINITY:
        return '-Infinity'
    return float.__repr__(value)


_INFINITY = float('inf')
_encode_json_string = json.encoder.encode_basestring_ascii


def dumps_indented(obj: Any, indent: int = 2) -> str:
    """
    ``json.dumps(obj, indent=indent, default=_dataclass_as_json_object)``,
    byte for byte, for a positive int ``indent`` - written as one plain
    recursion that appends to a list.

    The standard library has no C encoder for indented output: it falls back
    to a chain of Python generators that hands every scalar up through every
    nesting level, which made saving a traced fleet recording (14 MB, 5
    million nodes) a noticeable share of the battle. Same rules as the
    stdlib encoder: ensure_ascii strings, repr floats with NaN/Infinity, dict
    keys of str/int/float/bool/None, insertion order, "[]"/"{}" when empty,
    dataclass instances as objects of their fields. Anything else raises
    TypeError; BattleRecording.to_json then lets json.dumps produce the
    result (or the proper error). tests/test_perf_equivalence.py pins the
    byte equality.
    """
    out: List[str] = []
    append = out.append
    indents = ['\n' + ' ' * (indent * level) for level in range(64)]

    float_repr = float.__repr__

    def write(o: Any, level: int) -> None:
        kind = type(o)
        if kind is float:
            # The common leaf by far (positions, velocities). repr() of a
            # finite float never ends in a letter; 'nan'/'inf'/'-inf' do.
            text = float_repr(o)
            append(text if text[-1] not in 'fn' else _float_json(o))
        elif isinstance(o, str):
            append(_encode_json_string(o))
        elif o is None:
            append('null')
        elif o is True:
            append('true')
        elif o is False:
            append('false')
        elif isinstance(o, int):
            append(int.__repr__(o))
        elif isinstance(o, float):
            append(_float_json(o))
        elif isinstance(o, (list, tuple)):
            if not o:
                append('[]')
                return
            inner = indents[level + 1]
            separator = '[' + inner
            for item in o:
                append(separator)
                write(item, level + 1)
                separator = ',' + inner
            append(indents[level])
            append(']')
        elif isinstance(o, dict):
            if not o:
                append('{}')
                return
            inner = indents[level + 1]
            separator = '{' + inner
            for key, value in o.items():
                append(separator)
                if isinstance(key, str):
                    append(_encode_json_string(key))
                elif key is True:
                    append('"true"')
                elif key is False:
                    append('"false"')
                elif key is None:
                    append('"null"')
                elif isinstance(key, int):
                    append('"' + int.__repr__(key) + '"')
                elif isinstance(key, float):
                    append('"' + _float_json(key) + '"')
                else:
                    raise TypeError(f'keys must be str, int, float, bool or None, '
                                    f'not {key.__class__.__name__}')
                append(': ')
                write(value, level + 1)
                separator = ',' + inner
            append(indents[level])
            append('}')
        else:
            write(_dataclass_as_json_object(o), level)

    write(obj, 0)
    return ''.join(out)


def _dataclass_as_json_object(obj: Any) -> Dict[str, Any]:
    """json ``default`` hook: a dataclass instance as a dict of its fields, in
    field order - what ``dataclasses.asdict`` turns it into, one level at a
    time (the encoder calls back for nested instances)."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: getattr(obj, f.name) for f in fields(obj)}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


@dataclass
class BattleEvent:
    """A single recorded battle event."""
    timestamp: float  # Simulation time in seconds
    event_type: str
    ship_id: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)

    event_id: str = ""
    sequence: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_id": self.event_id,
            "sequence": self.sequence,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "ship_id": self.ship_id,
            "data": self.data,
        }


@dataclass
class BattleRecording:
    """Complete recording of a battle."""
    # Metadata
    recording_version: str = "3.0"  # Stable IDs, command provenance and model input assets
    provenance: Dict[str, Any] = field(default_factory=dict)
    assets: Dict[str, Any] = field(default_factory=dict)
    commentary: List[Dict[str, Any]] = field(default_factory=list)
    recorded_at: str = ""
    is_fleet_battle: bool = False
    battle_name: str = ""

    # Battle config (1v1 mode)
    alpha_model: str = ""
    beta_model: str = ""
    alpha_name: str = ""
    beta_name: str = ""
    alpha_ship: str = ""
    beta_ship: str = ""
    alpha_personality: str = ""
    beta_personality: str = ""
    initial_distance_km: float = 0.0
    time_limit_s: float = 0.0
    max_checkpoints: int = 0
    unlimited_mode: bool = False

    # Ship specs (for replay - 1v1 mode)
    alpha_specs: Dict[str, Any] = field(default_factory=dict)
    beta_specs: Dict[str, Any] = field(default_factory=dict)

    # Fleet battle config
    alpha_fleet: Dict[str, Any] = field(default_factory=dict)  # Admiral + ships
    beta_fleet: Dict[str, Any] = field(default_factory=dict)

    # Events (checkpoints, commands, hits, etc.)
    events: List[Dict[str, Any]] = field(default_factory=list)

    # Simulation trace - per-step tracking of all objects
    # Each frame: {"t": float, "ships": {...}, "projectiles": [...], "torpedoes": [...]}
    sim_trace: List[Dict[str, Any]] = field(default_factory=list)
    # Seconds between decision checkpoints (sim_trace plans end on the next one)
    decision_interval_s: Optional[float] = None
    # Sim time of checkpoint 1: 0.0 since pass 5 (orders before the clock
    # starts); None on older recordings, whose first checkpoint is one
    # decision interval in.
    first_checkpoint_s: Optional[float] = None

    # Result
    winner: Optional[str] = None
    result_reason: str = ""
    duration_s: float = 0.0
    total_checkpoints: int = 0
    alpha_ships_remaining: int = 0
    beta_ships_remaining: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        # Not json.dumps(self.to_dict()): asdict() deep-copies the whole
        # recording first (millions of nodes for a traced fleet battle, a
        # tenth of the battle's CPU time) only for the copy to be serialised
        # and dropped. Serialising the fields directly gives the same text,
        # byte for byte (tests/test_perf_equivalence.py).
        record = {f.name: getattr(self, f.name) for f in fields(self)}
        if type(indent) is int and indent > 0:
            try:
                return dumps_indented(record, indent)
            except (TypeError, IndexError, RecursionError):
                pass    # something exotic: the stdlib encoder decides
        return json.dumps(record, indent=indent, default=_dataclass_as_json_object)

    def to_compact_json(self) -> str:
        """The recording as compact JSON (no indent, ',' / ':' separators):
        what goes inside a ``.json.gz`` recording. Parses to the same object
        as ``to_json()``; the C encoder makes it ~3x faster to write."""
        record = {f.name: getattr(self, f.name) for f in fields(self)}
        return json.dumps(record, separators=(',', ':'), default=_dataclass_as_json_object)


class BattleRecorder:
    """
    Records all battle events for replay functionality.

    Usage:
        recorder = BattleRecorder()
        recorder.start_recording(config, alpha_config, beta_config)

        # During battle:
        recorder.record_shot_fired(...)
        recorder.record_hit(...)
        recorder.record_message(...)

        # After battle:
        recorder.end_recording(result)
        recorder.save("battle_2024_01_10.json")
    """

    def __init__(self):
        self.recording = BattleRecording()
        self.events: List[BattleEvent] = []
        self._is_recording = False
        self._lock = threading.RLock()
        self.simulation_event = None

    def start_recording(
        self,
        battle_config: Any,
        alpha_config: Any,
        beta_config: Any,
        alpha_ship: Any = None,
        beta_ship: Any = None,
    ) -> None:
        """Start recording a new battle."""
        self._is_recording = True
        self.events = []

        self.recording = BattleRecording(
            recorded_at=datetime.now().isoformat(),
            alpha_model=alpha_config.model,
            beta_model=beta_config.model,
            alpha_name=alpha_config.name,
            beta_name=beta_config.name,
            alpha_ship=alpha_config.ship_name,
            beta_ship=beta_config.ship_name,
            alpha_personality=alpha_config.personality.value,
            beta_personality=beta_config.personality.value,
            initial_distance_km=battle_config.initial_distance_km,
            time_limit_s=battle_config.time_limit_s,
            max_checkpoints=battle_config.max_checkpoints,
            unlimited_mode=getattr(battle_config, 'unlimited_mode', False),
            decision_interval_s=_interval_s(battle_config),
        )

        # Record ship specs if available
        if alpha_ship:
            self.recording.alpha_specs = self._extract_ship_specs(alpha_ship)
        if beta_ship:
            self.recording.beta_specs = self._extract_ship_specs(beta_ship)

        self._record_event(BattleEvent(
            timestamp=0.0,
            event_type=EventType.BATTLE_START,
            data={
                "distance_km": battle_config.initial_distance_km,
                "alpha": alpha_config.name,
                "beta": beta_config.name,
            }
        ))

    def start_fleet_recording(
        self,
        fleet_config: Any,
        battle_config: Any,
        alpha_ships: Dict[str, Any],
        beta_ships: Dict[str, Any],
        alpha_admiral: Any = None,
        beta_admiral: Any = None,
    ) -> None:
        """Start recording a fleet battle."""
        self._is_recording = True
        self.events = []

        self.recording = BattleRecording(
            recorded_at=datetime.now().isoformat(),
            is_fleet_battle=True,
            battle_name=fleet_config.battle_name,
            initial_distance_km=battle_config.initial_distance_km,
            time_limit_s=battle_config.time_limit_s,
            max_checkpoints=battle_config.max_checkpoints,
            decision_interval_s=_interval_s(fleet_config) or _interval_s(battle_config),
            unlimited_mode=getattr(battle_config, 'unlimited_mode', False),
        )

        # Record alpha fleet
        alpha_fleet_data = {
            "admiral": None,
            "ships": [],
        }
        if alpha_admiral:
            alpha_fleet_data["admiral"] = {
                "name": alpha_admiral.name,
                "model": alpha_admiral.config.model,
            }
        for ship_id, ship in alpha_ships.items():
            ship_data = self._extract_ship_specs(ship)
            ship_data["ship_name"] = getattr(ship, 'name', ship_id)
            alpha_fleet_data["ships"].append(ship_data)
        self.recording.alpha_fleet = alpha_fleet_data

        # Record beta fleet
        beta_fleet_data = {
            "admiral": None,
            "ships": [],
        }
        if beta_admiral:
            beta_fleet_data["admiral"] = {
                "name": beta_admiral.name,
                "model": beta_admiral.config.model,
            }
        for ship_id, ship in beta_ships.items():
            ship_data = self._extract_ship_specs(ship)
            ship_data["ship_name"] = getattr(ship, 'name', ship_id)
            beta_fleet_data["ships"].append(ship_data)
        self.recording.beta_fleet = beta_fleet_data

        # For backward compatibility, use first ships for alpha_model/beta_model
        if alpha_ships:
            first_alpha = list(alpha_ships.values())[0]
            self.recording.alpha_ship = getattr(first_alpha, 'name', 'Alpha Fleet')
        if beta_ships:
            first_beta = list(beta_ships.values())[0]
            self.recording.beta_ship = getattr(first_beta, 'name', 'Beta Fleet')

        # Get model names for filename generation
        if alpha_admiral:
            self.recording.alpha_model = alpha_admiral.config.model
        elif alpha_fleet_data["ships"]:
            # Use first captain's model
            self.recording.alpha_model = fleet_config.alpha_fleet.ships[0].model
        if beta_admiral:
            self.recording.beta_model = beta_admiral.config.model
        elif beta_fleet_data["ships"]:
            self.recording.beta_model = fleet_config.beta_fleet.ships[0].model

        self._record_event(BattleEvent(
            timestamp=0.0,
            event_type=EventType.BATTLE_START,
            data={
                "is_fleet_battle": True,
                "battle_name": fleet_config.battle_name,
                "distance_km": fleet_config.initial_distance_km,
                "alpha_ships": len(alpha_ships),
                "beta_ships": len(beta_ships),
                "alpha_admiral": alpha_admiral.name if alpha_admiral else None,
                "beta_admiral": beta_admiral.name if beta_admiral else None,
            }
        ))

    def _extract_ship_specs(self, ship: Any) -> Dict[str, Any]:
        """Extract ship specifications for replay."""
        specs = {
            "ship_id": ship.ship_id,
            "ship_type": getattr(ship, 'ship_type', 'destroyer'),
            "hull_integrity": 100.0,
        }

        # Armor
        if hasattr(ship, 'armor') and ship.armor:
            specs["armor"] = {}
            for section_name in ["nose", "lateral", "tail"]:
                section = ship.armor.get_section(section_name)
                if section:
                    specs["armor"][section_name] = {
                        "thickness_cm": section.thickness_cm,
                        "material": getattr(section, 'material', 'titanium'),
                    }

        # Weapons
        if hasattr(ship, 'weapons'):
            specs["weapons"] = {}
            from ..simulation import WeaponState
            for slot, weapon in ship.weapons.items():
                if isinstance(weapon, WeaponState):
                    # Sim ships hold WeaponState wrappers; the spec is .weapon
                    wtype = weapon.weapon.weapon_type
                    damage_gj = weapon.weapon.kinetic_energy_gj
                else:
                    wtype = type(weapon).__name__
                    damage_gj = getattr(weapon, 'damage_gj', 0)
                specs["weapons"][slot] = {"type": wtype, "damage_gj": damage_gj}

        # Propulsion
        specs["max_acceleration_g"] = getattr(ship, 'max_acceleration_g', 2.0)
        specs["delta_v_budget_kps"] = getattr(ship, 'delta_v_budget_kps', 500)
        from ..physics import ShipState
        state = getattr(ship, "kinematic_state", None)
        if isinstance(state, ShipState):
            specs["max_acceleration_g"] = state.max_acceleration_g()
            specs["delta_v_budget_kps"] = state.remaining_delta_v_kps()

        return specs

    def _record_event(self, event: BattleEvent) -> None:
        """Record a single event."""
        with self._lock:
            if self._is_recording:
                if event.event_type in ('admiral_plan', 'admiral_order', 'admiral_directive'):
                    faction = event.data.get('faction')
                    if not faction:
                        for side in ('alpha', 'beta'):
                            if any(s.get('ship_id') == event.ship_id for s in getattr(self.recording, side + '_fleet').get('ships', [])):
                                faction = side
                                break
                    event.data['parent_event_ids'] = [e.event_id for e in self.events
                        if e.timestamp == event.timestamp and e.event_type == 'model_call'
                        and e.data.get('actor') == 'admiral' and e.data.get('faction') == faction
                        and not e.data.get('phase')]   # not the draft's or the approach's calls
                event.sequence = len(self.events) + 1
                event.event_id = f'e{event.sequence}'
                if self.simulation_event is not None:
                    raw = self.simulation_event
                    event.data = {**raw.data, **event.data}
                    event.data.setdefault('target_id', raw.target_id)
                self.events.append(event)
        return event

    def absorb(self, earlier: "BattleRecorder", phase: str) -> None:
        """Take over the events of a recorder that ran before this one started:
        at T+0, marked with their phase ('draft', 'approach'); an approach event
        keeps its own time as approach_time_s."""
        self.recording.assets.update(earlier.recording.assets)
        for event in earlier.events:
            own_time = {'approach_time_s': event.timestamp} if phase == 'approach' else {}
            self.record(0, event.event_type, event.ship_id, **event.data, **own_time, phase=phase)

    def record(self, timestamp, event_type, ship_id=None, **data):
        return self._record_event(BattleEvent(timestamp, event_type, ship_id, json_value(data)))

    def asset(self, value):
        # API inputs are JSON already: preserve every key, including underscores.
        value = json.loads(json.dumps(value))
        key = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
        with self._lock:
            self.recording.assets.setdefault(key, value)
        return key

    def record_checkpoint(
        self,
        timestamp: float,
        checkpoint_num: int,
        alpha_state: Dict[str, Any],
        beta_state: Dict[str, Any],
        distance_km: float,
    ) -> None:
        """Record a checkpoint with full ship states."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.CHECKPOINT,
            data={
                "checkpoint": checkpoint_num,
                "distance_km": distance_km,
                "alpha": alpha_state,
                "beta": beta_state,
            }
        ))

    def record_ship_state(
        self,
        timestamp: float,
        ship_id: str,
        position: tuple,
        velocity: tuple,
        forward: tuple,
        hull_integrity: float,
        heat_percent: float,
        armor_nose_cm: float,
        armor_lateral_cm: float,
        armor_tail_cm: float,
        delta_v_remaining: float,
        radiators_extended: bool,
    ) -> None:
        """Record complete ship state."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.SHIP_STATE,
            ship_id=ship_id,
            data={
                "position": position,
                "velocity": velocity,
                "forward": forward,
                "hull_integrity": hull_integrity,
                "heat_percent": heat_percent,
                "armor": {
                    "nose_cm": armor_nose_cm,
                    "lateral_cm": armor_lateral_cm,
                    "tail_cm": armor_tail_cm,
                },
                "delta_v_remaining": delta_v_remaining,
                "radiators_extended": radiators_extended,
            }
        ))

    def record_maneuver(
        self,
        timestamp: float,
        ship_id: str,
        maneuver_type: str,
        throttle: float,
        target_id: Optional[str] = None,
    ) -> None:
        """Record a maneuver command."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.MANEUVER,
            ship_id=ship_id,
            data={
                "maneuver_type": maneuver_type,
                "throttle": throttle,
                "target_id": target_id,
            }
        ))

    def record_weapons_order(
        self,
        timestamp: float,
        ship_id: str,
        weapon_slot: str,
        firing_mode: str,
        target_id: Optional[str] = None,
        min_hit_probability: float = 0.0,
        max_range_km: float = 500.0,
    ) -> None:
        """Record a weapons order."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.WEAPONS_ORDER,
            ship_id=ship_id,
            data={
                "weapon_slot": weapon_slot,
                "firing_mode": firing_mode,
                "target_id": target_id,
                "min_hit_probability": min_hit_probability,
                "max_range_km": max_range_km,
            }
        ))

    def record_shot_fired(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        weapon_slot: str,
        hit_probability: float,
        distance_km: float,
        projectile_energy_gj: float,
        muzzle_velocity_kps: float,
        weapon_name: str = "unknown",
        eta_s: float = 0.0,
    ) -> None:
        """Record a shot being fired."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.SHOT_FIRED,
            ship_id=shooter_id,
            data={
                "target_id": target_id,
                "weapon_slot": weapon_slot,
                "weapon_name": weapon_name,
                "hit_probability": hit_probability,
                "distance_km": distance_km,
                "eta_s": eta_s,
                "projectile_energy_gj": projectile_energy_gj,
                "muzzle_velocity_kps": muzzle_velocity_kps,
            }
        ))

    def record_hit(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        weapon_slot: str,
        hit_location: str,
        impact_angle_deg: float,
        kinetic_energy_gj: float,
        armor_ablation_cm: float,
        armor_remaining_cm: float,
        damage_to_hull_gj: float,
        penetrated: bool,
        critical_hit: bool = False,
        flight_time_s: float = 0.0,
        projectile_id: str | None = None,
        impact_position: list[float] | None = None,
    ) -> None:
        """Record a hit with full damage details."""
        data = {
            "shooter_id": shooter_id,
            "weapon_slot": weapon_slot,
            "hit_location": hit_location,
            "impact_angle_deg": impact_angle_deg,
            "kinetic_energy_gj": kinetic_energy_gj,
            "armor_ablation_cm": armor_ablation_cm,
            "armor_remaining_cm": armor_remaining_cm,
            "damage_to_hull_gj": damage_to_hull_gj,
            "penetrated": penetrated,
            "critical_hit": critical_hit,
            "flight_time_s": flight_time_s,
        }
        if projectile_id:
            data["projectile_id"] = projectile_id
        if impact_position:
            data["impact_position"] = impact_position

        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.HIT,
            ship_id=target_id,
            data=data
        ))

    def record_miss(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        weapon_slot: str,
        hit_probability: float,
        distance_km: float,
        flight_time_s: float = 0.0,
    ) -> None:
        """Record a miss."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.MISS,
            ship_id=shooter_id,
            data={
                "target_id": target_id,
                "weapon_slot": weapon_slot,
                "hit_probability": hit_probability,
                "distance_km": distance_km,
                "flight_time_s": flight_time_s,
            }
        ))

    def record_armor_damage(
        self,
        timestamp: float,
        ship_id: str,
        location: str,
        ablation_cm: float,
        remaining_cm: float,
        chipping_fraction: float,
        damage_gj: float = 0.0,
        penetrated: bool = False,
        source: str = "",
        armor_panel: Optional[str] = None,
    ) -> None:
        """
        Record armor ablation - EVERY ablating hit, not only breaching ones.

        This used to be fed exclusively from the simulation's ARMOR_PENETRATED
        event, so a recording contained one 'armor_damage' entry per BREACH and
        nothing at all for the ablation that got the armor there. Penetration is
        now its own event (record_penetration); this one is the ablation ledger.
        """
        payload: Dict[str, Any] = {
            "location": location,
            "ablation_cm": ablation_cm,
            "remaining_cm": remaining_cm,
            "chipping_fraction": chipping_fraction,
            "damage_gj": damage_gj,
            "penetrated": penetrated,
            "source": source,
        }
        if armor_panel:
            payload["armor_panel"] = armor_panel
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.ARMOR_DAMAGE,
            ship_id=ship_id,
            data=payload,
        ))

    def record_penetration(
        self,
        timestamp: float,
        ship_id: str,
        location: str,
        remaining_energy_gj: float,
        chipping_fraction: float = 0.0,
        critical_through_chip: bool = False,
        armor_panel: Optional[str] = None,
    ) -> None:
        """Record armor being breached (energy passing through to the hull)."""
        payload: Dict[str, Any] = {
            "location": location,
            "remaining_energy_gj": remaining_energy_gj,
            "chipping_fraction": chipping_fraction,
            "critical_through_chip": critical_through_chip,
        }
        if armor_panel:
            payload["armor_panel"] = armor_panel
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PENETRATION,
            ship_id=ship_id,
            data=payload,
        ))

    # -------------------------------------------------------------------------
    # Torpedo lifecycle
    # -------------------------------------------------------------------------

    def record_torpedo_launched(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        initial_velocity_kps: float = 0.0,
        delta_v_kps: float = 0.0,
        warhead_gj: float = 0.0,
        guidance_mode: str = "",
        launch_distance_km: float = 0.0,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a torpedo leaving the tube: who fired, at whom, with what
        (``extra``: optional fields appended verbatim - launch profile, launch
        sequence mount / round / eject geometry)."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_LAUNCHED,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "target_id": target_id,
                "initial_velocity_kps": initial_velocity_kps,
                "delta_v_kps": delta_v_kps,
                "warhead_gj": warhead_gj,
                "guidance_mode": guidance_mode,
                "launch_distance_km": launch_distance_km,
                **(extra or {}),
            }
        ))

    def record_torpedo_impact(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        total_damage_gj: float = 0.0,
        kinetic_damage_gj: float = 0.0,
        explosive_damage_gj: float = 0.0,
        impact_speed_kps: float = 0.0,
        hit_location: str = "unknown",
        penetrator_mass_kg: float = 0.0,
    ) -> None:
        """Record a torpedo hitting a ship, with damage and impact geometry."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_IMPACT,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "target_id": target_id,
                "total_damage_gj": total_damage_gj,
                "kinetic_damage_gj": kinetic_damage_gj,
                "explosive_damage_gj": explosive_damage_gj,
                "impact_speed_kps": impact_speed_kps,
                "hit_location": hit_location,
                "penetrator_mass_kg": penetrator_mass_kg,
            }
        ))

    def record_torpedo_miss(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        closest_approach_km: float = 0.0,
        hit_probability: float = 0.0,
        reason: Optional[str] = None,
    ) -> None:
        """Record a torpedo running past its target without connecting.

        reason 'left_battle': the round was culled at the battle edge (10,000
        km from its target or an hour of flight) instead of passing it.
        """
        data = {
            "torpedo_id": torpedo_id,
            "target_id": target_id,
            "closest_approach_km": closest_approach_km,
            "hit_probability": hit_probability,
        }
        if reason:
            data["reason"] = reason
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_MISS,
            ship_id=shooter_id,
            data=data,
        ))

    def record_torpedo_intercepted(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        total_heat_absorbed_j: float = 0.0,
        **how: Any,
    ) -> None:
        """Record a torpedo destroyed short of its target (``cause``: a ship's
        blast, a collision with another round, or that round's fragments)."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_INTERCEPTED,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "target_id": target_id,
                "total_heat_absorbed_j": total_heat_absorbed_j,
                **how,
            }
        ))

    def record_torpedo_fuel_exhausted(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        distance_to_target_km: float = 0.0,
        speed_kps: float = 0.0,
    ) -> None:
        """Record a torpedo burning out and going ballistic."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_FUEL_EXHAUSTED,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "target_id": target_id,
                "distance_to_target_km": distance_to_target_km,
                "speed_kps": speed_kps,
            }
        ))

    def record_torpedo_retargeted(
        self,
        timestamp: float,
        shooter_id: str,
        torpedo_id: str,
        old_target_id: str,
        new_target_id: str,
        distance_km: float = 0.0,
        time_to_intercept_s: float = 0.0,
        dv_remaining_kps: float = 0.0,
    ) -> None:
        """Record a guided round swinging onto a replacement target."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_RETARGETED,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "old_target_id": old_target_id,
                "new_target_id": new_target_id,
                "distance_km": distance_km,
                "time_to_intercept_s": time_to_intercept_s,
                "dv_remaining_kps": dv_remaining_kps,
            }
        ))

    def record_torpedo_in_flight_at_end(
        self,
        timestamp: float,
        shooter_id: str,
        target_id: str,
        torpedo_id: str,
        distance_to_target_km: float = 0.0,
        heat_absorbed_j: float = 0.0,
        blinded: bool = False,
    ) -> None:
        """
        Record a torpedo that was still flying when the battle ended.

        Without this a round that neither hit, missed nor was intercepted simply
        vanished from the ledger, and launches never balanced against outcomes.
        """
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.TORPEDO_IN_FLIGHT_AT_END,
            ship_id=shooter_id,
            data={
                "torpedo_id": torpedo_id,
                "target_id": target_id,
                "distance_to_target_km": distance_to_target_km,
                "heat_absorbed_j": heat_absorbed_j,
                "blinded": blinded,
            }
        ))

    def record_module_damaged(
        self,
        timestamp: float,
        ship_id: str,
        module_name: str,
        damage_gj: float,
        destroyed: bool,
    ) -> None:
        """Record damage to a ship module."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.MODULE_DAMAGED,
            ship_id=ship_id,
            data={
                "module_name": module_name,
                "damage_gj": damage_gj,
                "destroyed": destroyed,
            }
        ))

    def record_module_destroyed(
        self,
        timestamp: float,
        ship_id: str,
        module_name: str,
    ) -> None:
        """Record destruction of a ship module."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.MODULE_DESTROYED,
            ship_id=ship_id,
            data={
                "module_name": module_name,
            }
        ))

    def record_pd_fired(
        self,
        timestamp: float,
        ship_id: str,
        turret_name: str,
        target_type: str,
        target_id: str,
        distance_km: float,
        mass_ablated_kg: float = 0.0,
        total_ablated_kg: float = 0.0,
        energy_delivered_j: float = 0.0,
        heat_delivered_j: float = 0.0,
        total_heat_j: float = 0.0,
    ) -> None:
        """
        Record a point defense laser shot.

        Slug engagements report ablated MASS; torpedo engagements report
        absorbed HEAT: telemetry of how much light it took. What blinds a round
        is the light on one patch of its skin (src/torpedo_body.py).
        """
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PD_FIRED,
            ship_id=ship_id,
            data={
                "turret_name": turret_name,
                "target_type": target_type,
                "target_id": target_id,
                "distance_km": distance_km,
                "mass_ablated_kg": mass_ablated_kg,
                "total_ablated_kg": total_ablated_kg,
                "energy_delivered_j": energy_delivered_j,
                "heat_delivered_j": heat_delivered_j,
                "total_heat_j": total_heat_j,
            }
        ))

    def record_pd_slug_damaged(
        self,
        timestamp: float,
        ship_id: str,
        projectile_id: str,
        remaining_mass_kg: float,
    ) -> None:
        """Record PD damage to a kinetic slug."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PD_SLUG_DAMAGED,
            ship_id=ship_id,
            data={
                "projectile_id": projectile_id,
                "remaining_mass_kg": remaining_mass_kg,
            }
        ))

    def record_pd_slug_destroyed(
        self,
        timestamp: float,
        ship_id: str,
        projectile_id: str,
        source_ship_id: str,
    ) -> None:
        """Record PD destruction of a kinetic slug."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PD_SLUG_DESTROYED,
            ship_id=ship_id,
            data={
                "projectile_id": projectile_id,
                "source_ship_id": source_ship_id,
            }
        ))

    def record_pd_torpedo_disabled(
        self,
        timestamp: float,
        ship_id: str,
        torpedo_id: str,
        source_ship_id: str,
        total_heat_absorbed_j: float = 0.0,
        cause: Optional[str] = None,
        stuck_main: Optional[float] = None,
        stuck_rcs: Optional[int] = None,
    ) -> None:
        """Record PD burning out a torpedo's guidance (it flies on): why
        (burn_through | overheat | tumbling), the throttle its motor is stuck at
        and how many thruster rings are stuck open."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PD_TORPEDO_DISABLED,
            ship_id=ship_id,
            data={
                "torpedo_id": torpedo_id,
                "source_ship_id": source_ship_id,
                "total_heat_absorbed_j": total_heat_absorbed_j,
                **{k: v for k, v in (("cause", cause), ("stuck_main", stuck_main),
                                     ("stuck_rcs", stuck_rcs)) if v is not None},
            }
        ))

    def record_pd_torpedo_destroyed(
        self,
        timestamp: float,
        ship_id: str,
        torpedo_id: str,
        source_ship_id: str,
        total_heat_absorbed_j: float = 0.0,
        **how: Any,
    ) -> None:
        """Record PD destruction of a torpedo (its fuel went up)."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.PD_TORPEDO_DESTROYED,
            ship_id=ship_id,
            data={
                "torpedo_id": torpedo_id,
                "source_ship_id": source_ship_id,
                "total_heat_absorbed_j": total_heat_absorbed_j,
                **how,
            }
        ))

    def record_message(
        self,
        timestamp: float,
        sender_id: str,
        sender_name: str,
        ship_name: str,
        message: str,
    ) -> None:
        """Record a message between captains."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.MESSAGE,
            ship_id=sender_id,
            data={
                "sender_name": sender_name,
                "ship_name": ship_name,
                "message": message,
            }
        ))

    def record_comms_message(
        self,
        timestamp: float,
        message: Dict[str, Any],
        parent_event_ids: Optional[List[str]] = None,
    ) -> BattleEvent:
        """
        Record one fleet comms message (CommsMessage.to_dict()).

        data: {msg_id, channel, kind, sender_id, sender_role, sender_name,
        faction, recipient_spec, recipient_ids, text, structured, checkpoint,
        sent_t, deliver_at_t} (+ parent_event_ids: the sender's model call).
        ship_id is the sending ship for captain traffic, else None.
        """
        data = dict(message)
        if parent_event_ids:
            data["parent_event_ids"] = list(parent_event_ids)
        ship_id = data.get("sender_id") if data.get("sender_role") == "captain" else None
        return self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.COMMS_MESSAGE,
            ship_id=ship_id,
            data=json_value(data),
        ))

    def record_comms_delivered(
        self,
        timestamp: float,
        msg_id: str,
        recipient_id: str,
        delivered_t: float,
        checkpoint: int,
        **extra: Any,
    ) -> BattleEvent:
        """
        Record that a recipient was handed a message (ship_id = recipient).

        recipient_id is a ship id, '<faction>_admiral' or 'mcp:<faction>'. A
        captain_report's delivery to its admiral carries the refreshed
        `compliance` as an extra field.
        """
        return self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.COMMS_DELIVERED,
            ship_id=recipient_id,
            data=json_value({
                "msg_id": msg_id,
                "recipient_id": recipient_id,
                "delivered_t": delivered_t,
                "checkpoint": checkpoint,
                **extra,
            }),
        ))

    def record_captain_report(
        self,
        timestamp: float,
        ship_id: str,
        report: Dict[str, Any],
        answers_order_event_id: Optional[str] = None,
        decision_event_id: Optional[str] = None,
    ) -> BattleEvent:
        """
        Record a captain's report to its admiral (ship_id = reporter).

        data: {report_id, faction, checkpoint, captain_name, ship_name,
        status: ACK|DEVIATE|UNABLE, reason, intent, contact|null,
        request|null, compliance|null, implicit, ...} plus the order it
        answers and the decision it belongs to.
        """
        data = dict(report)
        data["answers_order_event_id"] = answers_order_event_id
        data["decision_event_id"] = decision_event_id
        return self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.CAPTAIN_REPORT,
            ship_id=ship_id,
            data=json_value(data),
        ))

    def record_surrender(
        self,
        timestamp: float,
        ship_id: str,
        captain_name: str,
        faction: Optional[str] = None,
        reason: Optional[str] = None,
        hull_pct: Optional[float] = None,
        could_deal_damage: Optional[bool] = None,
    ) -> None:
        """Record a surrender (1v1 and fleet battles, once per ship).

        data: captain_name always; faction, reason (null when the captain
        gave none), hull_pct and could_deal_damage (the ship still had an
        operational gun with ammunition or a tube with rounds when it struck
        its colours) when the caller knows them.
        """
        data: Dict[str, Any] = {"captain_name": captain_name}
        if faction is not None:
            data["faction"] = faction
            data["reason"] = reason
        if hull_pct is not None:
            data["hull_pct"] = round(float(hull_pct), 1)
        if could_deal_damage is not None:
            data["could_deal_damage"] = bool(could_deal_damage)
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.SURRENDER,
            ship_id=ship_id,
            data=data,
        ))

    def record_draw_proposal(
        self,
        timestamp: float,
        ship_id: str,
        captain_name: str,
    ) -> None:
        """Record a draw proposal."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.DRAW_PROPOSAL,
            ship_id=ship_id,
            data={"captain_name": captain_name}
        ))

    def record_radiator_change(
        self,
        timestamp: float,
        ship_id: str,
        extended: bool,
        reason: Optional[str] = None,
    ) -> None:
        """Record radiator state change (reason: 'heat_limit', 'auto_*' when not a command)."""
        data: Dict[str, Any] = {"extended": extended}
        if reason:
            data["reason"] = reason
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.RADIATOR_CHANGE,
            ship_id=ship_id,
            data=data,
        ))

    def record_heat_warning(
        self,
        timestamp: float,
        ship_id: str,
        level: float,
        heat: float,
    ) -> None:
        """Record an upward crossing of a heat-warning level (0.9 / 1.0 / 1.25)."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.HEAT_WARNING,
            ship_id=ship_id,
            data={"ship_id": ship_id, "level": level, "heat": heat},
        ))

    def record_reactor_meltdown(
        self,
        timestamp: float,
        ship_id: str,
        heat: float,
    ) -> None:
        """Record a reactor meltdown (the ship_destroyed event follows, cause 'reactor_overheat')."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.REACTOR_MELTDOWN,
            ship_id=ship_id,
            data={"ship_id": ship_id, "heat": heat},
        ))

    def record_thermal_warning(
        self,
        timestamp: float,
        ship_id: str,
        heat_percent: float,
        is_critical: bool,
    ) -> None:
        """Record thermal warning."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.THERMAL_WARNING,
            ship_id=ship_id,
            data={
                "heat_percent": heat_percent,
                "is_critical": is_critical,
            }
        ))

    def record_admiral_directive(
        self,
        timestamp: float,
        admiral_name: str,
        faction: str,
        directive: str,
    ) -> None:
        """Record fleet-wide directive from admiral."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.ADMIRAL_DIRECTIVE,
            data={
                "admiral_name": admiral_name,
                "faction": faction,
                "directive": directive,
            }
        ))

    def record_admiral_plan(
        self,
        timestamp: float,
        admiral_name: str,
        faction: str,
        plan: str,
    ) -> None:
        """Record a new/amended standing battle plan from an admiral."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.ADMIRAL_PLAN,
            data={
                "admiral_name": admiral_name,
                "faction": faction,
                "plan": plan,
            }
        ))

    def record_captain_log(
        self,
        timestamp: float,
        ship_id: str,
        captain_name: str,
        note: str,
    ) -> None:
        """Record a captain's log note (self-authored durable state)."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.CAPTAIN_LOG,
            ship_id=ship_id,
            data={
                "captain_name": captain_name,
                "note": note,
            }
        ))

    def record_admiral_order(
        self,
        timestamp: float,
        admiral_name: str,
        ship_id: str,
        ship_name: str,
        order_text: str,
        priority: str = "NORMAL",
        suggested_target: Optional[str] = None,
        **context,
    ) -> None:
        """Record order from admiral to specific captain."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.ADMIRAL_ORDER,
            ship_id=ship_id,
            data={
                "admiral_name": admiral_name,
                "ship_name": ship_name,
                "order_text": order_text,
                "priority": priority,
                "suggested_target": suggested_target,
                **json_value(context),
            }
        ))

    def record_captain_decision(
        self,
        timestamp: float,
        ship_id: str,
        captain_name: str,
        ship_name: str,
        maneuver_type: str,
        throttle: float,
        target_id: Optional[str] = None,
        target_name: Optional[str] = None,
        radiators_extended: bool = False,
        acknowledgment: Optional[str] = None,
        **context,
    ) -> BattleEvent:
        """Record requested orders; execution is captured separately by the engine."""
        return self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.CAPTAIN_DECISION,
            ship_id=ship_id,
            data={
                "captain_name": captain_name,
                "ship_name": ship_name,
                "maneuver_type": maneuver_type,
                "throttle": throttle,
                "target_id": target_id,
                "target_name": target_name,
                "radiators_extended": radiators_extended,
                "acknowledgment": acknowledgment,
                **json_value(context),
            }
        ))

    def record_captain_admiral_discussion(
        self,
        timestamp: float,
        ship_id: str,
        captain_name: str,
        admiral_name: str,
        captain_question: str,
        admiral_response: str,
        exchange_number: int,
    ) -> None:
        """Record discussion exchange between captain and admiral."""
        self._record_event(BattleEvent(
            timestamp=timestamp,
            event_type=EventType.CAPTAIN_ADMIRAL_DISCUSSION,
            ship_id=ship_id,
            data={
                "captain_name": captain_name,
                "admiral_name": admiral_name,
                "captain_question": captain_question,
                "admiral_response": admiral_response,
                "exchange_number": exchange_number,
            }
        ))

    def record_sim_frame(
        self,
        timestamp: float,
        ships: Dict[str, Any],
        projectiles: List[Any],
        torpedoes: List[Any],
        relay_pt_s: Optional[tuple[float, float]] = None,
    ) -> None:
        """
        Record a single simulation frame with all object states.

        This is called every simulation step to capture detailed trajectory data
        for analysis of hit mechanics, evasion patterns, etc.

        Args:
            timestamp: Simulation time in seconds
            ships: Dict of ship_id -> ship state dict
            projectiles: List of projectile state dicts
            torpedoes: List of torpedo state dicts
            relay_pt_s: Cumulative Alpha and Beta relay scores after this tick
        """
        if not self._is_recording:
            return

        frame = {
            "t": round(timestamp, 2),
            "ships": {},
            "projectiles": [],
            "torpedoes": [],
        }
        if relay_pt_s is not None:
            frame["relay_pt_s"] = [round(total, 6) for total in relay_pt_s]

        # Record ship states
        for ship_id, ship in ships.items():
            frame["ships"][ship_id] = {
                "pos": [round(ship["position"][0], 1), round(ship["position"][1], 1), round(ship["position"][2], 1)],
                "vel": [round(ship["velocity"][0], 1), round(ship["velocity"][1], 1), round(ship["velocity"][2], 1)],
                "fwd": [round(ship["forward"][0], 4), round(ship["forward"][1], 4), round(ship["forward"][2], 4)],
                "thrust": round(ship.get("thrust", 0.0), 2),
                "requested_thrust": round(ship.get("requested_thrust", 0.0), 2),
                "execution_mode": ship.get("execution_mode", "UNKNOWN"),
                "maneuver": ship.get("maneuver", "MAINTAIN"),
                "destroyed": ship.get("is_destroyed", False),
                "dying": ship.get("is_dying", False),
                "hull": ship.get("hull_pct", 100.0),
                "armor": ship.get("armor", {}),
            }
            # Optional enrichment (src/trajectory_prediction.TraceEnricher),
            # already rounded by the producer.
            for key in _TRACE_OPTIONAL_SHIP_KEYS:
                if key in ship:
                    frame["ships"][ship_id][key] = ship[key]

        # Record projectile states (coilgun slugs)
        for proj in projectiles:
            frame["projectiles"].append({
                "id": proj["id"],
                "pos": [round(proj["position"][0], 1), round(proj["position"][1], 1), round(proj["position"][2], 1)],
                "vel": [round(proj["velocity"][0], 1), round(proj["velocity"][1], 1), round(proj["velocity"][2], 1)],
                "mass_kg": round(proj["mass_kg"], 2),
                "source": proj["source_ship_id"],
                "target": proj["target_ship_id"],
                "pd_engaged": proj.get("pd_engaged", False),
                "pd_damage_kg": round(proj.get("pd_ablation_kg", 0.0), 3),
            })

        # Record torpedo states
        for torp in torpedoes:
            entry = {
                "id": torp["id"],
                "pos": [round(torp["position"][0], 1), round(torp["position"][1], 1), round(torp["position"][2], 1)],
                "vel": [round(torp["velocity"][0], 1), round(torp["velocity"][1], 1), round(torp["velocity"][2], 1)],
                "source": torp["source_ship_id"],
                "target": torp.get("target_ship_id"),
                "dv_remaining": round(torp.get("dv_remaining_kps", 0.0), 2),
                "pd_heat_j": round(torp.get("heat_absorbed_j", 0.0), 0),
                "disabled": torp.get("is_disabled", False),
            }
            # Thruster telemetry (viewer: plume, attitude, RCS puffs):
            # thr = main throttle 0..1; fwd = unit thrust/nose direction,
            # only while the engine burns; rcs = lateral RCS thrust vector
            # (unit direction x throttle), only while the RCS fires.
            if "main_throttle" in torp:
                thr = round(torp["main_throttle"], 3)
                entry["thr"] = thr
                # A recorded false distinguishes ordinary powered flight from
                # legacy traces where the viewer can only estimate the phase.
                if thr > 0 and "terminal_burn" in torp:
                    entry["term"] = bool(torp["terminal_burn"])
                fwd = torp.get("main_direction")
                if thr > 0 and fwd is not None:
                    entry["fwd"] = [round(fwd[0], 3), round(fwd[1], 3), round(fwd[2], 3)]
                rcs = [round(c, 3) for c in torp.get("rcs_thrust") or (0.0, 0.0, 0.0)]
                if any(rcs):
                    entry["rcs"] = rcs
            # Launch sequence (src/torpedo_launch.py): ph = "eject" /
            # "separate" while the torch is cold, nose = unit nose direction
            # then; both absent once the torch burns (and on old recordings).
            if torp.get("launch_phase"):
                entry["ph"] = torp["launch_phase"]
                nose = torp.get("nose")
                if nose is not None:
                    entry["nose"] = [round(nose[0], 4), round(nose[1], 4), round(nose[2], 4)]
            # Condition of a damaged round (src/torpedo_body.py), each key only
            # when there is something to say: nose / up = its attitude, spin
            # (rad/s) once nobody steers it, hot patches, p = tank pressure 0..1.
            elif torp.get("up") is not None:
                entry["nose"] = [round(c, 4) for c in torp["nose"]]
                entry["up"] = [round(c, 4) for c in torp["up"]]
                if torp.get("spin") is not None:
                    entry["spin"] = [round(c, 3) for c in torp["spin"]]
            if torp.get("hot"):
                entry["hot"] = torp["hot"]
            if torp.get("pressure") is not None:
                entry["p"] = round(torp["pressure"], 3)
            frame["torpedoes"].append(entry)

        self.recording.sim_trace.append(frame)

    def end_recording(
        self,
        result: Any,
        final_time: float,
    ) -> None:
        """End recording and finalize the battle."""
        self._record_event(BattleEvent(
            timestamp=final_time,
            event_type=EventType.BATTLE_END,
            data={
                "winner": result.winner,
                "reason": result.reason,
                "outcome": result.outcome.value,
            }
        ))

        self.recording.winner = result.winner
        self.recording.result_reason = result.reason
        self.recording.duration_s = result.duration_s
        self.recording.total_checkpoints = result.checkpoints_used
        self.recording.events = [e.to_dict() for e in self.events]

        self._is_recording = False

    def save(self, filepath: str, compress: Optional[bool] = None) -> str:
        """
        Save the recording. ``compress`` True writes gzip (compact JSON inside,
        deterministic bytes; src/recording_io.py), False the plain indented
        ``to_json()`` text; None decides by the ``.gz`` extension.
        """
        if compress is None:
            compress = recording_io.is_gzip_path(filepath)
        text = self.recording.to_compact_json() if compress else self.recording.to_json()
        return recording_io.dump_recording(text, filepath, compress=compress)

    def get_recording(self) -> BattleRecording:
        """Get the current recording."""
        return self.recording


def create_battle_filename(
    alpha_model: str,
    beta_model: str,
    timestamp: Optional[datetime] = None,
    compress: bool = False,
) -> str:
    """Generate a filename for a battle recording (``.json``, or ``.json.gz``
    with ``compress``)."""
    if timestamp is None:
        timestamp = datetime.now()

    # Clean model names.
    # Whitelist rather than blacklist: free-tier ids carry a ":free" suffix and a
    # colon is illegal in filenames on Windows and awkward everywhere else, so
    # replacing only "-" and "." let it through into the recording path.
    def clean_name(name: str) -> str:
        name = name.split("/")[-1]
        cleaned = "".join(c if c.isalnum() else "_" for c in name)
        return cleaned.strip("_")[:20]

    alpha_clean = clean_name(alpha_model)
    beta_clean = clean_name(beta_model)
    date_str = timestamp.strftime("%Y%m%d_%H%M%S")

    return f"battle_{alpha_clean}_vs_{beta_clean}_{date_str}" + recording_io.recording_suffix(compress)

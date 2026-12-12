"""
LLM-powered captain for space combat simulation.

Makes strategic decisions via tool/function calling.
"""

import json
import re
from src.replay_evidence import tool_evidence
import math
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

from .client import DEFAULT_MODEL, CaptainClient, LLMCallError, ToolCall
from .tools import get_captain_tools, get_captain_tools_for_ship, get_weapon_groups_for_ship, PERSONALITY_SELECTION_TOOLS, RESPOND_TO_ORDERS_TOOL, radiator_command_from_args
from . import arcs_status
from .prompts import (
    build_captain_prompt,
    build_captain_messages,
    build_personality_selection_prompt,
    format_admiral_orders_for_captain,
    ship_has_guns,
    ship_ref,
    pd_doctrine_numbers,
    CaptainPersonality,
    PERSONALITY_PRESETS,
)
from .communication import (
    CaptainMessage, MessageType, MAX_DISCUSSION_EXCHANGES, MAX_ENEMY_MESSAGES_PER_DECISION,
    MAX_FLEET_SIGNALS_PER_DECISION, REPORT_REASON_CHARS, SIGNAL_TEXT_CHARS, clip, normalize_report,
    normalize_signal,
)
from .tools import (
    ACTION_REASON_TOOLS, FLEET_SIGNAL_TOOL, REPORT_TO_ADMIRAL_TOOL, with_reason_fields,
    without_admiral_texts)
from .admiral_tools import DISCUSS_WITH_ADMIRAL_TOOL
from .maneuver_orders import maneuver_label

from .captain_status import _CaptainStatusMixin
from .captain_tools import _CaptainToolsMixin

# Tools that make the ship DO something (move, fire, aim). A decision that
# produces none of their commands leaves the ship coasting with its guns on
# whatever policy they had - measured across three prompt-carrying battles,
# 31% of captain decisions were exactly that (an acknowledgment and nothing
# else), and two whole sides never moved or fired.
ACTION_TOOLS = frozenset({"set_maneuver", "set_heading", "launch_torpedo",
                          "set_weapons_order", "set_primary_target"})
# Follow-up rounds per checkpoint when a reply issued no action (all decide()
# calls of one checkpoint - discussion re-decides included - share it).
MAX_FOLLOWUP_ROUNDS = 2
# finish_reason values that mean the reply was cut off or broke, not that the
# model chose to say nothing (CP-09: 'length' at max_tokens spent entirely on
# reasoning, 'error' mid-generation - both used to be recorded as "none").
FAILED_FINISH_REASONS = frozenset({"error", "length", "refusal"})
# A refused call (Anthropic stop_reason "refusal") is not re-asked: the turn is
# lost and recorded as such - re-running it, on this or another model, would
# put a different decision in this model's column.
NO_RETRY_FINISH_REASONS = frozenset({"refusal"})
# Torpedo fire solutions per decision: the nearest contacts get a flown
# solution (each ~5-50 ms of shadow engine), the rest are out of reach anyway.
MAX_TORPEDO_SOLUTIONS = 6
MAX_THREAT_HULL_SOLUTIONS = 4
# Distances quoted in an order that disagree with this ship's sensors by more
# than this (and by NUMBER_CHECK_MIN_KM) get a NUMBER CHECK line.
NUMBER_CHECK_REL = 0.3
NUMBER_CHECK_MIN_KM = 30.0
_TRIPLE_RE = re.compile(
    r"\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)")
_XYZ_RE = re.compile(
    r"X\s*=\s*([+-]?\d+(?:\.\d+)?)\s*,?\s*Y\s*=\s*([+-]?\d+(?:\.\d+)?)\s*,?\s*Z\s*=\s*([+-]?\d+(?:\.\d+)?)",
    re.IGNORECASE)
# A distance, not a speed: "86 km" but never the "3" of "3 km/s".
_KM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*km\b(?!\s*/\s*s)", re.IGNORECASE)
_THROTTLE_RE = re.compile(r"(\d{1,3})\s*%")
_INTERCEPT_RE = re.compile(r"\bINTERCEPT\b", re.IGNORECASE)
# Order prose is not a parser: these keep the text heuristics from printing
# an engine "check" of something the order does not say (a CHECK showing an
# order failing is a reason to DEVIATE, so a false one does real harm).
_NEGATION_RE = re.compile(r"\b(?:not|no|never|avoid|don'?t|cancel|stop|without)\b",
                          re.IGNORECASE)
_SPEED_AFTER_RE = re.compile(r"\s*(?:k?m\s*/\s*s|kps)\b", re.IGNORECASE)
_VELOCITY_BEFORE_RE = re.compile(r"\b(?:vel(?:ocity)?|moving|speed|drift(?:ing)?)\b[^()]{0,16}$",
                                 re.IGNORECASE)
_NOT_THROTTLE_RE = re.compile(r"\b(?:hull|armou?r|heat|fuel|integrity|health|delta|dv|PD)\b",
                              re.IGNORECASE)


def _ordered_intercept(text: str) -> Optional[float]:
    """
    Throttle (0-1) of an INTERCEPT the order text actually orders, or None.

    Skips a negated mention ("do NOT intercept"), and reads the throttle only
    from a percentage next to the word - in the same clause right after it
    ("INTERCEPT Lancer-1 at 80%", "INTERCEPT@80%") or just before it ("80%
    INTERCEPT") - never from an unrelated "hull is at 40%". 1.0 when unstated.
    """
    for m in _INTERCEPT_RE.finditer(text):
        clause = re.split(r"[.;:!?,\n]", text[max(0, m.start() - 40):m.start()])[-1]
        if _NEGATION_RE.search(" ".join(clause.split()[-3:])):
            continue
        after = re.split(r"[.;!?\n]", text[m.end():m.end() + 40], maxsplit=1)[0]
        pct = _THROTTLE_RE.search(after)
        if pct is not None and _NOT_THROTTLE_RE.search(after[:pct.start()][-14:]):
            pct = None
        if pct is None:
            pct = re.search(r"(\d{1,3})\s*%\s*(?:throttle\s*|thrust\s*)?$",
                            text[max(0, m.start() - 18):m.start()], re.IGNORECASE)
        return min(100, int(pct.group(1))) / 100.0 if pct else 1.0
    return None


def _quoted_triples(text: str) -> List[Tuple[float, float, float]]:
    """
    Coordinate triples quoted in order text ("(90,55,10)", "X=90, Y=55,
    Z=10"), minus velocities: a triple followed by km/s / m/s, or introduced
    by "velocity" / "moving at", is a speed, not a position.
    """
    out = []
    for m in list(_TRIPLE_RE.finditer(text)) + list(_XYZ_RE.finditer(text)):
        if _SPEED_AFTER_RE.match(text, m.end()):
            continue
        if _VELOCITY_BEFORE_RE.search(text[max(0, m.start() - 30):m.start()]):
            continue
        out.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return out


def _has_launchers(ship: Any) -> bool:
    """True when the ship mounts torpedo launchers (tolerates test doubles)."""
    launchers = getattr(ship, "ready_torpedo_launchers", None)
    if isinstance(launchers, (list, tuple)):
        return bool(launchers)
    single = getattr(ship, "torpedo_launcher", None)
    return single is not None and hasattr(single, "current_magazine")


def _bare_name(name: str) -> str:
    """'OCS Lancer-4' -> 'Lancer-4' (admiral prose drops the fleet prefix)."""
    parts = str(name).split(" ", 1)
    return parts[1] if len(parts) == 2 and parts[0].isupper() and len(parts[0]) <= 4 else str(name)


def _crew_state(ship):
    """drive_plume.crew_state (works for both import styles)."""
    try:
        from ..drive_plume import crew_state
    except ImportError:  # imported as a top-level module
        from drive_plume import crew_state
    return crew_state(ship)


def _plume_status_lines(simulation, ship):
    """drive_plume.plume_status_lines (works for both import styles)."""
    try:
        from ..drive_plume import plume_status_lines
    except ImportError:  # imported as a top-level module
        from drive_plume import plume_status_lines
    return plume_status_lines(simulation, ship)


def pd_turrets_needed(rep_laser: Any, torp_flight: Any, dist_km: float,
                      closing_ms: float) -> Optional[int]:
    """
    Turrets needed to seeker-kill a torpedo before impact (one PD laser as the
    representative). A fuelled round is floored at the guidance closure
    MIN_CLOSING_SPEED_KPS (see the THREATS TO ME triage): flooring scored 30
    of 31 live checkpoints where the instantaneous speed scored 24.
    """
    from ..torpedo import MIN_CLOSING_SPEED_KPS
    if rep_laser is None or closing_ms <= 0:
        return None
    try:
        torp = getattr(torp_flight, 'torpedo', None)
        fuelled = not getattr(torp, 'fuel_exhausted', True)
        effective_ms = (max(closing_ms, MIN_CLOSING_SPEED_KPS * 1000.0) if fuelled else closing_ms)
        e = rep_laser.energy_before_impact_j(dist_km, effective_ms)
        heat_to_kill = max(0.0, torp_flight.ELECTRONICS_THRESHOLD_J - torp_flight.heat_absorbed_j)
        if e <= 0:
            return 99
        return max(1, math.ceil(heat_to_kill / e))
    except (AttributeError, TypeError):
        return None


def _strike_radius_km(ship: Any) -> Optional[float]:
    """Largest cross-section radius of ``ship`` (km): a ballistic round whose
    closest approach is inside it strikes the hull (simulation's chance-
    collision test uses the cross-section the round arrives at)."""
    geom = getattr(ship, "geometry", None)
    if geom is None:
        return None
    try:
        area = max(float(getattr(geom, a)) for a in (
            "nose_cross_section_m2", "lateral_cross_section_m2", "tail_cross_section_m2"))
    except (AttributeError, TypeError, ValueError):
        return None
    return math.sqrt(area / math.pi) / 1000.0


# A captain heading within this angle of the applied admiral heading (same
# throttle and evade) reproduces the order: compliance, the order keeps flying.
REPRODUCE_HEADING_DEG = 3.0

# The kinetic phase of a torpedo hit (simulation._resolve_torpedo_hit), bound
# to the engine by tests/test_fixes_cmdcap.py TestTorpedoArmor.
TORPEDO_KINETIC_IMPACT_AREA_M2 = 0.1
TORPEDO_KINETIC_FLAT_CHIPPING = 0.3
ROUNDS_TO_BREACH_CAP = 20


def rounds_to_breach(section: Any, gj: float, cap: int = ROUNDS_TO_BREACH_CAP) -> Optional[int]:
    """
    Rounds of ``gj`` kinetic energy that ablate ``section`` to 0 cm, trialled
    on a copy with the engine's own armor model (no RNG: the chip-through
    critical roll is left out, so a breach can come sooner). 0 when already
    breached, None when it holds more than ``cap``.
    """
    import copy
    if getattr(section, "thickness_cm", 0.0) <= 0.0:
        return 0
    if gj <= 0:
        return None
    trial = copy.deepcopy(section)
    for n in range(1, cap + 1):
        trial.apply_energy_damage(energy_gj=gj, flat_chipping=TORPEDO_KINETIC_FLAT_CHIPPING,
                                  impact_area_m2=TORPEDO_KINETIC_IMPACT_AREA_M2)
        if trial.thickness_cm <= 0.0:
            return n
    return None


@dataclass
class LLMCaptainConfig:
    """Configuration for an LLM captain."""
    name: str
    ship_name: str
    model: str = DEFAULT_MODEL
    personality: CaptainPersonality = CaptainPersonality.BALANCED
    personality_text: Optional[str] = None  # Custom personality description
    temperature: float = 0.7
    has_torpedoes: bool = False
    ship_type: str = "destroyer"
    fleet_data: Optional[Dict[str, Any]] = None
    # Accepted commander-notebook lessons for this model (cross-battle memory,
    # src/llm/notebook.py). Stable for the whole battle -> lives in the cached
    # doctrine prefix. None when notebooks are disabled.
    notebook_text: Optional[str] = None


def ship_has_torpedoes(ship_type: str, fleet_data: Dict[str, Any]) -> bool:
    """True if this ship class mounts a torpedo launcher, per the fleet data."""
    spec = (fleet_data or {}).get("ships", {}).get(ship_type, {})
    return any(
        (w.get("type") or "").startswith("torpedo")
        for w in spec.get("weapons", [])
    )


class LLMCaptain(_CaptainStatusMixin, _CaptainToolsMixin):
    """
    LLM-powered captain that makes strategic decisions via tools.

    Uses OpenRouter/LiteLLM for model flexibility.
    Decisions are made via structured tool calls, not text parsing.
    """

    def __init__(
        self,
        config: LLMCaptainConfig,
        client: CaptainClient,
    ):
        """
        Initialize the LLM captain.

        Args:
            config: Captain configuration
            client: LLM client for API calls
        """
        self.config = config
        self.client = client

        # Derive torpedo availability from the fleet data. has_torpedoes defaults
        # to False and nothing ever set it, so launch_torpedo was never offered to
        # any captain. For a corvette - whose only weapon IS the torpedo launcher
        # - that left the captain with no usable weapon at all.
        if not config.has_torpedoes and config.fleet_data and config.ship_type:
            config.has_torpedoes = ship_has_torpedoes(config.ship_type, config.fleet_data)

        self.tools = self._build_tools()

        # State tracking
        self.decision_count = 0
        self.last_call_failed = False
        self.enemy_ship_class: Optional[str] = None
        self.decision_history: List[Dict[str, Any]] = []
        self.pending_message: Optional[str] = None
        self.received_messages: List[CaptainMessage] = []
        self.message_history: List[Dict[str, Any]] = []  # Full conversation log
        self.has_surrendered = False
        self.surrender_reason: Optional[str] = None
        self.has_proposed_draw = False
        self.has_retracted_draw = False

        # Personality (can be updated by select_personality)
        self.personality_text: Optional[str] = config.personality_text
        self.chosen_name: Optional[str] = None

        # Battle state tracking for context
        self.initial_distance_km: Optional[float] = None
        self.min_distance_km: float = float('inf')
        self.max_distance_km: float = 0
        self.passes_count: int = 0  # Number of close passes
        self.last_distance_km: float = 0

        # Shot history for learning from engagement data
        # Each entry: {distance_km, rel_velocity_kps, weapon, result: "HIT"/"MISS", damage_gj}
        self.shot_history: List[Dict[str, Any]] = []

        # Multi-ship targeting support
        self.primary_target_id: Optional[str] = None  # Current target ship ID
        self.targeting_me: List[str] = []  # Ship IDs that have us as primary target

        # Recent hits tracking (cleared each checkpoint)
        # Each entry: {time, weapon, location, damage_cm, remaining_cm, source}
        self.recent_hits: List[Dict[str, Any]] = []

        # Tool errors from the previous decision. There is no assistant/tool-result
        # round trip in this design, so without replaying them into the next turn
        # the model never learns that a call was rejected and repeats it forever.
        self.pending_tool_errors: List[str] = []
        self.last_tool_errors: List[str] = []
        # Accepted-with-a-warning results (e.g. a launch the engine check says
        # is ESCAPABLE or OVERKILL): the tool's answer, replayed next turn.
        self.pending_tool_notes: List[str] = []
        self.last_tool_notes: List[str] = []

        # Failed / truncated model calls (CP-09). lost_turn is the notice for
        # the NEXT prompt; last_failure_reason is for the battle record.
        self.lost_turn: Optional[Dict[str, Any]] = None
        self.last_failure_reason: Optional[str] = None
        # Follow-up rounds already spent per checkpoint time (R1).
        self._followups_used: Dict[float, int] = {}
        # Sim times at which the ORDER CHECK follow-up was already asked.
        self._order_checks_used: Dict[float, int] = {}
        self.last_followup_rounds = 0
        # Shadow-engine fire solutions, memoised per decision.
        self._solution_cache: Dict[Any, Any] = {}
        # Standing orders as last seen (directive text/time, orders/time), so
        # a checkpoint without new orders shows the old ones WITH their age.
        self._last_directive_seen: Optional[Tuple[str, float]] = None
        self._last_orders_seen: Optional[Tuple[List[Any], float]] = None
        # Tool names offered so far (sticky: keeps the cached doctrine stable).
        self._known_tool_names: set = set()
        self._recorded_msg_ids: set = set()

        # Captain's log: self-authored notes (log_note tool) echoed back into
        # every subsequent turn. The rest of the prompt is telemetry the harness
        # compressed for the captain; this is the only channel where the captain
        # decides what its future self needs to remember.
        self.captain_log: List[Dict[str, Any]] = []

        # Weapon groups - will be populated when we know the ship type
        self.weapon_groups: Dict[str, List[str]] = {}

        # Current weapon configuration for display
        self.current_weapon_orders: Dict[str, str] = {
            "spinal": "HOLD_FIRE",
            "turret": "HOLD_FIRE",
        }

        # Admiral interaction
        self.has_admiral: bool = False  # Set by battle runner if Admiral exists
        self.admiral_orders: List[Any] = []  # Orders from Admiral
        self.fleet_directive: str = ""  # Overall fleet strategy
        self.discussion_exchanges: int = 0  # Track discussion rounds
        self.max_discussion_exchanges: int = MAX_DISCUSSION_EXCHANGES
        # This checkpoint's report to the Admiral (report_to_admiral, or the
        # legacy respond_to_orders alias): {status, reason, intent, contact,
        # request, tool}. The runner files it after the decision; the Admiral
        # reads it at the next checkpoint (admiral.captain_reports).
        self.order_response: Optional[Dict[str, Any]] = None
        # `reason` given on this checkpoint's action calls (with_reason_fields):
        # filed as the report's reason when no report_to_admiral was made.
        self.call_reasons: List[str] = []
        # Set by the runner when it files this ship's report: what the engine's
        # compliance verdict is computed from, shown back next checkpoint
        # when it says NOT as ordered (comms audit M1). fleet_channel: the
        # runner's FleetCommunicationChannel (target matching for it).
        self.verdict_basis: Optional[Dict[str, Any]] = None
        self.fleet_channel: Any = None
        # This checkpoint's admiral orders for every ship of the fleet (ship
        # id -> orders), set by the runner: the ORDERED TARGETS line.
        self.fleet_orders: Dict[str, List[Any]] = {}
        # Sequential captains (BattleConfig.captain_order; the default for a
        # side with no admiral): set by the runner. peer_turns: what the
        # captains of this side who decided before this one ordered THIS
        # checkpoint (peer_turn_summary dicts); peer_turn_position: (n, of).
        self.sequential_captains: bool = False
        self.peer_turns: Optional[List[Dict[str, Any]]] = None
        self.peer_turn_position: Optional[Tuple[int, int]] = None

        # Fleet comms. outbox: messages composed this checkpoint (fleet_signal,
        # send_message), drained and routed by the runner after the decision.
        # inbox: comms_message dicts delivered to this ship this checkpoint
        # (fleet net, direct, engine datalink, enemy channel) - replaced by
        # the runner every checkpoint. fleet_peer_names: living friendly
        # ships, set with the inbox (no peers: no fleet_signal tool).
        # discussions: this checkpoint's discuss_with_admiral Q&A.
        self.outbox: List[Dict[str, Any]] = []
        self.inbox: List[Dict[str, Any]] = []
        # (checkpoint, fleet_intel.battle_clock dict) set by the fleet runner
        # each checkpoint; None (duels, test doubles): no clock line.
        self.battle_clock: Optional[Tuple[int, Dict[str, Any]]] = None
        self.inbox_delivered_t: Optional[float] = None
        self.fleet_peer_names: List[str] = []
        self.discussions: List[Dict[str, Any]] = []

    def setup_weapon_groups(self, ship_type: str, fleet_data: Dict[str, Any]) -> None:
        """Set up weapon groups based on ship type."""
        self.weapon_groups = get_weapon_groups_for_ship(ship_type, fleet_data)

    @property
    def name(self) -> str:
        """Get captain's name (from config or chosen during personality selection)."""
        return self.chosen_name or self.config.name

    @property
    def ship_name(self) -> str:
        """Get ship's name from config."""
        return self.config.ship_name

    def select_personality(self, distance_km: float, verbose: bool = False) -> Dict[str, Any]:
        """
        Let the LLM choose its personality before battle starts.

        Args:
            distance_km: Starting distance for scenario context
            verbose: Whether to print selection info

        Returns:
            Dict with chosen personality info
        """
        # Extract a clean model name for personalization
        # e.g., "anthropic/claude-3.5-sonnet" -> "Claude-3.5-Sonnet"
        model_path = self.config.model.replace("openrouter/", "")
        model_name = model_path.split("/")[-1]  # Get last part after provider
        # Capitalize nicely: claude-3.5-sonnet -> Claude-3.5-Sonnet
        model_name = "-".join(part.capitalize() for part in model_name.split("-"))

        # Pass the ACTUAL ship class. build_personality_selection_prompt defaults
        # to "Destroyer", and this call never overrode it - so every captain in
        # every battle formed its doctrine believing it commanded a destroyer.
        # In a corvette duel that is badly wrong: a corvette is a torpedo boat
        # with no guns at all, and the captains reasoned about gunnery.
        ship_class = (self.config.ship_type or "destroyer").replace("_", " ").title()
        prompt = build_personality_selection_prompt(
            distance_km,
            model_name=model_name,
            ship_class=ship_class,
            enemy_ship_class=(self.enemy_ship_class or ship_class),
        )

        messages = [{"role": "user", "content": prompt}]

        # Call LLM with personality selection tool (use captain's configured model)
        try:
            tool_calls = self.client.decide_with_tools(
                messages=messages,
                tools=PERSONALITY_SELECTION_TOOLS,
                model=self.config.model,
                temperature=self.config.temperature,
            )
        except LLMCallError as e:
            print(f"[CAPTAIN {self.config.name}] personality selection failed: {e}")
            tool_calls = []

        result = {
            "personality_description": None,
        }

        for tc in tool_calls:
            if tc.name == "choose_personality":
                personality_desc = tc.arguments.get("personality_description", "")

                result["personality_description"] = personality_desc

                # Update personality
                if personality_desc:
                    self.config.personality = CaptainPersonality.CUSTOM
                    self.personality_text = personality_desc

                if verbose:
                    print(f"  [{self.config.ship_name}] Defined personality")
                    if personality_desc:
                        print(f"    {personality_desc[:80]}...")

        return result

    def receive_messages(self, messages: List[CaptainMessage]) -> None:
        """
        Receive messages from enemy captain.

        Args:
            messages: List of messages to receive
        """
        self.received_messages.extend(messages)

    def receive_admiral_orders(
        self,
        orders: List[Any],
        fleet_directive: str = "",
    ) -> None:
        """
        Receive orders from Admiral before making decisions.

        Args:
            orders: List of AdmiralOrder objects for this ship
            fleet_directive: Overall fleet strategy
        """
        self.admiral_orders = orders
        self.fleet_directive = fleet_directive
        # Orders reached this ship this checkpoint (an empty directive then
        # means "no NEW directive", not "nothing was delivered").
        self.orders_delivered = True
        # Reset discussion counter for new checkpoint
        self.discussion_exchanges = 0

    def get_tools_for_context(self) -> List[Dict[str, Any]]:
        """
        Get tools appropriate for current context.

        If Admiral exists:
        - Remove propose_draw and retract_draw (only Admiral can)
        - Add discuss_with_admiral and report_to_admiral (the captain->admiral
          channel; respond_to_orders survives only as an execution alias)
        With living friendly ships to talk to: add fleet_signal.
        """
        # Get base tools
        tools = self._build_tools()

        if self.has_admiral:
            # Remove draw tools - only Admiral can propose draws
            tools = [
                t for t in tools
                if t["function"]["name"] not in ("propose_draw", "retract_draw")
            ]
            tools = with_reason_fields(tools)
            tools.append(DISCUSS_WITH_ADMIRAL_TOOL)
            tools.append(REPORT_TO_ADMIRAL_TOOL)
        if self.fleet_peer_names:
            tools.append(FLEET_SIGNAL_TOOL)
        if not self.has_admiral:
            tools = without_admiral_texts(tools)

        return tools

    def clear_admiral_context(self) -> None:
        """Clear Admiral context at end of checkpoint."""
        self.admiral_orders = []
        self.fleet_directive = ""
        self.orders_delivered = False
        self.discussion_exchanges = 0
        self.order_response = None
        self.call_reasons = []
        self.discussions = []

    def decide(
        self,
        ship_id: str,
        simulation: Any,
    ) -> List[Any]:
        """
        Make strategic decisions using LLM tool calls.

        One request per checkpoint normally. Two harness rules on top:
        - a reply that issues NO action (only a report, a note, prose) gets a
          follow-up request in the same checkpoint saying so, up to
          MAX_FOLLOWUP_ROUNDS (R1: ack-only turns left ships drifting);
        - a call that fails or is cut off before any tool call is retried
          once, and if it still fails the previous maneuver is renewed and the
          next prompt says the orders were lost (CP-09).

        Args:
            ship_id: ID of this captain's ship
            simulation: CombatSimulation instance

        Returns:
            List of commands to execute (Maneuvers, fire orders, etc.)
        """
        self.last_tool_calls = []
        self.last_requested_tool_calls = []
        self.last_followup_rounds = 0
        self.last_failure_reason = None
        if self.has_surrendered:
            return []

        # Get ship state
        ship = simulation.get_ship(ship_id)
        if not ship or ship.is_destroyed:
            return []
        self.ship_id = ship_id
        now = float(getattr(simulation, "current_time", 0.0))
        interval = float(getattr(simulation, "decision_interval", 30.0) or 30.0)
        self._decision_interval_s = interval

        # Set up weapon groups if not done yet
        if not self.weapon_groups and self.config.fleet_data and self.config.ship_type:
            self.setup_weapon_groups(self.config.ship_type, self.config.fleet_data)

        # Get enemy for tactical info
        enemies = simulation.get_enemy_ships(ship_id)
        enemy = enemies[0] if enemies else None

        # Build status dicts
        self._solution_cache = {}
        ship_status = self._build_ship_status(ship)
        # Drive plume wash (src/drive_plume.py): whose exhaust this ship sits
        # in, which friendlies its own exhaust reaches.
        # The per-class blind-cone line is in the cached doctrine (_arcs_note).
        plume = _plume_status_lines(simulation, ship) + arcs_status.arcs_status_lines(
            simulation, ship, with_blind_cones=False)
        if plume:
            ship_status["plume_wash"] = plume
        self._add_launch_status(ship_status, ship, simulation)
        tactical_status = self._build_tactical_status(ship, enemy, simulation)
        if self.has_admiral:
            try:
                line = self._ordered_targets_line(simulation, ship,
                                                  tactical_status.get("friendlies") or [])
            except Exception:  # noqa: BLE001 - advisory only
                line = None
            if line:
                tactical_status["ordered_targets"] = line

        # Update battle tracking
        distance_km = tactical_status.get("distance_km", 1000)
        self._update_battle_tracking(distance_km)

        # FLEET NET / ENEMY TRANSMISSIONS for this checkpoint (inbox + legacy).
        comms = self._collect_comms(simulation, ship)

        # Roll last turn's rejected tool calls into this turn's feedback, then
        # start a fresh error bucket for the calls we are about to execute.
        self.last_tool_errors = self.pending_tool_errors
        self.pending_tool_errors = []
        self.last_tool_notes = self.pending_tool_notes
        self.pending_tool_notes = []

        # Get context-appropriate tools (may exclude draw tools if Admiral exists)
        tools = self.get_tools_for_context()
        tool_names = self._tool_names(tools)

        # Range control: closest approach, stopping distance, merge warning and
        # ready-made world-frame headings (cancel closure / open range / pass
        # wide / flank / coast & shoot) - the vector math done for the captain.
        range_infos, range_text = self._range_control(simulation, ship)
        merge_warnings = [f"{info.label}: {info.warning}" for info in range_infos if info.warning]

        orders_text = None
        if self.has_admiral:
            orders_text = self._format_orders(simulation, ship, tactical_status, range_infos,
                                              tool_names)

        # C5: a compact turn while the admiral's maneuver flies and nothing
        # triggers (merge, conflict, torpedoes, a deviation verdict).
        compact = self._compact_turn(range_infos, orders_text, tactical_status)
        if compact:
            try:
                from .range_control import format_captain_range_control
                range_text = format_captain_range_control(range_infos, compact=True)
            except Exception:  # noqa: BLE001 - advisory only
                compact = False

        from .execution_feedback import execution_feedback
        from .fleet_intel import relay_status
        feedback = execution_feedback(simulation, [ship_id])

        prompt_kwargs = dict(
            captain_name=self.config.name,
            ship_name=self.config.ship_name,
            ship_status=ship_status,
            tactical_status=tactical_status,
            personality=self.config.personality,
            personality_text=self.personality_text,
            decision_history=self._format_decision_history(last_n=5, simulation=simulation),
            message_history=self._format_message_history(last_n=6, before=now),
            battle_summary=self._format_battle_summary(distance_km),
            shot_history=self._format_shot_history(last_n=10),
            recent_hits=self._format_recent_hits() or None,
            ship_type=self.config.ship_type,
            fleet_data=self.config.fleet_data,
            notebook_text=self.config.notebook_text,
            decision_interval_s=interval,
            decision_number=self.decision_count + 1,
            lost_turn=self._format_lost_turn(),
            range_control=range_text,
            merge_warnings=merge_warnings,
            orders=orders_text,
            comms=comms,
            own_faction=getattr(ship, "faction", None),
            captain_log=self._format_captain_log() or None,
            execution_feedback=feedback or None,
            tool_errors=self._format_tool_errors() or None,
            tool_names=tool_names,
            has_admiral=self.has_admiral,
            compact=compact,
            battle_clock=getattr(self, "battle_clock", None),
            objective_line=relay_status(simulation, ship),
            sequential_captains=self.sequential_captains,
            peer_turns=self.peer_turns if self.sequential_captains else None,
            peer_turn_position=self.peer_turn_position if self.sequential_captains else None,
        )
        # Split into a stable system prompt and a volatile user turn so the
        # provider can serve the doctrine from cache across checkpoints.
        messages = build_captain_messages(**prompt_kwargs)
        self.lost_turn = None  # delivered

        # Call LLM with tools (use captain's configured model)
        tool_calls, failure = self._call_model(messages, tools)
        if failure is not None and getattr(self, "last_finish", None) in NO_RETRY_FINISH_REASONS:
            return self._lose_turn(ship, simulation, failure)
        if failure is not None:
            # One retry, with a nudge: a truncated reply usually spent its
            # whole budget reasoning, an errored one may simply recover.
            retry = self._with_notice(messages, (
                f"=== RETRY (same checkpoint, T+{now:.0f}) ===\nYour previous reply failed before "
                f"any tool call ({failure}). Keep your reasoning short and issue your orders as "
                "tool calls now."))
            tool_calls, failure = self._call_model(retry, tools)
            if failure is not None:
                return self._lose_turn(ship, simulation, failure)
        self.last_call_failed = False

        commands: List[Any] = []
        executed: List[ToolCall] = []
        requested: List[ToolCall] = list(tool_calls)
        state = {"maneuver_issued": False}
        self._execute_round(tool_calls, simulation, ship_id, commands, executed, state)

        # R1: a reply with no action gets told so, in the same checkpoint.
        self._followups_used = {t: n for t, n in self._followups_used.items() if t >= now}
        while enemies and self._needs_followup(executed, commands, ship, now):
            self._followups_used[now] = self._followups_used.get(now, 0) + 1
            self.last_followup_rounds += 1
            notice = self._followup_notice(executed, ship, simulation, tool_names)
            calls, failure = self._call_model(self._with_notice(messages, notice), tools)
            if failure is not None:
                print(f"[CAPTAIN {self.config.name}] follow-up failed: {failure}")
                break
            requested.extend(calls)
            self._execute_round(calls, simulation, ship_id, commands, executed, state)

        # Comms audit M1: a call that departs from the admiral's order (a
        # maneuver replacing one already flying, another target) with no
        # reason is put back to the captain once, neutrally: say why, keep
        # the order, or change the call.
        self._order_checks_used = {t: n for t, n in self._order_checks_used.items() if t >= now}
        devs = self._needs_order_check(executed, ship, commands, now) if enemies else []
        if devs:
            self._order_checks_used[now] = 1
            self.last_followup_rounds += 1
            notice = self._deviation_followup_notice(devs, executed, now, interval)
            calls, failure = self._call_model(self._with_notice(messages, notice), tools)
            if failure is None:
                requested.extend(calls)
                self._apply_order_check_reply(calls, devs, simulation, ship_id, commands,
                                              executed, state)
            else:
                print(f"[CAPTAIN {self.config.name}] order-check follow-up failed: {failure}")

        # Track decision
        self.decision_count += 1
        self.last_tool_calls = executed  # Store only executed calls for verbose output
        self.last_requested_tool_calls = requested
        self.decision_history.append({
            "checkpoint": self.decision_count,
            "time": now,
            "tool_calls": [{"name": tc.name, "args": tc.arguments} for tc in executed],
            "commands_count": len(commands),
            "followups": self.last_followup_rounds,
            "acted": any(self._is_action_command(c) for c in commands) or bool(state.get("kept_order")),
            # An admiral HEADING / MANEUVER order applied this checkpoint flies
            # without a captain call: "no commands" then does not mean a coast.
            "order_flew": self._admiral_heading_applied(),
        })

        return commands

    # ------------------------------------------------------------------
    # decide() helpers
    # ------------------------------------------------------------------

    def _call_model(self, messages: List[Dict[str, Any]],
                    tools: List[Dict[str, Any]]) -> Tuple[List[ToolCall], Optional[str]]:
        """
        One model request -> (tool calls, failure reason or None).

        A reply that ends with finish_reason 'error' or 'length' and carries no
        tool call is a FAILURE, not a decision to do nothing.
        """
        self.last_finish = None   # never carry a refusal over to a later call error
        try:
            # Per-captain temperature was parsed from fleet config and stored, but
            # never sent - every captain silently sampled at the shared client's
            # default regardless of its configured value.
            calls = self.client.decide_with_tools(
                messages,
                tools,
                model=self.config.model,
                temperature=self.config.temperature,
            )
        except LLMCallError as e:
            print(f"[CAPTAIN {self.config.name}] decision call failed: {e}")
            return [], f"model call failed: {e}"
        calls = list(calls or [])
        finish = getattr(self.client, "last_finish_reason", None)
        finish = finish() if callable(finish) else None
        self.last_finish = finish if isinstance(finish, str) else None
        if finish == "refusal":
            # Never act on a refused turn, even on a tool call it carried.
            print(f"[CAPTAIN {self.config.name}] the model refused this turn - no orders")
            return [], "the model refused this turn (stop_reason=refusal)"
        if not calls and isinstance(finish, str) and finish in FAILED_FINISH_REASONS:
            what = ("cut off at the output limit" if finish == "length"
                    else "the provider returned an error")
            print(f"[CAPTAIN {self.config.name}] reply {what} with no tool call")
            return [], f"reply {what} (finish_reason={finish}) before any tool call"
        return calls, None

    @staticmethod
    def _with_notice(messages: List[Dict[str, Any]], notice: str) -> List[Dict[str, Any]]:
        """
        Same request with a notice appended to the user turn.

        A fresh request rather than an assistant/tool-result continuation:
        reasoning models reject a continuation whose assistant turn lacks the
        (unavailable) thinking blocks, and the system prefix stays cached.
        """
        out = [dict(m) for m in messages]
        out[-1]["content"] = f"{out[-1]['content']}\n\n{notice}"
        return out

    def _execute_round(self, tool_calls: List[ToolCall], simulation: Any, ship_id: str,
                       commands: List[Any], executed: List[ToolCall],
                       state: Dict[str, Any]) -> None:
        """Execute one round of tool calls into ``commands`` / ``executed``."""
        # Track maneuver commands - only one maneuver per decision allowed
        maneuver_tools = {"set_maneuver", "set_heading"}
        seen = {(tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                for tc in executed}
        for tc in tool_calls:
            key = (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
            if key in seen and tc.name not in ACTION_TOOLS:
                continue  # a follow-up repeating the report / note verbatim
            seen.add(key)
            # Skip duplicate maneuver commands (only first one takes effect)
            if tc.name in maneuver_tools:
                if state.get("maneuver_issued"):
                    self.pending_tool_errors.append(
                        f'{tc.name}: ignored because only the first maneuver is applied in a decision')
                    continue
                state["maneuver_issued"] = True

            cmd = self._execute_tool(tc, simulation, ship_id)
            executed.append(tc)
            if cmd is not None and tc.name in maneuver_tools:
                kept = self._reproduces_applied_order(cmd, simulation, ship_id)
                if kept:
                    # Re-issuing the admiral's order is compliance, and the
                    # order (a formation's matched throttle and synced burn
                    # start included) keeps flying instead of a copy.
                    self._record_tool_note(f"{tc.name}: {kept}")
                    state["kept_order"] = True
                    cmd = None
            if cmd is not None:
                # A tool may emit a salvo (e.g. launch_torpedo count=2).
                if isinstance(cmd, list):
                    commands.extend(c for c in cmd if c is not None)
                else:
                    commands.append(cmd)

    def _reproduces_applied_order(self, cmd: Any, simulation: Any, ship_id: str) -> Optional[str]:
        """
        The tool note when a set_heading / set_maneuver call reproduces the
        admiral maneuver already applied this checkpoint - a HEADING within
        REPRODUCE_HEADING_DEG at the ordered (or the formation-matched)
        throttle with the same evade, or the same PADLOCK / MAINTAIN /
        INTERCEPT / HOLD_RANGE at the same ship with the same evade - else
        None. Haiku captains re-issued the fleet heading 178 times in B3-B5,
        90 of them formation orders: the copy replaced the formation's
        matched throttle and synchronised burn start with a solo burn.
        """
        if not self.has_admiral or not self._admiral_heading_applied():
            return None
        ship = simulation.get_ship(ship_id) if hasattr(simulation, "get_ship") else None
        now = float(getattr(simulation, "current_time", 0.0))
        applied = getattr(ship, "current_maneuver", None)
        if applied is None or abs(float(getattr(applied, "start_time", -1.0)) - now) > 1e-6:
            return None
        if getattr(cmd, "maneuver_type", None) != applied.maneuver_type:
            return None
        if (getattr(cmd, "burn_mode", None) or "auto") != (getattr(applied, "burn_mode", None) or "auto"):
            return None
        if (getattr(cmd, "evade", None) or None) != (getattr(applied, "evade", None) or None):
            return None
        from .fleet_comms import primary_order
        order = primary_order(self.admiral_orders)
        kind = applied.maneuver_type.name
        if kind == "HEADING":
            if getattr(cmd, "heading_target_id", None) or getattr(cmd, "heading_point_km", None) \
                    or getattr(applied, "heading_target_id", None) or getattr(applied, "heading_point_km", None):
                return None
            a, b = cmd.heading_direction or {}, applied.heading_direction or {}
            na = math.sqrt(sum(float(a.get(k, 0)) ** 2 for k in "xyz"))
            nb = math.sqrt(sum(float(b.get(k, 0)) ** 2 for k in "xyz"))
            if not na or not nb:
                return None
            dot = sum(float(a.get(k, 0)) * float(b.get(k, 0)) for k in "xyz") / (na * nb)
            if math.degrees(math.acos(max(-1.0, min(1.0, dot)))) > REPRODUCE_HEADING_DEG:
                return None
            throttles = {round(float(applied.throttle), 3)}
            for value in (getattr(order, "throttle", None), getattr(order, "applied_throttle", None)):
                if value is not None:
                    throttles.add(round(float(value), 3))
            if not any(abs(float(cmd.throttle) - t) <= 0.01 for t in throttles):
                return None
            if getattr(order, "formation", False):
                return (f"matches your Admiral's FORMATION heading already flying (within "
                        f"{REPRODUCE_HEADING_DEG:g} deg, same throttle and evade): the order keeps "
                        f"flying - {float(applied.throttle) * 100:.0f}% throttle matched to the "
                        f"slowest hull, burn start synchronised with the fleet. A heading of your "
                        f"own replaces both (own throttle, own start).")
            return ("matches your Admiral's HEADING order already flying (same direction, "
                    "throttle and evade): the order keeps flying - no call was needed.")
        if kind in ("PADLOCK", "MAINTAIN", "INTERCEPT", "HOLD_RANGE"):
            if getattr(cmd, "target_id", None) != getattr(applied, "target_id", None):
                return None
            for key in ("standoff_m", "arrival_closing_mps", "hold_range_m"):
                if getattr(cmd, key, None) is not None and getattr(cmd, key, None) != getattr(applied, key, None):
                    return None
            if kind not in ("PADLOCK", "MAINTAIN") and abs(float(cmd.throttle) - float(applied.throttle)) > 0.01:
                return None
            return (f"matches your Admiral's {kind} order already flying (same target and "
                    f"evade): the order keeps flying - no call was needed.")
        return None

    @staticmethod
    def _is_action_command(cmd: Any) -> bool:
        """A command that moves, aims or fires the ship (not radiators/notes)."""
        if isinstance(cmd, dict):
            return cmd.get("type") in ("set_target", "weapons_orders", "weapons_order",
                                       "launch_torpedo")
        return cmd is not None  # Maneuver objects (and any other engine command)

    def _admiral_heading_applied(self) -> bool:
        """
        True when an admiral order this checkpoint carries motion the runner
        already applied to the ship: a HEADING (``heading``) or a structured
        maneuver (``maneuver``: INTERCEPT with standoff, HOLD_RANGE, ...).
        """
        return any(isinstance(getattr(o, "heading", None), dict) or getattr(o, "maneuver", None)
                   for o in self.admiral_orders or [])

    def _needs_followup(self, executed: List[ToolCall], commands: List[Any],
                        ship: Any, now: float) -> bool:
        """
        True when this checkpoint's replies issued no action and a follow-up
        round is still allowed. Not when the captain surrendered, asked its
        admiral (the runner re-decides with the answer), or is already flying
        an admiral HEADING / MANEUVER order (acknowledging it is the
        prescribed reply - a follow-up would push a set_maneuver over it).
        """
        if self.has_surrendered or any(self._is_action_command(c) for c in commands):
            return False
        names = {tc.name for tc in executed}
        if "discuss_with_admiral" in names or "surrender" in names:
            return False
        if self._admiral_heading_applied():
            return False
        return self._followups_used.get(now, 0) < MAX_FOLLOWUP_ROUNDS

    def _followup_notice(self, executed: List[ToolCall], ship: Any, simulation: Any,
                         tool_names: List[str]) -> str:
        """The 'NO COMMANDS ISSUED' follow-up for an action-less reply."""
        now = simulation.current_time
        if executed:
            called = ", ".join(
                tc.name + (f"({tc.arguments.get('response_type') or tc.arguments.get('status')})"
                           if tc.arguments.get("response_type") or tc.arguments.get("status") else "")
                for tc in executed)
            what = f"Your reply called only: {called} - recorded."
        else:
            what = "Your reply contained no tool calls."
        speed = ship.velocity.magnitude / 1000.0
        m = getattr(ship, "current_maneuver", None)
        if m is not None and not m.is_complete(now + 1e-6):
            motion = (f"Your {m.maneuver_type.name} maneuver keeps running, but nothing was "
                      "aimed, launched or renewed.")
        else:
            motion = (f"No maneuver is active, so the ship COASTS at {speed:.2f} km/s for the next "
                      f"{simulation.decision_interval:g} s.")
        actions = ["set_maneuver or set_heading (MAINTAIN = a deliberate coast)"]
        if "set_weapons_order" in tool_names:
            actions.append("set_weapons_order")
        if "launch_torpedo" in tool_names:
            actions.append("launch_torpedo")
        actions.append("set_primary_target")
        lines = [f"=== FOLLOW-UP (same checkpoint, T+{now:.0f}) ===",
                 f"{what} NO COMMANDS ISSUED: nothing will move, aim or fire. {motion}"]
        if self.pending_tool_errors:
            lines.append("Rejected: " + "; ".join(self.pending_tool_errors[-3:]))
        lines.append(f"Issue your orders now as tool calls: {', '.join(actions)}. "
                     "Do not repeat the report or the note.")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Compliance: the verdict the admiral reads, shown to the captain
    # ------------------------------------------------------------------

    def _order_deviations(self, ship: Any, commands: List[Any], now: float) -> List[str]:
        """
        This decision's departures from the admiral's order, as the engine's
        compliance check will file them for the admiral ("maneuver: ordered
        HEADING, flew EVADE", "target: ordered A, engaging B") - the maneuver
        only when the captain's own call replaced an order that was already
        flying, and the target. Empty when nothing departs.
        """
        from .fleet_comms import (commanded_target, compliance, executed_maneuver, launch_targets,
                                  primary_order)
        order = primary_order(self.admiral_orders)
        if order is None or getattr(self, "fleet_channel", None) is None:
            return []
        try:
            comp = compliance(order, self.fleet_channel, executed_maneuver(ship, commands, now),
                              commanded_target(ship, commands), 0, final=False,
                              launch_target_ids=launch_targets(commands))
        except Exception:  # noqa: BLE001 - advisory only
            return []
        replaced = self._admiral_heading_applied() and any(
            hasattr(c, "maneuver_type") and hasattr(c, "throttle") for c in commands)
        return [dev for dev in (comp or {}).get("deviations") or []
                if dev.startswith("target:") or (dev.startswith("maneuver:") and replaced)]

    def _order_text_for(self, order: Any) -> str:
        """'HEADING (+0.99,+0.15,+0.07) @100% with evade full' for an order's motion."""
        from .maneuver_orders import describe_maneuver_spec
        heading = getattr(order, "heading", None)
        spec = getattr(order, "maneuver", None)
        if isinstance(heading, dict):
            thr = getattr(order, "applied_throttle", None)
            thr = getattr(order, "throttle", None) if thr is None else thr
            thr = 1.0 if thr is None else float(thr)
            text = (f"HEADING ({heading.get('x', 0):+.2f},{heading.get('y', 0):+.2f},"
                    f"{heading.get('z', 0):+.2f}) @{thr * 100:.0f}%")
            if isinstance(spec, dict) and spec.get("evade"):
                text += f" with evade {spec['evade']}"
            return text
        return describe_maneuver_spec(spec) if isinstance(spec, dict) else "maneuver order"

    def _needs_order_check(self, executed: List[ToolCall], ship: Any, commands: List[Any],
                           now: float) -> List[str]:
        """Deviations worth an ORDER CHECK follow-up: none when the captain
        already said why (a DEVIATE / UNABLE report, a `reason`, a question to
        the admiral) or the check was already asked this checkpoint."""
        if not self.has_admiral or self._order_checks_used.get(now):
            return []
        names = {tc.name for tc in executed}
        report = self.order_response or {}
        if (report.get("status") in ("DEVIATE", "UNABLE") or self.call_reasons
                or "discuss_with_admiral" in names or self.has_surrendered):
            return []
        return self._order_deviations(ship, commands, now)

    def _deviation_followup_notice(self, devs: List[str], executed: List[ToolCall],
                                   now: float, interval: float) -> str:
        """The same-checkpoint ORDER CHECK: what departs, stated neutrally,
        and how to say why or to keep the order."""
        from .fleet_comms import primary_order
        order = primary_order(self.admiral_orders)
        lines = [f"=== ORDER CHECK (same checkpoint, T+{now:.0f}) ===",
                 f"This decision departs from your Admiral's order; at T+{now + interval:.0f} the "
                 "Admiral reads NOT as ordered, with no reason:"]
        call = next((tc for tc in executed if tc.name in ("set_maneuver", "set_heading")), None)
        for dev in devs:
            if dev.startswith("maneuver:") and call is not None:
                part = self._history_part(call.name, call.arguments, str)
                line = (f"- maneuver: your Admiral's {self._order_text_for(order)} was already "
                        f"flying; your {call.name} {part} REPLACES it.")
                spec = getattr(order, "maneuver", None)
                kind = str(call.arguments.get("maneuver_type", "")).upper()
                if isinstance(spec, dict) and spec.get("evade") and "EVADE" in kind:
                    line += (" EVADE as a maneuver weaves around your CURRENT course; the "
                             "order's evade already rides on it.")
                lines.append(line)
            else:
                lines.append(f"- {dev}.")
        lines.append(
            "Deviating can be right. To deviate, say why: report_to_admiral DEVIATE (or reason= "
            "on the call). To keep the order instead: report_to_admiral status ACK - your "
            "departing call is withdrawn and the order stands. A new set_maneuver / set_heading "
            "now replaces your first one. Your other calls stand either way.")
        return "\n".join(lines)

    def _apply_order_check_reply(self, calls: List[ToolCall], devs: List[str], simulation: Any,
                                 ship_id: str, commands: List[Any], executed: List[ToolCall],
                                 state: Dict[str, Any]) -> None:
        """
        Execute the ORDER CHECK reply. An explicit ACK withdraws the departing
        maneuver / target command (the admiral's order stands); a new maneuver
        call replaces the first one; everything else executes as usual.
        """
        def is_maneuver(cmd: Any) -> bool:
            return hasattr(cmd, "maneuver_type") and hasattr(cmd, "throttle")

        # The follow-up is a fresh request: a model repeats its whole turn.
        # Calls identical to ones already executed are dropped (action tools
        # included - a repeated launch_torpedo fired twice), and launches are
        # never taken from this round (they were decided in the first reply).
        done = {(tc.name, json.dumps(tc.arguments, sort_keys=True, default=str))
                for tc in executed}
        fresh = []
        for tc in calls:
            if (tc.name, json.dumps(tc.arguments, sort_keys=True, default=str)) in done:
                continue
            if tc.name == "launch_torpedo":
                self._record_tool_note("ORDER CHECK reply: launch_torpedo ignored - launches "
                                       "come from your first reply only")
                continue
            fresh.append(tc)
        calls = fresh
        ack = any(tc.name in ("report_to_admiral", "respond_to_orders")
                  and normalize_report(tc.arguments or {},
                                       legacy=(tc.name == "respond_to_orders"))[0]["status"] == "ACK"
                  for tc in calls)
        if ack:
            # Withdrawn calls leave the command list AND the executed list: the
            # next turn's YOUR RECENT DECISIONS must not show them as flown.
            if any(d.startswith("maneuver:") for d in devs):
                commands[:] = [c for c in commands if not is_maneuver(c)]
                executed[:] = [tc for tc in executed if tc.name not in ("set_maneuver", "set_heading")]
            if any(d.startswith("target:") for d in devs):
                commands[:] = [c for c in commands
                               if not (isinstance(c, dict) and c.get("type") == "set_target")]
                executed[:] = [tc for tc in executed if tc.name != "set_primary_target"]
                ordered = self._ordered_target(simulation, ship_id)
                if ordered is not None:
                    self.primary_target_id = ordered
                    commands.append({"type": "set_target", "target_id": ordered})
            self._record_tool_note("ORDER CHECK: ACK - your departing call was withdrawn; your "
                                   "Admiral's order stands")
        else:
            if any(tc.name in ("set_maneuver", "set_heading") for tc in calls):
                commands[:] = [c for c in commands if not is_maneuver(c)]
                state["maneuver_issued"] = False
            if any(tc.name == "set_primary_target" for tc in calls):
                # A new target in the reply replaces the first one (the engine
                # applies the last set_target, the compliance check the first).
                commands[:] = [c for c in commands
                               if not (isinstance(c, dict) and c.get("type") == "set_target")]
        self._execute_round(calls, simulation, ship_id, commands, executed, state)

    def _ordered_target(self, simulation: Any, ship_id: str) -> Optional[str]:
        """Ship id of the admiral's ordered target, when it resolves to one live enemy."""
        from .fleet_comms import primary_order
        order = primary_order(self.admiral_orders)
        raw = getattr(order, "torpedo_target", None) or getattr(order, "suggested_target", None)
        if not raw:
            return None
        enemy, _ = self._resolve_ship(raw, simulation.get_enemy_ships(ship_id))
        return enemy.ship_id if enemy is not None else None

    def _format_verdict(self, simulation: Any) -> Optional[str]:
        """
        One ORDERS line when - and only when - the engine's compliance verdict
        on this ship's last checkpoint was NOT as ordered (the line its admiral
        read): what was ordered, what was flown, which of the captain's own
        calls did it, and whether a reason was filed.
        """
        b = getattr(self, "verdict_basis", None)
        now = float(getattr(simulation, "current_time", 0.0))
        interval = float(getattr(simulation, "decision_interval", 30.0) or 30.0)
        if not b or b.get("order") is None or not (0 < now - b["t"] <= 1.5 * interval):
            return None
        from .fleet_comms import compliance
        events = list(getattr(simulation, "events", []) or [])
        sid = getattr(self, "ship_id", None)
        launched = sum(1 for e in events[b["cursor"]:]
                       if e.ship_id == sid and e.event_type.name == "TORPEDO_LAUNCHED")
        try:
            comp = compliance(b["order"], b["channel"], b["executed"], b["target_id"], launched,
                              final=True, launch_target_ids=b.get("launch_targets"))
        except Exception:  # noqa: BLE001 - advisory only
            return None
        if not comp or comp.get("followed", True):
            return None
        entry = next((d for d in reversed(self.decision_history)
                      if abs(d.get("time", -1.0) - b["t"]) < 1e-6), None)
        calls = (entry or {}).get("tool_calls") or []

        def resolve(ref: Any) -> str:
            ship = simulation.get_ship(str(ref)) if hasattr(simulation, "get_ship") else None
            return ship_ref(getattr(ship, "name", ref), str(ref)) if ship is not None else str(ref)

        parts = []
        for dev in comp.get("deviations") or []:
            if dev.startswith("maneuver:"):
                call = next((c for c in calls if c["name"] in ("set_maneuver", "set_heading")), None)
                dev += (f" (your {call['name']} "
                        f"{self._history_part(call['name'], call['args'], resolve)} replaced it)"
                        if call else " (no maneuver call of yours)")
            elif dev.startswith("target:"):
                call = next((c for c in calls if c["name"] == "set_primary_target"), None)
                dev += (" (your set_primary_target "
                        f"{resolve(call['args'].get('target_id') or call['args'].get('target_name', '?'))})"
                        if call else " (no set_primary_target of yours named the ordered one)")
            parts.append(dev)
        status = b.get("status") or "ACK"
        why = (f"you filed {status}: {b.get('reason')}" if status != "ACK" and b.get("reason")
               else "no reason filed")
        return (f"  LAST CHECKPOINT (T+{b['t']:.0f}) your Admiral read NOT as ordered: "
                + "; ".join(parts) + f"; {why}.")

    def _renewed_maneuver(self, ship: Any, now: float, interval: float) -> Optional[Any]:
        """The ship's current maneuver re-issued for the next window, if any."""
        from .maneuver_orders import renewed_maneuver
        m = getattr(ship, "current_maneuver", None)
        if m is None or not hasattr(m, "start_time"):
            return None
        if m.start_time >= now - 1e-6:
            return None  # already fresh (e.g. an admiral heading applied now)
        # Runtime latches and formation sync belong to the old window.
        return renewed_maneuver(ship, now, interval)

    def _lose_turn(self, ship: Any, simulation: Any, reason: str) -> List[Any]:
        """
        CP-09: the model failed twice. Keep flying the previous maneuver for
        another window instead of letting it expire mid-merge, record the turn
        as LOST (not as a deliberate "none") and tell the next prompt.
        """
        now = simulation.current_time
        interval = getattr(simulation, "decision_interval", 30.0)
        self.last_call_failed = True
        self.last_failure_reason = reason
        renewed = self._renewed_maneuver(ship, now, interval)
        kept = fresh = None
        until = now + interval
        if renewed is not None:
            kept = maneuver_label(renewed.maneuver_type, renewed.throttle)
        else:
            # A maneuver set THIS checkpoint (the runner applied an admiral
            # HEADING / MANEUVER order before asking) needs no renewal - it
            # flies on. The ship did not coast, and the record must not say so.
            m = getattr(ship, "current_maneuver", None)
            if (m is not None and getattr(m, "start_time", None) is not None
                    and m.start_time >= now - 1e-6 and not m.is_complete(now + 1e-6)):
                whose = "your Admiral's " if self._admiral_heading_applied() else ""
                fresh = f"{whose}{maneuver_label(m.maneuver_type, m.throttle)}"
                if 0 < m.duration < 1e6:  # duration <= 0: open-ended
                    until = m.start_time + m.duration
        self.lost_turn = {"time": now, "reason": reason, "renewed": kept, "kept": fresh,
                          "until": until}
        self.decision_count += 1
        self.decision_history.append({
            "checkpoint": self.decision_count, "time": now, "tool_calls": [],
            "commands_count": 1 if renewed is not None else 0,
            "lost": reason, "renewed": kept, "kept": fresh,
        })
        return [renewed] if renewed is not None else []

    def _format_lost_turn(self) -> Optional[str]:
        lost = self.lost_turn
        if not lost:
            return None
        if lost.get("renewed"):
            what = f"the engine renewed your previous {lost['renewed']} until T+{lost['until']:.0f}"
        elif lost.get("kept"):
            what = (f"{lost['kept']} (applied at T+{lost['time']:.0f}) kept flying until "
                    f"T+{lost['until']:.0f}")
        else:
            what = (f"no maneuver was active, so the ship COASTED "
                    f"T+{lost['time']:.0f}-{lost['until']:.0f}")
        return (f"!! YOUR LAST ORDERS WERE LOST (T+{lost['time']:.0f}: {lost['reason']}): {what}. "
                "Nothing else was aimed or launched. Re-issue your orders now.")

    # ORDERS-block markers that make a turn need the full blocks.
    _FULL_TURN_MARKERS = ("!! ", "NOT FLYABLE", "LAST CHECKPOINT", "NOT APPLIED")

    def peer_turn_summary(self, ship_id: str, simulation: Any,
                          commands: List[Any]) -> Dict[str, Any]:
        """
        What this captain ordered this checkpoint, for the captains of its
        side who decide after it (sequential captains): its fleet_signal
        traffic, the target its guns follow, its launches (rounds, target,
        profile, flown time of flight) and its maneuver - the same facts the
        FLEET NET, the datalink and FRIENDLIES carry a checkpoint later.
        """
        ship = simulation.get_ship(ship_id)
        out: Dict[str, Any] = {"ship_id": ship_id,
                               "name": getattr(ship, "name", None) or self.ship_name,
                               "t": float(getattr(simulation, "current_time", 0.0))}
        maneuver = next((c for c in commands
                         if hasattr(c, "maneuver_type") and hasattr(c, "throttle")), None)
        if maneuver is not None:
            tgt = simulation.get_ship(maneuver.target_id) if maneuver.target_id else None
            out["maneuver"] = {"type": maneuver.maneuver_type.name,
                               "throttle": maneuver.throttle,
                               "heading": maneuver.heading_direction,
                               "evade": getattr(maneuver, "evade", None),
                               "target_name": getattr(tgt, "name", None)}
            if getattr(maneuver, "burn_mode", None):
                out["maneuver"]["burn_mode"] = maneuver.burn_mode
        else:
            current = getattr(ship, "current_maneuver", None)
            out["maneuver"] = None
            out["keeps"] = (current.maneuver_type.name if current is not None
                            and hasattr(current, "maneuver_type") else None)
        target_id = next((c.get("target_id") for c in commands
                          if isinstance(c, dict) and c.get("type") == "set_target"), None)
        target_id = target_id or getattr(ship, "primary_target_id", None) or self.primary_target_id
        if target_id:
            tgt = simulation.get_ship(target_id)
            out["target"] = ship_ref(getattr(tgt, "name", target_id), target_id)
        launches: Dict[Tuple[Any, str], Dict[str, Any]] = {}
        for c in commands:
            if not (isinstance(c, dict) and c.get("type") == "launch_torpedo"):
                continue
            key = (c.get("target_id"), c.get("profile") or "sprint")
            row = launches.setdefault(key, {"target_id": key[0], "profile": key[1], "count": 0})
            row["count"] += 1
        for (tid, profile), row in launches.items():
            tgt = simulation.get_ship(tid) if tid else None
            row["target"] = ship_ref(getattr(tgt, "name", tid), tid) if tid else "?"
            sol = self._torpedo_solution(simulation, ship, tgt) if tgt is not None else None
            shot = None
            if sol is not None:
                shot = (sol.vs_coasting_reserve if profile == "reserve" and sol.vs_coasting_reserve
                        else sol.best_shot)
            if shot is not None and shot.tof_s is not None:
                row["eta_s"] = float(shot.tof_s)
        out["launches"] = list(launches.values())
        out["signals"] = [{k: m.get(k) for k in ("kind", "to", "text", "target", "eta_s")}
                          for m in self.outbox if m.get("tool") == "fleet_signal"]
        return out

    def _compact_turn(self, range_infos: List[Any], orders_text: Optional[str],
                      tactical_status: Dict[str, Any]) -> bool:
        """
        True when the turn may be compact (audit C5): an admiral maneuver is
        already flying and nothing triggers - no merge warning, no order
        conflict / unflyable order / deviation verdict, no torpedo (live or
        blinded) inbound. Captains without an admiral, and MCP clients
        (they never come here), always get the full blocks.
        """
        if not self.has_admiral or not self._admiral_heading_applied():
            return False
        if any(getattr(o, "maneuver_error", None) for o in self.admiral_orders or []):
            return False
        if any(getattr(i, "warning", None) for i in range_infos or []):
            return False
        if any(m in (orders_text or "") for m in self._FULL_TURN_MARKERS):
            return False
        if tactical_status.get("torpedo_threats"):
            return False
        return True

    def _tool_names(self, tools: List[Dict[str, Any]]) -> List[str]:
        """Names of the offered tools, sticky across the battle (cache-stable doctrine)."""
        self._known_tool_names.update(t["function"]["name"] for t in tools)
        return sorted(self._known_tool_names)

    def _range_control(self, simulation: Any, ship: Any) -> Tuple[List[Any], str]:
        """Range-control analysis (merge warnings feed THREATS TO ME) and its block."""
        try:
            from .range_control import analyze_range_control, format_captain_range_control
            infos = analyze_range_control(simulation, [ship], detail=True)
            return infos, format_captain_range_control(infos)
        except Exception:  # noqa: BLE001 - advisory only: never let it kill a decision
            return [], ""

    def _collect_comms(self, simulation: Any, ship: Any) -> List[Dict[str, Any]]:
        """
        This checkpoint's traffic as comms_message dicts: ``self.inbox``
        (filled by the runner, comms schema) plus legacy CaptainMessage
        deliveries, each classified by the SENDER's side - nothing is
        labelled enemy traffic just for having arrived.

        This is the ONE place received traffic enters ``message_history``
        (the comms runner's ``receive_inbox`` only stores the list), once per
        message: a same-checkpoint re-decide sees the same inbox again and is
        de-duplicated by msg_id. Engine datalink items (sender_role 'engine':
        launches, kills, PD losses) are telemetry - shown in FLEET NET the
        turn they arrive, kept out of the 6-entry log they would flush.
        """
        from .prompts import is_friendly_comms
        now = simulation.current_time
        own_faction = getattr(ship, "faction", None)
        items: List[Dict[str, Any]] = []
        # A discussion re-decide in the same checkpoint must still see the
        # legacy deliveries the first decide() consumed.
        cached_t, cached = getattr(self, "_legacy_comms", (None, []))
        legacy: List[Dict[str, Any]] = list(cached) if cached_t == now else []
        for item in getattr(self, "inbox", None) or []:
            if not isinstance(item, dict):
                continue
            items.append(item)
            if item.get("sender_role") == "engine":
                continue
            key = item.get("msg_id") or (item.get("sender_id"), item.get("sent_t"),
                                         str(item.get("text", "")))
            if key in self._recorded_msg_ids:
                continue
            self._recorded_msg_ids.add(key)
            self._record_received_message(
                str(item.get("text", "")), float(item.get("sent_t", now) or now),
                sender=ship_ref(item.get("sender_name"), item.get("sender_id")),
                side="friendly" if is_friendly_comms(item, own_faction) else "enemy",
                received_at=now)
        for msg in self.received_messages:
            sender_ship = (simulation.get_ship(msg.sender_id)
                           if getattr(msg, "sender_id", None) and hasattr(simulation, "get_ship")
                           else None)
            friendly = bool(sender_ship is not None and own_faction is not None
                            and sender_ship.faction == own_faction)
            if msg.message_type == MessageType.NORMAL:
                text = msg.content
            else:
                text = msg.format_for_llm()
            legacy.append({
                "channel": "fleet_net" if friendly else "enemy_broadcast",
                "sender_role": "admiral" if msg.message_type in (
                    MessageType.ADMIRAL_ORDER, MessageType.ADMIRAL_TO_ADMIRAL) else "captain",
                "sender_name": msg.ship_name or msg.sender_name,
                "sender_id": msg.sender_id,
                "faction": sender_ship.faction if sender_ship is not None else None,
                "text": text,
                "sent_t": msg.timestamp,
            })
            self._record_received_message(
                msg.content, msg.timestamp,
                sender=ship_ref(msg.ship_name or msg.sender_name, msg.sender_id),
                side="friendly" if friendly else "enemy", received_at=now)
        self.received_messages.clear()
        self._legacy_comms = (now, legacy)
        from .fleet_comms import compress_datalink
        return compress_datalink(items) + legacy

    def _add_launch_status(self, status: Dict[str, Any], ship: Any, simulation: Any) -> None:
        """Tube readiness and launches possible before the next decision."""
        if status.get("torpedoes_remaining") is None:
            return
        now = getattr(simulation, "current_time", 0.0)
        tubes = []
        for tube in getattr(ship, "ready_torpedo_launchers", None) or []:
            try:
                wait = max(0.0, tube.last_launch_time + tube.cooldown_seconds - now)
            except (AttributeError, TypeError):
                continue
            tubes.append({"ready": wait <= 0 and tube.current_magazine > 0, "cooldown": wait})
        if tubes:
            status["torpedo_tubes"] = tubes
        try:
            status["launch_capacity"] = self._max_torpedo_salvo(ship.ship_id, simulation)
        except Exception:  # noqa: BLE001 - display only
            pass

    # ------------------------------------------------------------------
    # Ship resolution, fire solutions, order checks
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_ship(ref: Any, ships: List[Any]) -> Tuple[Optional[Any], List[Any]]:
        """
        Find a ship by id, exact name, bare name ("Lancer-4" for "OCS
        Lancer-4") or a UNIQUE partial match. Returns (ship, candidates):
        ship is None when nothing or several ships match (candidates then
        lists the ambiguous matches). Names repeat across fleets ("TIS
        Lancer-1" / "OCS Lancer-1"), so a first-substring-wins match picked
        whichever ship happened to be listed first.
        """
        from .maneuver_orders import enum_token
        text = enum_token(ref or "")     # quotes around a name / id tolerated
        if not text:
            return None, []
        low = text.lower()
        exact = [s for s in ships
                 if s.ship_id == text or str(getattr(s, "name", s.ship_id)).lower() == low]
        if exact:
            return exact[0], []
        bare = [s for s in ships
                if _bare_name(getattr(s, "name", s.ship_id)).lower() == _bare_name(text).lower()]
        if len(bare) == 1:
            return bare[0], []
        partial = [s for s in ships if low in str(getattr(s, "name", s.ship_id)).lower()]
        if len(partial) == 1:
            return partial[0], []
        return None, bare or partial

    def _torpedo_solution(self, simulation: Any, ship: Any, target: Any):
        """Flown torpedo fire solution (memoised per decision); None if n/a."""
        if target is None or not self.config.fleet_data or not self.config.has_torpedoes:
            return None
        from .fire_solutions import torpedo_solution
        if len(self._solution_cache) > 256:  # callers that never reset it per decision
            self._solution_cache.clear()
        try:
            return torpedo_solution(simulation, ship, target, self.config.fleet_data,
                                    cache=self._solution_cache)
        except Exception as e:  # noqa: BLE001 - advisory only, never fail a decision
            print(f"[CAPTAIN {self.config.name}] torpedo solution failed: {e}")
            return None

    @staticmethod
    def _salvo_check_text(sol: Any, ordered: int, capacity: Optional[int]) -> str:
        if sol is None:
            return ""
        if sol.verdict == "UNREACHABLE":
            text = f"{sol.summary()}. DEVIATE is the correct response - say why."
        elif sol.verdict == "ESCAPABLE":
            text = f"{sol.summary()}. Launch only if he is not evading; otherwise DEVIATE."
        elif sol.verdict in ("TOO CLOSE", "OVERKILL"):
            text = f"{sol.summary()}. DEVIATE (say why) unless the admiral knows better."
        else:
            text = sol.summary()
        if capacity is not None and ordered > capacity:
            text += f" You can launch only {capacity} before your next decision."
        return text

    def _cpa_under_burn(self, simulation: Any, ship: Any, enemies: List[Any],
                        direction: Any, throttle: float, burn_s: float,
                        horizon_s: float = 600.0,
                        evade: bool = False, continuous: bool = False) -> Optional[Tuple[float, float, str, float]]:
        """
        Closest approach to any enemy if this ship turns onto ``direction``,
        burns ``burn_s`` at ``throttle`` and then coasts (enemies coast).
        Returns (cpa_km, t_s, enemy name, relative speed km/s at the pass).
        ``evade``: the order carries the evade overlay, which under fire burns
        through the turn as well (range_control.turn_burn_segments) and swings
        the burn inside its cone afterwards (cos(cone) of the push on the line).
        A continuous heading spends the turn inside the order's time budget.
        """
        from ..physics import Vector3D
        try:
            accel = ship.kinematic_state.max_acceleration_ms2() * ship.get_effective_thrust_fraction()
        except (AttributeError, TypeError):
            return None
        d = direction.normalized() if direction.magnitude > 0 else direction
        turn_s = 0.0
        if hasattr(simulation, "_estimate_turn_time"):
            try:
                turn_s = simulation._estimate_turn_time(ship, ship.forward.angle_to(d), engines_on=True)
            except (AttributeError, TypeError, ValueError):
                turn_s = 0.0
        a = d * (accel * max(0.0, min(1.0, throttle)))
        turn_segs: List[Any] = []
        if (evade or continuous) and accel > 0 and hasattr(simulation, "_evade_burn_swing"):
            from .range_control import turn_burn_segments
            turn_s, turn_segs = turn_burn_segments(
                simulation, [ship], d, accel * max(0.0, min(1.0, throttle)))
            if evade:
                a = a * math.cos(simulation._evade_burn_swing(ship)[0])
        end_s = burn_s if continuous else turn_s + burn_s
        best = None
        dt = 1.0
        for e in enemies:
            p = ship.position - e.position
            v = ship.velocity - e.velocity
            t = 0.0
            while t < horizon_s:
                acc = a if turn_s <= t < end_s else Vector3D(0.0, 0.0, 0.0)
                for t0, t1, seg in turn_segs:
                    if t0 <= t < t1 and t < end_s:
                        acc = seg
                p = p + v * dt + acc * (0.5 * dt * dt)
                v = v + acc * dt
                t += dt
                rng = p.magnitude
                if best is None or rng < best[0]:
                    best = (rng, t, getattr(e, "name", e.ship_id), v.magnitude, e.ship_id)
                # Past the closest approach and opening after the burn: done.
                if t > end_s and p.dot(v) > 0:
                    break
        if best is None:
            return None
        return best[0] / 1000.0, best[1], ship_ref(best[2], best[4]), best[3] / 1000.0

    def _spec_motion(self, spec: Dict[str, Any], thr: float, target: Any, ship: Any,
                     enemies: List[Any], friendlies: List[Any],
                     interval: float) -> Optional[Tuple[str, Any, float, float]]:
        """
        The straight-line motion of an admiral's structured maneuver, for the
        ENGINE ORDER CHECK - (label, direction, throttle, burn s) - or None.

        Only what flies straight is modelled: a plain INTERCEPT (it never
        brakes) and a HEADING toward a point or ship. An INTERCEPT with a
        standoff or arrival speed, HOLD_RANGE and the rest brake or steer on
        their own, so a straight-burn closest approach would be a false MERGE.
        """
        from ..physics import Vector3D
        kind = str(spec.get("maneuver_type") or "").upper()
        if thr <= 0:
            return None
        if kind == "INTERCEPT":
            if spec.get("standoff_km") is not None or spec.get("arrival_closing_kps") is not None:
                return None
            aim = self._resolve_ship(spec["target"], enemies)[0] if spec.get("target") else None
            aim = aim or target
            if aim is None and self.primary_target_id:
                aim = next((e for e in enemies if e.ship_id == self.primary_target_id), None)
            if aim is None and enemies:
                aim = min(enemies, key=lambda e: (e.position - ship.position).magnitude)
            if aim is None:
                return None
            return (f"INTERCEPT@{thr * 100:.0f}% held for 2 checkpoints",
                    aim.position - ship.position, thr, 2 * interval)
        if kind == "HEADING":
            vec = None
            point = spec.get("toward_point")
            if isinstance(point, dict):
                vec = Vector3D(float(point.get("x", 0)) * 1000.0, float(point.get("y", 0)) * 1000.0,
                               float(point.get("z", 0)) * 1000.0) - ship.position
            elif spec.get("toward_ship"):
                other, _ = self._resolve_ship(spec["toward_ship"], list(enemies) + list(friendlies))
                vec = other.position - ship.position if other is not None else None
            if vec is not None and vec.magnitude > 0:
                return ("this heading for one checkpoint, then coasting", vec, thr, interval)
        return None

    @staticmethod
    def _enemy_mention(text: str, enemy: Any, own_side: List[Any]) -> Optional[re.Match]:
        """
        Where ``text`` names ``enemy``: by id, full name, or bare name - the
        bare name only when no ship of ours shares it and no other fleet's
        prefix stands in front of it ("Form up on TIS Lancer-2" is not about
        OCS Lancer-2; names repeat across fleets).
        """
        name = str(getattr(enemy, "name", enemy.ship_id))
        for candidate in (enemy.ship_id, name):
            m = re.search(r"(?<![\w-])" + re.escape(candidate) + r"(?![\w-])", text, re.IGNORECASE)
            if m:
                return m
        bare = _bare_name(name)
        ours = [str(getattr(s, "name", s.ship_id)) for s in own_side]
        if bare == name or any(_bare_name(n).lower() == bare.lower() for n in ours):
            return None
        # Our fleet prefixes ("TIS"), when they differ from the enemy's.
        foreign = {n[:-len(_bare_name(n))].strip().upper() for n in ours if _bare_name(n) != n}
        foreign.discard(name[:-len(bare)].strip().upper())
        for m in re.finditer(r"(?<![\w-])" + re.escape(bare) + r"(?![\w-])", text, re.IGNORECASE):
            prefix = re.search(r"(\w+)\s+$", text[max(0, m.start() - 8):m.start()])
            if prefix and prefix.group(1).upper() in foreign:
                continue
            return m
        return None

    def _order_check(self, order: Any, simulation: Any, ship: Any,
                     range_infos: List[Any]) -> Dict[str, Any]:
        """Engine-resolved lines for one order (see format_admiral_orders_for_captain)."""
        from ..physics import Vector3D
        from .range_control import MERGE_KM
        check: Dict[str, Any] = {}
        enemies = simulation.get_enemy_ships(ship.ship_id)
        friendlies = (simulation.get_friendly_ships(ship.ship_id)
                      if hasattr(simulation, "get_friendly_ships") else [])
        text = str(getattr(order, "order_text", "") or "")
        interval = float(getattr(simulation, "decision_interval", 30.0) or 30.0)

        target = None
        tname = getattr(order, "suggested_target", None) or getattr(order, "torpedo_target", None)
        if tname:
            target, candidates = self._resolve_ship(tname, enemies)
            if target is not None:
                rel = target.position - ship.position
                rng = rel.magnitude
                closing = -(rel.normalized()).dot(target.velocity - ship.velocity) / 1000.0 if rng else 0.0
                closing = 0.0 if abs(closing) < 0.005 else closing
                rate = (f"closing {closing:.2f} km/s" if closing >= 0
                        else f"OPENING {-closing:.2f} km/s")
                line = (f"{ship_ref(getattr(target, 'name', target.ship_id), target.ship_id)} - "
                        f"your sensors: {rng / 1000.0:.0f} km, {rate}")
                twin, _ = self._resolve_ship(_bare_name(str(tname)), list(friendlies) + [ship])
                if twin is not None and _bare_name(str(tname)) == _bare_name(getattr(twin, "name", "")):
                    line += (f" (the name also matches your own "
                             f"{ship_ref(getattr(twin, 'name', twin.ship_id), twin.ship_id)})")
                check["target"] = line
            elif candidates:
                check["target"] = (f"{tname} is ambiguous: " + ", ".join(
                    ship_ref(getattr(c, "name", c.ship_id), c.ship_id) for c in candidates[:4])
                    + " - name the id")
            else:
                check["target"] = f"{tname} - no such enemy on your sensors (destroyed or misnamed?)"

        salvo = getattr(order, "torpedo_salvo", None)
        if salvo and self.config.has_torpedoes:
            tgt = target
            if getattr(order, "torpedo_target", None):
                tgt, _ = self._resolve_ship(order.torpedo_target, enemies)
            if tgt is None and self.primary_target_id:
                tgt = next((e for e in enemies if e.ship_id == self.primary_target_id), None)
            if tgt is None and enemies:
                tgt = min(enemies, key=lambda e: (e.position - ship.position).magnitude)
            sol = self._torpedo_solution(simulation, ship, tgt)
            try:
                capacity = self._max_torpedo_salvo(ship.ship_id, simulation)
            except Exception:  # noqa: BLE001 - display only
                capacity = None
            check["salvo"] = self._salvo_check_text(sol, int(salvo), capacity)
            if getattr(order, "torpedo_profile", None):
                check["salvo"] += (f" Ordered launch profile: {order.torpedo_profile} "
                                   "(launch_torpedo uses it unless you name another).")

        # The prose and the structured order disagree on the burn (e.g. "fly
        # the fleet heading at 50%" under a structured MAINTAIN, which coasts).
        from .maneuver_orders import order_throttle_conflict
        conflict = order_throttle_conflict(order)
        if conflict:
            check["throttle"] = conflict

        # ENGINE ORDER CHECK: what the ordered motion does to the closest approach.
        motion = None
        heading = getattr(order, "heading", None)
        spec = getattr(order, "maneuver", None)
        thr = getattr(order, "applied_throttle", None)
        thr = getattr(order, "throttle", None) if thr is None else thr
        if isinstance(heading, dict):
            thr = 1.0 if thr is None else float(thr)
            vec = Vector3D(float(heading.get("x", 0)), float(heading.get("y", 0)),
                           float(heading.get("z", 0)))
            if vec.magnitude > 0 and thr > 0:
                motion = ("this heading for one checkpoint, then coasting", vec, thr, interval)
        elif isinstance(spec, dict):
            # A structured admiral maneuver (AdmiralOrder.maneuver), applied by
            # the runner: it, not the prose, is what the ship flies.
            if thr is None:
                thr = spec.get("throttle")
            motion = self._spec_motion(spec, 1.0 if thr is None else float(thr), target,
                                       ship, enemies, friendlies, interval)
        else:
            thr = _ordered_intercept(text)
            aim = target
            if aim is None and self.primary_target_id:
                aim = next((e for e in enemies if e.ship_id == self.primary_target_id), None)
            if aim is None and enemies:
                aim = min(enemies, key=lambda e: (e.position - ship.position).magnitude)
            if thr is not None and aim is not None and thr > 0:
                motion = (f"INTERCEPT@{thr * 100:.0f}% held for 2 checkpoints",
                          aim.position - ship.position, thr, 2 * interval)
        # A burn ordered to a dead drive cannot be flown (c beta_5 was ordered
        # five burns running on a 0 g drive and re-issued every one).
        try:
            dead = float(ship.get_effective_thrust_fraction()) <= 0.0
        except (AttributeError, TypeError, ValueError):
            dead = False
        if dead:
            kind = str((spec or {}).get("maneuver_type") or "").upper() if isinstance(spec, dict) else ""
            burns = (motion is not None and motion[2] > 0) or (
                isinstance(heading, dict) and (thr is None or float(thr) > 0)) or (
                kind not in ("", "PADLOCK", "MAINTAIN", "OVERLAY") and (thr is None or float(thr) > 0))
            if burns:
                check["engine"] = ("NOT FLYABLE: your drive is DEAD (0 g) - no burn happens; the "
                                   "ship coasts on its present velocity (RCS turns only)")
                motion = None
        if motion and enemies:
            label, vec, thr, burn = motion
            # A formation ("all ships") order holds the burn until the synced
            # start, so the hull comes round before it burns (range_control:
            # no evade clause on formation headings).
            evade = (isinstance(spec, dict) and bool(spec.get("evade"))
                     and not getattr(order, "formation", False))
            continuous = isinstance(spec, dict) and spec.get("burn_mode") == "continuous"
            res = self._cpa_under_burn(simulation, ship, enemies, vec, thr, burn,
                                       evade=evade, continuous=continuous)
            if res is not None:
                cpa_km, t_s, who, rel_kps = res
                if continuous:
                    label += ", burning through the turn"
                elif evade:
                    from .range_control import EVADE_NOTE_MIN_DEG
                    off = math.degrees(ship.forward.angle_to(vec.normalized()))
                    if off >= EVADE_NOTE_MIN_DEG:
                        turn = simulation._estimate_turn_time(ship, math.radians(off),
                                                              engines_on=True)
                        label += (f", with evade under fire the {turn:.0f} s turn burns too "
                                  f"({off:.0f}° off)")
                engine = (f"{label} -> closest approach {cpa_km:.1f} km to {who} in {t_s:.0f} s, "
                          f"passing at {rel_kps:.1f} km/s")
                if cpa_km < MERGE_KM:
                    engine += " = a MERGE (a pass at that distance)"
                    if any(getattr(i, "warning", None) for i in range_infos):
                        check["conflict"] = ("Your order and RANGE CONTROL conflict (merge): choose "
                                             "and explain - DEVIATE is allowed.")
                check["engine"] = engine
        elif (not check.get("engine") and isinstance(spec, dict) and not isinstance(heading, dict)
              and str(spec.get("maneuver_type") or "").upper() in ("PADLOCK", "MAINTAIN")):
            # The engine-off orders get the same check as a burn (audit C6:
            # PADLOCK was 73-95% of one model's orders and the only kind with
            # none): their closest approach is RANGE CONTROL's coast line.
            kind = str(spec.get("maneuver_type")).upper()
            coast = [i for i in range_infos if getattr(i, "cpa_t_s", 0.0) > 0.5]
            if range_infos:
                if coast:
                    near = min(coast, key=lambda i: i.cpa_km)
                    who = near.cpa_ship or (near.names[0] if near.names else near.label)
                    engine = (f"{kind} coasts (engine off) -> closest approach {near.cpa_km:.1f} km "
                              f"to {who} in {near.cpa_t_s:.0f} s")
                    if near.cpa_km < MERGE_KM:
                        engine += " = a MERGE (a pass at that distance)"
                        if any(getattr(i, "warning", None) for i in range_infos):
                            check["conflict"] = ("Your order and RANGE CONTROL conflict (merge): "
                                                 "choose and explain - DEVIATE is allowed.")
                else:
                    engine = f"{kind} coasts (engine off) -> range to every enemy group is not closing"
                check["engine"] = engine

        # Absolute positions quoted in the text: resolve to a direction from here.
        own_km = ship.position * (1.0 / 1000.0)
        points = []
        for x, y, z in _quoted_triples(text):
            p = Vector3D(x, y, z)
            if p.magnitude <= 2.0:
                continue  # a unit-ish direction, not a position
            off = p - own_km
            if off.magnitude <= 0:
                continue
            u = off.normalized()
            points.append(f"({p.x:.0f},{p.y:.0f},{p.z:.0f}) km is a POSITION: from you dir_to "
                          f"({u.x:+.2f},{u.y:+.2f},{u.z:+.2f}), {off.magnitude:.0f} km - "
                          f"set_heading takes that direction, not the position")
            if len(points) >= 2:
                break
        if points:
            check["points"] = points

        # Distances quoted for named enemies vs this ship's own sensors.
        numbers = []
        own_side = list(friendlies) + [ship]
        for e in enemies:
            m = self._enemy_mention(text, e, own_side)
            if not m:
                continue
            # The distance quoted right after the name, inside the same clause.
            snippet = re.split(r"[.;]\s", text[m.end():m.end() + 40], maxsplit=1)[0]
            km = _KM_RE.search(snippet)
            if not km:
                continue
            claimed = float(km.group(1))
            actual = (e.position - ship.position).magnitude / 1000.0
            if abs(claimed - actual) > max(NUMBER_CHECK_MIN_KM, NUMBER_CHECK_REL * actual):
                numbers.append(f"order quotes {claimed:.0f} km next to "
                               f"{ship_ref(getattr(e, 'name', e.ship_id), e.ship_id)}; "
                               f"your sensors: {actual:.0f} km from you")
            if len(numbers) >= 2:
                break
        if numbers:
            check["numbers"] = numbers
        return check

    def _format_orders(self, simulation: Any, ship: Any, tactical_status: Dict[str, Any],
                       range_infos: List[Any], tool_names: List[str]) -> str:
        """The ORDERS block: orders as fields, with ages and engine checks."""
        now = simulation.current_time
        delivered = getattr(self, "orders_delivered", bool(self.admiral_orders or self.fleet_directive))
        directive = self.fleet_directive if delivered else None
        previous_directive = self._last_directive_seen
        if directive:
            self._last_directive_seen = (directive, now)
            previous_directive = None
        orders = list(self.admiral_orders or [])
        previous_orders = self._last_orders_seen
        standing = [o for o in orders if not str(o.order_text).lstrip().startswith("[CLARIFICATION]")]
        if standing:
            self._last_orders_seen = (standing, now)
        checks = []
        for order in orders:
            try:
                checks.append(self._order_check(order, simulation, ship, range_infos))
            except Exception as e:  # noqa: BLE001 - checks are advisory
                print(f"[CAPTAIN {self.config.name}] order check failed: {e}")
                checks.append({})
        reply = "report_to_admiral" if "report_to_admiral" in tool_names else "respond_to_orders"
        text = format_admiral_orders_for_captain(
            orders, directive, now=now, checks=checks, reply_tool=reply,
            previous_directive=previous_directive,
            previous_orders=None if orders else previous_orders,
        )
        try:
            verdict = self._format_verdict(simulation)
        except Exception as e:  # noqa: BLE001 - advisory only
            print(f"[CAPTAIN {self.config.name}] verdict line failed: {e}")
            verdict = None
        if verdict:
            head, _, rest = text.partition("\n")
            text = f"{head}\n{verdict}" + (f"\n{rest}" if rest else "")
        return text

    def revert_last_decision(self) -> None:
        """
        Undo the bookkeeping of the most recent ``decide()`` call.

        The runner may call ``decide()`` several times for a single checkpoint
        (Admiral discussion, then a forced retry) and keep only one of the
        resulting command lists. Without this, one wall-clock checkpoint produced
        up to three history entries all stamped with the same simulation time -
        flooding the 5-entry window the captain is shown - and pushed
        ``decision_count`` (rendered as "DECISION POINT n") out of step with the
        actual checkpoint number.
        """
        if self.decision_history:
            self.decision_history.pop()
        if self.decision_count > 0:
            self.decision_count -= 1

    def get_last_decision_summary(self) -> str:
        """Get a human-readable summary of the last decision."""
        if not hasattr(self, 'last_tool_calls') or not self.last_tool_calls:
            return "No actions"

        actions = []
        had_discussion_or_response = False

        for tc in self.last_tool_calls:
            if tc.name == "set_maneuver":
                maneuver = tc.arguments.get("maneuver_type", "?")
                throttle = tc.arguments.get("throttle", 1.0)
                actions.append(f"{maneuver} @ {throttle*100:.0f}%")
            elif tc.name == "set_primary_target":
                target = tc.arguments.get("target_name", "?")
                actions.append(f"TARGET: {target}")
            elif tc.name == "set_heading":
                direction = tc.arguments.get("direction") or {}
                throttle = tc.arguments.get("throttle", 1.0)
                point = tc.arguments.get("toward_point")
                if tc.arguments.get("toward_ship"):
                    where = f"to ship {tc.arguments['toward_ship']}"
                elif isinstance(point, dict):
                    where = (f"to point ({point.get('x', 0)},{point.get('y', 0)},"
                             f"{point.get('z', 0)}) km")
                elif isinstance(direction, dict):
                    where = (f"({direction.get('x', 0):.1f},{direction.get('y', 0):.1f},"
                             f"{direction.get('z', 0):.1f})")
                else:
                    where = "(?)"
                actions.append(f"HEADING {where} @ {throttle*100:.0f}%")
            elif tc.name == "set_weapons_order":
                spinal = tc.arguments.get("spinal_mode")
                turret = tc.arguments.get("turret_mode")
                if spinal and turret:
                    actions.append(f"WEAPONS spinal:{spinal}, turret:{turret}")
                elif spinal:
                    actions.append(f"WEAPONS spinal:{spinal}")
                elif turret:
                    actions.append(f"WEAPONS turret:{turret}")
                else:
                    actions.append("WEAPONS all: FIRE_WHEN_OPTIMAL")
            elif tc.name == "launch_torpedo":
                actions.append("LAUNCH TORPEDO")
            elif tc.name == "set_radiators":
                cmd = radiator_command_from_args(tc.arguments)
                if cmd.get("mode") == "auto":
                    actions.append(f"AUTO radiators (extend at {cmd['auto_extend_pct']:.0f}%)")
                else:
                    actions.append("EXTEND radiators" if cmd["extend"] else "RETRACT radiators")
            elif tc.name == "send_message":
                msg = tc.arguments.get("message", "")[:30]
                recipient = tc.arguments.get("recipient", "ALL_ENEMIES")
                if recipient != "ALL_ENEMIES":
                    actions.append(f"MSG ({recipient}): \"{msg}...\"" if len(msg) >= 30 else f"MSG ({recipient}): \"{msg}\"")
                else:
                    actions.append(f"MSG: \"{msg}...\"" if len(msg) >= 30 else f"MSG: \"{msg}\"")
            elif tc.name == "log_note":
                note = tc.arguments.get("note", "")[:40]
                actions.append(f"LOG: \"{note}\"")
            elif tc.name == "surrender":
                actions.append("SURRENDER")
            elif tc.name == "propose_draw":
                actions.append("PROPOSE DRAW")
            elif tc.name == "retract_draw":
                actions.append("RETRACT DRAW")
            elif tc.name in ("respond_to_orders", "discuss_with_admiral"):
                had_discussion_or_response = True

        if actions:
            return ", ".join(actions)
        elif had_discussion_or_response:
            return "(maintaining current orders)"
        else:
            return "No actions"

    def _launch_outcomes(self, simulation: Any) -> Dict[str, Dict[str, Any]]:
        """
        torpedo_id -> {t, target_id, outcome, gj} for every round THIS ship
        launched, from the simulation's own event log (impact > PD-destroyed
        > blinded > fuel out > retargeted > in flight).
        """
        ship_id = getattr(self, "ship_id", None)
        events = getattr(simulation, "events", None) if simulation is not None else None
        if not ship_id or not events:
            return {}
        rank = {"in flight": 0, "retargeted": 1, "fuel out": 2, "blinded": 3,
                "destroyed by PD": 4, "destroyed by blast": 4, "hit": 5}
        out: Dict[str, Dict[str, Any]] = {}
        for ev in events:
            kind = getattr(getattr(ev, "event_type", None), "name", "")
            data = getattr(ev, "data", None) or {}
            tid = data.get("torpedo_id")
            if not tid:
                continue
            if kind == "TORPEDO_LAUNCHED" and ev.ship_id == ship_id:
                out[tid] = {"t": ev.timestamp, "target_id": ev.target_id,
                            "launch_target_id": ev.target_id,
                            "outcome": "in flight", "gj": 0.0, "retask": None}
                continue
            rec = out.get(tid)
            if rec is None:
                continue
            outcome = {"TORPEDO_IMPACT": "hit", "PD_TORPEDO_DESTROYED": "destroyed by PD",
                       # a reactor blast caught it (src/battle_damage.py)
                       "TORPEDO_INTERCEPTED": "destroyed by blast",
                       "PD_TORPEDO_DISABLED": "blinded", "TORPEDO_FUEL_EXHAUSTED": "fuel out",
                       "TORPEDO_RETARGETED": "retargeted"}.get(kind)
            if outcome is None:
                continue
            if outcome == "hit":
                rec["gj"] = float(data.get("total_damage_gj", 0.0) or 0.0)
            if outcome == "retargeted":
                rec["target_id"] = data.get("new_target_id", rec["target_id"])
                # datalink reassignment: where and why (absent: pre-link rule)
                rec["retask"] = {"target_lost": "target lost",
                                 "target_surrendered": "target surrendered",
                                 "datalink_surplus": "surplus"}.get(data.get("reason"),
                                                                     "target lost")
            if rank[outcome] > rank[rec["outcome"]]:
                rec["outcome"] = outcome
        return out

    @staticmethod
    def _history_part(name: str, args: Dict[str, Any], resolve) -> Optional[str]:
        """Compact text for one executed tool call (None: shown elsewhere)."""
        args = args or {}
        if name == "set_maneuver":
            return maneuver_label(args.get("maneuver_type", "?"), args.get("throttle", 1.0))
        if name == "set_heading":
            thr = args.get("throttle", 1.0)
            try:
                thr = float(thr)
            except (TypeError, ValueError):
                thr = 1.0
            d = args.get("direction")
            if isinstance(d, dict):
                where = (f"({float(d.get('x', 0)):+.2f},{float(d.get('y', 0)):+.2f},"
                         f"{float(d.get('z', 0)):+.2f})")
            elif isinstance(args.get("toward_point"), dict):
                p = args["toward_point"]
                where = (f"toward point ({float(p.get('x', 0)):+.0f},{float(p.get('y', 0)):+.0f},"
                         f"{float(p.get('z', 0)):+.0f}) km")
            elif args.get("toward_ship"):
                where = f"toward {resolve(args['toward_ship'])}"
            else:
                where = "?"
            return f"HEADING {where}@{thr * 100:.0f}%"
        if name == "set_weapons_order":
            modes = [f"{k[:-5]} {v}" for k, v in args.items() if k.endswith("_mode") and v]
            return "guns " + (", ".join(modes) if modes else "FIRE_WHEN_OPTIMAL")
        if name == "set_primary_target":
            return f"tgt {resolve(args.get('target_id') or args.get('target_name', '?'))}"
        if name == "set_radiators":
            cmd = radiator_command_from_args(args)
            return "radiators " + ("auto" if cmd.get("mode") == "auto"
                                   else "extend" if cmd["extend"] else "retract")
        if name in ("respond_to_orders", "report_to_admiral"):
            kind = args.get("response_type") or args.get("status") or "ACK"
            kind = "ACK" if str(kind).upper().startswith("ACK") else str(kind).upper()
            reason = args.get("deviation_reason") or args.get("reason") or ""
            reason = " ".join(str(reason).split())
            return f"report {kind}" + (f": {reason[:60]}{'...' if len(reason) > 60 else ''}"
                                       if reason and kind != "ACK" else "")
        if name in ("send_message", "fleet_signal"):
            return "signal fleet" if name == "fleet_signal" else \
                f"msg {str(args.get('recipient', 'ALL_ENEMIES')).lower()}"
        if name == "log_note":
            return "log"
        if name == "discuss_with_admiral":
            return "asked admiral"
        if name in ("surrender", "propose_draw", "retract_draw"):
            return name.upper()
        if name == "launch_torpedo":
            return None  # rendered from the launch events, with outcomes
        return name

    def _format_decision_history(self, last_n: int = 5, simulation: Any = None) -> str:
        """
        Recent decisions as issued, newest last, with what the launches did.

        Every executed tool appears (torpedo launches, headings, targets,
        reports); the old renderer knew maneuvers and spinal/turret orders
        only, so a torpedo boat's history read "none" on the turn it fired.
        """
        if not self.decision_history:
            return ""
        names: Dict[str, str] = {}
        ships = getattr(simulation, "ships", None) if simulation is not None else None
        by_name = ({str(getattr(s, "name", sid)).lower(): sid for sid, s in ships.items()}
                   if isinstance(ships, dict) else {})

        def resolve(ref: Any) -> str:
            ref = str(ref)
            if ref not in names:
                sid = ref if isinstance(ships, dict) and ref in ships else by_name.get(ref.lower())
                ship = ships.get(sid) if sid else None
                names[ref] = ship_ref(getattr(ship, "name", sid), sid) if ship is not None else ref
            return names[ref]

        outcomes = self._launch_outcomes(simulation)
        interval = float(getattr(simulation, "decision_interval", 30.0) or 30.0) \
            if simulation is not None else 30.0
        lines = ["YOUR RECENT DECISIONS (newest last):"]
        for d in self.decision_history[-last_n:]:
            t = d["time"]
            if d.get("lost"):
                kept = (f"engine renewed {d['renewed']}" if d.get("renewed")
                        else f"{d['kept']} kept flying" if d.get("kept")
                        else "the ship coasted")
                lines.append(f"  T+{t:.0f} LOST ({d['lost']}) - {kept}")
                continue
            parts = []
            requested = 0
            for tc in d["tool_calls"]:
                if tc["name"] == "launch_torpedo":
                    try:
                        requested += int(tc["args"].get("count", 1))
                    except (TypeError, ValueError):
                        requested += 1
                part = self._history_part(tc["name"], tc["args"], resolve)
                if part:
                    parts.append(part)
            launched = [r for r in outcomes.values() if t - 1e-6 <= r["t"] < t + interval - 1e-6]
            if launched:
                by_target: Dict[str, List[Dict[str, Any]]] = {}
                for r in launched:
                    by_target.setdefault(r["target_id"], []).append(r)
                for target_id, rounds in by_target.items():
                    retasked = [r for r in rounds if r.get("retask")
                                and r.get("launch_target_id") != target_id]
                    if retasked:
                        froms = {}
                        for r in retasked:
                            k = (r["launch_target_id"], r["retask"])
                            froms[k] = froms.get(k, 0) + 1
                        parts.append("datalink re-tasked " + ", ".join(
                            f"{n} from {resolve(src)} ({why})"
                            for (src, why), n in sorted(froms.items())))
                    hits = [r for r in rounds if r["outcome"] == "hit"]
                    tally = []
                    if hits:
                        tally.append(f"{len(hits)} hit {sum(r['gj'] for r in hits):.0f} GJ")
                    for outcome in ("destroyed by PD", "destroyed by blast", "blinded",
                                    "fuel out", "retargeted", "in flight"):
                        n = sum(1 for r in rounds if r["outcome"] == outcome)
                        if n:
                            tally.append(f"{n} {outcome}")
                    parts.append(f"torp x{len(rounds)} -> {resolve(target_id)}: {', '.join(tally)}")
            elif requested:
                parts.append(f"torp x{requested} requested - none left the tube")
            text = " | ".join(parts) if parts else "none"
            if d.get("followups"):
                text += f" (after {d['followups']} follow-up{'s' if d['followups'] > 1 else ''})"
            if d.get("acted") is False:
                text += (" - no commands of yours: your Admiral's maneuver order flew"
                         if d.get("order_flew") else " - NO COMMANDS: the ship coasted")
            lines.append(f"  T+{t:.0f} {text}")
        return "\n".join(lines)

    def _format_message_history(self, last_n: int = 6, before: Optional[float] = None) -> str:
        """
        Earlier traffic, labelled by side. Messages that arrived THIS
        checkpoint (received_at == before) are in FLEET NET / ENEMY
        TRANSMISSIONS already and are not repeated here.
        """
        msgs = [m for m in self.message_history
                if before is None or m.get("received_at") is None or m["received_at"] < before]
        if not msgs:
            return ""
        lines = ["COMMUNICATION LOG (earlier checkpoints):"]
        for msg in msgs[-last_n:]:
            text = msg["text"]
            # Truncate long messages
            if len(text) > 100:
                text = text[:100] + "..."
            if msg["sender"] == "self":
                who = "You"
            elif msg.get("side") == "friendly":
                who = f"{msg.get('from') or 'friendly'} (friendly)"
            else:
                who = f"ENEMY {msg.get('from') or ''}".rstrip()
            lines.append(f"  T+{msg['time']:.0f}s [{who}]: \"{text}\"")
        return "\n".join(lines)

    def _format_battle_summary(self, distance_km: float) -> str:
        """Format battle progression summary."""
        if self.initial_distance_km is None:
            return ""

        line = (f"BATTLE PROGRESSION: started {self.initial_distance_km:.0f} km apart, closest "
                f"approach so far {self.min_distance_km:.0f} km")
        if self.passes_count > 0:
            line += f", {self.passes_count} close pass{'es' if self.passes_count > 1 else ''} (<100 km)"
        return line

    def _update_battle_tracking(self, distance_km: float) -> None:
        """Update battle state tracking for history context."""
        # Track initial distance
        if self.initial_distance_km is None:
            self.initial_distance_km = distance_km

        # Track min/max distance
        self.min_distance_km = min(self.min_distance_km, distance_km)
        self.max_distance_km = max(self.max_distance_km, distance_km)

        # Detect close passes (crossed under 100km threshold)
        if self.last_distance_km > 100 and distance_km <= 100:
            self.passes_count += 1

        self.last_distance_km = distance_km

    def record_shot(
        self,
        weapon: str,
        distance_km: float,
        rel_velocity_kps: float,
        result: str,
        damage_gj: float = 0.0
    ) -> None:
        """Record a shot fired by this captain for learning."""
        self.shot_history.append({
            "weapon": weapon,
            "distance_km": distance_km,
            "rel_velocity_kps": rel_velocity_kps,
            "result": result,  # "HIT" or "MISS"
            "damage_gj": damage_gj,
        })

    def record_hit_received(
        self,
        time: float,
        weapon: str,
        location: str,
        damage_cm: float,
        remaining_cm: float,
        source_ship: str,
    ) -> None:
        """Record a hit received by this ship."""
        self.recent_hits.append({
            "time": time,
            "weapon": weapon,
            "location": location,
            "damage_cm": damage_cm,
            "remaining_cm": remaining_cm,
            "source": source_ship,
        })

    def clear_recent_hits(self) -> None:
        """Clear recent hits at start of each checkpoint."""
        self.recent_hits = []

    def _build_tools(self) -> List[Dict[str, Any]]:
        """
        Tool surface matched to this ship's actual armament.

        Falls back to the generic set when fleet data is unavailable (test
        doubles, legacy callers).
        """
        if self.config.fleet_data and self.config.ship_type:
            return get_captain_tools_for_ship(
                self.config.ship_type,
                self.config.fleet_data,
                has_torpedoes=self.config.has_torpedoes,
                decision_interval_s=getattr(self, "_decision_interval_s", 30.0),
            )
        return get_captain_tools(has_torpedoes=self.config.has_torpedoes)

    def _max_torpedo_salvo(self, ship_id: str, simulation: Any) -> int:
        """
        How many torpedoes can physically be launched before the next decision.

        Bounded by the reload interval over the decision window and by rounds
        remaining in the magazine.
        """
        if hasattr(simulation, "torpedo_launch_capacity"):
            capacity = simulation.torpedo_launch_capacity(ship_id)
            if isinstance(capacity, int):
                return capacity
        # Tolerate simulation doubles that do not implement get_ship: fall back to
        # the reload-derived ceiling rather than refusing to launch.
        ship = None
        if simulation is not None and hasattr(simulation, "get_ship"):
            try:
                ship = simulation.get_ship(ship_id)
            except Exception:
                ship = None
        launcher = getattr(ship, "torpedo_launcher", None) if ship else None
        if launcher is None:
            interval = getattr(simulation, "decision_interval", 30.0) or 30.0
            return max(1, int(interval // 12.0))

        interval = getattr(simulation, "decision_interval", 30.0) or 30.0
        cooldown = getattr(launcher, "cooldown_seconds", 12.0) or 12.0
        # Scale with the number of launchers the hull mounts. ShipCombatState
        # currently exposes a single `torpedo_launcher`, so this is 1 today - but
        # the ceiling is derived rather than hardcoded so multi-launcher hulls
        # get their full salvo automatically once the model supports them.
        launcher_count = getattr(ship, "torpedo_launcher_count", None) or 1
        by_cooldown = max(1, int(interval // cooldown)) * int(launcher_count)
        by_magazine = getattr(launcher, "current_magazine", None)
        if by_magazine is None:
            return by_cooldown
        return max(0, min(by_cooldown, int(by_magazine)))

    def _record_tool_error(self, message: str) -> None:
        """
        Record a rejected/ignored tool call so the model can be told about it.

        Errors used to go to stdout only, which the model never sees; the same
        invalid call would then be reissued at every checkpoint for the rest of
        the battle.
        """
        print(f"[CAPTAIN {self.name}] {message}")
        self.pending_tool_errors.append(message)

    def _record_tool_note(self, message: str) -> None:
        """
        An EXECUTED call's answer worth seeing next turn (a launch warning, an
        ignored parameter). Its own channel, replayed as "ENGINE NOTES ON YOUR
        LAST ORDERS (accepted ...)": on the tool-error channel it would sit
        under "REJECTED, reissue correctly" and invite a second launch.
        """
        print(f"[CAPTAIN {self.name}] note: {message}")
        self.pending_tool_notes.append(message)

    def _throttle_arg(self, args: Dict[str, Any], tool: str) -> Any:
        """
        The throttle of a set_maneuver / set_heading call. A number passes
        through unchanged (bit-identical maneuvers); a string ("0.5", "50%")
        is parsed; an unreadable one flies the tool's default 1.0 and the
        error names the field - it never discards the call.
        """
        value = args.get("throttle", 1.0)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value
        if value is None:
            return 1.0
        from .maneuver_orders import enum_token
        text = enum_token(value)
        try:
            number = float(text.rstrip("%").strip())
            if text.endswith("%") or number > 1.0:
                number /= 100.0
            if not math.isfinite(number):
                raise ValueError(text)
            return max(0.0, min(1.0, number))
        except (TypeError, ValueError):
            self._record_tool_error(f"{tool}: throttle {value!r} is not a number 0-1 - flown at "
                                    "the default 1.0 (full); reissue with a number")
            return 1.0

    def _without_bad_evade(self, args: Dict[str, Any], tool: str, what: str) -> Dict[str, Any]:
        """``args`` minus an unreadable ``evade`` (with a tool error naming it):
        the rest of the call is applied, without the overlay."""
        from .maneuver_orders import ManeuverArgError, parse_evade
        if args.get("evade") in (None, ""):
            return args
        try:
            parse_evade(args.get("evade"))
            return args
        except ManeuverArgError as e:
            self._record_tool_error(f"{tool}: {e} - the {what} WAS applied, without evasion; "
                                    "reissue evade as full or dodge to add it")
            return {k: v for k, v in args.items() if k != "evade"}

    def _torpedo_feasible(self, simulation: Any, ship_id: str, target_id: str,
                          count: int, args: Dict[str, Any]) -> bool:
        """
        Launch feasibility from a flown shadow round (see fire_solutions).

        Refused: UNREACHABLE while the target is opening (it misses even if he
        holds course) - unless override_check=true. Accepted with a warning
        note: UNREACHABLE while closing (rare), ESCAPABLE, TOO CLOSE, OVERKILL,
        and a lone round trickled into point defense that blinds it.
        """
        get_ship = getattr(simulation, "get_ship", None)
        if get_ship is None:
            return True
        ship, target = get_ship(ship_id), get_ship(target_id)
        if ship is None or target is None:
            return True
        sol = self._torpedo_solution(simulation, ship, target)
        if sol is None:
            return True
        ref = ship_ref(getattr(target, 'name', target_id), target_id)
        from .maneuver_orders import enum_token
        override = enum_token(args.get("override_check", "")).lower() in ("true", "1", "yes")
        if sol.verdict == "UNREACHABLE" and sol.closing_kps < 0 and not override:
            self._record_tool_error(
                f"launch_torpedo x{count} -> {ref}: REFUSED, {sol.summary()}. "
                f"Pass override_check=true to launch anyway.")
            return False
        if sol.verdict != "REACHABLE":
            self._record_tool_note(f"launch_torpedo x{count} -> {ref} launched: {sol.summary()}")
        elif count + sol.friendly_inbound < sol.salvo_to_saturate:
            self._record_tool_note(
                f"launch_torpedo x{count} -> {ref} launched: TRICKLE - {sol.pd_cover} PD turrets "
                f"cover him; rounds arriving alone get blinded (salvo >= "
                f"{sol.salvo_to_saturate} together needed, {sol.friendly_inbound} already inbound)")
        return True

    def _format_tool_errors(self) -> str:
        """Format last turn's rejected tool calls (and launch warnings) for the next prompt."""
        lines = []
        if self.last_tool_errors:
            lines.append("ERRORS FROM YOUR LAST ORDERS (these calls were REJECTED, reissue correctly):")
            lines.extend(f"  - {err}" for err in self.last_tool_errors[-5:])
        notes = getattr(self, "last_tool_notes", None) or []
        if notes:
            lines.append("ENGINE NOTES ON YOUR LAST ORDERS (accepted, but check these):")
            lines.extend(f"  - {note}" for note in notes[-4:])
        return "\n".join(lines)

    # Keep the echoed log small: it rides in the volatile user turn every
    # checkpoint, so a runaway log would tax every remaining call of the battle.
    MAX_LOG_ENTRIES = 3
    MAX_LOG_NOTE_CHARS = 300

    def _format_captain_log(self) -> str:
        """Render the captain's own notes back into the next turn."""
        if not self.captain_log:
            return ""
        lines = ["YOUR CAPTAIN'S LOG (your notes - execute or supersede them):"]
        for entry in self.captain_log[-self.MAX_LOG_ENTRIES:]:
            lines.append(f"  T+{entry['time']:.0f}s: {entry['note']}")
        return "\n".join(lines)

    def _format_torpedo_section(
        self,
        ship_status: Dict[str, Any],
        tactical_status: Dict[str, Any],
    ) -> str:
        """
        Render this ship's own torpedo magazine.

        Inbound threats are rendered once, in the turn state, by
        prompts.format_torpedo_threats - this section used to duplicate them.
        Returns "" for hulls without launchers so gun ships carry no dead text.
        """
        remaining = ship_status.get("torpedoes_remaining")
        if remaining is None:
            return ""
        capacity = ship_status.get("torpedo_capacity")
        cap_txt = f"/{capacity}" if capacity else ""
        return f"YOUR TORPEDOES REMAINING: {remaining}{cap_txt}"

    def set_primary_target(self, target_id: Optional[str]) -> None:
        """Set the primary target for this captain."""
        self.primary_target_id = target_id

    def update_targeting_me(self, ship_ids: List[str]) -> None:
        """Update list of ships that have us as their primary target."""
        self.targeting_me = ship_ids

    def get_primary_target_id(self) -> Optional[str]:
        """Get current primary target ID."""
        return self.primary_target_id

    def _format_shot_history(self, last_n: int = 10) -> str:
        """Format recent shot history for prompt."""
        if not self.shot_history:
            return ""

        recent = self.shot_history[-last_n:]

        # Calculate stats by range bracket
        hits_by_range = {"<100km": [0, 0], "100-300km": [0, 0], ">300km": [0, 0]}
        for shot in self.shot_history:
            d = shot["distance_km"]
            if d < 100:
                bracket = "<100km"
            elif d < 300:
                bracket = "100-300km"
            else:
                bracket = ">300km"
            hits_by_range[bracket][1] += 1  # total
            if shot["result"] == "HIT":
                hits_by_range[bracket][0] += 1  # hits

        lines = ["YOUR SHOTS FIRED (at enemy):"]

        # Stats by range
        for bracket, (hits, total) in hits_by_range.items():
            if total > 0:
                pct = (hits / total) * 100
                lines.append(f"  {bracket}: {hits}/{total} hits ({pct:.0f}%)")

        # Recent shots detail
        lines.append("  Recent:")
        for shot in recent[-5:]:  # Last 5 only for detail
            result_str = f"HIT enemy {shot['damage_gj']:.1f}GJ" if shot["result"] == "HIT" else "MISS"
            # rel_velocity_kps follows the repo-wide convention -r_hat . v_rel,
            # i.e. POSITIVE means closing (see battle_runner._record_captain_shot).
            # This comparison used to be inverted, so every shot the captain was
            # shown had its geometry described backwards.
            closing = "closing" if shot["rel_velocity_kps"] > 0 else "separating"
            lines.append(
                f"    You fired {shot['weapon']}: {shot['distance_km']:.0f}km, "
                f"{abs(shot['rel_velocity_kps']):.1f}km/s {closing} -> {result_str}"
            )

        return "\n".join(lines)

    def _format_recent_hits(self) -> str:
        """Format recent hits received for the prompt."""
        if not self.recent_hits:
            return ""

        lines = ["DAMAGE TAKEN (last 30s):"]
        for hit in self.recent_hits[-5:]:  # Last 5 hits
            time = hit["time"]
            weapon = hit["weapon"].capitalize()
            location = hit["location"].upper()
            damage = hit["damage_cm"]
            remaining = hit["remaining_cm"]
            source = hit.get("source", "Unknown")
            lines.append(
                f"  T+{time:.0f}s: {weapon} from {source} → {location} armor "
                f"(-{damage:.1f} cm, {remaining:.1f} cm remaining)"
            )

        return "\n".join(lines)

    def _record_sent_message(self, message: str, time: float) -> None:
        """Record a message sent by this captain."""
        self.message_history.append({
            "sender": "self",
            "time": time,
            "text": message,
        })

    def _record_received_message(self, message: str, time: float,
                                 sender: Optional[str] = None, side: str = "enemy",
                                 received_at: Optional[float] = None) -> None:
        """Record a received message with the sender's side (friendly/enemy)."""
        self.message_history.append({
            "sender": "enemy" if side != "friendly" else "friendly",
            "side": side,
            "from": sender,
            "time": time,
            "received_at": received_at,
            "text": message,
        })


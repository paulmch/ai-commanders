"""
LLM Battle Runner - Orchestrates battles between LLM-controlled captains.

Handles simulation setup, checkpoint timing, and victory evaluation.
Supports both legacy 1v1 battles and multi-ship fleet battles with Admirals.
Also supports MCP-controlled fleets for external control (e.g., Claude Code).
"""

import asyncio
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from types import SimpleNamespace
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path

from .client import CaptainClient
from .captain import LLMCaptain, LLMCaptainConfig
from .communication import (
    CHANNEL_CAPTAIN_TO_ADMIRAL, CHANNEL_ENEMY, ROLE_ADMIRAL, ROLE_CAPTAIN, ROLE_MCP,
    CommunicationChannel, FleetCommunicationChannel, MessageType, admiral_id,
)
from .victory import VictoryEvaluator, BattleOutcome
from .prompts import CaptainPersonality
from .battle_recorder import BattleRecorder, EventType, create_battle_filename
from .fleet_config import (BattleFleetConfig, FleetDefinition, ShipConfig, AdmiralConfig, MCPConfig,
                           validate_battle_options, validate_fleet_config)
from .admiral import LLMAdmiral, AdmiralOrder
from .mcp_controller import MCPController, MCPControllerConfig, apply_mcp_commands_to_simulation
from .mcp_chat import AdmiralChat

from .runner_comms import _RunnerCommsMixin
from .runner_recording import _RunnerRecordingMixin

from .runner_types import (
    _thermal_trace_fields,
    SHIP_CLASS_VALUES,
    DISARMED_SHIP_SCORE_FACTOR,
    ADRIFT_SHIP_SCORE_FACTOR,
    surviving_ship_score_factor,
    ship_class_value,
    BattleConfig,
    BattleResult,
)

class LLMBattleRunner(_RunnerCommsMixin, _RunnerRecordingMixin):
    """
    Orchestrates a battle between two LLM-controlled ships.

    Flow:
    1. Setup simulation with two ships
    2. Run simulation for decision_interval seconds
    3. Pause, deliver messages, query LLMs for decisions
    4. Apply commands, resume simulation
    5. Repeat until victory condition or checkpoint limit
    """

    def __init__(
        self,
        config: BattleConfig,
        alpha_config: LLMCaptainConfig,
        beta_config: LLMCaptainConfig,
        client: CaptainClient,
        fleet_config: Optional[BattleFleetConfig] = None,
    ):
        self.config = config
        self.alpha_config = alpha_config
        self.beta_config = beta_config
        self.client = client
        self.fleet_config = fleet_config

        self.simulation = None
        self.alpha_captain: Optional[LLMCaptain] = None
        self.beta_captain: Optional[LLMCaptain] = None
        self.communication: Optional[CommunicationChannel] = None
        self.fleet_communication: Optional[FleetCommunicationChannel] = None
        self.evaluator = VictoryEvaluator()
        self.recorder: Optional[BattleRecorder] = None

        self.checkpoint_count = 0
        self._intervals_flown = 1       # decision intervals the last checkpoint's orders flew
        self.decision_log: List[Dict[str, Any]] = []
        self.recording_file: Optional[str] = None

        # Track whether draw notifications have been sent (to avoid duplicates)
        self._alpha_draw_notified = False
        self._beta_draw_notified = False

        # Fleet mode: multiple ships and optional admirals
        self.is_fleet_mode = fleet_config is not None
        self.alpha_ships: Dict[str, Any] = {}  # ship_id -> ShipCombatState
        self.beta_ships: Dict[str, Any] = {}
        self.alpha_captains: Dict[str, LLMCaptain] = {}  # ship_id -> LLMCaptain
        self.beta_captains: Dict[str, LLMCaptain] = {}
        self.alpha_admiral: Optional[LLMAdmiral] = None
        self.beta_admiral: Optional[LLMAdmiral] = None

        # MCP controllers (replaces admirals when MCP-controlled)
        self.alpha_mcp: Optional[MCPController] = None
        self.beta_mcp: Optional[MCPController] = None

        # Shared chat for MCP inter-admiral communication
        self.mcp_chat: Optional[AdmiralChat] = None

        # Pre-checkpoint snapshot time offset for Admirals (seconds before checkpoint)
        self.admiral_pre_snapshot_offset = 15.0

        # Admiral vision (docs/admiral_vision.md): rolling trail/event history
        # plus rendered-checkpoint output dir. Only allocated when at least
        # one admiral has vision enabled on a vision-capable model.
        self._admiral_view = None
        self._admiral_view_dir: Optional[Path] = None

        # Fleet comms bookkeeping (see the "Fleet comms" section below).
        self._datalink = None                       # fleet_comms.EngineDatalink
        self._filed_reports: Dict[str, List[Dict[str, Any]]] = {}   # faction -> filed at N
        self._admiral_signals: Dict[str, List[Dict[str, Any]]] = {}  # ship -> to=ADMIRAL signals
        self._admiral_deliveries: Dict[str, List[str]] = {}  # faction -> msg ids due at its admiral
        self._admiral_inbox_cp: Dict[str, int] = {}  # faction -> checkpoint its inbox was handed over
        self._mcp_chat_cursor = 0
        self.approach_result = None
        self.objective_tracker = None

    def _seed_rng(self) -> None:
        """
        Seed the RNG used by combat resolution, if a seed was configured.

        Combat resolution in src/simulation.py draws from the module-level
        `random` generator, so an unseeded battle is not reproducible even with
        an identical decision script. Seeding here (before any ship is created)
        makes the whole run replayable.
        """
        if self.config.seed is None:
            return
        import random

        random.seed(self.config.seed)
        if self.config.verbose:
            print(f"[SEED] RNG seeded with {self.config.seed}")

    def setup_battle(self, fleet_data: Dict[str, Any]) -> None:
        """
        Initialize simulation and captains.

        Args:
            fleet_data: Ship specifications from fleet_ships.json
        """
        from ..simulation import CombatSimulation
        from ..physics import Vector3D

        self._seed_rng()

        # Create simulation
        # config.seed must reach the SIMULATION's rng. _seed_rng() seeds the
        # module-level `random`, but combat resolution was migrated to
        # self.rng = random.Random(seed) and the runner was never updated - so a
        # "seeded" battle still rolled hits from an unseeded generator and was
        # not reproducible.
        self.simulation = CombatSimulation(
            time_step=1.0,
            decision_interval=self.config.decision_interval_s,
            seed=self.config.seed,
        )

        # Calculate positions
        half_dist = self.config.initial_distance_km * 1000 / 2  # meters
        offset = self.config.initial_offset_km * 1000  # meters

        # Create alpha ship (left side, facing right)
        alpha_ship = self._create_ship(
            ship_id="alpha",
            faction="alpha",
            ship_type=self.config.alpha_ship_type,
            fleet_data=fleet_data,
            position=Vector3D(-half_dist, 0, 0),
            velocity=Vector3D(0, 0, 0),
            forward=Vector3D(1, 0, 0),
        )
        # Display name, as setup_fleet_battle sets it: prompts label every
        # other ship by ship.name, so without it the duel enemy was a bare "beta".
        alpha_ship.name = self.alpha_config.ship_name
        self.simulation.add_ship(alpha_ship)

        # Create beta ship (right side, facing left)
        beta_ship = self._create_ship(
            ship_id="beta",
            faction="beta",
            ship_type=self.config.beta_ship_type,
            fleet_data=fleet_data,
            position=Vector3D(half_dist, offset, 0),
            velocity=Vector3D(0, 0, 0),
            forward=Vector3D(-1, 0, 0),
        )
        beta_ship.name = self.beta_config.ship_name
        self.simulation.add_ship(beta_ship)

        # Store fleet_data on the runner
        self.fleet_data = fleet_data

        # Store ship types and fleet_data on captain configs before creating captains
        self.alpha_config.ship_type = self.config.alpha_ship_type
        self.beta_config.ship_type = self.config.beta_ship_type
        self.alpha_config.fleet_data = fleet_data
        self.beta_config.fleet_data = fleet_data

        # Create captains
        self.alpha_captain = self._make_captain(self.alpha_config, "alpha")
        self.beta_captain = self._make_captain(self.beta_config, "beta")

        # Create communication channel
        self.communication = CommunicationChannel(
            alpha_name=self.alpha_config.name,
            alpha_ship=self.alpha_config.ship_name,
            beta_name=self.beta_config.name,
            beta_ship=self.beta_config.ship_name,
        )

        # Disable auto decision callback - we'll call manually
        self.simulation._decision_callback = None

        # Initialize battle recorder
        if self.config.record_battle:
            self.recorder = BattleRecorder()
            self.recorder.start_recording(
                battle_config=self.config,
                alpha_config=self.alpha_config,
                beta_config=self.beta_config,
                alpha_ship=alpha_ship,
                beta_ship=beta_ship,
            )
            self.recorder.recording.first_checkpoint_s = self.FIRST_CHECKPOINT_S
            if self.approach_result is not None:
                self.recorder.recording.provenance["approach_phase"] = self.approach_result.to_dict()

        # Register the event callback unconditionally: it also feeds captain
        # combat feedback (shots fired, damage taken), which must not depend on
        # whether the battle happens to be recorded.
        self._install_call_policy()
        from .replay_audit import attach_audit
        attach_audit(self)
        self.simulation.add_event_callback(self._handle_simulation_event)

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"LLM BATTLE: {self.alpha_config.ship_name} vs {self.beta_config.ship_name}")
            print(f"{'='*60}")
            print(f"Distance: {self.config.initial_distance_km} km")
            print(f"Alpha: {self.alpha_config.name}")
            print(f"Beta: {self.beta_config.name}")
            print(f"{'='*60}\n")

    def _create_ship(
        self,
        ship_id: str,
        faction: str,
        ship_type: str,
        fleet_data: Dict[str, Any],
        position: Any,
        velocity: Any,
        forward: Any,
    ) -> Any:
        """Create a ship from fleet data."""
        from ..simulation import create_ship_from_fleet_data

        return create_ship_from_fleet_data(
            ship_id=ship_id,
            ship_type=ship_type,
            faction=faction,
            fleet_data=fleet_data,
            position=position,
            velocity=velocity,
            forward=forward,
        )

    def _notebook_text_for(self, model: str, role: str) -> Optional[str]:
        """
        This model's accepted commander-notebook lessons, if the battle opted in.

        Returns None (no prompt change at all) unless the fleet config sets
        use_notebooks - evaluation battles must measure the raw model.
        """
        if not (self.config.use_notebooks or
                (self.fleet_config and self.fleet_config.use_notebooks)):
            return None
        from .notebook import notebook_prompt_text
        try:
            return notebook_prompt_text(model, role)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[NOTEBOOK] could not load notebook for {model}: {e}")
            return None

    def _make_captain(self, captain_config: LLMCaptainConfig,
                      faction: Optional[str] = None) -> LLMCaptain:
        """
        Build the right captain for a ship config.

        The sentinel model "heuristic" (draft mode's cheap AI) gets the
        rule-based captain; anything else is a normal LLM-backed captain.
        """
        from .heuristic_captain import HEURISTIC_MODEL, HeuristicCaptain
        if captain_config.model == HEURISTIC_MODEL:
            doctrine = (self.config.heuristic_doctrine or {}).get(faction) if faction else None
            return HeuristicCaptain(captain_config, doctrine=doctrine)
        captain_config.notebook_text = self._notebook_text_for(
            captain_config.model, "captain")
        return LLMCaptain(captain_config, self.client)

    # Schedule (pass 5, owner "Move to T+0"): checkpoint 1 is at T+0 - the
    # commanders give their first orders before the clock starts - and
    # checkpoint k at (k-1) x interval. Every checkpoint's orders fly a full
    # interval: after the last checkpoint the battle runs one more interval
    # (capped by the time limit), so N checkpoints end at T+N x interval and
    # no model call is paid for orders that are never flown. Every runner
    # (sync, async/MCP, live draft, duel) follows it; the admirals' clock and
    # the tactical plot read it from here.
    FIRST_CHECKPOINT_S = 0.0
    FLIES_LAST_ORDERS = True

    def _admiral_battle_clock(self) -> Optional[Dict[str, Any]]:
        """When this battle ends, as the fleet loop flies it (fleet_intel.battle_clock)."""
        from .fleet_intel import battle_clock
        fc = self.fleet_config
        return battle_clock(
            fc.time_limit_s if fc else self.config.time_limit_s,
            self.config.max_checkpoints,
            fc.decision_interval_s if fc else 30.0,
            unlimited=self.config.unlimited_mode,
            last_orders_fly=self.FLIES_LAST_ORDERS)

    def setup_fleet_battle(self, fleet_data: Dict[str, Any]) -> None:
        """
        Initialize simulation with fleet configuration (multi-ship, Admirals).

        Args:
            fleet_data: Ship specifications from fleet_ships.json
        """
        from ..simulation import CombatSimulation
        from ..physics import Vector3D

        if not self.fleet_config:
            raise ValueError("Fleet config required for fleet battles")

        errors = validate_fleet_config(self.fleet_config, fleet_data)
        if errors:
            raise ValueError("; ".join(errors))

        self._seed_rng()

        # Create simulation
        self.simulation = CombatSimulation(
            time_step=1.0,
            decision_interval=self.fleet_config.decision_interval_s,
            seed=self.config.seed,
        )

        # Calculate base positions
        half_dist = self.fleet_config.initial_distance_km * 1000 / 2  # meters

        # Store fleet_data on the runner
        self.fleet_data = fleet_data
        self.approach_result = None
        self.objective_tracker = None

        # Optional Pre-Battle Reactive Orbital Approach Phase
        handoff_states: Dict[str, Any] = {}
        if getattr(self.config, "enable_approach", False):
            from .orbital_approach import (
                ApproachConfig,
                HeuristicApproachAdmiral,
                LLMApproachAdmiral,
                ObjectiveTracker,
                run_orbital_approach,
            )
            acfg = self.config.approach_config or ApproachConfig(
                seed=self.config.seed if self.config.seed is not None else 42,
                tactical_window_s=self.fleet_config.time_limit_s or self.config.time_limit_s,
            )
            a_adm_cfg = self.fleet_config.alpha_fleet.admiral
            b_adm_cfg = self.fleet_config.beta_fleet.admiral
            # The approach is over before the battle's recorder starts: its
            # model calls wait in this one (merged below, phase "approach").
            self.approach_recorder = BattleRecorder()
            self.approach_recorder._is_recording = True
            self.approach_recorder.pending_calls = getattr(self, "live_pending", None)
            clock = SimpleNamespace(current_time=0.0)
            a_app = (
                LLMApproachAdmiral("alpha", a_adm_cfg.model, self._approach_client("alpha", clock),
                                   a_adm_cfg.name, clock, acfg)
                if (a_adm_cfg and a_adm_cfg.enabled and self.client is not None)
                else HeuristicApproachAdmiral(
                    "alpha",
                    doctrine=(self.config.heuristic_doctrine or {}).get("alpha", "tactical"),
                )
            )
            b_app = (
                LLMApproachAdmiral("beta", b_adm_cfg.model, self._approach_client("beta", clock),
                                   b_adm_cfg.name, clock, acfg)
                if (b_adm_cfg and b_adm_cfg.enabled and self.client is not None)
                else HeuristicApproachAdmiral(
                    "beta",
                    doctrine=(self.config.heuristic_doctrine or {}).get("beta", "tactical"),
                )
            )
            self.approach_result = run_orbital_approach(
                alpha_fleet=self.fleet_config.alpha_fleet,
                beta_fleet=self.fleet_config.beta_fleet,
                fleet_data=fleet_data,
                config=acfg,
                alpha_admiral=a_app,
                beta_admiral=b_app,
            )
            handoff_states = self.approach_result.ship_states
            self.objective_tracker = ObjectiveTracker(
                objective=acfg.objective,
                mission_deadline_s=self.approach_result.mission_deadline_s,
            )
            self.simulation.objective_tracker = self.objective_tracker
            self.simulation.approach_handoff_time_s = self.approach_result.handoff_time_s
            # The battle has the same length whenever contact came.
            rem_s = self.approach_result.remaining_mission_time_s
            self.fleet_config.time_limit_s = rem_s
            self.config.time_limit_s = rem_s
            interval = max(1.0, float(self.fleet_config.decision_interval_s or self.config.decision_interval_s))
            needed_cp = int(math.ceil(rem_s / interval)) + 1
            if self.config.max_checkpoints < needed_cp:
                self.config.max_checkpoints = needed_cp
            if self.config.verbose:
                ar = self.approach_result
                print(
                    f"\n[ORBITAL APPROACH] Handoff at T+{ar.handoff_time_s:.0f}s "
                    f"({ar.handoff_reason}, min range {ar.handoff_range_km:.0f} km, "
                    f"closing {ar.closing_speed_at_handoff_kps:.1f} km/s, "
                    f"battle of {ar.remaining_mission_time_s:.0f}s)"
                )

        def _apply_handoff_state(ship_obj: Any, ship_id: str) -> None:
            hs = handoff_states.get(ship_id)
            if hs is None:
                return
            th = getattr(ship_obj, "thermal_system", None)
            if th is not None:
                th.heatsink.current_heat_gj = hs.heat_gj
                th.radiator_mode = hs.radiator_mode
                for r in th.radiators.radiators.values():
                    r.set_target_extension(hs.radiator_target, instant=False)
                    r.extension_fraction = hs.radiator_extension
            # Reflect pre-battle Δv burned into remaining propellant mass (rocket eq.)
            ks = getattr(ship_obj, "kinematic_state", None)
            if ks is not None and hs.delta_v_used_kps > 0.0 and getattr(ks, "exhaust_velocity_ms", 0.0) > 0.0:
                dv_ms = hs.delta_v_used_kps * 1000.0
                ratio = math.exp(-dv_ms / ks.exhaust_velocity_ms)
                new_mass = max(ks.dry_mass_kg, ks.mass_kg * ratio)
                ks.mass_kg = new_mass

        # Create alpha fleet ships
        alpha_ship_ids = []
        for i, ship_config in enumerate(self.fleet_config.alpha_fleet.ships):
            hs = handoff_states.get(ship_config.ship_id)
            if hs is not None:
                pos = hs.position_m
                vel = hs.velocity_ms
                fwd = hs.forward
            else:
                fwd = Vector3D(1, 0, 0)
                if ship_config.position:
                    pos = Vector3D(
                        ship_config.position.get('x', -half_dist / 1000.0) * 1000,
                        ship_config.position.get('y', i * 5.0) * 1000,
                        ship_config.position.get('z', 0.0) * 1000,
                    )
                else:
                    pos = Vector3D(-half_dist, i * 5000, 0)

                if ship_config.velocity:
                    vel = Vector3D(
                        ship_config.velocity.get('x', 0) * 1000,
                        ship_config.velocity.get('y', 0) * 1000,
                        ship_config.velocity.get('z', 0) * 1000,
                    )
                else:
                    vel = Vector3D(0, 0, 0)

            ship = self._create_ship(
                ship_id=ship_config.ship_id,
                faction="alpha",
                ship_type=ship_config.ship_type,
                fleet_data=fleet_data,
                position=pos,
                velocity=vel,
                forward=fwd,
            )
            _apply_handoff_state(ship, ship_config.ship_id)
            # Set ship name
            ship.name = ship_config.ship_name
            self.simulation.add_ship(ship)
            self.alpha_ships[ship_config.ship_id] = ship
            alpha_ship_ids.append(ship_config.ship_id)

            # Create captain for this ship
            captain_config = LLMCaptainConfig(
                name=ship_config.captain_name,
                model=ship_config.model,
                ship_name=ship_config.ship_name,
                ship_type=ship_config.ship_type,
                fleet_data=fleet_data,
                temperature=ship_config.temperature,
            )
            captain = self._make_captain(captain_config, "alpha")
            captain.ship_id = ship_config.ship_id
            captain.faction = "alpha"

            # Mark if captain has an Admiral
            if self.fleet_config.alpha_fleet.admiral and self.fleet_config.alpha_fleet.admiral.enabled:
                captain.has_admiral = True

            self.alpha_captains[ship_config.ship_id] = captain

        # Create beta fleet ships
        beta_ship_ids = []
        for i, ship_config in enumerate(self.fleet_config.beta_fleet.ships):
            hs = handoff_states.get(ship_config.ship_id)
            if hs is not None:
                pos = hs.position_m
                vel = hs.velocity_ms
                fwd = hs.forward
            else:
                fwd = Vector3D(-1, 0, 0)
                if ship_config.position:
                    pos = Vector3D(
                        ship_config.position.get('x', half_dist / 1000.0) * 1000,
                        ship_config.position.get('y', i * 5.0) * 1000,
                        ship_config.position.get('z', 0.0) * 1000,
                    )
                else:
                    pos = Vector3D(half_dist, i * 5000, 0)

                if ship_config.velocity:
                    vel = Vector3D(
                        ship_config.velocity.get('x', 0) * 1000,
                        ship_config.velocity.get('y', 0) * 1000,
                        ship_config.velocity.get('z', 0) * 1000,
                    )
                else:
                    vel = Vector3D(0, 0, 0)

            ship = self._create_ship(
                ship_id=ship_config.ship_id,
                faction="beta",
                ship_type=ship_config.ship_type,
                fleet_data=fleet_data,
                position=pos,
                velocity=vel,
                forward=fwd,
            )
            _apply_handoff_state(ship, ship_config.ship_id)
            # Set ship name
            ship.name = ship_config.ship_name
            self.simulation.add_ship(ship)
            self.beta_ships[ship_config.ship_id] = ship
            beta_ship_ids.append(ship_config.ship_id)

            # Create captain for this ship
            captain_config = LLMCaptainConfig(
                name=ship_config.captain_name,
                model=ship_config.model,
                ship_name=ship_config.ship_name,
                ship_type=ship_config.ship_type,
                fleet_data=fleet_data,
                temperature=ship_config.temperature,
            )
            captain = self._make_captain(captain_config, "beta")
            captain.ship_id = ship_config.ship_id
            captain.faction = "beta"

            # Mark if captain has an Admiral
            if self.fleet_config.beta_fleet.admiral and self.fleet_config.beta_fleet.admiral.enabled:
                captain.has_admiral = True

            self.beta_captains[ship_config.ship_id] = captain

        # Create shared chat for MCP communication (if any MCP fleet)
        if self.fleet_config.has_any_mcp():
            self.mcp_chat = AdmiralChat()

        # Create MCP controllers or Admirals based on configuration
        # MCP takes precedence over Admiral if both are configured
        if self.fleet_config.alpha_fleet.mcp and self.fleet_config.alpha_fleet.mcp.enabled:
            mcp_config = MCPControllerConfig(
                faction="alpha",
                name=self.fleet_config.alpha_fleet.mcp.name,
                command_timeout=self.fleet_config.alpha_fleet.mcp.command_timeout,
            )
            self.alpha_mcp = MCPController(
                config=mcp_config,
                fleet_data=fleet_data,
                chat=self.mcp_chat,
            )
        elif self.fleet_config.alpha_fleet.admiral and self.fleet_config.alpha_fleet.admiral.enabled:
            from .admiral import LLMAdmiral
            self.alpha_admiral = LLMAdmiral(
                config=self.fleet_config.alpha_fleet.admiral,
                faction="alpha",
                client=self.client,
                fleet_data=fleet_data,
            )
            self.alpha_admiral.parallel_ship_orders = self.config.parallel_llm
            self.alpha_admiral.config.notebook_text = self._notebook_text_for(
                self.alpha_admiral.config.model, "admiral")

        if self.fleet_config.beta_fleet.mcp and self.fleet_config.beta_fleet.mcp.enabled:
            mcp_config = MCPControllerConfig(
                faction="beta",
                name=self.fleet_config.beta_fleet.mcp.name,
                command_timeout=self.fleet_config.beta_fleet.mcp.command_timeout,
            )
            self.beta_mcp = MCPController(
                config=mcp_config,
                fleet_data=fleet_data,
                chat=self.mcp_chat,
            )
        elif self.fleet_config.beta_fleet.admiral and self.fleet_config.beta_fleet.admiral.enabled:
            from .admiral import LLMAdmiral
            self.beta_admiral = LLMAdmiral(
                config=self.fleet_config.beta_fleet.admiral,
                faction="beta",
                client=self.client,
                fleet_data=fleet_data,
            )
            self.beta_admiral.parallel_ship_orders = self.config.parallel_llm
            self.beta_admiral.config.notebook_text = self._notebook_text_for(
                self.beta_admiral.config.model, "admiral")

        # The admirals' clock: "checkpoint N of M, battle ends at T+..." (cmdadm).
        for admiral in (self.alpha_admiral, self.beta_admiral):
            if admiral is not None:
                admiral.battle_clock = self._admiral_battle_clock()
                if self.approach_result is not None:
                    admiral.standing_plan = self.approach_result.plan_notes(admiral.faction)

        # Admiral vision: allocate the plot state (each side's previous
        # checkpoint frame) only if some admiral will consume rendered frames.
        if any(a and a.wants_vision for a in (self.alpha_admiral, self.beta_admiral)):
            from .admiral_view import AdmiralViewState
            self._admiral_view = AdmiralViewState()
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            # Next to the recording (default data/recordings/vision/<stamp>),
            # so a run given its own recording_dir writes nothing elsewhere.
            self._admiral_view_dir = Path(self.config.recording_dir) / "vision" / stamp
            if self.config.verbose:
                enabled = [a.name for a in (self.alpha_admiral, self.beta_admiral)
                           if a and a.wants_vision]
                print(f"[ADMIRAL VISION] Enabled for: {', '.join(enabled)} "
                      f"(frames -> {self._admiral_view_dir})")

        # Create fleet communication channel and register ships
        self.fleet_communication = FleetCommunicationChannel()

        # Register alpha ships
        for ship_id in alpha_ship_ids:
            ship = self.alpha_ships[ship_id]
            captain = self.alpha_captains[ship_id]
            self.fleet_communication.register_ship(
                ship_id=ship_id,
                captain_name=captain.config.name,
                ship_name=ship.name,
                faction="alpha",
            )

        # Register beta ships
        for ship_id in beta_ship_ids:
            ship = self.beta_ships[ship_id]
            captain = self.beta_captains[ship_id]
            self.fleet_communication.register_ship(
                ship_id=ship_id,
                captain_name=captain.config.name,
                ship_name=ship.name,
                faction="beta",
            )

        # Register admirals/MCP controllers and set ship mappings
        alpha_name_to_id = {ship.name: ship_id for ship_id, ship in self.alpha_ships.items()}
        beta_name_to_id = {ship.name: ship_id for ship_id, ship in self.beta_ships.items()}

        if self.alpha_mcp:
            self.fleet_communication.register_admiral("alpha", self.alpha_mcp.name)
            self.alpha_mcp.set_ship_mapping(alpha_name_to_id)
        elif self.alpha_admiral:
            self.fleet_communication.register_admiral("alpha", self.alpha_admiral.name)
            self.alpha_admiral.set_ship_mapping(alpha_name_to_id)

        if self.beta_mcp:
            self.fleet_communication.register_admiral("beta", self.beta_mcp.name)
            self.beta_mcp.set_ship_mapping(beta_name_to_id)
        elif self.beta_admiral:
            self.fleet_communication.register_admiral("beta", self.beta_admiral.name)
            self.beta_admiral.set_ship_mapping(beta_name_to_id)

        # Disable auto decision callback - we'll call manually
        self.simulation._decision_callback = None

        from .fleet_comms import EngineDatalink
        self._datalink = EngineDatalink()
        self._datalink.prime(self.simulation)

        # Initialize fleet battle recorder
        if self.config.record_battle:
            self.recorder = BattleRecorder()
            self.recorder.start_fleet_recording(
                fleet_config=self.fleet_config,
                battle_config=self.config,
                alpha_ships=self.alpha_ships,
                beta_ships=self.beta_ships,
                alpha_admiral=self.alpha_admiral,
                beta_admiral=self.beta_admiral,
            )
            self.recorder.recording.first_checkpoint_s = self.FIRST_CHECKPOINT_S
            if self.approach_result is not None:
                self.recorder.recording.provenance["approach_phase"] = self.approach_result.to_dict()
                self.recorder.absorb(self.approach_recorder, "approach")

        # Register the event callback unconditionally - see setup_battle().
        self._install_call_policy()
        from .replay_audit import attach_audit
        attach_audit(self)
        self.simulation.add_event_callback(self._handle_simulation_event)

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"FLEET BATTLE: {self.fleet_config.battle_name}")
            print(f"{'='*60}")
            print(f"Distance: {self.fleet_config.initial_distance_km} km")
            print(f"\nAlpha Fleet ({len(self.alpha_ships)} ships):")
            for ship_id, ship in self.alpha_ships.items():
                captain = self.alpha_captains[ship_id]
                print(f"  - {ship.name} ({ship_id}): {captain.name}")
            if self.alpha_mcp:
                print(f"  MCP Controller: {self.alpha_mcp.name}")
            elif self.alpha_admiral:
                print(f"  Admiral: {self.alpha_admiral.name}")

            print(f"\nBeta Fleet ({len(self.beta_ships)} ships):")
            for ship_id, ship in self.beta_ships.items():
                captain = self.beta_captains[ship_id]
                print(f"  - {ship.name} ({ship_id}): {captain.name}")
            if self.beta_mcp:
                print(f"  MCP Controller: {self.beta_mcp.name}")
            elif self.beta_admiral:
                print(f"  Admiral: {self.beta_admiral.name}")
            print(f"{'='*60}\n")

    def check_budget(self) -> bool:
        """
        True once the battle's spend cap (client.budget, a RequestBudget) has
        refused a request: the battle stops at this checkpoint, records a
        battle_stopped event, and its result is a no-verdict DRAW whose reason
        says so (the partial recording is saved as usual). A battle without a
        budget never stops here. LiveDraftRunner overrides this to raise.
        """
        if getattr(self, "stop_reason", None):
            return True
        budget = getattr(self.client, "budget", None) if self.client is not None else None
        if budget is None or not getattr(budget, "exhausted", False):
            return False
        self.stop_reason = (
            f"Spending ceiling reached: battle stopped at checkpoint {self.checkpoint_count} "
            f"(${budget.reported_usd:.4f} reported, ${budget.committed_usd:.4f} committed "
            f"of ${budget.limit_usd:.2f}); partial recording saved")
        print(f"[SPEND CAP] {self.stop_reason}", flush=True)
        if self.recorder and self.simulation is not None:
            self.recorder.record(self.simulation.current_time, 'battle_stopped', reason=self.stop_reason)
        return True

    # ------------------------------------------------------------------
    # Experiment plumbing: per-role effort, captain triggers, quiet turns
    # (src/llm/call_policy.py). Nothing here runs unless a BattleConfig
    # experiment field is set; the default battle never wraps a client.
    # ------------------------------------------------------------------

    def _approach_client(self, faction: str, clock: Any) -> Any:
        """The client of an approach admiral: this battle's effort policy, every call recorded."""
        from .call_policy import EffortPolicy, PolicyClient
        from .replay_audit import AuditedClient, records_calls
        policy = EffortPolicy(self.config.effort_policy)
        client = PolicyClient(self.client, faction, "admiral", policy) if policy else self.client
        if records_calls(client):
            client = AuditedClient(client, self.approach_recorder, clock, "admiral", faction)
        return client

    def _install_call_policy(self) -> None:
        """Wrap each LLM agent's client in a PolicyClient when an effort policy is set."""
        self._policy_clients: Dict[str, Any] = {}
        self._turn_state: Dict[str, Dict[str, Any]] = {}
        from .call_policy import EffortPolicy, PolicyClient
        policy = EffortPolicy(self.config.effort_policy)
        if not policy:
            return
        for faction in ("alpha", "beta"):
            captains = dict(getattr(self, f"{faction}_captains", {}) or {})
            duel = getattr(self, f"{faction}_captain", None)
            if not captains and duel is not None:
                captains = {faction: duel}
            for ship_id, captain in captains.items():
                inner = getattr(captain, "client", None)
                if inner is None or getattr(captain, "is_heuristic", False):
                    continue
                if type(captain).__name__ == "HeuristicCaptain":
                    continue
                captain.client = PolicyClient(inner, faction, "captain", policy)
                self._policy_clients[ship_id] = captain.client
            admiral = getattr(self, f"{faction}_admiral", None)
            if admiral is not None and getattr(admiral, "client", None) is not None:
                admiral.client = PolicyClient(admiral.client, faction, "admiral", policy)

    def _captain_turn_facts(self, ship_id: str, captain: Any,
                            orders: Optional[List[Any]]) -> Any:
        """TurnFacts for one captain from data the runner already holds."""
        from .call_policy import TurnFacts, order_kind, order_signature
        sim = self.simulation
        ship = sim.get_ship(ship_id)
        state = self._turn_state.setdefault(ship_id, {})
        torpedoes = 0
        gather = getattr(sim, "_gather_guided_torpedo_threats", None)
        if ship is not None and callable(gather):
            try:
                torpedoes = len(gather(ship, latch_commit=False) or [])
            except (TypeError, AttributeError):
                torpedoes = 0
        merge = False
        if ship is not None:
            try:
                from .range_control import analyze_range_control
                merge = any(getattr(i, "warning", None)
                            for i in analyze_range_control(sim, [ship], detail=False))
            except Exception:  # noqa: BLE001 - advisory only
                merge = False
        from .maneuver_orders import admiral_order_moves_ship
        kind = order_kind(orders)
        signature = order_signature(orders)
        # New traffic: peers and the admiral, plus the datalink's kills and
        # losses (a dead primary target, a fleet-mate lost); launches, target
        # switches and the like on the datalink do not count.
        from .fleet_comms import SIGNAL_KILL, SIGNAL_LOSS
        inbox = [m for m in (getattr(captain, "inbox", None) or [])
                 if isinstance(m, dict) and (m.get("sender_role") != "engine"
                                             or m.get("kind") in (SIGNAL_KILL, SIGNAL_LOSS))]
        facts = TurnFacts(
            first_turn="kind" not in state,
            torpedoes_inbound=torpedoes,
            merge_warning=merge,
            damage_taken=bool(getattr(captain, "recent_hits", None)),
            order_moves_ship=any(admiral_order_moves_ship(o) for o in orders or []),
            order_kind=kind,
            previous_order_kind=state.get("kind"),
            order_changed=signature != state.get("signature"),
            new_messages=len(inbox),
        )
        state["kind"], state["signature"] = kind, signature
        return facts

    def _plan_captain_turns(self, captain_entries: List[Tuple[str, Any, str]],
                            admiral_orders: Dict[str, List[Any]]) -> Dict[str, str]:
        """
        One TurnFacts per LLM captain this checkpoint: sets each wrapped
        captain's effort (trigger effort) and, with quiet_turns, returns the
        captains to skip {ship_id: reason}.
        """
        from .call_policy import captain_triggers, quiet_turn_reason
        skip: Dict[str, str] = {}
        if not hasattr(self, "_turn_state"):
            self._turn_state = {}
        for ship_id, captain, faction in captain_entries:
            client = getattr(self, "_policy_clients", {}).get(ship_id)
            llm = type(captain).__name__ != "HeuristicCaptain" and getattr(captain, "client", None)
            if client is None and not (self.config.quiet_turns and llm):
                continue
            facts = self._captain_turn_facts(ship_id, captain, admiral_orders.get(ship_id))
            if client is not None:
                client.turn_effort = client.policy.captain_turn(faction, captain_triggers(facts))
            if self.config.quiet_turns and llm:
                reason = quiet_turn_reason(facts)
                if reason:
                    skip[ship_id] = reason
        return skip

    def _skip_captain_turn(self, ship_id: str, captain: Any, faction: str, reason: str) -> List[Any]:
        """
        A quiet turn: no model call. The ship keeps flying its current
        maneuver, renewed for the next window exactly as a lost turn renews it
        (a maneuver applied this checkpoint, e.g. an admiral heading, flies
        on unrenewed). Recorded as captain_turn_skipped.
        """
        from .maneuver_orders import maneuver_label, renewed_maneuver
        sim = self.simulation
        ship = sim.get_ship(ship_id)
        now = sim.current_time
        interval = float(getattr(sim, "decision_interval", 30.0) or 30.0)
        current = getattr(ship, "current_maneuver", None) if ship is not None else None
        commands: List[Any] = []
        kept = None
        if current is not None and hasattr(current, "start_time"):
            if current.start_time < now - 1e-6:
                renewed = renewed_maneuver(ship, now, interval)
                if renewed is not None:
                    commands.append(renewed)
            kept = maneuver_label(current.maneuver_type, getattr(current, "throttle", None))
        if self.config.verbose:
            print(f"  [{captain.ship_name}] quiet turn skipped ({reason}); keeps {kept or 'coasting'}")
        if self.recorder:
            self.recorder.record(now, 'captain_turn_skipped', ship_id, faction=faction,
                                 captain_name=getattr(captain, "name", None), reason=reason,
                                 kept_maneuver=kept, renewed=bool(commands))
        return commands

    def _open_checkpoint(self, interval_s: float) -> float:
        """
        Number this checkpoint and return when the next one is due: one
        decision interval from now, or several while nobody can reach anybody
        (BattleConfig.long_turns). Every text and forecast of the turn reads
        the length from the simulation's decision interval.
        """
        self.checkpoint_count += self._intervals_flown
        n = 1
        if self.config.long_turns:
            from .call_policy import intervals_until_next_decision
            left = self.config.max_checkpoints - self.checkpoint_count + 1
            if not self.config.unlimited_mode:
                left = min(left, int((self.fleet_config.time_limit_s - self.simulation.current_time)
                                     / interval_s + 1e-6))
            n = intervals_until_next_decision(self.simulation, interval_s, left)
            self.simulation.decision_interval = n * interval_s
            clock = self._admiral_battle_clock()
            for admiral in (self.alpha_admiral, self.beta_admiral):
                if admiral is not None and clock:
                    admiral.battle_clock = {**clock, "checkpoint": self.checkpoint_count}
            if n > 1 and self.recorder:
                self.recorder.record(self.simulation.current_time, "long_turn", None,
                                     checkpoint=self.checkpoint_count, orders_fly_s=n * interval_s)
        self._intervals_flown = n
        return self.simulation.current_time + n * interval_s

    def _advance_to_checkpoint(self, deadline: float, fleet_mode: bool = False):
        """Step to a checkpoint exactly, including fractional intervals and limits."""
        # Every order for the checkpoint just passed is applied by now.
        self._refresh_checkpoint_plans()
        if not self.config.unlimited_mode:
            time_limit = self.fleet_config.time_limit_s if fleet_mode else self.config.time_limit_s
            deadline = min(deadline, time_limit)
        pre_snapshot_time = deadline - self.admiral_pre_snapshot_offset
        while self.simulation.current_time < deadline - 1e-9:
            now = self.simulation.current_time
            if fleet_mode and abs(now - pre_snapshot_time) < 1e-9:
                self._capture_admiral_pre_snapshots()
            step_end = deadline
            if fleet_mode and now < pre_snapshot_time - 1e-9:
                step_end = min(step_end, pre_snapshot_time)
            nominal_dt = self.simulation.time_step
            actual_dt = min(nominal_dt, step_end - now)
            self.simulation.time_step = actual_dt
            try:
                self.simulation.step()
            finally:
                self.simulation.time_step = nominal_dt
            if getattr(self, "objective_tracker", None) is not None and getattr(self, "approach_result", None) is not None:
                self.objective_tracker.update(
                    self.approach_result.handoff_time_s + self.simulation.current_time,
                    actual_dt,
                    list(self.simulation.ships.values()),
                )
            yield

    def run_battle(self, fleet_data: Dict[str, Any]) -> BattleResult:
        """
        Run a complete battle with LLM-controlled captains.

        Args:
            fleet_data: Ship specifications

        Returns:
            BattleResult with outcome and statistics
        """
        # Dispatch to fleet battle if in fleet mode
        if self.is_fleet_mode:
            return self.run_fleet_battle(fleet_data)

        self.setup_battle(fleet_data)

        # === PERSONALITY SELECTION PHASE ===
        if self.config.personality_selection:
            if self.config.verbose:
                print("\n=== PERSONALITY SELECTION PHASE ===")

            # Let each captain choose their personality
            if self.config.verbose:
                print(f"\n[{self.alpha_config.name}] Defining combat personality...")
            try:
                alpha_personality = self.alpha_captain.select_personality(
                    distance_km=self.config.initial_distance_km,
                    verbose=False,
                )
                if self.config.verbose:
                    desc = alpha_personality.get("personality_description", "")
                    if desc:
                        print(f"  {desc}")
            except Exception as e:
                if self.config.verbose:
                    print(f"  [ERROR] Personality selection failed: {e}")

            if self.config.verbose:
                print(f"\n[{self.beta_config.name}] Defining combat personality...")
            try:
                beta_personality = self.beta_captain.select_personality(
                    distance_km=self.config.initial_distance_km,
                    verbose=False,
                )
                if self.config.verbose:
                    desc = beta_personality.get("personality_description", "")
                    if desc:
                        print(f"  {desc}")
            except Exception as e:
                if self.config.verbose:
                    print(f"  [ERROR] Personality selection failed: {e}")

        while not self._is_battle_over():
            # === SIMULATION PHASE ===
            # Run for decision_interval seconds (checkpoint 1 at T+0)
            deadline = (self.FIRST_CHECKPOINT_S if self.checkpoint_count == 0
                        else self.simulation.current_time + self.config.decision_interval_s)
            for _ in self._advance_to_checkpoint(deadline):

                # Record sim frame if enabled
                if self.recorder and self.config.record_sim_trace:
                    self._record_sim_frame()

                if self._is_battle_over():
                    break

            if self._is_battle_over():
                break

            # === CHECKPOINT ===
            self.checkpoint_count += 1

            if self.config.verbose:
                print(f"\n=== CHECKPOINT {self.checkpoint_count} at T+{self.simulation.current_time:.0f}s ===")
                self._print_status()

            # Record checkpoint state
            if self.recorder:
                alpha = self.simulation.get_ship("alpha")
                beta = self.simulation.get_ship("beta")
                if alpha and beta:
                    dist = (alpha.position - beta.position).magnitude / 1000
                    self.recorder.record_checkpoint(
                        timestamp=self.simulation.current_time,
                        checkpoint_num=self.checkpoint_count,
                        alpha_state=self._build_ship_state_dict(alpha),
                        beta_state=self._build_ship_state_dict(beta),
                        distance_km=dist,
                    )

            # Refresh who-is-hunting-whom before anyone decides.
            self._refresh_targeting_awareness()
            if self.check_budget():
                break

            # Phase 1: Deliver pending messages
            alpha_msgs = self.communication.deliver_messages("alpha")
            beta_msgs = self.communication.deliver_messages("beta")
            self.alpha_captain.receive_messages(alpha_msgs)
            self.beta_captain.receive_messages(beta_msgs)

            # Print delivered messages
            if self.config.verbose:
                for msg in alpha_msgs + beta_msgs:
                    print(f"  {msg.format_for_display()}")

            # Phase 2: Get decisions from both captains
            if self.config.verbose:
                print(f"\n[Alpha] {self.alpha_config.name} deciding...")
            alpha_commands = self.alpha_captain.decide("alpha", self.simulation)
            if self.config.verbose:
                print(f"  -> {self.alpha_captain.get_last_decision_summary()}")

            if self.config.verbose:
                print(f"[Beta] {self.beta_config.name} deciding...")
            beta_commands = self.beta_captain.decide("beta", self.simulation)
            if self.config.verbose:
                print(f"  -> {self.beta_captain.get_last_decision_summary()}")

            # Phase 3: Queue outgoing messages (every one composed this turn)
            self._queue_duel_messages("alpha", self.alpha_captain, self.alpha_config)
            self._queue_duel_messages("beta", self.beta_captain, self.beta_config)

            # Phase 4: Check surrender/draw
            if self.alpha_captain.has_surrendered:
                self.communication.alpha_surrendered = True
                self._record_ship_surrender(
                    self.simulation.get_ship("alpha"), self.alpha_config.name,
                    getattr(self.alpha_captain, 'surrender_reason', None))
            if self.beta_captain.has_surrendered:
                self.communication.beta_surrendered = True
                self._record_ship_surrender(
                    self.simulation.get_ship("beta"), self.beta_config.name,
                    getattr(self.beta_captain, 'surrender_reason', None))
            # Handle alpha draw proposals/retractions
            if self.alpha_captain.has_proposed_draw and not self._alpha_draw_notified:
                # Queue message to notify beta captain
                self.communication.queue_message(
                    "alpha", "", self.simulation.current_time, MessageType.PROPOSE_DRAW
                )
                self._alpha_draw_notified = True
                if self.recorder:
                    self.recorder.record_draw_proposal(
                        timestamp=self.simulation.current_time,
                        ship_id="alpha",
                        captain_name=self.alpha_config.name,
                    )
                if self.config.verbose:
                    print(f"  [DRAW PROPOSED] {self.alpha_config.name} proposes draw")
            elif self.alpha_captain.has_retracted_draw and self._alpha_draw_notified:
                # Queue message to notify beta captain of retraction
                self.communication.queue_message(
                    "alpha", "", self.simulation.current_time, MessageType.RETRACT_DRAW
                )
                self._alpha_draw_notified = False
                self.alpha_captain.has_retracted_draw = False  # Clear the flag
                if self.config.verbose:
                    print(f"  [DRAW RETRACTED] {self.alpha_config.name} retracts draw")

            # Handle beta draw proposals/retractions
            if self.beta_captain.has_proposed_draw and not self._beta_draw_notified:
                # Queue message to notify alpha captain
                self.communication.queue_message(
                    "beta", "", self.simulation.current_time, MessageType.PROPOSE_DRAW
                )
                self._beta_draw_notified = True
                if self.recorder:
                    self.recorder.record_draw_proposal(
                        timestamp=self.simulation.current_time,
                        ship_id="beta",
                        captain_name=self.beta_config.name,
                    )
                if self.config.verbose:
                    print(f"  [DRAW PROPOSED] {self.beta_config.name} proposes draw")
            elif self.beta_captain.has_retracted_draw and self._beta_draw_notified:
                # Queue message to notify alpha captain of retraction
                self.communication.queue_message(
                    "beta", "", self.simulation.current_time, MessageType.RETRACT_DRAW
                )
                self._beta_draw_notified = False
                self.beta_captain.has_retracted_draw = False  # Clear the flag
                if self.config.verbose:
                    print(f"  [DRAW RETRACTED] {self.beta_config.name} retracts draw")

            if self.communication.is_battle_ended():
                break

            # Preserve the final decision before command execution, also in duels.
            self._record_captain_decision('alpha', self.alpha_captain, alpha_commands)
            self._record_captain_decision('beta', self.beta_captain, beta_commands)
            # Phase 5: Apply commands
            for cmd in alpha_commands:
                success = self.simulation.inject_command("alpha", cmd)
                if self.config.verbose and isinstance(cmd, dict) and cmd.get('type') == 'fire_at':
                    print(f"  [FIRE] Alpha {cmd.get('weapon_slot')} -> {'HIT' if success else 'FAILED'}")
            for cmd in beta_commands:
                success = self.simulation.inject_command("beta", cmd)
                if self.config.verbose and isinstance(cmd, dict) and cmd.get('type') == 'fire_at':
                    print(f"  [FIRE] Beta {cmd.get('weapon_slot')} -> {'HIT' if success else 'FAILED'}")

            # Log decision
            self._log_decision(alpha_commands, beta_commands)
            if self.check_budget():
                break

            # Damage taken from here on belongs to the NEXT checkpoint's report
            self._clear_captain_hit_logs()

            # Phase 6: Check checkpoint limit (skip in unlimited mode)
            if not self.config.unlimited_mode:
                if self.checkpoint_count >= self.config.max_checkpoints:
                    if self.config.verbose:
                        print(f"\n=== CHECKPOINT LIMIT REACHED ===")
                    self._fly_last_orders(fleet_mode=False)
                    break

        return self._evaluate_result()

    def run_fleet_battle(self, fleet_data: Dict[str, Any]) -> BattleResult:
        """
        Run a complete fleet battle with Admirals and multiple ships per side.

        Args:
            fleet_data: Ship specifications

        Returns:
            BattleResult with outcome and statistics
        """
        self.setup_fleet_battle(fleet_data)

        # Get decision interval from fleet config
        decision_interval = self.fleet_config.decision_interval_s if self.fleet_config else 30.0

        # === PERSONALITY SELECTION PHASE ===
        if self.config.personality_selection:
            if self.config.verbose:
                print("\n=== PERSONALITY SELECTION PHASE ===")

            # Let Admirals choose their personality first
            if self.alpha_admiral:
                if self.config.verbose:
                    print(f"\n[Admiral {self.alpha_admiral.name}] Defining command personality...")
                try:
                    personality = self.alpha_admiral.select_personality(
                        num_ships=len(self.alpha_ships),
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Admiral personality selection failed: {e}")

            if self.beta_admiral:
                if self.config.verbose:
                    print(f"\n[Admiral {self.beta_admiral.name}] Defining command personality...")
                try:
                    personality = self.beta_admiral.select_personality(
                        num_ships=len(self.beta_ships),
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Admiral personality selection failed: {e}")

            # Let each captain choose their personality
            for ship_id, captain in {**self.alpha_captains, **self.beta_captains}.items():
                if self.config.verbose:
                    print(f"\n[{captain.name}] Defining combat personality...")
                try:
                    personality = captain.select_personality(
                        distance_km=self.fleet_config.initial_distance_km if self.fleet_config else 500.0,
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Personality selection failed: {e}")

        # Checkpoint 1 is at T+0 (FIRST_CHECKPOINT_S): the first advance is empty.
        next_checkpoint_time = self.FIRST_CHECKPOINT_S
        self._record_opening_frame()

        while not self._is_fleet_battle_over():
            # === SIMULATION PHASE ===
            for _ in self._advance_to_checkpoint(next_checkpoint_time, fleet_mode=True):

                # Record sim frame if enabled
                if self.recorder and self.config.record_sim_trace:
                    self._record_sim_frame()

                if self._is_fleet_battle_over():
                    break

            if self._is_fleet_battle_over():
                break

            # === CHECKPOINT ===
            next_checkpoint_time = self._open_checkpoint(decision_interval)

            if self.config.verbose:
                fly = next_checkpoint_time - self.simulation.current_time
                print(f"\n=== CHECKPOINT {self.checkpoint_count} at T+{self.simulation.current_time:.0f}s"
                      + (f" (nobody in reach: orders fly {fly:.0f} s)" if self._intervals_flown > 1 else "") + " ===")
                self._print_fleet_status()

            # Refresh who-is-hunting-whom before anyone decides.
            self._refresh_targeting_awareness()
            if self.check_budget():
                break

            # Phase 1: Admiral decisions (both sides)
            admiral_orders = {}  # ship_id -> list of AdmiralOrder
            if self.config.verbose and (self.alpha_admiral or self.beta_admiral):
                print("\n--- ADMIRAL DECISIONS ---")

            admiral_jobs: List[Tuple[str, LLMAdmiral, List[LLMCaptain], Optional[LLMAdmiral]]] = []
            if self.alpha_admiral:
                # Filter out surrendered ships - Admiral shouldn't command them
                active_alpha_captains = [
                    c for c in self.alpha_captains.values()
                    if not getattr(self.alpha_ships.get(c.ship_id), 'is_surrendered', False)
                    and not getattr(self.alpha_ships.get(c.ship_id), 'is_dying', False)
                ]
                admiral_jobs.append(
                    ("alpha", self.alpha_admiral, active_alpha_captains, self.beta_admiral))
            if self.beta_admiral:
                active_beta_captains = [
                    c for c in self.beta_captains.values()
                    if not getattr(self.beta_ships.get(c.ship_id), 'is_surrendered', False)
                    and not getattr(self.beta_ships.get(c.ship_id), 'is_dying', False)
                ]
                admiral_jobs.append(
                    ("beta", self.beta_admiral, active_beta_captains, self.alpha_admiral))

            for (faction, admiral, _, _), decision in zip(
                    admiral_jobs, self._run_admiral_decisions(admiral_jobs)):
                captains = self.alpha_captains if faction == "alpha" else self.beta_captains

                # Distribute orders to captains
                for order in decision.fleet_orders:
                    ship_id = self._find_ship_id_by_name(order.target_ship_id, faction)
                    if ship_id and ship_id in captains:
                        admiral_orders.setdefault(ship_id, []).append(order)

                if self.config.verbose:
                    print(f"  [{faction.title()} Admiral] {admiral.name}:")
                    if decision.fleet_directive:
                        print(f"    Directive: {decision.fleet_directive}")
                    for order in decision.fleet_orders:
                        # Show full order text with proper indentation
                        order_lines = order.order_text.strip().split('\n')
                        print(f"    -> {order.target_ship_id}:")
                        for line in order_lines:
                            print(f"         {line}")

                self._record_admiral_intent(admiral, decision, faction)

            # Phase 1b: Admiral <-> Admiral diplomacy (provider-agnostic)
            self._exchange_admiral_messages()

            # Phase 2+3: Deliver fleet comms, then captain decisions (with
            # Admiral orders and discussion) - both in _run_captain_decisions,
            # shared with the async loop.
            all_commands = {}  # ship_id -> list of commands
            if self.config.verbose:
                print("\n--- CAPTAIN DECISIONS ---")

            # Process all captains
            all_captains = [
                (ship_id, captain, "alpha")
                for ship_id, captain in self.alpha_captains.items()
            ] + [
                (ship_id, captain, "beta")
                for ship_id, captain in self.beta_captains.items()
            ]

            # Skip destroyed, dying, or surrendered ships
            decidable = [
                (ship_id, captain, faction)
                for ship_id, captain, faction in all_captains
                if (ship := self.simulation.get_ship(ship_id))
                and not ship.is_destroyed
                and not getattr(ship, 'is_dying', False)
                and not getattr(ship, 'is_surrendered', False)
            ]

            all_commands = self._run_captain_decisions(decidable, admiral_orders)

            # Phase 5: Check surrender/draw
            self._check_fleet_surrender_draw()

            if self._is_fleet_battle_over():
                break

            # Phase 6: Apply commands
            for ship_id, commands in all_commands.items():
                for cmd in commands:
                    # Filter out discussion markers (handled above)
                    if isinstance(cmd, dict) and cmd.get('type') == 'discuss_with_admiral':
                        continue
                    success = self.simulation.inject_command(ship_id, cmd)
                    if self.config.verbose and isinstance(cmd, dict) and cmd.get('type') == 'fire_at':
                        print(f"    [FIRE] {ship_id} {cmd.get('weapon_slot')} -> {'HIT' if success else 'FAILED'}")

            # Log decision
            self._log_fleet_decision(all_commands)
            if self.check_budget():
                break

            # Damage taken from here on belongs to the NEXT checkpoint's report
            self._clear_captain_hit_logs()

            # Phase 7: Check limits
            if not self.config.unlimited_mode:
                max_checkpoints = self.config.max_checkpoints
                if self.checkpoint_count >= max_checkpoints:
                    if self.config.verbose:
                        print(f"\n=== CHECKPOINT LIMIT REACHED ===")
                    break

        return self._evaluate_fleet_result()

    async def run_fleet_battle_async(self, fleet_data: Dict[str, Any]) -> BattleResult:
        """
        Run a fleet battle with async support for MCP controllers.

        This method should be used when any fleet is MCP-controlled.
        Non-MCP fleets still use synchronous LLM calls.

        Args:
            fleet_data: Ship specifications

        Returns:
            BattleResult with outcome and statistics
        """
        self.setup_fleet_battle(fleet_data)

        # Get decision interval from fleet config
        decision_interval = self.fleet_config.decision_interval_s if self.fleet_config else 30.0

        # Skip personality selection for MCP-controlled fleets
        if self.config.personality_selection:
            if self.config.verbose:
                print("\n=== PERSONALITY SELECTION PHASE ===")

            # Let non-MCP Admirals choose personality
            if self.alpha_admiral and not self.alpha_mcp:
                if self.config.verbose:
                    print(f"\n[Admiral {self.alpha_admiral.name}] Defining command personality...")
                try:
                    personality = self.alpha_admiral.select_personality(
                        num_ships=len(self.alpha_ships),
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Admiral personality selection failed: {e}")

            if self.beta_admiral and not self.beta_mcp:
                if self.config.verbose:
                    print(f"\n[Admiral {self.beta_admiral.name}] Defining command personality...")
                try:
                    personality = self.beta_admiral.select_personality(
                        num_ships=len(self.beta_ships),
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Admiral personality selection failed: {e}")

            # Skip captain personality selection for MCP-controlled fleets
            # (MCP controls ships directly, bypassing captains)
            for ship_id, captain in {**self.alpha_captains, **self.beta_captains}.items():
                # Skip if this fleet is MCP-controlled
                faction = captain.faction if hasattr(captain, 'faction') else None
                if (faction == "alpha" and self.alpha_mcp) or (faction == "beta" and self.beta_mcp):
                    continue

                if self.config.verbose:
                    print(f"\n[{captain.name}] Defining combat personality...")
                try:
                    personality = captain.select_personality(
                        distance_km=self.fleet_config.initial_distance_km if self.fleet_config else 500.0,
                        verbose=False,
                    )
                    if self.config.verbose:
                        desc = personality.get("personality_description", "")
                        if desc:
                            print(f"  {desc}")
                except Exception as e:
                    if self.config.verbose:
                        print(f"  [ERROR] Personality selection failed: {e}")

        # Checkpoint 1 is at T+0 (FIRST_CHECKPOINT_S): the first advance is empty.
        next_checkpoint_time = self.FIRST_CHECKPOINT_S
        self._record_opening_frame()

        # Advance chat turn at start
        if self.mcp_chat:
            self.mcp_chat.new_turn()

        while not self._is_fleet_battle_over():
            # === SIMULATION PHASE ===
            for _ in self._advance_to_checkpoint(next_checkpoint_time, fleet_mode=True):

                # Record sim frame if enabled
                if self.recorder and self.config.record_sim_trace:
                    self._record_sim_frame()

                if self._is_fleet_battle_over():
                    break

            if self._is_fleet_battle_over():
                break

            # === CHECKPOINT ===
            self.checkpoint_count += 1
            next_checkpoint_time = self.simulation.current_time + decision_interval

            if self.config.verbose:
                print(f"\n=== CHECKPOINT {self.checkpoint_count} at T+{self.simulation.current_time:.0f}s ===")
                self._print_fleet_status()

            # Refresh who-is-hunting-whom before anyone decides.
            self._refresh_targeting_awareness()
            if self.check_budget():
                break

            # Advance chat turn
            if self.mcp_chat:
                self.mcp_chat.new_turn()

            # === MCP/ADMIRAL DECISION PHASE ===
            admiral_orders = {}  # ship_id -> list of AdmiralOrder
            all_commands = {}    # ship_id -> list of commands

            # Handle alpha fleet
            if self.alpha_mcp:
                # MCP-controlled: get commands from MCP client
                if self.config.verbose:
                    print(f"\n--- MCP COMMAND PHASE (Alpha: {self.alpha_mcp.name}) ---")
                    print(f"  Waiting for MCP client commands...")

                mcp_commands = await self.alpha_mcp.get_commands(
                    self.simulation,
                    list(self.alpha_captains.values()),
                )

                if self.config.verbose:
                    print(f"  Received {len(mcp_commands)} commands")

                # Apply MCP commands directly to simulation
                results = apply_mcp_commands_to_simulation(
                    mcp_commands, self.simulation, "alpha"
                )
                self.alpha_mcp.record_command_results(results, self.simulation.current_time)

                if self.config.verbose and results.get("applied"):
                    for cmd_result in results["applied"]:
                        print(f"    Applied: {cmd_result}")
                if self.config.verbose:
                    for cmd_error in results.get("errors", []):
                        print(f"    [MCP ERROR] {cmd_error}")

            elif self.alpha_admiral:
                # LLM Admiral: use existing logic
                if self.config.verbose:
                    print("\n--- ADMIRAL DECISIONS ---")

                active_alpha_captains = [
                    c for c in self.alpha_captains.values()
                    if not getattr(self.alpha_ships.get(c.ship_id), 'is_surrendered', False)
                    and not getattr(self.alpha_ships.get(c.ship_id), 'is_dying', False)
                ]
                alpha_decision = self._get_admiral_decision(
                    self.alpha_admiral,
                    active_alpha_captains,
                    self.beta_admiral,
                )
                for order in alpha_decision.fleet_orders:
                    ship_id = self._find_ship_id_by_name(order.target_ship_id, "alpha")
                    if ship_id and ship_id in self.alpha_captains:
                        if ship_id not in admiral_orders:
                            admiral_orders[ship_id] = []
                        admiral_orders[ship_id].append(order)

                if self.config.verbose:
                    print(f"  [Alpha Admiral] {self.alpha_admiral.name}:")
                    if alpha_decision.fleet_directive:
                        print(f"    Directive: {alpha_decision.fleet_directive}")
                    for order in alpha_decision.fleet_orders:
                        order_lines = order.order_text.strip().split('\n')
                        print(f"    -> {order.target_ship_id}:")
                        for line in order_lines:
                            print(f"         {line}")

                self._record_admiral_intent(self.alpha_admiral, alpha_decision, "alpha")

            # Handle beta fleet
            if self.beta_mcp:
                # MCP-controlled: get commands from MCP client
                if self.config.verbose:
                    print(f"\n--- MCP COMMAND PHASE (Beta: {self.beta_mcp.name}) ---")
                    print(f"  Waiting for MCP client commands...")

                mcp_commands = await self.beta_mcp.get_commands(
                    self.simulation,
                    list(self.beta_captains.values()),
                )

                if self.config.verbose:
                    print(f"  Received {len(mcp_commands)} commands")

                # Apply MCP commands directly to simulation
                results = apply_mcp_commands_to_simulation(
                    mcp_commands, self.simulation, "beta"
                )
                self.beta_mcp.record_command_results(results, self.simulation.current_time)

                if self.config.verbose and results.get("applied"):
                    for cmd_result in results["applied"]:
                        print(f"    Applied: {cmd_result}")
                if self.config.verbose:
                    for cmd_error in results.get("errors", []):
                        print(f"    [MCP ERROR] {cmd_error}")

            elif self.beta_admiral:
                # LLM Admiral: use existing logic
                active_beta_captains = [
                    c for c in self.beta_captains.values()
                    if not getattr(self.beta_ships.get(c.ship_id), 'is_surrendered', False)
                    and not getattr(self.beta_ships.get(c.ship_id), 'is_dying', False)
                ]
                beta_decision = self._get_admiral_decision(
                    self.beta_admiral,
                    active_beta_captains,
                    self.alpha_admiral,
                )
                for order in beta_decision.fleet_orders:
                    ship_id = self._find_ship_id_by_name(order.target_ship_id, "beta")
                    if ship_id and ship_id in self.beta_captains:
                        if ship_id not in admiral_orders:
                            admiral_orders[ship_id] = []
                        admiral_orders[ship_id].append(order)

                if self.config.verbose:
                    print(f"  [Beta Admiral] {self.beta_admiral.name}:")
                    if beta_decision.fleet_directive:
                        print(f"    Directive: {beta_decision.fleet_directive}")
                    for order in beta_decision.fleet_orders:
                        order_lines = order.order_text.strip().split('\n')
                        print(f"    -> {order.target_ship_id}:")
                        for line in order_lines:
                            print(f"         {line}")

                self._record_admiral_intent(self.beta_admiral, beta_decision, "beta")

            # === MESSAGE BRIDGE: LLM Admiral <-> LLM Admiral ===
            # No-op unless both sides are LLM admirals (the MCP bridge below owns
            # the mixed cases), so the two paths cannot double-drain a mailbox.
            self._exchange_admiral_messages()

            # === MESSAGE BRIDGE: MCP <-> LLM Admiral (and MCP <-> MCP) ===
            self._bridge_mcp_messages()

            # === CAPTAIN DECISIONS (only for non-MCP fleets) ===
            if self.config.verbose and (not self.alpha_mcp or not self.beta_mcp):
                print("\n--- CAPTAIN DECISIONS ---")

            all_captains = [
                (ship_id, captain, "alpha")
                for ship_id, captain in self.alpha_captains.items()
            ] + [
                (ship_id, captain, "beta")
                for ship_id, captain in self.beta_captains.items()
            ]

            # Skip MCP-controlled fleets and destroyed/surrendered ships
            decidable = [
                (ship_id, captain, faction)
                for ship_id, captain, faction in all_captains
                if not (faction == "alpha" and self.alpha_mcp)
                and not (faction == "beta" and self.beta_mcp)
                and (ship := self.simulation.get_ship(ship_id))
                and not ship.is_destroyed
                and not getattr(ship, 'is_dying', False)
                and not getattr(ship, 'is_surrendered', False)
            ]

            # Use the same decision provenance in sync, async and MCP battles.
            all_commands.update(
                self._run_captain_decisions(decidable, admiral_orders)
            )

            # Check surrender/draw (including MCP)
            if self.alpha_mcp:
                if self.alpha_mcp.has_surrendered:
                    # Mark all alpha ships as surrendered (recorded per ship)
                    self._surrender_fleet_ships(self.alpha_ships, self.alpha_mcp.name)
                    if self.config.verbose:
                        print(f"  [SURRENDER] {self.alpha_mcp.name} surrenders")

            if self.beta_mcp:
                if self.beta_mcp.has_surrendered:
                    # Mark all beta ships as surrendered (recorded per ship)
                    self._surrender_fleet_ships(self.beta_ships, self.beta_mcp.name)
                    if self.config.verbose:
                        print(f"  [SURRENDER] {self.beta_mcp.name} surrenders")

            # Check for mutual draw (MCP)
            if self.alpha_mcp and self.beta_mcp:
                if self.alpha_mcp.has_proposed_draw and self.beta_mcp.has_accepted_draw:
                    if self.config.verbose:
                        print("  [DRAW ACCEPTED] Mutual draw agreed")
                    break
                if self.beta_mcp.has_proposed_draw and self.alpha_mcp.has_accepted_draw:
                    if self.config.verbose:
                        print("  [DRAW ACCEPTED] Mutual draw agreed")
                    break

            self._check_fleet_surrender_draw()

            if self._is_fleet_battle_over():
                break

            # Apply captain commands (non-MCP only)
            for ship_id, commands in all_commands.items():
                for cmd in commands:
                    if isinstance(cmd, dict) and cmd.get('type') == 'discuss_with_admiral':
                        continue
                    success = self.simulation.inject_command(ship_id, cmd)
                    if self.config.verbose and isinstance(cmd, dict) and cmd.get('type') == 'fire_at':
                        print(f"    [FIRE] {ship_id} {cmd.get('weapon_slot')} -> {'HIT' if success else 'FAILED'}")

            # Log decision
            self._log_fleet_decision(all_commands)
            if self.check_budget():
                break

            # Check limits
            if not self.config.unlimited_mode:
                max_checkpoints = self.config.max_checkpoints
                if self.checkpoint_count >= max_checkpoints:
                    if self.config.verbose:
                        print(f"\n=== CHECKPOINT LIMIT REACHED ===")
                    break

        return self._evaluate_fleet_result()

    def _capture_admiral_pre_snapshots(self) -> None:
        """Capture pre-checkpoint snapshots for Admirals at T-15s."""
        if self.alpha_admiral:
            self.alpha_admiral.capture_pre_snapshot(
                self.simulation,
                list(self.alpha_captains.values())
            )
        if self.beta_admiral:
            self.beta_admiral.capture_pre_snapshot(
                self.simulation,
                list(self.beta_captains.values())
            )

    def _render_admiral_frame(self, admiral: LLMAdmiral) -> Optional[bytes]:
        """
        Render (and optionally save) the tactical plot for a vision admiral.

        Kept out of the decision call so both admirals' frames can be rendered
        sequentially on the main thread - matplotlib is not thread-safe - before
        the decisions themselves run concurrently.
        """
        if not (self._admiral_view and admiral.wants_vision):
            return None
        battle_image_png = None
        try:
            from .admiral_view import score_header
            clock = getattr(admiral, "battle_clock", None) or {}
            battle_image_png = self._admiral_view.render(
                self.simulation,
                self._ships_meta(),
                faction=admiral.faction,
                checkpoint=int(getattr(admiral, "checkpoint_number", 1) or 1),
                total_checkpoints=clock.get("checkpoints"),
                score_text=(score_header(self.simulation, admiral.faction)
                            if getattr(admiral.config, "show_score", False) else None),
            )
        except Exception as e:  # noqa: BLE001 - vision must never kill a battle
            print(f"[ADMIRAL VISION] render failed at "
                  f"T+{self.simulation.current_time:.0f}s: {e}")
        if battle_image_png and self._admiral_view_dir:
            try:
                self._admiral_view_dir.mkdir(parents=True, exist_ok=True)
                out = (self._admiral_view_dir /
                       f"cp{self.checkpoint_count:03d}_{admiral.faction}.png")
                out.write_bytes(battle_image_png)
            except OSError as e:
                print(f"[ADMIRAL VISION] could not save frame: {e}")
        return battle_image_png

    def _get_admiral_decision(
        self,
        admiral: LLMAdmiral,
        friendly_captains: List[LLMCaptain],
        enemy_admiral: Optional[LLMAdmiral],
    ) -> Any:
        """Get Admiral's decision for the checkpoint."""
        if enemy_admiral is None:
            enemy_admiral = self.beta_mcp if admiral.faction == "alpha" else self.alpha_mcp
        self._prepare_admiral_inbox(admiral)
        return admiral.decide(
            simulation=self.simulation,
            captains=friendly_captains,
            enemy_admiral=enemy_admiral,
            battle_image_png=self._render_admiral_frame(admiral),
        )

    def _run_admiral_decisions(
        self,
        jobs: List[Tuple[str, LLMAdmiral, List[LLMCaptain], Optional[LLMAdmiral]]],
    ) -> List[Any]:
        """
        Run each (faction, admiral, captains, enemy_admiral) job's decision.

        With two LLM admirals and parallel_llm on, both sides decide
        concurrently. This is also fairer than the old fixed order: neither
        admiral gets to observe state the other set earlier in the SAME
        checkpoint (e.g. a just-proposed draw).
        """
        if self.config.parallel_llm and len(jobs) > 1:
            frames = [self._render_admiral_frame(admiral) for _, admiral, _, _ in jobs]
            for _, admiral, _, _ in jobs:
                self._prepare_admiral_inbox(admiral)
            with ThreadPoolExecutor(
                max_workers=len(jobs),
                thread_name_prefix="admiral-decide",
            ) as pool:
                futures = [
                    pool.submit(
                        admiral.decide,
                        simulation=self.simulation,
                        captains=captains,
                        enemy_admiral=enemy,
                        battle_image_png=frame,
                    )
                    for (_, admiral, captains, enemy), frame in zip(jobs, frames)
                ]
                return [f.result() for f in futures]
        return [
            self._get_admiral_decision(admiral, captains, enemy)
            for _, admiral, captains, enemy in jobs
        ]

    def _run_captain_decisions(
        self,
        captain_entries: List[Tuple[str, LLMCaptain, str]],
        admiral_orders: Dict[str, List[Any]],
        record: bool = True,
    ) -> Dict[str, List[Any]]:
        """
        Deliver orders and collect every listed captain's decision.

        Each captain's decide/discuss/retry chain is independent of the other
        captains' (commands are applied only after everyone has decided), so
        with parallel_llm the chains run concurrently and a checkpoint costs
        one captain's wall-clock instead of the fleet's sum. Order delivery
        and reporting stay sequential in fleet order.
        """
        # A crew incapacitated by plume radiation (src/drive_plume.py) decides
        # nothing: no captain call, no order applied. An admiral order to it
        # comes back as an UNABLE report whose compliance says "not executable".
        crew_out = [entry for entry in captain_entries
                    if getattr(self.simulation.get_ship(entry[0]), 'crew_incapacitated', False) is True]
        if crew_out:
            captain_entries = [entry for entry in captain_entries if entry not in crew_out]
        self._apply_admiral_headings(captain_entries, admiral_orders)
        self._deliver_fleet_messages(captain_entries)
        # Experiment plumbing (cmdrun): per-turn captain effort and the
        # quiet-turn policy. A no-op unless BattleConfig.effort_policy or
        # .quiet_turns is set.
        skipped: Dict[str, str] = {}
        if getattr(self, "_policy_clients", None) or self.config.quiet_turns:
            skipped = self._plan_captain_turns(captain_entries, admiral_orders)
        clock = self._admiral_battle_clock()
        for ship_id, captain, faction in captain_entries:
            captain.clear_admiral_context()
            # The battle clock line of the captain's turn (fleet_intel.battle_clock).
            captain.battle_clock = (self.checkpoint_count, clock) if clock else None
            captain.fleet_channel = self.fleet_communication
            # Every fleet-mate's orders this checkpoint (ORDERED TARGETS line).
            captain.fleet_orders = {sid: admiral_orders[sid] for sid, _, f in captain_entries
                                    if f == faction and sid in admiral_orders}
            if ship_id in admiral_orders:
                orders = admiral_orders[ship_id]
                admiral = self.alpha_admiral if faction == "alpha" else self.beta_admiral
                # No hasattr guard: a missing attribute is a bug that must
                # surface, not silently degrade to "no directive".
                directive = getattr(admiral, "last_directive", None) if admiral else None
                # last_directive holds THIS checkpoint's directive only ("" when
                # the directive call failed). One issued for an earlier sim time
                # is stale and is never handed over as current (ADM-02: beta's
                # captains flew the T+180 directive through the T+210 merge).
                issued = getattr(admiral, "last_directive_t", None) if admiral else None
                if directive and issued is not None and issued != self.simulation.current_time:
                    directive = ""
                captain.receive_admiral_orders(orders, directive)

        quiet = [entry for entry in captain_entries if entry[0] in skipped]
        if quiet:
            captain_entries = [entry for entry in captain_entries if entry[0] not in skipped]
        if self.config.verbose:
            for _, captain, _ in captain_entries:
                print(f"  [{captain.ship_name}] {captain.name} deciding...")

        # One job per captain (parallel sides) or per side (sequential
        # sides: its captains one after another, see _decide_side_in_order).
        # The jobs run concurrently with parallel_llm: the two sides never
        # wait for each other.
        jobs: List[Any] = []
        for faction in dict.fromkeys(f for _, _, f in captain_entries):
            side = [entry for entry in captain_entries if entry[2] == faction]
            sequential = self._captain_order_for(faction) == "sequential"
            for _, captain, _ in side:
                captain.sequential_captains = sequential
            if sequential:
                jobs.append(lambda side=side: self._decide_side_in_order(side))
            else:
                jobs.extend((lambda entry=entry: [(entry[0], self._get_captain_decision_with_discussion(*entry))])
                            for entry in side)
        if self.config.parallel_llm and len(jobs) > 1:
            with ThreadPoolExecutor(
                max_workers=min(8, len(jobs)),
                thread_name_prefix="captain-decide",
            ) as pool:
                done = list(pool.map(lambda job: job(), jobs))
        else:
            done = [job() for job in jobs]
        decided = {ship_id: commands for chunk in done for ship_id, commands in chunk}
        results = [decided[ship_id] for ship_id, _, _ in captain_entries]

        all_commands: Dict[str, List[Any]] = {}
        for (ship_id, captain, faction), commands in zip(captain_entries, results):
            all_commands[ship_id] = commands
            if self.config.verbose:
                print(f"  [{captain.ship_name}] -> "
                      f"{self._get_ship_status_line(ship_id, commands)}")
            self._finish_captain_turn(ship_id, captain, faction, commands,
                                      admiral_orders.get(ship_id), record=record)
        for ship_id, captain, faction in quiet:
            all_commands[ship_id] = self._skip_captain_turn(ship_id, captain, faction, skipped[ship_id])
        for ship_id, captain, faction in crew_out:
            all_commands[ship_id] = []
            report = self._build_captain_report(ship_id, captain, faction, [],
                                                admiral_orders.get(ship_id))
            if report and self.recorder:
                self.recorder.record_captain_report(
                    self.simulation.current_time, ship_id, report,
                    answers_order_event_id=None, decision_event_id=None)
        return all_commands

    def _captain_order_for(self, faction: str) -> str:
        """'sequential' or 'parallel' for this side's captains (BattleConfig.
        captain_order; auto: sequential exactly when the side has no LLM
        admiral - an admiral already coordinates its captains)."""
        order = getattr(self.config, "captain_order", None)
        if order in ("sequential", "parallel"):
            return order
        return "parallel" if self._llm_admiral(faction) is not None else "sequential"

    def captain_turn_order(self, side: List[Tuple[str, Any, str]]) -> List[Tuple[str, Any, str]]:
        """
        The order a sequential side's captains decide in this checkpoint:
        ship ids in natural order (alpha_2 before alpha_10), rotated by one
        place per checkpoint. Deterministic and independent of how the
        entries were listed; every captain goes first, and last, equally
        often over a battle (the last one sees the most, the first one sets
        the plan); each side applies the same rule to its own ships, and the
        sides never see each other's turns, so neither is favoured.
        """
        def key(entry):
            head, _, tail = entry[0].rpartition("_")
            return (head, int(tail)) if tail.isdigit() else (entry[0], 0)
        ordered = sorted(side, key=key)
        if not ordered:
            return ordered
        shift = self.checkpoint_count % len(ordered)
        return ordered[shift:] + ordered[:shift]

    def _decide_side_in_order(self, side: List[Tuple[str, Any, str]]) -> List[Tuple[str, List[Any]]]:
        """
        One side's captains, one after another (captain_order sequential).
        Before each decides it gets `peer_turns`: what the captains before it
        ordered THIS checkpoint (captain.peer_turn_summary) - their fleet
        signals (those addressed to it or to all), target, launches and
        maneuver. The engine state is the start-of-checkpoint snapshot for
        all of them: nothing is applied until every captain of both sides
        has decided. No extra calls.
        """
        order = self.captain_turn_order(side)
        channel = self.fleet_communication
        before: List[Dict[str, Any]] = []
        out: List[Tuple[str, List[Any]]] = []
        for position, (ship_id, captain, faction) in enumerate(order):
            mine = []
            for turn in before:
                turn = dict(turn)
                signals = []
                for sig in turn.get("signals") or []:
                    to = sig.get("to") or "ALL"
                    if channel is not None:
                        try:
                            res = channel.resolve(turn["ship_id"], to, friendly_only=True)
                            if ship_id not in (res.recipient_ids or []):
                                continue
                        except Exception:  # noqa: BLE001 - show it rather than lose it
                            pass
                    signals.append(sig)
                turn["signals"] = signals
                mine.append(turn)
            captain.peer_turns = mine
            captain.peer_turn_position = (position + 1, len(order))
            commands = self._get_captain_decision_with_discussion(ship_id, captain, faction)
            out.append((ship_id, commands))
            try:
                before.append(captain.peer_turn_summary(ship_id, self.simulation, commands))
            except Exception as e:  # noqa: BLE001 - the next captain just sees less
                print(f"[RUNNER] peer turn summary failed for {ship_id}: {e}")
        return out

    def _apply_admiral_headings(
        self,
        captain_entries: List[Tuple[str, LLMCaptain, str]],
        admiral_orders: Dict[str, List[Any]],
    ) -> None:
        """
        Fly admiral HEADING orders at once, before the captains decide.

        A structured heading (issue_order heading/throttle) is a maneuver, not
        advice: it is injected as the ship's HEADING and the captain sees it as
        already applied (a captain maneuver still overrides it). Orders that
        inherit an "all ships" heading are expanded together through
        formation_heading_maneuvers: every hull's throttle is matched to the
        slowest hull's acceleration and the burn starts when the slowest has
        turned, so the formation holds.
        """
        from ..simulation import Maneuver, ManeuverType
        from .range_control import formation_heading_maneuvers
        from .maneuver_orders import (
            ManeuverArgError, apply_admiral_spec, fleet_heading_vector)

        formations: Dict[Tuple[Any, ...], List[Tuple[Any, Any]]] = {}
        for ship_id, _captain, faction in captain_entries:
            orders = [o for o in admiral_orders.get(ship_id, [])
                      if isinstance(getattr(o, "heading", None), dict)
                      or getattr(o, "maneuver", None)]
            ship = self.simulation.get_ship(ship_id)
            if not orders or ship is None:
                continue
            order = orders[-1]
            throttle = 1.0 if order.throttle is None else float(order.throttle)
            spec = getattr(order, "maneuver", None)
            if spec:
                order.maneuver_error = None
                order.maneuver_applied = None
            if spec and spec.get("maneuver_type") != "HEADING":
                # Structured maneuver (INTERCEPT standoff, HOLD_RANGE, EVADE,
                # ...): each ship flies its own, "all ships" included.
                if not apply_admiral_spec(self.simulation, ship, order, spec, throttle):
                    if self.config.verbose:
                        print(f"  [{ship_id}] admiral maneuver not applied: "
                              f"{order.maneuver_error}")
                continue
            if spec and spec.get("burn_mode") == "continuous":
                # Each hull starts now at its own ordered throttle.
                order.formation = False
            if getattr(order, "formation", False) is True:
                if spec and (spec.get("toward_point") or spec.get("toward_ship")):
                    # Grouped without evade: a per-ship evade overlay still
                    # flies in the same throttle-matched formation.
                    key = (faction, tuple(sorted((k, repr(v)) for k, v in spec.items()
                                                 if k != "evade")),
                           repr(order.heading), round(throttle, 6))
                else:
                    # A plain heading (an evade-only spec included: it flies
                    # with the rest of the formation, overlay on top).
                    if not isinstance(order.heading, dict):
                        order.maneuver_error = "no heading to fly"
                        continue
                    key = (faction,
                           tuple(round(float(order.heading.get(k, 0.0)), 6) for k in "xyz"),
                           round(throttle, 6))
                formations.setdefault(key, []).append((ship, order))
                continue
            if spec:
                # HEADING to a point / ship (flies there and stops), or a
                # heading with the evasion overlay.
                if not apply_admiral_spec(self.simulation, ship, order, spec, throttle):
                    if self.config.verbose:
                        print(f"  [{ship_id}] admiral heading not applied: "
                              f"{order.maneuver_error}")
                continue
            maneuver = Maneuver(
                maneuver_type=ManeuverType.HEADING,
                start_time=self.simulation.current_time,
                duration=getattr(self.simulation, "decision_interval", 30.0),
                throttle=throttle,
                heading_direction=dict(order.heading),
            )
            if self.simulation.inject_command(ship_id, maneuver):
                order.applied_throttle = throttle

        for key, members in formations.items():
            throttle = key[-1]
            ships = [ship for ship, _ in members]
            first = members[0][1]
            spec = getattr(first, "maneuver", None)
            heading = first.heading
            error = None
            if spec and (spec.get("toward_point") or spec.get("toward_ship")):
                # One heading from the fleet centre: re-aiming every hull at
                # the point on its own would collapse the formation.
                try:
                    heading = fleet_heading_vector(self.simulation, ships, spec)
                except ManeuverArgError as e:
                    heading, error = None, str(e)
            if not isinstance(heading, dict):
                for _ship, order in members:
                    if getattr(order, "maneuver", None):
                        order.maneuver_error = error or "no heading to fly"
                continue
            maneuvers = formation_heading_maneuvers(
                self.simulation, ships, heading, throttle)
            for ship, order in members:
                maneuver = maneuvers.get(ship.ship_id)
                if maneuver is None:
                    continue
                evade = (getattr(order, "maneuver", None) or {}).get("evade")
                if evade:
                    maneuver.evade = evade
                if not isinstance(order.heading, dict):
                    order.heading = dict(maneuver.heading_direction)
                if self.simulation.inject_command(ship.ship_id, maneuver):
                    order.applied_throttle = maneuver.throttle

    def _ships_meta(self) -> Dict[str, Dict[str, str]]:
        """ship_id -> {name, type, faction} for the tactical renderer."""
        meta: Dict[str, Dict[str, str]] = {}
        for faction, ships, captains in (
            ("alpha", self.alpha_ships, self.alpha_captains),
            ("beta", self.beta_ships, self.beta_captains),
        ):
            for ship_id, ship in ships.items():
                captain = captains.get(ship_id)
                meta[ship_id] = {
                    "name": getattr(ship, "name", None) or ship_id,
                    "type": captain.config.ship_type if captain else "",
                    "faction": faction,
                }
        return meta

    def _find_ship_id_by_name(self, name: str, faction: str) -> Optional[str]:
        """Find ship_id by ship name within a faction."""
        ships = self.alpha_ships if faction == "alpha" else self.beta_ships
        for ship_id, ship in ships.items():
            if getattr(ship, 'name', ship_id) == name or ship_id == name:
                return ship_id
        return None

    def _record_admiral_intent(self, admiral, decision, faction):
        if not self.recorder or not admiral:
            return
        directive = getattr(decision, 'fleet_directive', None)
        if directive:
            self.recorder.record_admiral_directive(self.simulation.current_time, admiral.name, faction, directive)
        # A checkpoint without a directive is a visible event, not a silence
        # (the ticker used to print "(no new directive)" for a truncated call).
        failure = getattr(decision, 'directive_failure', None)
        recovered = getattr(decision, 'directive_recovered', None)
        if isinstance(failure, str) and failure:
            self.recorder.record(self.simulation.current_time, 'admiral_directive_failed',
                                 admiral_name=admiral.name, faction=faction, reason=failure)
        elif isinstance(recovered, str) and recovered:
            self.recorder.record(self.simulation.current_time, 'admiral_directive_retried',
                                 admiral_name=admiral.name, faction=faction, reason=recovered)
        self._report_admiral_plan_update(admiral, decision, faction)
        for order in decision.fleet_orders:
            sid = self._find_ship_id_by_name(order.target_ship_id, faction) or order.target_ship_id
            extra = {}
            if isinstance(getattr(order, "heading", None), dict):
                extra = {"heading": order.heading, "throttle": order.throttle,
                         "formation": bool(getattr(order, "formation", False))}
            if getattr(order, "maneuver", None):
                extra.update(maneuver=order.maneuver, throttle=order.throttle,
                             formation=bool(getattr(order, "formation", False)))
            self.recorder.record_admiral_order(self.simulation.current_time, admiral.name, sid,
                order.target_ship_id, order.order_text, order.priority, order.suggested_target,
                torpedo_target=getattr(order, "torpedo_target", None), torpedo_salvo=getattr(order, "torpedo_salvo", None),
                **extra)
        fleet_heading = getattr(decision, "fleet_heading", None)
        if isinstance(getattr(fleet_heading, "heading", None), dict):
            extra = ({"maneuver": fleet_heading.maneuver}
                     if getattr(fleet_heading, "maneuver", None) else {})
            self.recorder.record_admiral_order(self.simulation.current_time, admiral.name, "all ships",
                "all ships", fleet_heading.order_text, fleet_heading.priority, None,
                heading=fleet_heading.heading, throttle=fleet_heading.throttle, formation=True,
                **extra)
        elif getattr(fleet_heading, "maneuver", None):
            self.recorder.record_admiral_order(self.simulation.current_time, admiral.name, "all ships",
                "all ships", fleet_heading.order_text, fleet_heading.priority, None,
                maneuver=fleet_heading.maneuver, throttle=fleet_heading.throttle, formation=True)

    def _report_admiral_plan_update(
        self,
        admiral: LLMAdmiral,
        decision: Any,
        faction: str,
    ) -> None:
        """Print and record a standing-plan change from an admiral's decision."""
        plan = getattr(decision, "battle_plan_update", None)
        if not plan:
            return
        if self.config.verbose:
            print(f"    Standing plan updated:")
            for line in plan.strip().split('\n'):
                print(f"      {line}")
        if self.recorder:
            self.recorder.record_admiral_plan(
                timestamp=self.simulation.current_time,
                admiral_name=admiral.name,
                faction=faction,
                plan=plan,
            )

    def _get_captain_decision_with_discussion(
        self,
        ship_id: str,
        captain: LLMCaptain,
        faction: str,
    ) -> List[Any]:
        """
        Get captain's decision, handling Admiral discussions.

        If the captain asks its Admiral (discuss_with_admiral), the Admiral
        answers with a live battle context and the captain decides again with
        the answer as a [CLARIFICATION] order. This repeats while the captain
        keeps asking and has exchanges left (captain.max_discussion_exchanges,
        the count the tool advertises - the old loop honoured only the first
        and silently dropped the second). Every question in one turn is
        answered before the re-decide.
        """
        admiral = self.alpha_admiral if faction == "alpha" else self.beta_admiral

        # Get initial decision
        commands = captain.decide(ship_id, self.simulation)

        # Separate tactical commands from discussion requests
        # Tactical commands are things like maneuvers, fire commands, etc.
        from ..simulation import Maneuver
        from .admiral import AdmiralOrder

        def is_tactical_command(cmd):
            # Maneuver objects are tactical commands
            if isinstance(cmd, Maneuver):
                return True
            # Dict commands - check if not a discussion/response type
            if isinstance(cmd, dict):
                cmd_type = cmd.get('type', '')
                return cmd_type not in ('discuss_with_admiral', 'discussion_limit_reached', 'respond_to_orders')
            # Other object types (e.g., dataclasses) are tactical commands
            return True

        def questions_in(cmds):
            return [c for c in cmds if isinstance(c, dict) and c.get('type') == 'discuss_with_admiral']

        def redecide():
            # Same checkpoint: drop the superseded turn's bookkeeping, and keep
            # its comms (outbox, report) unless the new pass replaces them.
            earlier = captain.take_comms_pass()
            captain.revert_last_decision()
            new = captain.decide(ship_id, self.simulation)
            captain.restore_comms_pass(earlier)
            return new

        tactical = [c for c in commands if is_tactical_command(c)]
        discussed = False
        rounds = 0
        while admiral and questions_in(commands) and rounds < captain.max_discussion_exchanges:
            rounds += 1
            discussed = True
            for cmd in questions_in(commands):
                question = cmd.get('question', '')
                exchange = cmd.get('exchange_number', 1)

                if self.config.verbose:
                    print(f"    [DISCUSS] {captain.name} asks Admiral:")
                    for line in question.split('\n'):
                        print(f"      {line}")

                response = admiral.respond_to_captain(
                    captain_ship_name=captain.ship_name,
                    question=question,
                    simulation=self.simulation,
                    ship_id=ship_id,
                )

                if self.config.verbose:
                    print(f"    [ADMIRAL] {admiral.name} responds:")
                    for line in response.split('\n'):
                        print(f"      {line}")

                if self.recorder:
                    self.recorder.record_captain_admiral_discussion(
                        timestamp=self.simulation.current_time,
                        ship_id=ship_id,
                        captain_name=captain.name,
                        admiral_name=admiral.name,
                        captain_question=question,
                        admiral_response=response,
                        exchange_number=exchange,
                    )
                self._record_discussion_comms(ship_id, captain, admiral, question, response)
                captain.discussions.append({
                    "t": self.simulation.current_time, "question": question, "answer": response})

                # The answer reaches the captain as an order it re-decides on.
                captain.admiral_orders.append(AdmiralOrder(
                    target_ship_id=ship_id,
                    target_ship_name=captain.ship_name,
                    order_text=f"[CLARIFICATION] {response}",
                    priority="NORMAL",
                    suggested_target=None,
                ))

            commands = redecide()
            new_tactical = [c for c in commands if is_tactical_command(c)]
            # Captain only acknowledged: keep the previous tactical commands.
            if new_tactical:
                tactical = new_tactical

        if discussed and not tactical:
            # No commands at all - force captain to decide again with explicit reminder
            if self.config.verbose:
                print(f"    [RETRY] {captain.name} must issue tactical commands...")
            captain.admiral_orders.append(AdmiralOrder(
                target_ship_id=ship_id,
                target_ship_name=captain.ship_name,
                order_text=self._force_retry_text(captain),
                priority="CRITICAL",
                suggested_target=None,
            ))
            tactical = [c for c in redecide() if is_tactical_command(c)]
            if not tactical and self.config.verbose:
                # Still nothing - warn and continue with empty commands (will drift)
                print(f"    [WARNING] {captain.name} still issued no tactical commands after retry")

        # Discussion markers never reach the engine. Outgoing comms are routed
        # by _finish_captain_turn, sequentially after every captain decided.
        return tactical

    @staticmethod
    def _force_retry_text(captain: LLMCaptain) -> str:
        """Last-resort order after a discussion produced no commands; names only
        the tools this hull has (a corvette has no set_weapons_order)."""
        from .prompts import ship_has_guns
        cfg = getattr(captain, "config", None)
        ship_type = getattr(cfg, "ship_type", None)
        fleet_data = getattr(cfg, "fleet_data", None)
        tools = ["set_maneuver (or set_heading)", "set_primary_target"]
        if ship_has_guns(ship_type, fleet_data):
            tools.append("set_weapons_order")
        if getattr(cfg, "has_torpedoes", False):
            tools.append("launch_torpedo if you have a solution")
        return ("[CRITICAL] No commands issued yet this checkpoint. Call " + ", ".join(tools)
                + " NOW - words alone leave your ship drifting.")

    def _all_captains(self) -> List[LLMCaptain]:
        """Every captain in the battle, in 1v1 or fleet mode."""
        captains = list(self.alpha_captains.values()) + list(self.beta_captains.values())
        if captains:
            return captains
        return [c for c in (self.alpha_captain, self.beta_captain) if c]

    def _clear_captain_hit_logs(self) -> None:
        """
        Reset the per-interval DAMAGE TAKEN log.

        Called at the END of a checkpoint so that what a captain sees at the next
        checkpoint is exactly the damage taken during the interval just fought.
        `clear_recent_hits` previously had no callers at all.
        """
        for captain in self._all_captains():
            captain.clear_recent_hits()



def load_fleet_data(path: Optional[str] = None) -> Dict[str, Any]:
    """Load fleet data from JSON file."""
    if path is None:
        path = Path(__file__).parent.parent.parent / "data" / "fleet_ships.json"
    else:
        path = Path(path)

    with open(path) as f:
        return json.load(f)

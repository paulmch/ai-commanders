"""Battle recording, trace serialization, scoring, and victory evaluation mixin for LLMBattleRunner."""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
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

class _RunnerRecordingMixin:
    def _record_captain_decision(
        self,
        ship_id: str,
        captain: LLMCaptain,
        commands: List[Any],
        report: Optional[Dict[str, Any]] = None,
    ) -> Optional[Any]:
        """
        Record captain's decision to battle recording.

        `report` is the captain_report filed for this decision (explicit or
        implicit); its one-line text is the decision's acknowledgment.
        """
        from ..simulation import Maneuver
        from .fleet_comms import report_text

        ship = self.simulation.get_ship(ship_id)
        if not ship or not self.recorder:
            return None

        # Extract maneuver info
        maneuver_type = "DRIFT"
        throttle = 0.0
        target_id = ship.primary_target_id
        target_name = None
        for cmd in commands:
            if isinstance(cmd, dict) and cmd.get('type') == 'set_target':
                target_id = cmd.get('target_id')

        for cmd in commands:
            if isinstance(cmd, Maneuver):
                maneuver_type = cmd.maneuver_type.name
                throttle = cmd.throttle
                if not target_id:
                    target_id = cmd.target_id
                break
        else:
            # No maneuver of its own: an admiral HEADING order applied this
            # checkpoint is what the ship flies.
            current = ship.current_maneuver
            if current is not None and current.start_time == self.simulation.current_time:
                maneuver_type = current.maneuver_type.name
                throttle = current.throttle

        # Get target name
        if target_id:
            target_ship = self.simulation.get_ship(target_id)
            if target_ship:
                target_name = getattr(target_ship, 'name', target_id)

        # Get radiator state: the ordered one, else the engine's current one
        # (an auto-mode order is resolved by the engine's rule layer).
        radiators_extended = bool(ship.radiators_extended)
        for cmd in commands:
            if (isinstance(cmd, dict) and cmd.get('type') == 'set_radiators'
                    and str(cmd.get('mode') or 'manual').lower() != 'auto'):
                radiators_extended = bool(cmd.get('extend', False))
                break

        # The acknowledgment is the captain's report to its Admiral (it used to
        # read `last_acknowledgment`, which nothing ever set: always null).
        if report is None and getattr(captain, 'order_response', None):
            report = captain.order_response
        acknowledgment = report_text(report)

        from ..replay_evidence import json_value
        at_time = [e for e in self.recorder.events if e.timestamp == self.simulation.current_time]
        faction = ship.faction
        parents = [e.event_id for e in at_time if
                   (e.ship_id == ship_id and e.event_type in ('model_call', 'admiral_order', 'captain_admiral_discussion'))
                   or (e.event_type in ('admiral_directive', 'admiral_plan') and e.data.get('faction') == faction)]
        event = self.recorder.record_captain_decision(
            timestamp=self.simulation.current_time,
            ship_id=ship_id,
            captain_name=captain.name,
            ship_name=captain.ship_name,
            maneuver_type=maneuver_type,
            throttle=throttle,
            target_id=target_id,
            target_name=target_name,
            radiators_extended=radiators_extended,
            acknowledgment=acknowledgment,
            commands=json_value(commands),
            tool_calls=json_value(getattr(captain, 'last_requested_tool_calls', getattr(captain, 'last_tool_calls', [])) or []),
            tool_errors=list(getattr(captain, 'pending_tool_errors', []) or []),
            parent_event_ids=parents, faction=faction,
            model=getattr(captain.config, 'model', 'heuristic'),
            call_failed=bool(getattr(captain, 'last_call_failed', False)),
            report_status=report.get('status') if report else None,
        )
        if event.event_id:
            self.simulation.evidence.decisions[ship_id] = event.event_id

        # Captain's log notes ride along with the decision's tool calls.
        for tc in getattr(captain, 'last_tool_calls', None) or []:
            if tc.name == "log_note" and tc.arguments.get("note"):
                self.recorder.record_captain_log(
                    timestamp=self.simulation.current_time,
                    ship_id=ship_id,
                    captain_name=captain.name,
                    note=str(tc.arguments["note"]),
                )
        return event

    def _log_fleet_decision(self, all_commands: Dict[str, List[Any]]) -> None:
        """Log fleet decision point."""
        log_entry = {
            "checkpoint": self.checkpoint_count,
            "time": self.simulation.current_time,
            "commands_by_ship": {
                ship_id: len(cmds)
                for ship_id, cmds in all_commands.items()
            },
        }

        # Add ship states
        for ship_id in list(self.alpha_ships.keys()) + list(self.beta_ships.keys()):
            ship = self.simulation.get_ship(ship_id)
            if ship:
                log_entry[f"{ship_id}_hull"] = ship.hull_integrity

        self.decision_log.append(log_entry)

    def _fleet_draw_agreed(self) -> bool:
        """
        True when one Admiral proposed a fleet draw and the other accepted it.

        Two bugs lived here. First, every consumer read ``admiral.proposed_draw``
        via ``getattr(..., False)`` while LLMAdmiral actually sets
        ``has_proposed_draw`` / ``has_accepted_draw`` - the default silenced the
        mismatch and admiral-level draws could never end a battle. Second, the old
        condition required BOTH sides to propose, which is not what the tools
        model: a draw is propose + accept, exactly as the MCP path already checks.
        Attributes are now read directly so a future rename fails loudly.
        """
        alpha = self.alpha_mcp or self.alpha_admiral
        beta = self.beta_mcp or self.beta_admiral
        if not (alpha and beta):
            return False
        return (
            (alpha.has_proposed_draw and beta.has_accepted_draw)
            or (beta.has_proposed_draw and alpha.has_accepted_draw)
        )

    def _is_fleet_battle_over(self) -> bool:
        """Check if fleet battle should end."""
        if self.simulation is None:
            return True

        # Check if all ships on one side are destroyed/surrendered
        alpha_active = any(
            not ship.is_destroyed and not getattr(ship, 'is_surrendered', False)
            for ship in self.alpha_ships.values()
        )
        beta_active = any(
            not ship.is_destroyed and not getattr(ship, 'is_surrendered', False)
            for ship in self.beta_ships.values()
        )

        if not alpha_active or not beta_active:
            return True

        # A fleet that can no longer deal damage (battle damage wrecked every
        # gun and tube, nothing of its own still in flight) has lost the fight.
        if self._combat_ineffective_outcome() is not None:
            return True

        # Check for mutual Admiral draw
        if self._fleet_draw_agreed():
            return True

        # In unlimited mode, only destruction/surrender/draw can end battle
        if self.config.unlimited_mode:
            return False

        # Time limit
        time_limit = self.fleet_config.time_limit_s if self.fleet_config else self.config.time_limit_s
        if self.simulation.current_time >= time_limit:
            return True

        return False

    def _combat_ineffective_outcome(self) -> Optional[tuple]:
        """
        (outcome, winner, reason) once a fleet that could deal damage at the
        start of the battle no longer can (src/battle_damage.side_can_deal_damage:
        no operational gun with ammunition, no tube with rounds, no torpedo or
        slug of its own in flight); None while the fight is still on.

        The side that can still fight wins. If neither can, the battle ends on
        points (the tactical-advantage verdict, which may itself be a draw).
        A fleet that was unarmed from the start never triggers this, so a
        config with deliberately unarmed hulls plays out as before.
        """
        if self.simulation is None or not self.alpha_ships or not self.beta_ships:
            return None
        from ..battle_damage import side_can_deal_damage
        can = {
            "alpha": side_can_deal_damage(self.simulation, self.alpha_ships.values()),
            "beta": side_can_deal_damage(self.simulation, self.beta_ships.values()),
        }
        armed = getattr(self, "_fleet_armed_at_start", None)
        if armed is None:
            # Latched on the first look (before the first tick).
            armed = self._fleet_armed_at_start = dict(can)
        disarmed = [side for side in ("alpha", "beta") if armed[side] and not can[side]]
        if not disarmed:
            return None
        if len(disarmed) == 1:
            other = "beta" if disarmed[0] == "alpha" else "alpha"
            if can[other]:
                outcome = (BattleOutcome.ALPHA_VICTORY if other == "alpha"
                           else BattleOutcome.BETA_VICTORY)
                return (outcome, other,
                        f"{disarmed[0].title()} fleet combat-ineffective "
                        f"(no weapon left that can deal damage)")
        outcome, winner, reason = self._evaluate_fleet_tactical_advantage()
        return outcome, winner, f"Both fleets combat-ineffective - on points: {reason}"

    def _fleet_loss_reason(self, faction: str) -> str:
        """
        How a fleet with no ship left in the fight was lost (result reason):
        "<Side> fleet eliminated" when every ship was destroyed (a dying
        hulk counts as destroyed), "<Side> fleet surrendered (N ships struck
        their colours)" when none was destroyed, and "<Side> fleet destroyed
        or surrendered (D destroyed, S surrendered)" for a mix.
        """
        ships = (self.alpha_ships if faction == "alpha" else self.beta_ships).values()
        # Destroyed first: an MCP fleet surrender flags dead ships too.
        destroyed = sum(1 for s in ships if s.is_destroyed or getattr(s, 'is_dying', False))
        surrendered = sum(1 for s in ships
                          if not (s.is_destroyed or getattr(s, 'is_dying', False))
                          and getattr(s, 'is_surrendered', False))
        side = faction.title()
        if surrendered == 0:
            return f"{side} fleet eliminated"
        if destroyed == 0:
            plural = "ship" if surrendered == 1 else "ships"
            return (f"{side} fleet surrendered ({surrendered} {plural} struck "
                    f"{'its' if surrendered == 1 else 'their'} colours)")
        return (f"{side} fleet destroyed or surrendered "
                f"({destroyed} destroyed, {surrendered} surrendered)")

    def _evaluate_fleet_result(self) -> BattleResult:
        """Evaluate final fleet battle result."""
        # Every fleet loop (sync, async, MCP HTTP) ends here: the last
        # checkpoint's orders fly their interval first (FLIES_LAST_ORDERS).
        if self.checkpoint_count >= self.config.max_checkpoints:
            self._fly_last_orders(fleet_mode=True)
        # Count active ships
        alpha_active = sum(
            1 for ship in self.alpha_ships.values()
            if not ship.is_destroyed and not getattr(ship, 'is_dying', False)
            and not getattr(ship, 'is_surrendered', False)
        )
        beta_active = sum(
            1 for ship in self.beta_ships.values()
            if not ship.is_destroyed and not getattr(ship, 'is_dying', False)
            and not getattr(ship, 'is_surrendered', False)
        )

        # Determine outcome
        if alpha_active == 0 and beta_active == 0:
            outcome = BattleOutcome.DRAW
            winner = None
            reason = (f"Mutual destruction/surrender: {self._fleet_loss_reason('alpha')}; "
                      f"{self._fleet_loss_reason('beta')}")
        elif alpha_active == 0:
            outcome = BattleOutcome.BETA_VICTORY
            winner = "beta"
            reason = self._fleet_loss_reason("alpha")
        elif beta_active == 0:
            outcome = BattleOutcome.ALPHA_VICTORY
            winner = "alpha"
            reason = self._fleet_loss_reason("beta")
        elif (ineffective := self._combat_ineffective_outcome()) is not None:
            outcome, winner, reason = ineffective
        elif (self.alpha_mcp or self.alpha_admiral) and (self.beta_mcp or self.beta_admiral):
            # Check for mutual draw
            if self._fleet_draw_agreed():
                # Resolve by fleet points
                alpha_points = sum(self._calculate_battle_points(ship) for ship in self.alpha_ships.values())
                beta_points = sum(self._calculate_battle_points(ship) for ship in self.beta_ships.values())
                if alpha_points > beta_points:
                    outcome = BattleOutcome.ALPHA_VICTORY
                    winner = "alpha"
                    reason = f"Draw accepted - Alpha wins on points ({alpha_points:.1f} vs {beta_points:.1f})"
                elif beta_points > alpha_points:
                    outcome = BattleOutcome.BETA_VICTORY
                    winner = "beta"
                    reason = f"Draw accepted - Beta wins on points ({beta_points:.1f} vs {alpha_points:.1f})"
                else:
                    outcome = BattleOutcome.DRAW
                    winner = None
                    reason = "Draw accepted - Perfect tie"
            else:
                # Time limit - evaluate by tactical advantage
                outcome, winner, reason = self._evaluate_fleet_tactical_advantage()
        else:
            # Time limit - evaluate by tactical advantage
            outcome, winner, reason = self._evaluate_fleet_tactical_advantage()
        if getattr(self, "stop_reason", None):
            # Stopped by the spend cap: a partial battle, no verdict.
            outcome, winner, reason = BattleOutcome.DRAW, None, self.stop_reason

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"FLEET BATTLE RESULT: {outcome.value.upper()}")
            print(f"{'='*60}")
            print(f"Winner: {winner or 'None (Draw)'}")
            print(f"Reason: {reason}")
            print(f"Duration: {self.simulation.current_time:.0f}s")
            print(f"Checkpoints: {self.checkpoint_count}")
            print(f"Alpha ships remaining: {alpha_active}/{len(self.alpha_ships)}")
            print(f"Beta ships remaining: {beta_active}/{len(self.beta_ships)}")
            print(f"{'='*60}\n")

        # End recording and save
        if self.recorder:
            # Create a result-like object for the recorder
            class FleetRecordingResult:
                pass
            rec_result = FleetRecordingResult()
            rec_result.winner = winner
            rec_result.reason = reason
            rec_result.outcome = outcome
            rec_result.duration_s = self.simulation.current_time
            rec_result.checkpoints_used = self.checkpoint_count

            # Set fleet-specific fields on recording
            self.recorder.recording.alpha_ships_remaining = alpha_active
            self.recorder.recording.beta_ships_remaining = beta_active

            self._refresh_checkpoint_plans()
            self._record_torpedoes_in_flight()
            if self.recorder.recording is not None:
                if getattr(self, "approach_result", None) is not None:
                    self.recorder.recording.provenance["approach_phase"] = self.approach_result.to_dict()
                if getattr(self, "objective_tracker", None) is not None:
                    self.recorder.recording.provenance["objective_result"] = self.objective_tracker.to_dict()
            self.recorder.end_recording(rec_result, self.simulation.current_time)

            # Save to file
            filename = create_battle_filename(
                self.recorder.recording.alpha_model,
                self.recorder.recording.beta_model,
                compress=self.config.compress_recording,
            )
            filepath = Path(self.config.recording_dir) / filename
            self.recording_file = self.recorder.save(
                str(filepath), compress=self.config.compress_recording)

            if self.config.verbose:
                print(f"Recording saved to: {self.recording_file}")

        # Collect per-ship stats
        alpha_fleet_stats = {
            ship_id: self._collect_stats(ship)
            for ship_id, ship in self.alpha_ships.items()
        }
        beta_fleet_stats = {
            ship_id: self._collect_stats(ship)
            for ship_id, ship in self.beta_ships.items()
        }

        # For backward compatibility, use first ship for legacy stats
        first_alpha = list(self.alpha_ships.values())[0] if self.alpha_ships else None
        first_beta = list(self.beta_ships.values())[0] if self.beta_ships else None

        return BattleResult(
            outcome=outcome,
            winner=winner,
            reason=reason,
            duration_s=self.simulation.current_time,
            checkpoints_used=self.checkpoint_count,
            alpha_stats=self._collect_stats(first_alpha),
            beta_stats=self._collect_stats(first_beta),
            alpha_fleet_stats=alpha_fleet_stats,
            beta_fleet_stats=beta_fleet_stats,
            decision_log=self.decision_log,
            messages=self.fleet_communication.get_all_messages_formatted() if self.fleet_communication else [],
            is_fleet_battle=True,
            recording_file=self.recording_file,
            seed=self.config.seed,
            approach_result=self.approach_result.to_dict() if getattr(self, "approach_result", None) is not None else None,
            objective_result=self.objective_tracker.to_dict() if getattr(self, "objective_tracker", None) is not None else None,
        )

    def _is_battle_over(self, ignore_checkpoint_limit: bool = False) -> bool:
        """Check if battle should end."""
        if self.simulation is None:
            return True

        # Ship destroyed - always ends battle
        alpha = self.simulation.get_ship("alpha")
        beta = self.simulation.get_ship("beta")

        if alpha and alpha.is_destroyed:
            return True
        if beta and beta.is_destroyed:
            return True

        # Communication end (surrender, mutual draw) - always ends battle
        if self.communication and self.communication.is_battle_ended():
            return True

        # In unlimited mode, only destruction/surrender/draw can end battle
        if self.config.unlimited_mode:
            return False

        # Time limit (only in limited mode)
        if self.simulation.current_time >= self.config.time_limit_s:
            return True

        # Checkpoint limit (only in limited mode)
        if not ignore_checkpoint_limit and self.checkpoint_count >= self.config.max_checkpoints:
            return True

        return False

    def _record_opening_frame(self) -> None:
        """A trace frame at T+0 before the first orders (the checkpoint-1 frame)."""
        if not (self.recorder and self.config.record_sim_trace and self.simulation):
            return
        trace = getattr(self.recorder.recording, "sim_trace", None)
        if trace and abs(trace[-1].get("t", -1.0) - round(self.simulation.current_time, 2)) < 1e-6:
            return
        self._record_sim_frame()

    def _fly_last_orders(self, fleet_mode: bool) -> None:
        """
        The last checkpoint's orders fly their full interval (capped by the
        time limit): the battle ends at T+checkpoints x interval.
        """
        if (getattr(self, "stop_reason", None) or self.config.unlimited_mode
                or getattr(self, "_last_orders_flown", False)):
            return
        self._last_orders_flown = True
        over = (self._is_fleet_battle_over if fleet_mode
                else (lambda: self._is_battle_over(ignore_checkpoint_limit=True)))
        if over():
            return
        interval = (self.fleet_config.decision_interval_s if fleet_mode and self.fleet_config
                    else self.config.decision_interval_s)
        for _ in self._advance_to_checkpoint(self.simulation.current_time + interval, fleet_mode=fleet_mode):
            if self.recorder and self.config.record_sim_trace:
                self._record_sim_frame()
            if over():
                break

    def _record_sim_frame(self) -> None:
        """Record current simulation state for detailed analysis."""
        if not self.recorder or not self.simulation:
            return

        # Build ship states - iterate over ALL ships in simulation (including destroyed)
        ships = {}
        for ship_id, ship in self.simulation.ships.items():
            if ship:
                # Get current maneuver type
                maneuver_str = "MAINTAIN"
                if ship.current_maneuver and not ship.is_destroyed:
                    maneuver_str = ship.current_maneuver.maneuver_type.name

                # Get current thrust fraction
                thrust = 0.0
                if ship.current_maneuver and not ship.is_destroyed:
                    thrust = getattr(ship, 'applied_throttle', 0.0)

                # A dying ship has no maneuver, but its torch still sputters:
                # record the throttle the death spiral actually applied so
                # the replay shows the flicker.
                if getattr(ship, 'is_dying', False):
                    maneuver_str = "ADRIFT"
                    thrust = getattr(ship, 'dying_thrust', 0.0)

                # Hull integrity percentage
                hull_pct = 0.0
                if hasattr(ship, 'hull_integrity'):
                    hull_pct = ship.hull_integrity

                # Extract armor thickness per section (plus sectioned lateral panels)
                armor_data = {}
                armor_panels = None
                if hasattr(ship, 'armor') and ship.armor:
                    for loc, armor in ship.armor.sections.items():
                        armor_data[loc.value] = round(armor.thickness_cm, 1)
                    if getattr(ship.armor, 'lateral_panels', None):
                        armor_panels = {
                            k: round(p.thickness_cm, 1)
                            for k, p in ship.armor.lateral_panels.items()
                        }

                ships[ship_id] = {
                    "position": (ship.position.x, ship.position.y, ship.position.z),
                    "velocity": (ship.velocity.x, ship.velocity.y, ship.velocity.z),
                    "forward": (ship.forward.x, ship.forward.y, ship.forward.z),
                    "thrust": thrust,
                    "requested_thrust": ship.current_maneuver.throttle if ship.current_maneuver else 0.0,
                    "execution_mode": getattr(ship, 'execution_mode', 'COAST'),
                    "maneuver": maneuver_str,
                    "is_destroyed": ship.is_destroyed,
                    "is_dying": getattr(ship, 'is_dying', False),
                    "hull_pct": round(hull_pct, 1),
                    "armor": armor_data,
                }
                if armor_panels:
                    ships[ship_id]["armor_panels"] = armor_panels
                if getattr(ship, "is_surrendered", False):
                    ships[ship_id]["surrendered"] = True
                ships[ship_id].update(_thermal_trace_fields(ship))
                # Weapon arcs: hull 'up' (roll included) and per-mount 'tur'
                arcs_fields = getattr(self.simulation, 'arcs_trace_fields', None)
                if arcs_fields is not None:
                    ships[ship_id].update(arcs_fields(ship))

        # Build projectile states
        projectiles = []
        for proj_flight in self.simulation.projectiles:
            proj = proj_flight.projectile
            # Check if any PD is engaging this projectile
            pd_engaged = hasattr(proj, '_pd_ablation') and proj._pd_ablation > 0

            projectiles.append({
                "id": proj_flight.projectile_id,
                "position": (proj.position.x, proj.position.y, proj.position.z),
                "velocity": (proj.velocity.x, proj.velocity.y, proj.velocity.z),
                "mass_kg": proj.mass_kg,
                "source_ship_id": proj_flight.source_ship_id,
                "target_ship_id": proj_flight.target_ship_id,
                "pd_engaged": pd_engaged,
                "pd_ablation_kg": getattr(proj, '_pd_ablation', 0.0),
            })

        # Build torpedo states
        torpedoes = []
        for torp_flight in self.simulation.torpedoes:
            torp = torp_flight.torpedo
            torpedoes.append({
                "id": torp_flight.torpedo_id,
                "position": (torp.position.x, torp.position.y, torp.position.z),
                "velocity": (torp.velocity.x, torp.velocity.y, torp.velocity.z),
                "source_ship_id": torp_flight.source_ship_id,
                # Torpedo exposes `target_id` and `remaining_delta_v_kps`. The
                # transposed name crashed the entire battle the moment a torpedo
                # was launched with --trace on, and the wrong target field would
                # have recorded None for every torpedo.
                "target_ship_id": torp.target_id,
                "dv_remaining_kps": torp.remaining_delta_v_kps,
                "fuel_exhausted": torp.fuel_exhausted,
                "heat_absorbed_j": torp_flight.heat_absorbed_j,
                "is_disabled": torp_flight.is_disabled,
                # Thruster telemetry of the tick just stepped (one sim step
                # per trace frame): main throttle, nose/thrust direction and
                # the lateral RCS thrust vector (direction x throttle).
                "main_throttle": torp.last_main_throttle,
                "terminal_burn": torp.last_terminal_burn,
                "main_direction": (torp.last_main_direction.to_tuple()
                                   if torp.last_main_direction is not None else None),
                "rcs_thrust": torp.last_rcs_thrust.to_tuple(),
                # Launch sequence (src/torpedo_launch.py): phase and nose while
                # the round ejects / separates (absent once its torch burns).
                **({"launch_phase": torp.launch_seq.phase,
                    "nose": torp.launch_seq.nose.to_tuple()}
                   if getattr(torp, "in_launch_sequence", False) else {}),
                **self._torpedo_condition(torp_flight),
            })

        self._enrich_trace_ships(ships)

        tracker = getattr(self, "objective_tracker", None)
        self.recorder.record_sim_frame(
            timestamp=self.simulation.current_time,
            ships=ships,
            projectiles=projectiles,
            torpedoes=torpedoes,
            relay_pt_s=(tracker.alpha_point_seconds, tracker.beta_point_seconds) if tracker else None,
        )

    @staticmethod
    def _torpedo_condition(torp_flight: Any) -> Dict[str, Any]:
        """Heat, leaks and the attitude of a round nobody steers any more
        (src/torpedo_body.py); empty for a healthy one."""
        body = torp_flight.body
        if body is None:
            return {}
        out: Dict[str, Any] = {}
        hot = body.glow()
        if hot:
            out["hot"] = hot
        if body.leaks or body.pressure < 0.95:
            out["pressure"] = body.pressure
        if (hot or torp_flight.is_disabled) and body.nose is not None:
            out["nose"], out["up"] = body.nose.to_tuple(), body.up.to_tuple()
            if torp_flight.is_disabled and body.omega.magnitude > 1e-4:
                out["spin"] = body.omega.to_tuple()
        return out

    def _enrich_trace_ships(self, ships: Dict[str, Dict[str, Any]]) -> None:
        """Add kinematics + the predicted checkpoint plan to trace entries."""
        if not getattr(self.recorder, "_is_recording", True):
            return
        enricher = getattr(self, "_trace_enricher", None)
        if enricher is None:
            from ..trajectory_prediction import TraceEnricher
            interval = (self.fleet_config.decision_interval_s
                        if getattr(self, "fleet_config", None) else self.config.decision_interval_s)
            enricher = self._trace_enricher = TraceEnricher(
                interval, predict=getattr(self.config, "record_predictions", True))
        try:
            enricher.enrich(self.simulation, ships)
        except Exception:
            # A look-ahead bug must never cost a (paid) battle: warn once and
            # keep recording without predictions.
            import traceback
            print("[TRACE] trajectory prediction failed; disabled for this battle")
            traceback.print_exc()
            enricher.predict = False

    def _refresh_checkpoint_plans(self) -> None:
        """
        Re-predict the plans of the frame recorded AT this checkpoint.

        That frame is recorded before the checkpoint's orders exist, so its
        plans fly out the expiring maneuvers and carry "stale": true. Once
        the orders are applied (called when the sim resumes, and before the
        recording ends) the frame is overwritten in place with plans for the
        new orders, so replays carry the right post-order prediction and the
        live /predictions endpoint drops the stale flag.
        """
        enricher = getattr(self, "_trace_enricher", None)
        if enricher is None or not enricher.predict or not self.recorder or not self.simulation:
            return
        trace = getattr(getattr(self.recorder, "recording", None), "sim_trace", None)
        if not trace:
            return
        frame = trace[-1]
        if abs(frame.get("t", -1.0) - round(self.simulation.current_time, 2)) > 1e-6:
            return
        ships = frame.get("ships", {})
        if not any((entry.get("plan") or {}).get("stale") for entry in ships.values()):
            return
        try:
            enricher.refresh_plans(self.simulation, ships)
        except Exception:
            import traceback
            print("[TRACE] trajectory prediction failed; disabled for this battle")
            traceback.print_exc()
            enricher.predict = False

    def _print_status(self) -> None:
        """Print current battle status."""
        alpha = self.simulation.get_ship("alpha")
        beta = self.simulation.get_ship("beta")

        if alpha and beta:
            dist = (alpha.position - beta.position).magnitude / 1000
            print(f"  Distance: {dist:.0f} km")

            # Get armor status for all sections
            from ..combat import HitLocation
            def get_armor(ship, loc):
                sec = ship.armor.get_section(loc) if ship.armor else None
                return sec.thickness_cm if sec else 0

            alpha_nose = get_armor(alpha, HitLocation.NOSE)
            alpha_lat = get_armor(alpha, HitLocation.LATERAL)
            alpha_tail = get_armor(alpha, HitLocation.TAIL)
            beta_nose = get_armor(beta, HitLocation.NOSE)
            beta_lat = get_armor(beta, HitLocation.LATERAL)
            beta_tail = get_armor(beta, HitLocation.TAIL)

            print(f"  Alpha: {alpha.hull_integrity:.0f}% hull, {alpha.thermal_system.heat_percent:.0f}% heat, armor: N{alpha_nose:.0f}/L{alpha_lat:.0f}/T{alpha_tail:.0f}cm, shots: {alpha.shots_fired}, hits: {alpha.hits_scored}")
            print(f"  Beta: {beta.hull_integrity:.0f}% hull, {beta.thermal_system.heat_percent:.0f}% heat, armor: N{beta_nose:.0f}/L{beta_lat:.0f}/T{beta_tail:.0f}cm, shots: {beta.shots_fired}, hits: {beta.hits_scored}")

    def _log_decision(
        self,
        alpha_commands: List[Any],
        beta_commands: List[Any],
    ) -> None:
        """Log decision point."""
        alpha = self.simulation.get_ship("alpha")
        beta = self.simulation.get_ship("beta")

        self.decision_log.append({
            "checkpoint": self.checkpoint_count,
            "time": self.simulation.current_time,
            "alpha_commands": len(alpha_commands),
            "beta_commands": len(beta_commands),
            "alpha_hull": alpha.hull_integrity if alpha else 0,
            "beta_hull": beta.hull_integrity if beta else 0,
        })

    def _calculate_battle_points(self, ship: Any) -> float:
        """
        Calculate battle points for a ship.

        Used for determining winner when both captains agree to draw.
        Points are awarded for:
        - Damage dealt (1 point per GJ)
        - Hull integrity bonus (up to 50 points)
        - Accuracy bonus (up to 20 points)
        - Delta-v remaining bonus (up to 30 points)

        Args:
            ship: Ship to calculate points for

        Returns:
            Total battle points
        """
        if ship is None:
            return 0.0

        points = 0.0

        # Damage dealt (1 point per GJ)
        points += ship.damage_dealt_gj

        # A lost ship keeps the damage it dealt, nothing else. Fleet draws sum
        # this over every hull, and a destroyed ship still carries its last
        # hull integrity and delta-v: a fleet that had lost half its ships
        # could win an agreed draw "on points".
        if (ship.is_destroyed or getattr(ship, 'is_dying', False)
                or getattr(ship, 'is_surrendered', False)):
            return points

        # Hull integrity bonus (up to 50 points)
        points += ship.hull_integrity * 0.5  # 100% hull = 50 points

        # Accuracy bonus (up to 20 points)
        if ship.shots_fired > 0:
            accuracy = ship.hits_scored / ship.shots_fired
            points += accuracy * 20

        # Delta-v remaining bonus (up to 30 points for a full tank of this class)
        budget_kps = ((getattr(self, "fleet_data", None) or {}).get("ships", {})
                      .get(getattr(ship, "ship_type", None), {})
                      .get("performance", {}).get("delta_v_kps") or 500.0)
        remaining_dv_pct = min(1.0, ship.remaining_delta_v_kps / budget_kps)
        points += remaining_dv_pct * 30

        return points

    def _resolve_draw(self, alpha: Any, beta: Any) -> tuple:
        """
        Resolve a mutual draw by calculating battle points.

        The game ends (both captains agreed to draw), but a winner is
        still determined based on battle performance.

        Args:
            alpha: Alpha ship
            beta: Beta ship

        Returns:
            Tuple of (outcome, winner, reason)
        """
        alpha_points = self._calculate_battle_points(alpha)
        beta_points = self._calculate_battle_points(beta)

        # Print points breakdown if verbose
        if self.config.verbose:
            print(f"\n[DRAW RESOLUTION]")
            print(f"  Alpha points: {alpha_points:.1f}")
            print(f"  Beta points: {beta_points:.1f}")

        if alpha_points > beta_points:
            return (
                BattleOutcome.ALPHA_VICTORY,
                "alpha",
                f"Draw accepted - Alpha wins on points ({alpha_points:.1f} vs {beta_points:.1f})"
            )
        elif beta_points > alpha_points:
            return (
                BattleOutcome.BETA_VICTORY,
                "beta",
                f"Draw accepted - Beta wins on points ({beta_points:.1f} vs {alpha_points:.1f})"
            )
        else:
            return (
                BattleOutcome.DRAW,
                None,
                f"Draw accepted - Perfect tie ({alpha_points:.1f} points each)"
            )

    def _evaluate_fleet_tactical_advantage(self) -> tuple:
        """
        Evaluate fleet battle by tactical advantage when time limit reached.

        Calculates a score for each fleet based on:
        - Ships destroyed/surrendered: Major penalty for losses
        - Hull integrity: Remaining health of surviving ships
        - Damage dealt: Combat effectiveness
        - Accuracy: Hit rate

        Returns:
            Tuple of (outcome, winner, reason)
        """
        # Calculate fleet scores (fleet_intel.time_limit_scores: the same
        # additions in the same order, reusable by the admiral's score line)
        from .fleet_intel import time_limit_scores
        alpha_score, beta_score = time_limit_scores(self.alpha_ships.values(),
                                                    self.beta_ships.values())

        # Print breakdown if verbose
        if self.config.verbose:
            print(f"\n[TACTICAL ADVANTAGE EVALUATION]")
            print(f"  Alpha fleet score: {alpha_score:.1f}")
            print(f"  Beta fleet score: {beta_score:.1f}")

        # If an Orbital Relay Objective was active and scored during the final
        # window, resolve mission victory by relay control (solving mutual
        # avoidance / high-speed flyby ties cleanly).
        tracker = getattr(self, "objective_tracker", None)
        if tracker is not None and tracker.scoring_elapsed_s > 0.0:
            relay_winner, relay_reason = tracker.winner()
            if self.config.verbose:
                print(
                    f"  [ORBITAL RELAY] Alpha {tracker.alpha_point_seconds:.0f} pt-s "
                    f"vs Beta {tracker.beta_point_seconds:.0f} pt-s -> {relay_reason}"
                )
            outcome = (
                BattleOutcome.ALPHA_VICTORY
                if relay_winner == "alpha"
                else BattleOutcome.BETA_VICTORY
            )
            return (outcome, relay_winner, relay_reason)

        # Margin for draw (5% of higher score or minimum 5 points)
        margin = max(5.0, max(alpha_score, beta_score) * 0.05)

        if abs(alpha_score - beta_score) < margin:
            return (
                BattleOutcome.DRAW,
                None,
                f"Too close to call ({alpha_score:.1f} vs {beta_score:.1f})"
            )
        elif alpha_score > beta_score:
            return (
                BattleOutcome.ALPHA_VICTORY,
                "alpha",
                f"Alpha tactical advantage ({alpha_score:.1f} vs {beta_score:.1f})"
            )
        else:
            return (
                BattleOutcome.BETA_VICTORY,
                "beta",
                f"Beta tactical advantage ({beta_score:.1f} vs {alpha_score:.1f})"
            )

    def _queue_duel_messages(self, side: str, captain: LLMCaptain, config: LLMCaptainConfig) -> None:
        """1v1: queue every message a captain composed this turn for the other captain."""
        while True:
            msg_data = captain.get_pending_message()
            if not msg_data:
                return
            msg_content = msg_data.get("content", "") if isinstance(msg_data, dict) else str(msg_data)
            msg_recipient = msg_data.get("recipient", "ALL_ENEMIES") if isinstance(msg_data, dict) else "ALL_ENEMIES"

            # Only queue if recipient includes enemies (in 1v1, this is the other captain)
            if msg_recipient in ("ALL", "ALL_ENEMIES", "SPECIFIC"):
                self.communication.queue_message(side, msg_content, self.simulation.current_time)
            if self.recorder:
                self.recorder.record_message(
                    timestamp=self.simulation.current_time,
                    sender_id=side,
                    sender_name=config.name,
                    ship_name=config.ship_name,
                    message=msg_content,
                )
            if self.config.verbose:
                recipient_tag = f" [{msg_recipient}]" if msg_recipient != "ALL_ENEMIES" else ""
                print(f"  [{config.ship_name}] {config.name}{recipient_tag}: \"{msg_content}\"")

    def _evaluate_result(self) -> BattleResult:
        """Evaluate final battle result."""
        alpha = self.simulation.get_ship("alpha")
        beta = self.simulation.get_ship("beta")

        # Check for mutual draw first - resolve by points
        mutual_draw = self.communication.has_mutual_draw() if self.communication else False
        if mutual_draw:
            outcome, winner, reason = self._resolve_draw(alpha, beta)
        else:
            # Determine if at time/checkpoint limit (never true in unlimited mode)
            if self.config.unlimited_mode:
                at_limit = False
            else:
                at_limit = (
                    self.simulation.current_time >= self.config.time_limit_s or
                    self.checkpoint_count >= self.config.max_checkpoints
                )

            outcome, winner, reason = self.evaluator.evaluate(
                alpha=alpha,
                beta=beta,
                alpha_surrendered=self.communication.alpha_surrendered if self.communication else False,
                beta_surrendered=self.communication.beta_surrendered if self.communication else False,
                mutual_draw=False,  # Already handled above
                at_time_limit=at_limit,
            )
        if getattr(self, "stop_reason", None):
            # Stopped by the spend cap: a partial battle, no verdict.
            outcome, winner, reason = BattleOutcome.DRAW, None, self.stop_reason

        # End recording and save
        if self.recorder:
            # Create a result-like object for the recorder
            class RecordingResult:
                pass
            rec_result = RecordingResult()
            rec_result.winner = winner
            rec_result.reason = reason
            rec_result.outcome = outcome
            rec_result.duration_s = self.simulation.current_time
            rec_result.checkpoints_used = self.checkpoint_count

            self._refresh_checkpoint_plans()
            self._record_torpedoes_in_flight()
            if self.recorder.recording is not None:
                if getattr(self, "approach_result", None) is not None:
                    self.recorder.recording.provenance["approach_phase"] = self.approach_result.to_dict()
                if getattr(self, "objective_tracker", None) is not None:
                    self.recorder.recording.provenance["objective_result"] = self.objective_tracker.to_dict()
            self.recorder.end_recording(rec_result, self.simulation.current_time)

            # Save to file
            filename = create_battle_filename(
                self.alpha_config.model,
                self.beta_config.model,
                compress=self.config.compress_recording,
            )
            filepath = Path(self.config.recording_dir) / filename
            self.recording_file = self.recorder.save(
                str(filepath), compress=self.config.compress_recording)

            if self.config.verbose:
                print(f"Recording saved to: {self.recording_file}")

        if self.config.verbose:
            print(f"\n{'='*60}")
            print(f"BATTLE RESULT: {outcome.value.upper()}")
            print(f"{'='*60}")
            print(f"Winner: {winner or 'None (Draw)'}")
            print(f"Reason: {reason}")
            print(f"Duration: {self.simulation.current_time:.0f}s")
            print(f"Checkpoints: {self.checkpoint_count}")
            print(f"{'='*60}\n")

        return BattleResult(
            outcome=outcome,
            winner=winner,
            reason=reason,
            duration_s=self.simulation.current_time,
            checkpoints_used=self.checkpoint_count,
            alpha_stats=self._collect_stats(alpha),
            beta_stats=self._collect_stats(beta),
            decision_log=self.decision_log,
            messages=self.communication.get_all_messages_formatted() if self.communication else [],
            recording_file=self.recording_file,
            seed=self.config.seed,
        )

    def _collect_stats(self, ship: Any) -> Dict[str, Any]:
        """Collect final statistics for a ship."""
        if ship is None:
            return {}

        return {
            "hull_integrity": ship.hull_integrity,
            "is_destroyed": ship.is_destroyed,
            "shots_fired": ship.shots_fired,
            "hits_scored": ship.hits_scored,
            "damage_dealt": ship.damage_dealt_gj,
            "damage_taken": ship.damage_taken_gj,
            "delta_v_remaining": ship.remaining_delta_v_kps,
        }

    def _build_ship_state_dict(self, ship: Any) -> Dict[str, Any]:
        """Build a comprehensive ship state dictionary for recording."""
        from ..combat import HitLocation

        state = {
            "ship_id": ship.ship_id,
            "position": (ship.position.x, ship.position.y, ship.position.z),
            "velocity": (ship.velocity.x, ship.velocity.y, ship.velocity.z),
            "forward": (ship.forward.x, ship.forward.y, ship.forward.z),
            "hull_integrity": ship.hull_integrity,
            "is_destroyed": ship.is_destroyed,
            "shots_fired": ship.shots_fired,
            "hits_scored": ship.hits_scored,
            "damage_dealt_gj": ship.damage_dealt_gj,
            "damage_taken_gj": ship.damage_taken_gj,
            "delta_v_remaining_kps": ship.remaining_delta_v_kps,
        }

        # Thermal
        if ship.thermal_system:
            state["heat_percent"] = ship.thermal_system.heat_percent
            state["heatsink_energy_gj"] = ship.thermal_system.heatsink.current_heat_gj
            state["heatsink_capacity_gj"] = ship.thermal_system.heatsink.capacity_gj
            state["radiators_extended"] = ship.thermal_system.radiators_extended
            state["radiator_mode"] = ship.thermal_system.radiator_mode
            state["radiator_health_pct"] = round(ship.thermal_system.radiators.health_percent, 1)
            state["heat_rate_mw"] = round(ship.thermal_system.heat_rate_gw * 1000.0, 1)
        else:
            state["heat_percent"] = 0
            state["radiators_extended"] = False

        # Armor
        if ship.armor:
            armor_state = {}
            for section_name in ["nose", "lateral", "tail"]:
                try:
                    section = ship.armor.get_section(HitLocation[section_name.upper()])
                    if section:
                        armor_state[section_name] = {
                            "thickness_cm": section.thickness_cm,
                            "original_cm": section.original_thickness_cm if hasattr(section, 'original_thickness_cm') else section.thickness_cm,
                        }
                except (KeyError, AttributeError):
                    pass
            state["armor"] = armor_state

        # Weapons ammo (if available)
        if hasattr(ship, 'weapons') and ship.weapons:
            weapons_state = {}
            for slot, weapon in ship.weapons.items():
                weapon_info = {
                    "type": type(weapon).__name__,
                }
                if hasattr(weapon, 'ammo_remaining'):
                    weapon_info["ammo_remaining"] = weapon.ammo_remaining
                if hasattr(weapon, 'ammo_capacity'):
                    weapon_info["ammo_capacity"] = weapon.ammo_capacity
                if hasattr(weapon, 'cooldown_remaining'):
                    weapon_info["cooldown_s"] = weapon.cooldown_remaining
                weapons_state[slot] = weapon_info
            state["weapons"] = weapons_state

        # Module health
        if hasattr(ship, 'module_layout') and ship.module_layout:
            modules_state = {}
            # Use get_all_modules() method if available, else try .modules attribute
            if hasattr(ship.module_layout, 'get_all_modules'):
                modules = ship.module_layout.get_all_modules()
            elif hasattr(ship.module_layout, 'modules'):
                modules = ship.module_layout.modules
            else:
                modules = []
            for module in modules:
                modules_state[module.name] = {
                    "health_percent": module.health_percent,
                    "is_destroyed": module.is_destroyed,
                    "is_functional": module.is_functional,
                    "is_critical": module.is_critical,
                }
            state["modules"] = modules_state

        return state

    def _handle_simulation_event(self, event: Any) -> None:
        recorder = self.recorder
        if not recorder:
            return self._record_simulation_event(event)
        before = len(recorder.events)
        recorder.simulation_event = event
        try:
            self._record_simulation_event(event)
            if len(recorder.events) == before:
                recorder.record(event.timestamp, event.event_type.name.lower(), event.ship_id,
                                **{**event.data, 'target_id': event.target_id})
        finally:
            recorder.simulation_event = None

    def _record_simulation_event(self, event: Any) -> None:
        """
        Handle simulation events and record them.

        This is called by the simulation for every event (shots, hits, damage, etc.)
        """
        # Captain-visible feedback first: it is part of the game, not part of the
        # recording, and must run even when record_battle is disabled.
        self._feed_captain_event(event)

        if not self.recorder:
            return

        from ..simulation import SimulationEventType

        event_type = event.event_type
        timestamp = event.timestamp
        ship_id = event.ship_id
        target_id = event.target_id
        data = event.data

        # Record projectile launches (shots fired)
        if event_type == SimulationEventType.PROJECTILE_LAUNCHED:
            self.recorder.record_shot_fired(
                timestamp=timestamp,
                shooter_id=ship_id,
                target_id=target_id or "unknown",
                weapon_slot=data.get("weapon_slot", "unknown"),
                weapon_name=data.get("weapon_name", "unknown"),
                hit_probability=data.get("hit_probability", 0),
                distance_km=data.get("distance_km", 0),
                eta_s=data.get("eta_s", 0),
                projectile_energy_gj=data.get("kinetic_energy_gj", 0),
                muzzle_velocity_kps=data.get("muzzle_velocity_kps", 0),
            )

        # Record projectile impacts (hits)
        # Note: event.ship_id is the shooter, event.target_id is the target
        elif event_type == SimulationEventType.PROJECTILE_IMPACT:
            self.recorder.record_hit(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                target_id=target_id or "unknown",
                weapon_slot=data.get("weapon_slot", "unknown"),
                hit_location=data.get("hit_location", "unknown"),
                impact_angle_deg=data.get("impact_angle_deg", 0),
                kinetic_energy_gj=data.get("kinetic_energy_gj", 0),
                armor_ablation_cm=data.get("armor_ablation_cm", 0),
                armor_remaining_cm=data.get("armor_remaining_cm", 0),
                damage_to_hull_gj=data.get("damage_to_hull_gj", 0),
                penetrated=data.get("penetrated", False),
                critical_hit=data.get("critical_hit", False),
                flight_time_s=data.get("flight_time_s", 0),
                projectile_id=data.get("projectile_id"),
                impact_position=data.get("impact_position"),
            )

        # Record misses. A torpedo that runs past its target is emitted as a
        # PROJECTILE_MISS tagged type='torpedo'; recording it as a gun miss made
        # the torpedo ledger impossible to balance, so it gets its own event.
        elif event_type == SimulationEventType.PROJECTILE_MISS:
            if data.get("type") == "torpedo":
                self.recorder.record_torpedo_miss(
                    timestamp=timestamp,
                    shooter_id=ship_id or "unknown",
                    target_id=target_id or "unknown",
                    torpedo_id=data.get("projectile_id", "unknown"),
                    closest_approach_km=data.get("closest_approach_km", 0),
                    hit_probability=data.get("hit_probability", 0),
                    reason=data.get("reason"),
                )
            else:
                self.recorder.record_miss(
                    timestamp=timestamp,
                    shooter_id=data.get("source_ship_id", ship_id or "unknown"),
                    target_id=target_id or "unknown",
                    weapon_slot=data.get("weapon_slot", "unknown"),
                    hit_probability=data.get("hit_probability", 0),
                    distance_km=data.get("closest_approach_km", 0),
                    flight_time_s=data.get("flight_time_s", 0),
                )

        # Record EVERY ablating hit on armor, not just breaching ones. This used
        # to be driven off ARMOR_PENETRATED - which fires only on a breach and
        # carries neither the ablation nor the remaining thickness - so a
        # recording showed one all-zero 'armor_damage' entry per penetration and
        # nothing for the ablation that led up to it.
        elif event_type == SimulationEventType.DAMAGE_TAKEN:
            if data.get("armor_ablation_cm", 0) > 0:
                self.recorder.record_armor_damage(
                    timestamp=timestamp,
                    ship_id=ship_id or "unknown",
                    location=data.get("location", "unknown"),
                    ablation_cm=data.get("armor_ablation_cm", 0),
                    remaining_cm=data.get("armor_remaining_cm", 0),
                    chipping_fraction=data.get("chipping_fraction", 0),
                    damage_gj=data.get("damage_gj", 0),
                    penetrated=data.get("penetrated", False),
                    source=data.get("damage_type") or data.get("source", ""),
                    armor_panel=data.get("armor_panel"),
                )

        # Record armor breach as its own event
        elif event_type == SimulationEventType.ARMOR_PENETRATED:
            self.recorder.record_penetration(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                location=data.get("location", data.get("hit_location", "unknown")),
                remaining_energy_gj=data.get(
                    "remaining_energy_gj", data.get("remaining_damage_gj", 0)),
                chipping_fraction=data.get("chipping_fraction", 0),
                critical_through_chip=data.get("critical_through_chip", False),
                armor_panel=data.get("armor_panel"),
            )

        # ------------------------------------------------------------------
        # Torpedo lifecycle. None of this reached the recorder before: a
        # corvette duel decided entirely by torpedoes recorded zero torpedo
        # events.
        # ------------------------------------------------------------------
        elif event_type == SimulationEventType.TORPEDO_LAUNCHED:
            self.recorder.record_torpedo_launched(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                target_id=target_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                initial_velocity_kps=data.get("initial_velocity_kps", 0),
                delta_v_kps=data.get("delta_v_kps", 0),
                warhead_gj=data.get("warhead_gj", 0),
                guidance_mode=data.get("guidance_mode", ""),
                launch_distance_km=data.get("launch_distance_km", 0),
                # launch profile (when not sprint) and the launch sequence's
                # mount / round / eject geometry (docs/pass-5-recording-additions.md)
                extra={k: data[k] for k in ("profile", "mount", "round", "eject_pos_m",
                                            "eject_dir", "nose", "eject_speed_mps")
                       if k in data},
            )

        elif event_type == SimulationEventType.TORPEDO_IMPACT:
            self.recorder.record_torpedo_impact(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                target_id=target_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                total_damage_gj=data.get("total_damage_gj", 0),
                kinetic_damage_gj=data.get("kinetic_damage_gj", 0),
                explosive_damage_gj=data.get("explosive_damage_gj", 0),
                impact_speed_kps=data.get("impact_speed_kps", 0),
                hit_location=data.get("hit_location", "unknown"),
                penetrator_mass_kg=data.get("penetrator_mass_kg", 0),
            )

        elif event_type == SimulationEventType.TORPEDO_INTERCEPTED:
            self.recorder.record_torpedo_intercepted(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                target_id=target_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                total_heat_absorbed_j=data.get("total_heat_absorbed_j", 0),
                **{k: data[k] for k in ("cause", "fuel_kg", "position", "other_id", "speed_ms",
                                        "section", "side") if k in data},
            )

        elif event_type == SimulationEventType.TORPEDO_FUEL_EXHAUSTED:
            self.recorder.record_torpedo_fuel_exhausted(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                target_id=target_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                distance_to_target_km=data.get("distance_to_target_km", 0),
                speed_kps=data.get("speed_kps", 0),
            )

        elif event_type == SimulationEventType.TORPEDO_RETARGETED:
            self.recorder.record_torpedo_retargeted(
                timestamp=timestamp,
                shooter_id=ship_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                old_target_id=data.get("old_target_id", "unknown"),
                new_target_id=data.get("new_target_id", "unknown"),
                distance_km=data.get("distance_km", 0),
                time_to_intercept_s=data.get("time_to_intercept_s", 0),
                dv_remaining_kps=data.get("dv_remaining_kps", 0),
            )

        # Record radiator changes
        elif event_type == SimulationEventType.RADIATOR_EXTENDED:
            self.recorder.record_radiator_change(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                extended=True,
                reason=(data or {}).get("reason"),
            )
        elif event_type == SimulationEventType.RADIATOR_RETRACTED:
            self.recorder.record_radiator_change(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                extended=False,
                reason=(data or {}).get("reason"),
            )

        # Heat ladder
        elif event_type == SimulationEventType.HEAT_WARNING:
            self.recorder.record_heat_warning(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                level=data.get("level", 0.0),
                heat=data.get("heat", 0.0),
            )
        elif event_type == SimulationEventType.REACTOR_MELTDOWN:
            self.recorder.record_reactor_meltdown(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                heat=data.get("heat", 0.0),
            )

        # Record thermal warnings
        elif event_type == SimulationEventType.THERMAL_WARNING:
            self.recorder.record_thermal_warning(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                heat_percent=data.get("heat_percent", 0),
                is_critical=False,
            )
        elif event_type == SimulationEventType.THERMAL_CRITICAL:
            self.recorder.record_thermal_warning(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                heat_percent=data.get("heat_percent", 0),
                is_critical=True,
            )

        # Record maneuvers
        elif event_type == SimulationEventType.MANEUVER_STARTED:
            self.recorder.record_maneuver(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                maneuver_type=data.get("maneuver_type", "unknown"),
                throttle=data.get("throttle", 1.0),
                target_id=data.get("target_id"),
            )

        # Record module damage and destruction
        elif event_type == SimulationEventType.MODULE_DAMAGED:
            self.recorder.record_module_damaged(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                module_name=data.get("module_name", "unknown"),
                damage_gj=data.get("damage_gj", 0),
                destroyed=data.get("destroyed", False),
            )

        elif event_type == SimulationEventType.MODULE_DESTROYED:
            self.recorder.record_module_destroyed(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                module_name=data.get("module_name", "unknown"),
            )

        # Record point defense events
        elif event_type == SimulationEventType.PD_ENGAGED:
            self.recorder.record_pd_fired(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                turret_name=data.get("turret", "unknown"),
                target_type=data.get("target_type", "unknown"),
                target_id=data.get("target_id", "unknown"),
                distance_km=data.get("distance_km", 0),
                mass_ablated_kg=data.get("mass_ablated_kg", 0),
                total_ablated_kg=data.get("total_ablated_kg", 0),
                energy_delivered_j=data.get("energy_delivered_j", 0),
                # Torpedo engagements report absorbed HEAT, not ablated mass
                # (telemetry: what decides is the light per patch of skin).
                heat_delivered_j=data.get("heat_delivered_j", 0),
                total_heat_j=data.get("total_heat_j", 0),
            )

        elif event_type == SimulationEventType.PD_SLUG_DAMAGED:
            self.recorder.record_pd_slug_damaged(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                projectile_id=data.get("projectile_id", "unknown"),
                remaining_mass_kg=data.get("remaining_mass_kg", 0),
            )

        elif event_type == SimulationEventType.PD_SLUG_DESTROYED:
            self.recorder.record_pd_slug_destroyed(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                projectile_id=data.get("projectile_id", "unknown"),
                source_ship_id=data.get("source_ship", "unknown"),
            )

        elif event_type == SimulationEventType.PD_TORPEDO_DISABLED:
            self.recorder.record_pd_torpedo_disabled(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                source_ship_id=data.get("source_ship", "unknown"),
                total_heat_absorbed_j=data.get("total_heat_absorbed_j", 0),
                cause=data.get("cause"),
                stuck_main=data.get("stuck_main"),
                stuck_rcs=data.get("stuck_rcs"),
            )

        elif event_type == SimulationEventType.PD_TORPEDO_DESTROYED:
            self.recorder.record_pd_torpedo_destroyed(
                timestamp=timestamp,
                ship_id=ship_id or "unknown",
                torpedo_id=data.get("torpedo_id", "unknown"),
                source_ship_id=data.get("source_ship", "unknown"),
                total_heat_absorbed_j=data.get("total_heat_absorbed_j", 0),
                **{k: data[k] for k in ("cause", "section", "side", "fuel_kg", "position") if k in data},
            )

    def _record_torpedoes_in_flight(self) -> None:
        """
        Close the torpedo ledger at battle end.

        A round that neither hit, missed, nor was intercepted just disappeared
        from the recording, so launches never balanced against outcomes. Called
        immediately before end_recording on both the 1v1 and fleet paths.
        """
        if not self.recorder or not self.simulation:
            return
        for ship_id, command, _ in getattr(self.simulation, 'pending_torpedo_launches', []):
            for cid in command.get('_command_ids', []):
                self.simulation._command_status(ship_id, cid, 'cancelled', 'Battle ended before queued launch')
        for tf in list(getattr(self.simulation, "torpedoes", []) or []):
            torp = tf.torpedo
            target = self.simulation.get_ship(torp.target_id) if torp.target_id else None
            distance_km = (
                torp.position.distance_to(target.position) / 1000.0
                if target else 0.0
            )
            self.recorder.record_torpedo_in_flight_at_end(
                timestamp=self.simulation.current_time,
                shooter_id=tf.source_ship_id,
                target_id=torp.target_id or "unknown",
                torpedo_id=tf.torpedo_id,
                distance_to_target_km=distance_km,
                heat_absorbed_j=tf.heat_absorbed_j,
                blinded=tf.is_disabled,
            )

    def get_captain_for_ship(self, ship_id: Optional[str]) -> Optional[LLMCaptain]:
        """Look up the captain commanding a ship, in either 1v1 or fleet mode."""
        if not ship_id:
            return None
        captain = self.alpha_captains.get(ship_id) or self.beta_captains.get(ship_id)
        if captain:
            return captain
        if ship_id == "alpha":
            return self.alpha_captain
        if ship_id == "beta":
            return self.beta_captain
        return None

    def _feed_captain_event(self, event: Any) -> None:
        """
        Route combat events into the captains' own feedback channels.

        Previously the only consumer of these events was the recorder, so
        `record_hit_received` had no callers at all (the DAMAGE TAKEN block never
        rendered) and shot feedback was hard-coded to the 1v1 ship ids.
        """
        if not self.simulation:
            return

        from ..simulation import SimulationEventType

        data = event.data or {}

        if event.event_type == SimulationEventType.PROJECTILE_IMPACT:
            self._record_captain_shot(
                source_id=data.get("source_ship_id") or event.ship_id,
                target_id=event.target_id,
                weapon_slot=data.get("weapon_slot", "unknown"),
                result="HIT",
                damage_gj=data.get("kinetic_energy_gj", 0),
            )

            # Tell the ship that was hit where it was hit and by whom.
            victim = self.get_captain_for_ship(event.target_id)
            if victim:
                source_id = data.get("source_ship_id") or event.ship_id
                source_ship = self.simulation.get_ship(source_id) if source_id else None
                source_name = getattr(source_ship, 'name', source_id) if source_ship else "Unknown"
                victim.record_hit_received(
                    time=event.timestamp,
                    weapon=self._weapon_name(source_id, data.get("weapon_slot", "unknown")),
                    location=data.get("hit_location", "unknown"),
                    damage_cm=data.get("armor_ablation_cm", 0.0),
                    remaining_cm=data.get("armor_remaining_cm", 0.0),
                    source_ship=source_name,
                )

        elif (event.event_type == SimulationEventType.PROJECTILE_MISS
              # A round culled 10,000 km out is bookkeeping, not a shot the
              # captain can learn from (it would land in the >300 km bracket).
              and data.get("reason") != "left_battle"):
            self._record_captain_shot(
                source_id=data.get("source_ship_id") or event.ship_id,
                target_id=event.target_id,
                weapon_slot=data.get("weapon_slot", "unknown"),
                result="MISS",
                damage_gj=0.0,
            )

    def _weapon_name(self, ship_id: Optional[str], weapon_slot: str) -> str:
        """Resolve a weapon slot to its display name on the given ship."""
        if not ship_id or not self.simulation:
            return weapon_slot
        ship = self.simulation.get_ship(ship_id)
        weapons = getattr(ship, 'weapons', None) or {}
        ws = weapons.get(weapon_slot)
        weapon = getattr(ws, 'weapon', None)
        return getattr(weapon, 'name', weapon_slot)

    def _refresh_targeting_awareness(self) -> None:
        """
        Tell each captain which enemy captains currently have them targeted.

        `update_targeting_me` had no callers, so `targeting_me` was permanently
        empty and every enemy was reported to the captain as `has_us_targeted:
        False` - the prompt advertised a threat channel that never fired.
        """
        alpha_items = list(self.alpha_captains.items())
        beta_items = list(self.beta_captains.items())
        if not alpha_items and not beta_items:
            # 1v1 mode
            if self.alpha_captain and self.beta_captain:
                alpha_items = [("alpha", self.alpha_captain)]
                beta_items = [("beta", self.beta_captain)]
            else:
                return

        for own_items, enemy_items in ((alpha_items, beta_items), (beta_items, alpha_items)):
            for ship_id, captain in own_items:
                hunters = [
                    enemy_ship_id
                    for enemy_ship_id, enemy_captain in enemy_items
                    if enemy_captain.primary_target_id == ship_id
                ]
                captain.update_targeting_me(hunters)

    def _record_captain_shot(
        self,
        source_id: Optional[str],
        target_id: Optional[str],
        weapon_slot: str,
        result: str,
        damage_gj: float,
    ) -> None:
        """Record a shot for captain learning feedback.

        Args:
            source_id: ID of the ship that fired
            target_id: ID of the ship that was fired at
            weapon_slot: Which weapon fired
            result: "HIT" or "MISS"
            damage_gj: Damage dealt (for hits)

        Distances and closing rates are computed between the actual shooter and
        the actual target; the old version assumed the literal ship ids "alpha"
        and "beta", which do not exist in fleet mode, so it returned early and no
        fleet captain ever saw its own hit rate.
        """
        if not self.simulation:
            return

        captain = self.get_captain_for_ship(source_id)
        if not captain:
            return

        shooter = self.simulation.get_ship(source_id)
        target = self.simulation.get_ship(target_id) if target_id else None
        if not shooter or not target:
            return

        rel_pos = target.position - shooter.position
        distance_m = rel_pos.magnitude
        distance_km = distance_m / 1000

        rel_vel = target.velocity - shooter.velocity
        if distance_m > 0:
            # Positive = closing, negative = separating (from shooter's perspective)
            closing_kps = -rel_pos.normalized().dot(rel_vel) / 1000
        else:
            closing_kps = 0.0

        captain.record_shot(
            weapon=self._weapon_name(source_id, weapon_slot),
            distance_km=distance_km,
            rel_velocity_kps=closing_kps,
            result=result,
            damage_gj=damage_gj,
        )


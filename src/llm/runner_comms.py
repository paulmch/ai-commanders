"""Fleet communication, captain reports, and status printing mixin for LLMBattleRunner."""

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

class _RunnerCommsMixin:
    def _exchange_admiral_messages(self) -> None:
        """
        Deliver messages between two LLM Admirals.

        ``message_enemy_admiral`` parks the text on the sender, but the only drain
        (``get_pending_enemy_message``) and the only delivery
        (``receive_enemy_admiral_message``) lived inside the MCP bridge, so in a
        pure LLM-vs-LLM fleet battle an Admiral could talk and nobody ever heard
        it. This runs in both the sync and async fleet loops.

        Both mailboxes are drained before either is delivered so that a message
        sent this checkpoint cannot be handed back to its own author, and so both
        sides see the same one-checkpoint delivery latency. Each message is
        recorded (comms_message, channel admiral_diplomacy); its comms_delivered
        follows when the recipient next decides.
        """
        if not (self.alpha_admiral and self.beta_admiral):
            return

        alpha_msg = self.alpha_admiral.get_pending_enemy_message()
        beta_msg = self.beta_admiral.get_pending_enemy_message()

        if alpha_msg:
            self.beta_admiral.receive_enemy_admiral_message(alpha_msg)
            self._record_diplomacy("alpha_admiral", ROLE_ADMIRAL, self.alpha_admiral.name,
                                   "alpha", "beta", alpha_msg)
            if self.config.verbose:
                print(f"  [MSG] Admiral {self.alpha_admiral.name} -> "
                      f"Admiral {self.beta_admiral.name}: \"{alpha_msg}\"")
        if beta_msg:
            self.alpha_admiral.receive_enemy_admiral_message(beta_msg)
            self._record_diplomacy("beta_admiral", ROLE_ADMIRAL, self.beta_admiral.name,
                                   "beta", "alpha", beta_msg)
            if self.config.verbose:
                print(f"  [MSG] Admiral {self.beta_admiral.name} -> "
                      f"Admiral {self.alpha_admiral.name}: \"{beta_msg}\"")

        # Draw offers as a real exchange: propose / accept / reject recorded,
        # a rejection clears the offer and the proposer is told (cmdadm).
        from .admiral import settle_draw_offers
        for faction, kind, text in settle_draw_offers(
                self.alpha_admiral, self.beta_admiral, self.simulation.current_time):
            sender = self.alpha_admiral if faction == "alpha" else self.beta_admiral
            self._record_diplomacy(f"{faction}_admiral", ROLE_ADMIRAL, sender.name, faction,
                                   "beta" if faction == "alpha" else "alpha", text, kind=kind)

    def _bridge_mcp_messages(self) -> None:
        """
        MCP commander <-> LLM admiral (and MCP <-> MCP) diplomacy, recorded.

        Shared by run_fleet_battle_async and the HTTP loop
        (mcp_http_server.run_fleet_battle_with_http), which used to carry two
        copies of this bridge and recorded none of the traffic.
        """
        chat = self.mcp_chat
        if not chat:
            return
        now = self.simulation.current_time
        mcp = {"alpha": self.alpha_mcp, "beta": self.beta_mcp}
        llm = {"alpha": self.alpha_admiral, "beta": self.beta_admiral}

        # Record what MCP commanders put on the chat since the last bridge
        # (to an enemy commander; an admiral-less enemy fleet gets it as a
        # captain broadcast below instead).
        history = chat.get_all_history()
        for msg in history[self._mcp_chat_cursor:]:
            sender = msg.sender_faction
            if mcp.get(sender) is None or getattr(msg, "recipient", "enemy") == "relay":
                continue  # LLM-admiral and relayed traffic is recorded where it is sent
            other = "beta" if sender == "alpha" else "alpha"
            if mcp.get(other) is not None or llm.get(other) is not None:
                self._record_diplomacy(f"mcp:{sender}", ROLE_MCP, mcp[sender].name, sender, other,
                                       msg.content, delivered_now=mcp.get(other) is not None)
        self._mcp_chat_cursor = len(history)

        for side, other in (("alpha", "beta"), ("beta", "alpha")):
            if mcp[side] and llm[other]:
                # MCP -> LLM admiral: read at the admiral's next decision;
                # recipient "all" also reaches the enemy captains.
                for msg in chat.get_pending_messages(other):
                    llm[other].receive_enemy_admiral_message(msg.content)
                    if getattr(msg, "recipient", "enemy") == "all":
                        self._mcp_to_captains(side, other, msg.content)
                    if self.config.verbose:
                        print(f"  [MSG] {side.title()} MCP -> {other.title()} Admiral: \"{msg.content}\"")
            elif mcp[side] and not mcp[other]:
                # No commander on the other side: its captains are the audience.
                for msg in chat.get_pending_messages(other):
                    self._mcp_to_captains(side, other, msg.content)
            # LLM admiral -> MCP: on the chat at once.
            if llm[side] and mcp[other]:
                text = llm[side].get_pending_enemy_message()
                if text:
                    chat.send_message(side, text, now)
                    self._record_diplomacy(admiral_id(side), ROLE_ADMIRAL, llm[side].name,
                                           side, other, text, delivered_now=True)
                    if self.config.verbose:
                        print(f"  [MSG] {side.title()} Admiral -> {other.title()} MCP: \"{text}\"")
        self._mcp_chat_cursor = len(chat.get_all_history())

    def _mcp_to_captains(self, side: str, other: str, text: str) -> None:
        """An MCP commander's message as an enemy-channel broadcast to `other`'s captains."""
        from .communication import CommsMessage
        channel = self.fleet_communication
        if not channel:
            return
        recipients = [sid for sid in channel.faction_ship_ids(other) if self._comms_alive(sid)]
        if not recipients:
            return
        now = self.simulation.current_time
        controller = self.alpha_mcp if side == "alpha" else self.beta_mcp
        message = channel.post(CommsMessage(
            msg_id=channel.next_msg_id(self.checkpoint_count, f"mcp:{side}"),
            channel=CHANNEL_ENEMY, kind="FREE", sender_id=f"mcp:{side}", sender_role=ROLE_MCP,
            sender_name=getattr(controller, "name", f"{side} commander"), faction=side,
            recipient_spec="ALL_ENEMIES", recipient_ids=recipients, text=text,
            checkpoint=self.checkpoint_count, sent_t=now, deliver_at_t=now))
        self._record_comms(message)

    # ------------------------------------------------------------------
    # Fleet comms
    #
    # Per checkpoint, in every battle loop:
    #   admiral decides  <- _prepare_admiral_inbox: reports filed last
    #                       checkpoint (+ refreshed compliance) and diplomacy
    #   captains decide  <- _deliver_fleet_messages: due fleet traffic and the
    #                       engine datalink into captain.inbox (budgeted)
    #   after each       -> _finish_captain_turn: route the outbox, record the
    #                       decision, file the report for the next checkpoint
    # ------------------------------------------------------------------

    def _events_now(self) -> List[Any]:
        """Recorded events stamped with the current time (the list's tail), oldest first."""
        if not self.recorder:
            return []
        now = self.simulation.current_time
        events = self.recorder.events
        i = len(events)
        while i > 0 and events[i - 1].timestamp >= now - 1e-9:
            i -= 1
        return [e for e in events[i:] if abs(e.timestamp - now) <= 1e-9]

    def _comms_alive(self, ship_id: str) -> bool:
        """Can this ship still read and act on traffic? (unknown ids: yes)"""
        from .fleet_comms import ship_alive
        ship = self.simulation.get_ship(ship_id) if self.simulation else None
        return ship is None or ship_alive(ship)

    def _llm_admiral(self, faction: str) -> Optional[LLMAdmiral]:
        """The faction's LLM admiral (None for MCP-commanded or admiral-less fleets)."""
        return self.alpha_admiral if faction == "alpha" else self.beta_admiral

    def _record_comms(self, message: Any, parents: Optional[List[str]] = None) -> None:
        """comms_message event, plus the legacy 'message' event for the enemy channel."""
        if not self.recorder:
            return
        now = self.simulation.current_time
        self.recorder.record_comms_message(now, message.to_dict(), parent_event_ids=parents)
        if message.channel == CHANNEL_ENEMY and message.sender_role == ROLE_CAPTAIN:
            # Legacy event: the viewer's combat log has always shown it.
            self.recorder.record(now, EventType.MESSAGE.value, message.sender_id,
                                 sender_name=message.sender_name, ship_name=message.sender_name,
                                 message=message.text, msg_id=message.msg_id)

    def _record_delivered(self, msg_id: str, recipient_id: str, **extra: Any) -> None:
        if self.recorder:
            now = self.simulation.current_time
            self.recorder.record_comms_delivered(now, msg_id, recipient_id, delivered_t=now,
                                                 checkpoint=self.checkpoint_count, **extra)

    def _record_diplomacy(self, sender_id: str, role: str, sender_name: str, faction: str,
                          other: str, text: str, delivered_now: bool = False,
                          kind: str = "DIPLOMACY") -> None:
        """Admiral <-> admiral traffic (LLM or MCP) as a comms_message."""
        from .communication import CHANNEL_DIPLOMACY, CommsMessage
        if not self.fleet_communication:
            return
        now = self.simulation.current_time
        interval = getattr(self.simulation, "decision_interval", 30.0)
        recipient = f"mcp:{other}" if (self.alpha_mcp if other == "alpha" else self.beta_mcp) \
            else admiral_id(other)
        message = self.fleet_communication.log(CommsMessage(
            msg_id=self.fleet_communication.next_msg_id(self.checkpoint_count, sender_id),
            channel=CHANNEL_DIPLOMACY, kind=kind, sender_id=sender_id, sender_role=role,
            sender_name=sender_name, faction=faction, recipient_spec="ENEMY ADMIRAL",
            recipient_ids=[recipient], text=text, checkpoint=self.checkpoint_count,
            sent_t=now, deliver_at_t=now if delivered_now else now + interval))
        self._record_comms(message)
        if delivered_now:
            self._record_delivered(message.msg_id, recipient)
        else:
            self._admiral_deliveries.setdefault(other, []).append(message.msg_id)

    def _record_discussion_comms(self, ship_id: str, captain: Any, admiral: Any,
                                 question: str, answer: str) -> None:
        """A discuss_with_admiral exchange as two comms_messages, delivered at once."""
        from .communication import CHANNEL_ADMIRAL_TO_CAPTAIN, CommsMessage
        channel = self.fleet_communication
        if not channel:
            return
        now = self.simulation.current_time
        faction = captain.faction
        common = dict(faction=faction, checkpoint=self.checkpoint_count, sent_t=now, deliver_at_t=now)
        ask = channel.log(CommsMessage(
            msg_id=channel.next_msg_id(self.checkpoint_count, ship_id),
            channel=CHANNEL_CAPTAIN_TO_ADMIRAL, kind="QUESTION", sender_id=ship_id,
            sender_role=ROLE_CAPTAIN, sender_name=captain.ship_name, recipient_spec="ADMIRAL",
            recipient_ids=[admiral_id(faction)], text=question, **common))
        reply = channel.log(CommsMessage(
            msg_id=channel.next_msg_id(self.checkpoint_count, admiral_id(faction)),
            channel=CHANNEL_ADMIRAL_TO_CAPTAIN, kind="ANSWER", sender_id=admiral_id(faction),
            sender_role=ROLE_ADMIRAL, sender_name=admiral.name, recipient_spec=captain.ship_name,
            recipient_ids=[ship_id], text=answer, structured={"in_reply_to": ask.msg_id}, **common))
        self._record_comms(ask)
        self._record_delivered(ask.msg_id, admiral_id(faction))
        self._record_comms(reply)
        self._record_delivered(reply.msg_id, ship_id)

    def _prepare_admiral_inbox(self, admiral: Any) -> None:
        """
        Hand an admiral what reached it since its last decision.

        `admiral.captain_reports` is REPLACED with the reports its captains
        filed at the previous checkpoint, compliance refreshed with what the
        ships actually did over the interval. Runs right before the admiral
        decides, once per checkpoint, in every loop.
        """
        faction = getattr(admiral, "faction", None)
        if faction is None or self._admiral_inbox_cp.get(faction) == self.checkpoint_count:
            return
        self._admiral_inbox_cp[faction] = self.checkpoint_count
        reports = [self._finalize_report(entry) for entry in self._filed_reports.pop(faction, [])]
        admiral.captain_reports = reports
        for report in reports:
            self._record_delivered(report["report_id"], admiral_id(faction),
                                   compliance=report.get("compliance"))
        for msg_id in self._admiral_deliveries.pop(faction, []):
            self._record_delivered(msg_id, admiral_id(faction))

    def _deliver_fleet_messages(self, captain_entries: List[Tuple[str, Any, str]]) -> None:
        """
        One delivery round per checkpoint for the captains about to decide.

        Generates the engine datalink signals (friendly launches with ETA,
        kills/losses, PD losses) from the interval just fought, delivers every
        due message to its living recipients, and REPLACES each deciding
        captain's `inbox` (empty list included) with its budgeted share.
        Enemy-channel traffic for an MCP-commanded fleet is relayed onto the
        MCP chat. Shared by the sync, async and HTTP loops.
        """
        channel = self.fleet_communication
        if not channel or not self.simulation:
            return
        from .communication import CHANNEL_ENEMY as ENEMY
        from .fleet_comms import budget_inbox, ship_alive
        now = self.simulation.current_time
        readers = {ship_id: captain for ship_id, captain, _ in captain_entries}
        factions = {faction for _, _, faction in captain_entries}

        if self._datalink is not None:
            for message in self._datalink.collect(
                    self.simulation, channel, factions, self.checkpoint_count, now,
                    lambda sender: channel.next_msg_id(self.checkpoint_count, sender)):
                channel.post(message)
                self._record_comms(message)

        if self.mcp_chat:
            for message in channel.due_messages(now):
                if message.channel != ENEMY:
                    continue
                for side, controller in (("alpha", self.alpha_mcp), ("beta", self.beta_mcp)):
                    if controller and any(channel.get_faction(r) == side for r in message.recipient_ids):
                        self.mcp_chat.relay(message.faction, f"[{message.sender_name}] {message.text}", now)
                        self._record_delivered(message.msg_id, f"mcp:{side}")

        delivered = channel.deliver_due(now, list(readers))
        for ship_id, captain in readers.items():
            chosen = budget_inbox(delivered.get(ship_id, []))
            captain.receive_inbox([m.inbox_item(now) for m in chosen], now)
            captain.fleet_peer_names = [
                channel.ship_name(sid) for sid in channel.faction_ship_ids(captain.faction)
                if sid != ship_id and ship_alive(self.simulation.get_ship(sid))]
            for message in chosen:
                self._record_delivered(message.msg_id, ship_id)
                if self.config.verbose:
                    print(f"  [COMMS -> {captain.ship_name}] {message.format_for_display()}")

    def _collect_captain_message(self, captain: Any, ship_id: str) -> List[Any]:
        """
        Route everything a captain composed this checkpoint.

        Each outbox entry is resolved (faction-checked; ship ids or names;
        ADMIRAL) and posted for the next checkpoint. A recipient that does not
        resolve becomes a tool error the captain sees next turn instead of a
        message silently queued for nobody - or for the enemy.
        """
        channel = self.fleet_communication
        if not channel:
            return []
        from .communication import CommsMessage
        now = self.simulation.current_time
        interval = getattr(self.simulation, "decision_interval", 30.0)
        faction = getattr(captain, "faction", None) or channel.get_faction(ship_id) or ""
        parents = [e.event_id for e in self._events_now()
                   if e.ship_id == ship_id and e.event_type == 'model_call'] or None
        posted = []
        for entry in captain.drain_outbox():
            tool = entry.get("tool", "send_message")
            resolution = channel.resolve(ship_id, entry.get("to"), friendly_only=(tool == "fleet_signal"),
                                         alive=self._comms_alive)
            if resolution.error:
                captain._record_tool_error(f"{tool}: NOT SENT - {resolution.error}")
                continue
            structured = {k: entry[k] for k in ("target", "eta_s") if entry.get(k) is not None}
            if entry.get("target"):
                matches = channel.match_ship(entry["target"], prefer=lambda sid: channel.get_faction(sid) != faction)
                if len(matches) == 1:
                    structured["target_id"] = matches[0]
            message = CommsMessage(
                msg_id=channel.next_msg_id(self.checkpoint_count, ship_id),
                channel=resolution.channel, kind=entry.get("kind") or "FREE",
                sender_id=ship_id, sender_role=ROLE_CAPTAIN, sender_name=captain.ship_name,
                faction=faction, recipient_spec=resolution.recipient_spec,
                recipient_ids=resolution.recipient_ids, text=entry.get("text", ""),
                structured=structured, checkpoint=self.checkpoint_count,
                sent_t=now, deliver_at_t=now + interval)
            if resolution.channel == CHANNEL_CAPTAIN_TO_ADMIRAL:
                # Reaches the Admiral on this ship's report (next checkpoint).
                channel.log(message)
                self._admiral_signals.setdefault(ship_id, []).append(
                    {"msg_id": message.msg_id, "kind": message.kind, "text": message.text,
                     "target": entry.get("target"), "eta_s": entry.get("eta_s")})
                self._admiral_deliveries.setdefault(faction, []).append(message.msg_id)
            else:
                channel.post(message)
            self._record_comms(message, parents)
            posted.append(message)
            # Only traffic that actually left enters the captain's own log.
            kind = f" [{message.kind}]" if tool == "fleet_signal" else ""
            captain.note_sent(message.text, now, f"{resolution.recipient_spec}{kind}")
            if self.config.verbose:
                print(f"  [MSG] {message.format_for_display()}")
        return posted

    def _build_captain_report(
        self,
        ship_id: str,
        captain: Any,
        faction: str,
        commands: List[Any],
        orders: Optional[List[Any]],
    ) -> Optional[Dict[str, Any]]:
        """
        This checkpoint's captain_report for a ship under an LLM admiral.

        Explicit (report_to_admiral / respond_to_orders) or implicit: silence
        is an ACK, a failed captain call an UNABLE - either way the admiral
        gets the engine compliance line, which is what exposes an
        acknowledge-and-drift captain. Filed now (compliance as committed),
        refreshed for the admiral at the next checkpoint.
        """
        from .fleet_comms import (
            commanded_target, committed_rounds, compliance, executed_maneuver,
            fold_admiral_signals, mark_not_executable, primary_order,
        )
        channel = self.fleet_communication
        if not channel or self._llm_admiral(faction) is None:
            return None
        ship = self.simulation.get_ship(ship_id)
        if ship is None:
            return None
        now = self.simulation.current_time
        explicit = getattr(captain, "order_response", None)
        crew_out = getattr(ship, "crew_incapacitated", False) is True
        if crew_out:
            fields = {"status": "UNABLE", "reason": "crew incapacitated by plume radiation "
                      f"({getattr(ship, 'crew_dose_sv', 0.0):.1f} Sv): the ship cannot execute orders - "
                      "it coasts and does not fire", "intent": "", "contact": None, "request": None}
            implicit = True
        elif explicit:
            fields = {k: explicit.get(k) for k in ("status", "reason", "intent", "contact", "request")}
            implicit = False
        elif getattr(captain, "last_call_failed", False):
            fields = {"status": "UNABLE", "reason": "no decision this checkpoint (captain call failed); "
                      "the ship flies its previous orders", "intent": "", "contact": None, "request": None}
            implicit = True
        else:
            fields = {"status": "ACK", "reason": "", "intent": "", "contact": None, "request": None}
            implicit = True
        # `reason` on the captain's action calls (tools.with_reason_fields):
        # filed as the report's reason - a DEVIATE when the engine finds the
        # ship off its order (set below), else read as the captain's intent.
        reasons = "; ".join(getattr(captain, "call_reasons", None) or [])
        if reasons and not crew_out:
            from .communication import REPORT_REASON_CHARS, clip
            if explicit:
                if not fields.get("reason"):
                    fields["reason"] = clip(reasons, REPORT_REASON_CHARS)
            elif not getattr(captain, "last_call_failed", False):
                # A reason on an action call is not a report: filed as an
                # implicit ACK carrying it as intent (recordings counted "114
                # explicit ACKs" where captains called report_to_admiral 7
                # times). It becomes a DEVIATE only for a deviation in what
                # the reasoned call itself did (below).
                fields = {"status": "ACK", "reason": "", "intent": clip(reasons, REPORT_REASON_CHARS),
                          "contact": None, "request": None, "from_reason": True}
        order = primary_order(orders)
        executed = executed_maneuver(ship, commands, now)
        target_id = commanded_target(ship, commands)
        from .fleet_comms import launch_targets
        launch_ids = launch_targets(commands)
        report = {
            "report_id": f"r{self.checkpoint_count}-{ship_id}",
            "faction": faction,
            "checkpoint": self.checkpoint_count,
            "captain_name": captain.name,
            "ship_name": captain.ship_name,
            **fields,
            "compliance": compliance(order, channel, executed, target_id,
                                     committed_rounds(commands), final=False,
                                     launch_target_ids=launch_ids),
            "ship_id": ship_id,
            "filed_t": now,
            "implicit": implicit,
        }
        if crew_out:
            mark_not_executable(report["compliance"])
        elif (reasons and not explicit and report["status"] == "ACK"
              and isinstance(report["compliance"], dict) and not report["compliance"]["followed"]):
            # Only a deviation the reasoned call made is explained by it: a
            # set_heading reason ("renewing the fleet heading") does not
            # explain a target the captain did not change (B4: 7 of 7 such
            # DEVIATEs were target deviations under a heading reason).
            kinds = {"set_heading": "maneuver", "set_maneuver": "maneuver",
                     "set_primary_target": "target", "launch_torpedo": "salvo"}
            reasoned = {kinds.get(r.split(":", 1)[0]) for r in captain.call_reasons}
            devs = {d.split(":", 1)[0] for d in report["compliance"].get("deviations") or []}
            if reasoned & devs:
                report["status"], report["reason"], report["intent"] = "DEVIATE", report["intent"], ""
                report["implicit"] = False
        # Next checkpoint the captain is shown the verdict the admiral reads
        # when it is NOT as ordered (captain._format_verdict), recomputed then
        # with the rounds that actually left the tubes.
        captain.verdict_basis = {"t": now, "order": order, "executed": executed,
                                 "target_id": target_id, "cursor": len(self.simulation.events),
                                 "launch_targets": launch_ids, "status": report["status"], "reason": report.get("reason") or "",
                                 "implicit": implicit, "channel": channel}
        self._note_drive_interlock(report, ship)
        fold_admiral_signals(report, self._admiral_signals.pop(ship_id, []))
        if getattr(captain, "discussions", None):
            report["discussion"] = [{"question": d["question"], "answer": d["answer"]}
                                    for d in captain.discussions]
        self._filed_reports.setdefault(faction, []).append({
            "report": report, "order": order, "executed": executed, "target_id": target_id,
            "launch_targets": launch_ids, "cursor": len(self.simulation.events)})
        return report

    def _note_drive_interlock(self, report: Dict[str, Any], ship: Any) -> None:
        """While the engine's drive interlock holds the ship's throttle
        (src/drive_plume.py), say so in its report: the reduced burn is the
        interlock's doing, not a deviation from the order."""
        try:
            from ..drive_plume import interlock_status_line
        except ImportError:  # pragma: no cover - script-style import path
            from drive_plume import interlock_status_line
        line = interlock_status_line(self.simulation, ship) if ship is not None else None
        if not line:
            return
        report["drive_interlock"] = line
        if isinstance(report.get("compliance"), dict):
            report["compliance"]["interlock"] = line

    def _finalize_report(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """A filed report as its admiral reads it: compliance over the whole interval."""
        from .fleet_comms import compliance, ship_alive
        report = dict(entry["report"])
        ship_id = report["ship_id"]
        if entry["order"] is not None:
            launched = sum(1 for e in self.simulation.events[entry["cursor"]:]
                           if e.ship_id == ship_id and e.event_type.name == "TORPEDO_LAUNCHED")
            report["compliance"] = compliance(entry["order"], self.fleet_communication,
                                              entry["executed"], entry["target_id"], launched, final=True,
                                              launch_target_ids=entry.get("launch_targets"))
            if (entry["report"].get("compliance") or {}).get("executable") is False:
                from .fleet_comms import mark_not_executable
                mark_not_executable(report["compliance"])
        self._note_drive_interlock(report, self.simulation.get_ship(ship_id))
        report["ship_lost"] = not ship_alive(self.simulation.get_ship(ship_id))
        report["delivered_t"] = self.simulation.current_time
        return report

    def _finish_captain_turn(
        self,
        ship_id: str,
        captain: Any,
        faction: str,
        commands: List[Any],
        orders: Optional[List[Any]] = None,
        record: bool = True,
    ) -> None:
        """
        After a captain decided: route its comms, record the decision (its
        acknowledgment is the report text), file its report. Sequential, in
        fleet order, so recorded event order does not depend on threads.
        """
        self._collect_captain_message(captain, ship_id)
        report = self._build_captain_report(ship_id, captain, faction, commands, orders)
        decision = None
        if record and self.recorder:
            decision = self._record_captain_decision(ship_id, captain, commands, report=report)
        if report and self.recorder:
            order_ids = [e.event_id for e in self._events_now()
                         if e.ship_id == ship_id and e.event_type == 'admiral_order']
            self.recorder.record_captain_report(
                self.simulation.current_time, ship_id, report,
                answers_order_event_id=order_ids[0] if order_ids else None,
                decision_event_id=getattr(decision, "event_id", None))

    def _record_ship_surrender(self, ship: Any, captain_name: str,
                               reason: Optional[str] = None) -> None:
        """
        Record a `surrender` event for a ship striking its colours, once per
        ship. Call it BEFORE setting is_surrendered: could_deal_damage is
        read from the ship's fittings (a surrendered ship never can). Ships
        already destroyed or dying are not surrenders and are skipped.
        """
        if ship is None or ship.is_destroyed or getattr(ship, 'is_dying', False):
            return
        recorded = self.__dict__.setdefault('_surrenders_recorded', set())
        if ship.ship_id in recorded or getattr(ship, 'is_surrendered', False):
            return
        recorded.add(ship.ship_id)
        if not self.recorder:
            return
        from ..battle_damage import ship_can_deal_damage
        self.recorder.record_surrender(
            timestamp=self.simulation.current_time,
            ship_id=ship.ship_id,
            captain_name=captain_name,
            faction=getattr(ship, 'faction', None),
            reason=reason,
            hull_pct=getattr(ship, 'hull_integrity', 0.0),
            could_deal_damage=ship_can_deal_damage(ship),
        )

    def _surrender_fleet_ships(self, ships: Dict[str, Any], commander_name: str) -> None:
        """An MCP commander surrendered its fleet: every ship strikes its colours."""
        for ship_id in ships:
            ship = self.simulation.get_ship(ship_id)
            if ship:
                self._record_ship_surrender(ship, commander_name, reason=None)
                ship.is_surrendered = True

    def _check_fleet_surrender_draw(self) -> None:
        """Check and handle surrenders and draws in fleet mode."""
        # Check each captain for surrender
        for ship_id, captain in {**self.alpha_captains, **self.beta_captains}.items():
            if captain.has_surrendered:
                ship = self.simulation.get_ship(ship_id)
                if ship and not getattr(ship, 'is_surrendered', False):
                    self._record_ship_surrender(
                        ship, captain.name, getattr(captain, 'surrender_reason', None))
                    ship.is_surrendered = True
                    ship.current_maneuver = None  # Stop maneuvering
                    if self.config.verbose:
                        print(f"  [SURRENDER] {captain.ship_name} ({captain.name}) surrenders")

        # Handle Admiral-level draw proposals.
        # LLMAdmiral exposes `has_proposed_draw`; the old `hasattr(..., 'proposed_draw')`
        # guard was never satisfied, so a proposal was never even announced.
        if self.alpha_admiral and self.alpha_admiral.has_proposed_draw:
            if not self._alpha_draw_notified:
                self._alpha_draw_notified = True
                if self.config.verbose:
                    print(f"  [DRAW PROPOSED] Admiral {self.alpha_admiral.name} proposes fleet draw")

        if self.beta_admiral and self.beta_admiral.has_proposed_draw:
            if not self._beta_draw_notified:
                self._beta_draw_notified = True
                if self.config.verbose:
                    print(f"  [DRAW PROPOSED] Admiral {self.beta_admiral.name} proposes fleet draw")

    def _print_fleet_status(self) -> None:
        """Print current fleet battle status."""
        from ..combat import HitLocation

        def get_armor(ship, loc):
            sec = ship.armor.get_section(loc) if ship.armor else None
            return sec.thickness_cm if sec else 0

        def get_closest_enemy_dist(ship, enemy_ships):
            """Get distance to closest enemy in km."""
            if not enemy_ships:
                return None
            min_dist = float('inf')
            for enemy in enemy_ships.values():
                if enemy.is_destroyed:
                    continue
                dist = (ship.position - enemy.position).magnitude / 1000  # km
                if dist < min_dist:
                    min_dist = dist
            return min_dist if min_dist != float('inf') else None

        def format_ship_status(ship, enemy_ships):
            status = "DESTROYED" if ship.is_destroyed else (
                "SURRENDERED" if getattr(ship, 'is_surrendered', False) else "ACTIVE"
            )
            if ship.is_destroyed:
                return f"{ship.name}: DESTROYED"
            if getattr(ship, 'is_dying', False):
                # Combat-dead hulk counting down to reactor detonation:
                # untargetable, and not worth another round from anyone.
                return f"{ship.name}: DYING (reactor going critical - do not engage)"

            # Get armor values
            nose = get_armor(ship, HitLocation.NOSE)
            lat = get_armor(ship, HitLocation.LATERAL)
            tail = get_armor(ship, HitLocation.TAIL)

            # Get heat
            heat = ship.thermal_system.heat_percent if ship.thermal_system else 0

            # Get position in km (rounded)
            pos_km_x = ship.position.x / 1000
            pos_km_y = ship.position.y / 1000
            pos_km_z = ship.position.z / 1000
            pos_str = f"({pos_km_x:.0f},{pos_km_y:.0f},{pos_km_z:.0f})"

            # Get velocity in km/s (vector and magnitude)
            vel_kps_x = ship.velocity.x / 1000
            vel_kps_y = ship.velocity.y / 1000
            vel_kps_z = ship.velocity.z / 1000
            speed_kps = ship.velocity.magnitude / 1000
            vel_str = f"({vel_kps_x:.1f},{vel_kps_y:.1f},{vel_kps_z:.1f}) {speed_kps:.1f}km/s"

            return (
                f"{ship.name}: {ship.hull_integrity:.0f}% hull, {heat:.0f}% heat, "
                f"armor: N{nose:.0f}/L{lat:.0f}/T{tail:.0f}cm, "
                f"pos: {pos_str}km, vel: {vel_str}, shots: {ship.shots_fired}, hits: {ship.hits_scored}, {status}"
            )

        print("  --- Fleet Status ---")

        # Alpha fleet
        print("  Alpha Fleet:")
        for ship_id, ship in self.alpha_ships.items():
            print(f"    {format_ship_status(ship, self.beta_ships)}")

        # Beta fleet
        print("  Beta Fleet:")
        for ship_id, ship in self.beta_ships.items():
            print(f"    {format_ship_status(ship, self.alpha_ships)}")

    def _get_ship_status_line(self, ship_id: str, commands: Optional[List[Any]] = None) -> str:
        """Get a one-line status showing ship's decided maneuver, target, and weapons.

        Args:
            ship_id: Ship to get status for
            commands: Optional list of commands just issued - shows these instead of current state
        """
        from ..simulation import Maneuver

        ship = self.simulation.get_ship(ship_id)
        if not ship:
            return "Ship not found"

        parts = []
        commands = commands or []

        # Find maneuver from commands, fall back to current
        new_maneuver = None
        for cmd in commands:
            if isinstance(cmd, Maneuver):
                new_maneuver = cmd
                break

        if new_maneuver:
            maneuver_type = new_maneuver.maneuver_type.name
            throttle = new_maneuver.throttle * 100
            parts.append(f"{maneuver_type} @ {throttle:.0f}%")
            target_id = new_maneuver.target_id
        elif ship.current_maneuver:
            maneuver_type = ship.current_maneuver.maneuver_type.name
            throttle = ship.current_maneuver.throttle * 100
            parts.append(f"{maneuver_type} @ {throttle:.0f}%")
            target_id = ship.current_maneuver.target_id
        else:
            parts.append("DRIFT")
            target_id = None

        # Target - use maneuver target or captain's primary_target_id
        if not target_id:
            # Check captain's target (captain stores target, not ship)
            captain = self.alpha_captains.get(ship_id) or self.beta_captains.get(ship_id)
            if captain:
                target_id = captain.get_primary_target_id()

        if target_id:
            target_ship = self.simulation.get_ship(target_id)
            if target_ship:
                target_name = getattr(target_ship, 'name', target_id)
                parts.append(f"target: {target_name}")
            else:
                parts.append(f"target: {target_id}")
        else:
            parts.append("target: None")

        # Radiator status - check commands first, then current state
        radiator_cmd = None
        for cmd in commands:
            if isinstance(cmd, dict) and cmd.get('type') == 'set_radiators':
                radiator_cmd = cmd
                break

        if radiator_cmd is not None:
            if str(radiator_cmd.get('mode') or '').lower() == 'auto':
                parts.append("RAD:AUTO")
            else:
                parts.append("RAD:EXT" if radiator_cmd.get('extend', False) else "RAD:RET")
        elif ship.thermal_system:
            parts.append("RAD:EXT" if ship.radiators_extended else "RAD:RET")

        return " | ".join(parts)


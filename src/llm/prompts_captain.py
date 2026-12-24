"""Captain doctrine and per-turn prompt builders (extracted from prompts.py)."""

from typing import Any, Dict, Iterable, List, Optional, Tuple
import math
import re

try:
    from .prompts_shared import *  # noqa: F401,F403
    from .. import thermal as _thermal
    from .. import combat as _combat
    from .. import drive_plume as _plume
    from ..pointdefense import PDLaser
    from ..torpedo import MIN_CLOSING_SPEED_KPS
    from ..torpedo_link import PD_TOO_LATE
    from ..power import KINETIC_WEAPON_EFFICIENCY
    from .torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT
except ImportError:
    from llm.prompts_shared import *  # noqa: F401,F403
    import thermal as _thermal
    import combat as _combat
    import drive_plume as _plume
    from pointdefense import PDLaser
    from torpedo import MIN_CLOSING_SPEED_KPS
    from torpedo_link import PD_TOO_LATE
    from power import KINETIC_WEAPON_EFFICIENCY
    from llm.torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT

def build_personality_selection_prompt(
    distance_km: float,
    model_name: str = "AI",
    ship_class: str = "Destroyer",
    enemy_ship_class: str = "Destroyer",
) -> str:
    """Build the personality selection prompt for pre-battle phase."""
    # Build battle description
    if ship_class.lower() == enemy_ship_class.lower():
        battle_description = f"Duel against another {enemy_ship_class}"
    else:
        battle_description = f"Duel against a {enemy_ship_class}"

    return PERSONALITY_SELECTION_PROMPT.format(
        simulation_disclaimer=SIMULATION_DISCLAIMER,
        distance_km=distance_km,
        model_name=model_name,
        ship_class=ship_class,
        battle_description=battle_description,
    )


def build_personality_prompt(
    personality: CaptainPersonality = CaptainPersonality.BALANCED,
    personality_text: Optional[str] = None,
    notebook_text: Optional[str] = None,
) -> str:
    """Personality (+ commander's notebook) for the cached doctrine."""
    personality_prompt = ""
    if personality_text:
        personality_prompt = f"YOUR PERSONALITY:\n{personality_text}"
    else:
        key = personality.value if isinstance(personality.value, str) else personality.name.lower()
        preset = PERSONALITY_PRESETS.get(key)
        if preset:
            personality_prompt = (f"YOUR PERSONALITY: {preset['name']}\n{preset['description']}"
                                  f"\nMotto: \"{preset['motto']}\"")
    # Commander's notebook (cross-battle lessons) rides with the personality in
    # the stable doctrine prefix: fixed for the whole battle, so it caches.
    if notebook_text:
        personality_prompt = (f"{personality_prompt}\n\n{notebook_text}" if personality_prompt
                              else notebook_text)
    return personality_prompt


def _captain_secondary_options() -> int:
    """range_control.CAPTAIN_SECONDARY_OPTIONS (the doctrine quotes it)."""
    try:
        from .range_control import CAPTAIN_SECONDARY_OPTIONS
    except ImportError:  # pragma: no cover - script-style imports
        from llm.range_control import CAPTAIN_SECONDARY_OPTIONS
    return CAPTAIN_SECONDARY_OPTIONS


def _arcs_note(ship_type: Optional[str]) -> str:
    """The hull class's static weapon-arc facts (arcs_status.blind_cone_doctrine)."""
    try:
        from .arcs_status import blind_cone_doctrine
    except ImportError:  # pragma: no cover - script-style imports
        from llm.arcs_status import blind_cone_doctrine
    try:
        return blind_cone_doctrine(ship_type)
    except Exception:  # noqa: BLE001 - doctrine text only
        return ""


def _end_battle_line(names: set) -> str:
    """The OTHER line for the battle-ending tools this captain is offered
    (propose_draw was listed to captains under an admiral, who lack it)."""
    tools = [t for t in ("surrender", "propose_draw") if t in names or not names]
    if not tools:
        return ""
    what = {"surrender": "strike your colours", "propose_draw": "offer a draw (decided by points)"}
    return "- " + " / ".join(tools) + ": " + "; ".join(what[t] for t in tools) + "\n"


def build_captain_doctrine(
    ship_type: Optional[str] = None,
    fleet_data: Optional[Dict[str, Any]] = None,
    personality: CaptainPersonality = CaptainPersonality.BALANCED,
    personality_text: Optional[str] = None,
    notebook_text: Optional[str] = None,
    decision_interval_s: float = 30.0,
    tool_names: Optional[Iterable[str]] = None,
    has_admiral: bool = False,
    ship_status: Optional[Dict[str, Any]] = None,
    sequential_captains: bool = False,
    **_ignored: Any,
) -> str:
    """
    The captain's cached system prompt: identical across every checkpoint of a
    battle and free of the ship's name, so hulls of one class with the same
    personality share one cached prefix.

    Gated on armament: torpedo-only hulls get no gun physics, gun tactics,
    ammo or weapons-order text (they used to, and reasoned about spinal
    coilguns they do not mount); gun hulls get no torpedo tactics.
    tool_names: the tools this captain is offered (fleet_signal / report
    tool / launch_torpedo mentions follow them).
    """
    ship_status = ship_status or {}
    names = set(tool_names or ())
    has_guns = ship_has_guns(ship_type, fleet_data)
    has_torps = ("launch_torpedo" in names) or bool(
        fleet_data and ship_type and any(
            (w.get("type") or "").startswith("torpedo")
            for w in fleet_data.get("ships", {}).get(ship_type, {}).get("weapons", [])))

    ship_capabilities = build_ship_capabilities(
        ship_name="",
        hull_integrity=ship_status.get("hull_integrity", 100),
        heat_percent=ship_status.get("heat_percent", 0),
        delta_v_remaining=ship_status.get("delta_v_remaining", 500),
        nose_armor=ship_status.get("nose_armor", 10),
        lateral_armor=ship_status.get("lateral_armor", 5),
        tail_armor=ship_status.get("tail_armor", 3),
        heatsink_capacity=ship_status.get("heatsink_capacity", 525),
        radiators_extended=False,
        ship_type=ship_type or "destroyer",
        fleet_data=fleet_data,
        decision_interval_s=decision_interval_s,
    )

    actions = ["set_maneuver or set_heading"]
    if has_guns:
        actions.append("set_weapons_order")
    if has_torps:
        actions.append("launch_torpedo")
    actions.append("set_primary_target")
    weapon_notes = []
    if has_guns:
        weapon_notes += [
            "- set_primary_target changes the target followed by persistent gun orders.",
            "- set_weapons_order sets firing policy; it persists until changed.",
            "- Guns fire salvos one slug at a time; the hit-probability gate and firing arc",
            "  are checked for EVERY shot. Interrupted salvos resume when firing is possible.",
        ]
    if has_torps:
        weapon_notes.append("- launch_torpedo orders a salvo for this decision window; check the "
                            "torpedo line of the target first.")

    comms = ["COMMUNICATION (only when it changes what someone will do):"]
    if "fleet_signal" in names:
        comms += [
            "- fleet_signal (read in FLEET NET next checkpoint; launches, kills, PD losses and target",
            "  switches already reach your fleet as ENGINE lines) - signal your INTENT, when you:",
            "    TARGET_CLAIM  claim or split targets (focus fire, no overkill): \"Taking <enemy B>;"
            " <friend> finishes <enemy A>.\"",
            "    TOT_SYNC  launch for a joint arrival: eta_s=45 \"3 rounds on <enemy A> - launch to"
            " land with them.\"",
            "    PD_COVER_REQUEST  face more rounds than your PD blinds: to=<friend> \"4 inbound,"
            " 2 turrets here - cover me.\"",
            "    BREAKING_OFF  leave your post or the formation: \"Hull 30%, opening range -"
            " <friend> take my lane.\"",
            "  (<enemy A> / <friend>: real ship names from your ENEMIES / FRIENDLIES.)",
        ]
    if sequential_captains:
        # A fact about the turn, not advice (lane cmdcap, sequential captains).
        comms.append("- Your side's captains decide one after another each checkpoint (ship order, "
                     "rotated one place per checkpoint), all on the same start-of-checkpoint "
                     "picture; every order takes effect together. THIS CHECKPOINT, BEFORE YOU "
                     "lists what the captains before you ordered (signals to you or all, target, "
                     "launches, maneuver); the captains after you see yours the same way.")
    if "send_message" in names or not names:
        comms.append("- send_message: the OPEN channel - the ENEMY reads it (taunts, surrender "
                     "demands). Not for coordination.")
    if has_admiral:
        report = "report_to_admiral" if "report_to_admiral" in names else "respond_to_orders"
        comms.append(f"- {report}: to your Admiral, ONLY to DEVIATE or report UNABLE (say why) or "
                     "to file a request/contact. Acting on your orders with tools IS the "
                     "acknowledgment - no reply needed.")
        comms.append("- discuss_with_admiral: ask before you act when an order is unclear "
                     "(one round trip).")
        comms.append("- ORDERS: follow them unless a CHECK printed under an order shows it fails "
                     "(UNREACHABLE salvo, merge, wrong range); then DEVIATE and say why.")

    return CAPTAIN_DOCTRINE.format(
        simulation_disclaimer=SIMULATION_DISCLAIMER,
        ship_capabilities=ship_capabilities,
        class_reference=class_reference_block(fleet_data),
        arcs_note=_arcs_note(ship_type),
        projectile_reference=GUN_PHYSICS_REFERENCE if has_guns else "",
        armor_breach_reference=ARMOR_BREACH_REFERENCE,
        tactics_block=GUN_TACTICS_BLOCK if has_guns else TORPEDO_TACTICS_BLOCK,
        gun_notes=gun_notes(ship_type, fleet_data) if has_guns else "",
        rhythm_note=GUN_RHYTHM_NOTE if has_guns else TORPEDO_RHYTHM_NOTE,
        damage_measure=" or ".join(
            ([("your expected GJ per shot (P(hit) x round energy)")] if has_guns else [])
            + (["a REACHABLE torpedo line and its impact energy"] if has_torps else []))
        or "the damage you can actually land",
        closeness_example=("a small fast hull at long range soaks shots for nothing" if has_guns
                           else "a close target whose torpedo line says TOO CLOSE is a wasted round"),
        primary_target_note=(
            ("the enemy your guns and INTERCEPT/PADLOCK follow"
             if has_guns else "the enemy INTERCEPT/PADLOCK and your launches follow by default")
            + (" (launch_torpedo can take its own target_id)" if has_torps else "")),
        comms_block="\n".join(comms) + "\n",
        end_battle=_end_battle_line(names),
        # Admiral-only text: a captain with no admiral is not told about
        # admiral orders, formations or report_to_admiral (cmdcap round 2).
        admiral_exception=(
            "  Exception: a HEADING or MANEUVER ORDER from your admiral is already applied to your\n"
            "  ship - calling set_maneuver/set_heading REPLACES it (and breaks formation; set_maneuver\n"
            "  EVADE replaces a heading too - its evade already rides on it). Overriding is your call;\n"
            "  the Admiral reads \"NOT as ordered\" - say why (reason= on the call, or report_to_admiral).\n"
            if has_admiral else ""),
        throttle_admiral=(
            " In fleet battles, your Admiral may\norder specific throttle (e.g., \"INTERCEPT at 50%\") "
            "to maintain formation with slower ships.\nFollow throttle orders if given - formation "
            "cohesion matters for mutual point defense." if has_admiral else ""),
        position_example="an admiral's" if has_admiral else "a fleet-mate's",
        full_others=FULL_SOLUTION_CONTACTS - 1,
        range_secondary=_captain_secondary_options(),
        compact_note=("\n- COMPACT TURN: while your Admiral's maneuver flies and there is no merge warning,"
                      "\n  order conflict, deviation or torpedo inbound, RANGE CONTROL lists vectors only,"
                      "\n  ENEMIES give full solutions for your primary and one other, FRIENDLIES no"
                      "\n  bearings. Any of those triggers brings the full blocks back."
                      if has_admiral else ""),
        compact_solution=" / ".join(
            (["best P(hit) of a gun that bears"] if has_guns else [])
            + (["torpedo verdict"] if has_torps else []))
        or "no fire solution",
        gun_legend=(f" Gun lines: P(hit) = the fire-control gate per shot now - it already counts\n  where his maneuvering and dodging can take him during the round's flight; shots = your "
                    f"chances in the next {decision_interval_s:g} s incl. salvo cooldown, if aim "
                    f"and evasion persist." if has_guns else ""),
        action_tools=", ".join(actions),
        execute_weapon_notes="".join(f"{line}\n" for line in weapon_notes),
        decision_interval_s=decision_interval_s,
        personality_prompt=build_personality_prompt(personality, personality_text, notebook_text),
    )


# ---------------------------------------------------------------------------
# Volatile captain turn
# ---------------------------------------------------------------------------

# Per-item budget for FLEET NET / ENEMY TRANSMISSIONS (~40 tokens each).
COMMS_ITEM_MAX_CHARS = 160
FLEET_NET_MAX_ITEMS = 8
ENEMY_TRANSMISSIONS_MAX_ITEMS = 3
# Channels of the comms_message schema heard as friendly traffic.
FRIENDLY_CHANNELS = frozenset({"fleet_net", "direct", "admiral_to_captain"})
# Heat outlook is shown only when 100% is this close (seconds).
HEAT_OUTLOOK_SHOW_S = 600.0


def strip_captain_title(name: Optional[str]) -> str:
    """'Captain Dart-3' -> 'Dart-3' (configs often include the title already)."""
    name = (name or "").strip()
    return name[len("Captain "):] if name.startswith("Captain ") else name


def ship_ref(name: Optional[str], ship_id: Optional[str]) -> str:
    """'OCS Lancer-1 [beta_3]': the id disambiguates names shared across fleets."""
    name = name or ship_id or "?"
    return f"{name} [{ship_id}]" if ship_id and ship_id != name else str(name)


def _vec(d: Optional[Dict[str, float]], fmt: str = "+.2f") -> str:
    d = d or {}
    return f"({d.get('x', 0.0):{fmt}},{d.get('y', 0.0):{fmt}},{d.get('z', 0.0):{fmt}})"


def _rate(closing_kps: float) -> str:
    return (f"closing {closing_kps:.2f} km/s" if closing_kps >= 0
            else f"OPENING {-closing_kps:.2f} km/s")


def _body_words(bearing: Optional[Dict[str, float]]) -> str:
    if not bearing:
        return ""
    return "-".join((
        "ahead" if bearing.get("forward", 0.0) >= 0 else "behind",
        "starboard" if bearing.get("starboard", 0.0) >= 0 else "port",
        "above" if bearing.get("up", 0.0) >= 0 else "below",
    ))


def _maneuver_text(m: Optional[Dict[str, Any]]) -> str:
    if not m:
        return "coasting"
    kind = m.get("type", "?")
    kind = "EVADE" if kind == "EVASIVE" else kind
    if kind in ("MAINTAIN", "PADLOCK"):
        return kind  # the drive is off: "PADLOCK@100%" read as a burn
    text = f"{kind}@{float(m.get('throttle', 1.0)) * 100:.0f}%"
    if kind == "HEADING" and m.get("heading"):
        text = f"HEADING {_vec(m['heading'])}@{float(m.get('throttle', 1.0)) * 100:.0f}%"
    if m.get("burn_mode"):
        text += " " + m["burn_mode"]
    return text


def _heat_lines(ship_status: Dict[str, Any], has_guns: bool = True) -> List[str]:
    """Heat + radiators; the time-to-100% outlook only when it is close. A
    gunless hull is not shown the guns-hold rung of the ladder."""
    thermal = ship_status.get("thermal")
    heat_pct = ship_status.get("heat_percent", 0.0)
    if not thermal:
        rad = "EXTENDED (+cooling, exposed)" if ship_status.get("radiators_extended") \
            else "RETRACTED (protected, no cooling)"
        return [f"  heat {heat_pct:.0f}% | radiators {rad}"]
    line = (f"  heat {thermal['heat_percent']:.0f}% ({thermal['heat_gj']:.0f}/"
            f"{thermal['capacity_gj']:.0f} GJ), net {thermal['net_rate_mw']:+.0f} MW")
    if thermal.get("guns_heat_limited"):
        line += " - GUNS HOLDING FIRE (too hot)"
    extended = thermal.get("radiators_extended")
    t100 = thermal.get("time_to_100_extended_s" if extended else "time_to_100_retracted_s")
    if thermal["heat_percent"] >= 50 or (t100 is not None and t100 < HEAT_OUTLOOK_SHOW_S):
        guns_rung = (f"guns hold {_thermal.HEAT_GUN_HOLD_FRACTION * 100:.0f}%, "
                     if has_guns else "")
        line += (f" [{guns_rung}radiators forced "
                 f"{_thermal.HEAT_AUTO_EXTEND_FRACTION * 100:.0f}%, MELTDOWN "
                 f"{_thermal.REACTOR_MELTDOWN_HEAT_FRACTION * 100:.0f}%]")
    if t100 is not None and t100 < HEAT_OUTLOOK_SHOW_S:
        tmelt = thermal.get("time_to_meltdown_extended_s" if extended
                            else "time_to_meltdown_retracted_s")
        line += f" | at this load: 100% in {_fmt_minutes(t100)}, meltdown in {_fmt_minutes(tmelt)}"
        if not extended:
            other = thermal.get("time_to_100_extended_s")
            line += (" (extended: never)" if other is None
                     else f" (extended: 100% in {_fmt_minutes(other)})")
    state = "EXTENDED (+cooling, exposed to fire)" if extended else "RETRACTED (protected, no cooling)"
    mode = thermal.get("radiator_mode", "manual")
    mode_txt = (f"auto: extends at {thermal.get('auto_extend_pct', 0):.0f}%" if mode == "auto"
                else "manual")
    panels = thermal.get("radiator_panels") or {}
    damaged = [f"{k.replace('tail_', '')} {v:.0f}%" for k, v in panels.items() if v < 99.5]
    rad = (f"  radiators {state} [{mode_txt}] {thermal['radiator_available_mw']:.0f}/"
           f"{thermal['radiator_rating_mw']:.0f} MW")
    if damaged:
        rad += " - damaged panels: " + ", ".join(damaged)
    return [line, rad]


def _weapons_line(ship_status: Dict[str, Any], has_guns: bool,
                  weapon_orders: Optional[Dict[str, str]] = None) -> str:
    parts = []
    remaining = ship_status.get("torpedoes_remaining")
    if remaining is not None:
        cap = ship_status.get("torpedo_capacity")
        tubes = ship_status.get("torpedo_tubes") or []
        ready = sum(1 for t in tubes if t.get("ready"))
        txt = f"torpedoes {remaining}{'/' + str(cap) if cap else ''}"
        if tubes:
            reloading = [t["cooldown"] for t in tubes if not t.get("ready") and t.get("cooldown")]
            txt += f", tubes {ready}/{len(tubes)} ready"
            if reloading:
                txt += f" (next in {min(reloading):.0f} s)"
        capacity = ship_status.get("launch_capacity")
        if capacity is not None:
            txt += f", up to {capacity} launch{'es' if capacity != 1 else ''} before your next decision"
        parts.append(txt)
    if has_guns and not ship_status.get("gun_groups"):
        # No per-mount status (legacy callers): the standing gun orders.
        orders = weapon_orders or {"spinal": "HOLD_FIRE", "turret": "HOLD_FIRE"}
        parts.append("guns " + ", ".join(f"{g} {m}" for g, m in orders.items()))
    if has_guns:
        for g in ship_status.get("gun_groups") or []:
            state = []
            if g.get("ready"):
                state.append(f"{g['ready']} ready")
            if g.get("reloading"):
                state.append(f"{len(g['reloading'])} reloading {min(g['reloading']):.0f} s")
            if g.get("destroyed"):
                state.append(f"{g['destroyed']} DESTROYED")
            label = g.get("label", g.get("group", "guns"))
            count = g.get("count", 1)
            parts.append(f"{label}{' x' + str(count) if count > 1 else ''} {g.get('mode', 'HOLD_FIRE')}"
                         f" ({', '.join(state) or 'idle'})")
    total = ship_status.get("pd_turrets_total")
    if total:
        op = ship_status.get("pd_turrets_operational", total)
        parts.append(f"PD {op}/{total} turrets{' - DEGRADED' if op < total else ''} (automatic)")
    parts.extend(ship_status.get("damaged_fittings") or [])
    return "  weapons: " + " | ".join(parts) if parts else ""


def format_my_ship(
    captain_name: str,
    ship_name: str,
    ship_type: Optional[str],
    ship_status: Dict[str, Any],
    tactical_status: Dict[str, Any],
    fleet_data: Optional[Dict[str, Any]],
    decision_interval_s: float = 30.0,
    recent_hits: Optional[str] = None,
) -> str:
    """MY SHIP: identity, world-frame state, condition, weapons, what it is flying."""
    own = tactical_status.get("own") or {}
    sim_time = tactical_status.get("sim_time", 0.0)
    turn = own.get("turn_90_s") or get_ship_turn_time_90deg(ship_type or "destroyer")
    head = f"MY SHIP: {ship_ref(ship_name, own.get('ship_id'))} - {class_label(ship_type)}"
    accel = own.get("accel_g")
    engine = own.get("engine_fraction")
    if isinstance(accel, (int, float)) and (accel <= 0.005 or (
            isinstance(engine, (int, float)) and engine <= 0.0)):
        # A 0 g drive used to vanish from the line (`if accel_g:`): captains
        # re-issued burns to a dead drive for checkpoints on end.
        head += ", DRIVE DEAD (0 g): cannot burn; RCS turns only"
        if isinstance(own.get("turn_90_rcs_s"), (int, float)):
            head += f" (90° ~{own['turn_90_rcs_s']:.0f} s)"
    else:
        if accel:
            head += f", {accel:.1f}g"
            if isinstance(engine, (int, float)) and engine < 0.995:
                head += f" (drive damaged: {engine * 100:.0f}% thrust)"
        head += f", 90° turn ~{turn:.0f} s"
    lines = [head]
    state = []
    if own.get("position_km"):
        state.append(f"position {_vec(own['position_km'], '+.1f')} km")
    if own.get("velocity_kps"):
        state.append(f"velocity {_vec(own['velocity_kps'])} km/s = {own.get('speed_kps', 0.0):.2f} km/s")
    fwd = tactical_status.get("ship_forward")
    if fwd:
        state.append(f"nose {_vec(fwd)}")
    if state:
        lines.append("  " + " | ".join(state))

    dv_total = 500.0
    if fleet_data and ship_type:
        dv_total = float(fleet_data.get("ships", {}).get(ship_type, {})
                         .get("performance", {}).get("delta_v_kps", 500))
    # Clamp: a fresh ship computed 502/500 from the rocket equation.
    dv = min(float(ship_status.get("delta_v_remaining", dv_total)), dv_total)
    damaged_panels = ship_status.get("damaged_armor_panels") or []
    weak_note = ""
    if damaged_panels:
        weak_str = ", ".join(f"{k} {cm:.0f}cm" for k, cm in damaged_panels[:4])
        weak_note = f" [weak: {weak_str}]"
    lines.append(
        f"  hull {ship_status.get('hull_integrity', 100):.0f}% | armor nose "
        f"{ship_status.get('nose_armor', 0.0):.0f} / lateral {ship_status.get('lateral_armor', 0.0):.0f}"
        f" / tail {ship_status.get('tail_armor', 0.0):.0f} cm{weak_note} | delta-v {dv:.0f}/{dv_total:.0f} km/s")
    lines.extend(_heat_lines(ship_status, ship_has_guns(ship_type, fleet_data)))
    lines.extend("  " + w for w in (ship_status.get("plume_wash") or []))
    weapons = _weapons_line(ship_status, ship_has_guns(ship_type, fleet_data),
                            (tactical_status.get("current_config") or {}).get("weapon_orders"))
    if weapons:
        lines.append(weapons)

    cfg = tactical_status.get("current_config") or {}
    m = cfg.get("current_maneuver")
    evasion = tactical_status.get("evasion_status") or {}
    if m:
        fly = f"  flying: {_maneuver_text(m)}"
        if m.get("type") == "EVASIVE" and evasion.get("mode"):
            mode = evasion["mode"]
            fly += f" (mode {mode}{': no threat, weaving around your course - not braking' if mode == 'WOBBLE' else ''})"
        start, dur = m.get("start_time"), m.get("duration")
        if start is not None and dur:
            end = start + dur
            if start >= sim_time - 1e-6:
                fly += f" - applied T+{start:.0f}, runs to T+{end:.0f}"
            elif end <= sim_time + 1e-6:
                fly += f" - issued T+{start:.0f}, EXPIRES NOW: renew it or the ship coasts"
            else:
                fly += f" - issued T+{start:.0f}, runs to T+{end:.0f}"
        lines.append(fly)
    else:
        speed = own.get("speed_kps")
        lines.append("  flying: nothing - COASTING" + (f" at {speed:.2f} km/s" if speed is not None else ""))

    target = None
    pid = tactical_status.get("primary_target_id")
    for e in tactical_status.get("enemies", []):
        if e.get("ship_id") == pid:
            target = ship_ref(e.get("name"), pid)
    lines.append(f"  primary target: {target or 'none (guns and INTERCEPT use the nearest enemy)'}")

    shots = tactical_status.get("our_shots")
    if shots:
        lines.append(f"  record: {shots} shot{'s' if shots != 1 else ''}, "
                     f"{tactical_status.get('our_hits', 0)} hit, dealt "
                     f"{tactical_status.get('our_damage_dealt', 0.0):.1f} GJ, took "
                     f"{tactical_status.get('our_damage_taken', 0.0):.1f} GJ")
    damage = format_damage_report(ship_status.get("damaged_modules") or {})
    if damage:
        lines.append("  " + damage.replace("\n  - ", "\n    - "))
    if recent_hits:
        lines.append("  " + recent_hits.replace("\n", "\n  "))
    return "\n".join(lines)


def _torpedo_threat_line(t: Dict[str, Any], allied_note: bool = True, verdict: bool = True,
                         drive_dead: bool = False) -> str:
    eta = t.get("eta_seconds", 999)
    eta_str = f"IMPACT IN {eta:.0f}s" if eta < 900 else "not closing"
    head = "BLINDED torpedo" if t.get("blinded") else "torpedo"
    source = t.get("source", "unknown")
    if t.get("blinded") and t.get("own_side"):
        source = f"{source} - YOUR OWN SIDE'S round"
    if t.get("blinded"):
        eta_str = _blinded_eta_text(t)
    line = (f"  - {head} from {source}: {t.get('distance_km', 0):.0f} km, "
            f"closing {t.get('closing_kps', 0):.1f} km/s, {eta_str}")
    if t.get("est_impact_gj") is not None:
        line += f", est ~{t['est_impact_gj']:.0f} GJ"
    if t.get("blinded"):
        # A fact about the round and the ship, not an instruction ("KEEP
        # MANEUVERING and it misses" was printed to dead-drive ships too).
        line += (" | it can no longer steer, but your drive is DEAD - nothing moves you off its line"
                 if drive_dead else " | it can no longer steer - moving off its line makes it miss")
        return line
    nez = t.get("nez_inside")
    if nez is True:
        line += " | NEZ: CANNOT be outrun"
    elif nez is False:
        line += " | NEZ: still escapable - RUN"
    needed = t.get("pd_turrets_needed")
    own = t.get("own_pd_turrets")
    if needed is not None and own is not None:
        allied = t.get("allied_pd_turrets") if allied_note else None
        if allied:
            total = own + allied
            line += f" | {pd_need_text(needed)}, you have {own} + allies {allied} bearing"
            # Under saturation the SATURATION line is the verdict: every turret
            # cannot shine on every round ("can blind it" on each of 15 rounds,
            # then "PD blinds at most 4" contradicted itself).
            if verdict:
                line += (": your PD umbrella can blind it" if needed <= total
                         else ": your PD umbrella CANNOT stop it")
        else:
            line += f" | {pd_need_text(needed)}, you have {own}"
            if verdict:
                line += ": your PD can blind it" if needed <= own else ": your PD alone CANNOT stop it"
    return line


def _pd_saturation(torps: List[Dict[str, Any]]) -> Optional[Tuple[int, int, int, int]]:
    """(live rounds, turrets bearing, turrets per round, rounds PD can blind)
    when several live rounds are inbound, else None."""
    live = [t for t in torps if not t.get("blinded") and t.get("pd_turrets_needed")]
    if len(live) < 2:
        return None
    per_round = max(1, min(int(t["pd_turrets_needed"]) for t in live))
    turrets = max((t.get("own_pd_turrets") or 0) + (t.get("allied_pd_turrets") or 0) for t in live)
    return len(live), turrets, per_round, min(len(live), turrets // per_round)


def _pd_saturation_line(torps: List[Dict[str, Any]]) -> str:
    """
    Several live rounds at once: the per-round PD numbers each assume every
    turret shines on THAT round. Say how many the umbrella can blind - the
    one PD verdict when it is saturated.
    """
    sat = _pd_saturation(torps)
    if sat is None:
        return ""
    live, turrets, per_round, can_blind = sat
    if per_round >= PD_TOO_LATE:
        return f"    PD: {live} live rounds, all {pd_need_text(per_round)}."
    if can_blind >= live:
        return (f"    PD: {live} live rounds vs {turrets} turrets bearing (~{per_round} per round): "
                f"enough turrets to blind every one.")
    return (f"    SATURATION: {live} live rounds vs {turrets} turrets bearing (~{per_round} per "
            f"round): PD blinds at most {can_blind}, {live - can_blind} arrive guided.")


def _armor_vs_torpedo_line(armor: Optional[Dict[str, Any]]) -> str:
    """What the hull's facings absorb of rounds like the first one inbound
    (captain._torpedo_armor: the engine's own ablation, trialled on copies)."""
    if not armor or not armor.get("faces"):
        return ""
    faces = ", ".join(
        f"{face} {cm:.0f} cm " + ("ALREADY BREACHED" if n == 0 else
                                  f"breaches after ~{n}" if n is not None else "holds 20+")
        for face, cm, n in armor["faces"])
    return (f"    ARMOR vs one ~{armor['gj']:.0f} GJ round (engine ablation): {faces}; past a "
            "breach a round reaches the internals.")


def format_threats_to_me(
    tactical_status: Dict[str, Any],
    merge_warnings: Optional[List[str]] = None,
    decision_interval_s: float = 30.0,
) -> str:
    """
    THREATS TO ME: what is on a collision course with this ship, who can put
    something there before the next decision, and any merge warning.
    """
    evasion = tactical_status.get("evasion_status") or {}
    torps = tactical_status.get("torpedo_threats") or []
    rounds = tactical_status.get("incoming_projectiles") or []
    hulls = tactical_status.get("torpedo_hulls_on_me") or []
    guns = tactical_status.get("guns_on_me") or []
    merges = merge_warnings or []
    if not (torps or rounds or hulls or guns or merges or evasion.get("threat_count")):
        return "THREATS TO ME: none - nothing inbound, no enemy has you targeted."

    lines = [f"THREATS TO ME ({format_threat_breakdown(evasion, 'on a collision course') if evasion else 'status unavailable'}):"]
    if torps:
        lines.append(f"  INBOUND ORDNANCE: {len(torps)} torpedo(es):")
        sat = _pd_saturation(torps)
        own = tactical_status.get("own") or {}
        dead = isinstance(own.get("engine_fraction"), (int, float)) and own["engine_fraction"] <= 0.0
        lines.extend("  " + _torpedo_threat_line(t, verdict=sat is None, drive_dead=dead)
                     for t in torps[:6])
        if len(torps) > 6:
            lines.append(f"    ... {len(torps) - 6} more")
        saturation = _pd_saturation_line(torps)
        if saturation:
            lines.append(saturation)
        armor = _armor_vs_torpedo_line(tactical_status.get("torpedo_armor"))
        if armor:
            lines.append(armor)
    if rounds:
        first = rounds[0]
        lines.append(
            f"  gun rounds inbound: {len(rounds)} - first {first.get('weapon_type', '?')} from "
            f"{first.get('source', '?')}, {first.get('distance_km', 0):.0f} km, ETA "
            f"{first.get('eta_seconds', 0):.1f} s, {first.get('bearing', '')}".rstrip(", "))
    if hulls:
        etas = [h["launch_tof_s"] for h in hulls if h.get("launch_tof_s") is not None]
        names = ", ".join(
            f"{ship_ref(h.get('name'), h.get('ship_id'))} ({h.get('tubes', 1)} tube"
            f"{'s' if h.get('tubes', 1) != 1 else ''}, {h.get('rounds', '?')} rounds)"
            for h in hulls[:4])
        line = f"  TORPEDO HULLS TARGETING YOU: {names}"
        if etas:
            soon = min(etas)
            line += (f" - a launch now lands in ~{soon:.0f}"
                     f"{'-' + format(max(etas), '.0f') if max(etas) - soon >= 5 else ''} s")
            if soon <= decision_interval_s:
                line += ", BEFORE you decide again"
            elif soon <= decision_interval_s * 2:
                line += ": after a launch you get at most ONE more decision"
        lines.append(line)
    if guns:
        lines.append("  GUNS ON YOU: " + "; ".join(
            f"{ship_ref(g.get('name'), g.get('ship_id'))} {g.get('range_km', 0):.0f} km, "
            f"P(hit you) {g.get('p_hit', 0):.0%} x {g.get('shots', 0)} shots/{decision_interval_s:g}s"
            for g in guns[:3]))
    for w in merges:
        lines.append(f"  !! {w}")
    return "\n".join(lines)


def _enemy_threat_text(e: Dict[str, Any]) -> str:
    """His remaining gun output (torpedo rounds are on the armament line)."""
    gun = e.get("gun_gj_per_min")
    return f"guns ~{gun:.0f} GJ/min" if gun else ""


def _group_forecasts(forecasts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Identical mounts (same weapon) as one entry: shots and expected hits summed."""
    grouped: Dict[str, Dict[str, Any]] = {}
    for f in forecasts:
        g = grouped.get(f["weapon_name"])
        if g is None:
            grouped[f["weapon_name"]] = dict(f, mounts=1)
            continue
        g["mounts"] += 1
        g["shots"] += f["shots"]
        g["expected_hits"] += f["expected_hits"]
        g["hit_probability"] = max(g["hit_probability"], f["hit_probability"])
        if f.get("expected_gj_per_shot") is not None:
            g["expected_gj_per_shot"] = max(g.get("expected_gj_per_shot") or 0.0,
                                            f["expected_gj_per_shot"])
    return list(grouped.values())


# ENEMIES: full fire solutions for the primary target and the best others
# (gun hulls: expected GJ in the window; launchers: torpedo verdict), one
# compact line for every other contact. An 8v8 turn used to print a two-line
# solution block for all 8 enemies (pass-4 follow-up: captain prompt size).
FULL_SOLUTION_CONTACTS = 3
# ...in a compact turn (captain._compact_turn): the primary + the best other.
COMPACT_SOLUTION_CONTACTS = 2
_TORPEDO_VERDICT_RANK = {"REACHABLE": 0, "ESCAPABLE": 1, "OVERKILL": 2, "TOO CLOSE": 3,
                         "UNREACHABLE": 4}


def _gun_label(name: Any) -> str:
    """'Coilgun Battery Mk3' -> 'Coilgun' (MY SHIP lists the full mount names)."""
    return re.sub(r"\s+(?:Battery|Mk\s?\d+)\b", "", str(name)).strip() or str(name)


def _expected_gj(e: Dict[str, Any]) -> float:
    """GJ this hull's guns are expected to land on ``e`` in the window."""
    return sum(float(f.get("shots") or 0) * float(f.get("expected_gj_per_shot") or 0.0)
               for f in e.get("weapon_hit_forecasts") or [])


def _full_solution_indices(enemies: List[Dict[str, Any]], has_guns: bool,
                           has_torpedoes: bool, limit: int = 0) -> set:
    """Which contacts get the full fire solution: the primary + the best others.
    With no primary target the nearest enemy stands in: it is the one the guns
    and INTERCEPT default to."""
    limit = limit or FULL_SOLUTION_CONTACTS
    if len(enemies) <= limit:
        return set(range(len(enemies)))
    chosen = [i for i, e in enumerate(enemies) if e.get("is_primary_target")][:1]
    if not chosen:
        chosen = [min(range(len(enemies)),
                      key=lambda i: (math.inf if enemies[i].get("distance_km") is None
                                     else float(enemies[i]["distance_km"])))]

    def rank(i: int) -> Tuple[float, float, int]:
        e = enemies[i]
        torp = (_TORPEDO_VERDICT_RANK.get(e.get("torpedo_verdict") or "", 9)
                if has_torpedoes and not has_guns else 0)
        return (torp, -_expected_gj(e) if has_guns else 0.0, i)

    for i in sorted((i for i in range(len(enemies)) if i not in chosen), key=rank):
        if len(chosen) >= limit:
            break
        chosen.append(i)
    return set(chosen)


def format_enemy_contacts(
    enemies: List[Dict[str, Any]],
    fleet_data: Optional[Dict[str, Any]] = None,
    has_guns: bool = True,
    has_torpedoes: bool = False,
    decision_interval_s: float = 30.0,
    compact_turn: bool = False,
) -> str:
    """
    ENEMIES: one line of live state per contact, then the fire solution that
    matters for THIS hull - a flown torpedo line (TOF, impact energy, PD
    cover, friendly rounds inbound, REACHABLE/...) on launchers, gun
    forecasts on gun ships - for the primary target and the best others
    (FULL_SOLUTION_CONTACTS). Every other contact is one compact line: the
    torpedo verdict / P(hit) per gun, no body-frame words. The legend (what
    P(hit) and shots mean, the window) and dir_to are in the cached doctrine;
    static class data is in its CLASS REFERENCE.
    """
    if not enemies:
        return "ENEMIES: none detected"
    weapon_types = (fleet_data or {}).get("weapon_types", {})
    # compact (captain._compact_turn): full solutions for the primary target
    # and the best other only, no dir_to on the one-line contacts.
    full = _full_solution_indices(enemies, has_guns, has_torpedoes,
                                  COMPACT_SOLUTION_CONTACTS if compact_turn else FULL_SOLUTION_CONTACTS)
    lines = [f"ENEMIES ({len(enemies)}):"]
    for i, e in enumerate(enemies):
        compact = i not in full
        sid = e.get("ship_id", "")
        stype = e.get("ship_type")
        cls = e.get("ship_class")
        if not cls or str(cls).lower() in ("unknown", "ship"):
            cls = class_label(stype) if stype else "Ship"
        head = "  [PRIMARY] " if e.get("is_primary_target") else "  "
        line = (f"{head}{ship_ref(e.get('name'), sid)} {cls} | {e.get('distance_km', 0):.0f} km, "
                f"{_rate(e.get('closing_rate', 0.0))}")
        if e.get("dir_to") and not (compact_turn and i not in full):
            line += f" | dir_to {_vec(e['dir_to'])}"
        angle = e.get("angle_deg")
        if angle is not None:
            words = "" if compact else _body_words(e.get("relative_bearing_km"))
            line += (f", {angle:.0f}° off {'nose' if compact else 'your nose'}"
                     + (f" ({words})" if words else ""))
        armor = e.get("armor") or {}
        nose = assess_armor_condition(armor.get("nose_damage_pct", 0))
        flank = assess_armor_condition(armor.get("lateral_damage_pct", 0))
        line += f" | hull {e.get('hull_percent', 100):.0f}%"
        if not nose == flank == "Intact":     # intact armor goes unsaid (doctrine)
            line += f", nose {nose}, flank {flank}"
        if e.get("crew_state") == "incapacitated":
            line += " | NOT MANEUVERING, NOT FIRING (crew incapacitated by plume wash)"
        elif e.get("crew_state") == "impaired":
            line += " | crew impaired by plume wash (slower fire)"
        spec = (fleet_data or {}).get("ships", {}).get(stype or "", {})
        if spec:
            armament = format_enemy_weapons_summary(
                spec.get("weapons", []), weapon_types,
                torpedoes_remaining=e.get("torpedoes_remaining"),
                pd_operational=e.get("pd_operational"), guns=not compact)
            if armament:
                line += " | " + armament
        threat = _enemy_threat_text(e)
        if threat:
            line += f" | {threat}"
        if e.get("has_us_targeted"):
            line += " | !! HAS YOU TARGETED"
        sol = e.get("torpedo_solution") if has_torpedoes else None
        forecasts = _group_forecasts(e.get("weapon_hit_forecasts") or []) if has_guns else []
        if compact:
            if sol:
                verdict = e.get("torpedo_verdict") or re.split(r"[ :(|]", str(sol), 1)[0]
                line += f" | torpedo {verdict}"
            if forecasts:
                bearing = [f["hit_probability"] for f in forecasts if f["shots"]]
                line += (f" | best P(hit) {max(bearing):.0%}" if bearing
                         else " | no gun bears")
            lines.append(line)
            continue
        lines.append(line)
        if sol:
            lines.append(f"    torpedo: {sol}")
        if forecasts:
            lines.append("    guns: " + " | ".join(
                f"{_gun_label(f['weapon_name'])}{' x' + str(f['mounts']) if f['mounts'] > 1 else ''} "
                f"P(hit) {f['hit_probability']:.0%}, {f['shots']} shots = "
                f"{f['expected_hits']:.2f} hits"
                + (f", ~{f['expected_gj_per_shot']:.2f} GJ/shot" if f.get("expected_gj_per_shot")
                   is not None else "")
                for f in forecasts))
            if e.get("gun_arcs"):
                lines.append(f"    arcs: {e['gun_arcs']}")
    return "\n".join(lines)


def _friendly_doing(f: Dict[str, Any]) -> Optional[str]:
    """'INTERCEPT@40% -> OCS Lancer-1 [beta_1]' (None when not reported)."""
    if "maneuver" not in f:
        return None
    text = _maneuver_text(f.get("maneuver"))
    if f.get("target_name"):
        text += f" -> {ship_ref(f['target_name'], f.get('target_id'))}"
    return text


def _friendly_line(f: Dict[str, Any], doing: bool = True, compact: bool = False) -> str:
    line = ship_ref(f.get("name"), f.get("ship_id"))
    if f.get("ship_type"):
        line += f" {class_label(f['ship_type'])}"
    line += f" | {f.get('distance_km', 0):.0f} km"
    if compact:
        pass        # no bearing / relative speed: no tool of a compact turn uses them
    elif f.get("dir_to"):
        line += f" dir_to {_vec(f['dir_to'])}"
    elif f.get("relative_bearing_km"):
        b = f["relative_bearing_km"]
        line += (f" ({abs(b.get('forward', 0)):.0f} km {'ahead' if b.get('forward', 0) >= 0 else 'behind'}, "
                 f"{abs(b.get('starboard', 0)):.0f} km {'starboard' if b.get('starboard', 0) >= 0 else 'port'})")
    elif f.get("relative_position"):
        line += f" (world frame {_vec(f['relative_position'], '+.0f')} km)"
    if f.get("rel_speed_kps") is not None and not compact:
        line += f" | rel {f['rel_speed_kps']:.2f} km/s"
    if doing and "maneuver" in f:
        line += f" | {_friendly_doing(f)}"
    if f.get("torpedoes_remaining") is not None:
        line += f" | torps {f['torpedoes_remaining']}"
        if f.get("rounds_in_flight"):
            line += f", {f['rounds_in_flight']} in flight"
            if f.get("first_impact_s") is not None:
                line += f" (first lands ~{f['first_impact_s']:.0f} s)"
    if f.get("pd_total") and f.get("pd_operational", f["pd_total"]) < f["pd_total"]:
        line += f" | PD {f['pd_operational']}/{f['pd_total']}"
    if f.get("torps_inbound"):
        # Engine-known threat to a fleet-mate (a cover request would arrive a
        # checkpoint late).
        n = f["torps_inbound"]
        line += f" | !! {n} torpedo{'es' if n != 1 else ''} inbound"
        if f.get("torps_first_s") is not None:
            line += f", first impact ~{f['torps_first_s']:.0f} s"
        pd = f.get("torps_pd")
        if pd:
            line += (f", {pd_need_text(pd['per_round'])}" if pd["per_round"] >= PD_TOO_LATE else
                     f", its PD umbrella ({pd['turrets']} turrets, ~{pd['per_round']} per round) "
                     + ("can blind all" if pd["can_blind"] >= n else
                        f"is SATURATED: blinds at most {pd['can_blind']}"))
    if round(float(f.get("hull_percent", 100) or 0)) < 100:
        line += f" | hull {f['hull_percent']:.0f}%"
    return line


def format_friendlies(
    friendlies: List[Dict[str, Any]],
    umbrella: Optional[Dict[str, Any]] = None,
    compact: bool = False,
    ordered_targets: Optional[str] = None,
) -> str:
    """
    FRIENDLIES: who is where, doing what, at whom - and the PD over you.
    Ships flying the same maneuver at the same target share one heading
    line ("3 ships PADLOCK -> OCS Lancer-2 [beta_2]:"), which also shows the
    fleet's fire split at a glance; hull and PD appear only when not intact.
    """
    if not friendlies:
        return "FRIENDLIES: none"
    head = ""
    if umbrella:
        allies = umbrella.get("allies") or []
        total = umbrella.get("own", 0) + sum(n for _, n in allies)
        head = (f"PD umbrella over you: {total} turrets within {umbrella.get('range_km', 250):.0f} km"
                f" - yours {umbrella.get('own', 0)} + {len(allies)} "
                f"{'ship' if len(allies) == 1 else 'ships'}; ")
    lines = [f"FRIENDLIES ({head}hull 100% and PD intact unless shown):"]
    if ordered_targets:
        lines.append(ordered_targets)
    groups: Dict[Optional[str], List[Dict[str, Any]]] = {}
    for f in friendlies:
        groups.setdefault(_friendly_doing(f), []).append(f)
    for doing, members in groups.items():
        if doing is not None and len(members) > 1:
            lines.append(f"  {len(members)} ships {doing}:")
            lines.extend("    " + _friendly_line(f, doing=False, compact=compact) for f in members)
        else:
            lines.extend("  " + _friendly_line(f, compact=compact) for f in members)
    return "\n".join(lines)


def _comms_line(item: Dict[str, Any]) -> str:
    role = item.get("sender_role")
    name = item.get("sender_name") or item.get("sender_id") or "?"
    if role == "engine":
        sender = "ENGINE"
    elif role == "admiral":
        sender = f"Admiral {strip_captain_title(name)}" if not str(name).startswith("Admiral") else name
    else:
        sender = ship_ref(name, item.get("sender_id"))
    channel = item.get("channel")
    to = {"direct": " -> you", "admiral_to_captain": " -> you", "fleet_net": " -> fleet"}.get(channel, "")
    text = " ".join(str(item.get("text", "")).split())
    if len(text) > COMMS_ITEM_MAX_CHARS:
        text = text[:COMMS_ITEM_MAX_CHARS - 3] + "..."
    t = item.get("sent_t", item.get("delivered_t"))
    when = f"T+{float(t):.0f} " if isinstance(t, (int, float)) else ""
    line = f"  {when}{sender}{to}: \"{text}\""
    # TOT_SYNC eta_s is seconds from the SENDER's checkpoint; read a
    # checkpoint later it was 30 s stale. Rebased to an absolute time.
    eta = (item.get("structured") or {}).get("eta_s")
    if isinstance(eta, (int, float)) and isinstance(t, (int, float)):
        line += f" [rounds land ~T+{float(t) + float(eta):.0f}]"
    return line


def is_friendly_comms(item: Dict[str, Any], own_faction: Optional[str] = None) -> bool:
    """FLEET NET vs ENEMY TRANSMISSIONS for one comms_message dict."""
    channel = item.get("channel")
    if item.get("sender_role") == "engine" or channel in FRIENDLY_CHANNELS:
        return True
    if channel == "enemy_broadcast":
        return False
    if own_faction and item.get("faction"):
        return item["faction"] == own_faction
    return False


def format_comms(
    items: Optional[List[Dict[str, Any]]],
    own_faction: Optional[str] = None,
) -> str:
    """
    FLEET NET (own fleet, admiral and engine signals) and ENEMY
    TRANSMISSIONS, as separate sections. Everything used to arrive under
    "ENEMY TRANSMISSION:", so a wingman's "taking Lancer-3" read as enemy
    chatter and captains stopped coordinating.
    """
    items = list(items or [])
    if not items:
        return ""
    friendly = [i for i in items if is_friendly_comms(i, own_faction)]
    enemy = [i for i in items if not is_friendly_comms(i, own_faction)]
    out = []
    if friendly:
        lines = ["FLEET NET (your fleet, your admiral and engine signals):"]
        lines += [_comms_line(i) for i in friendly[:FLEET_NET_MAX_ITEMS]]
        if len(friendly) > FLEET_NET_MAX_ITEMS:
            lines.append(f"  ... {len(friendly) - FLEET_NET_MAX_ITEMS} more")
        out.append("\n".join(lines))
    if enemy:
        lines = ["ENEMY TRANSMISSIONS (open channel - the enemy is talking):"]
        lines += [_comms_line(i) for i in enemy[:ENEMY_TRANSMISSIONS_MAX_ITEMS]]
        if len(enemy) > ENEMY_TRANSMISSIONS_MAX_ITEMS:
            lines.append(f"  ... {len(enemy) - ENEMY_TRANSMISSIONS_MAX_ITEMS} more")
        out.append("\n".join(lines))
    return "\n\n".join(out)


def format_peer_turns(peers: List[Dict[str, Any]],
                      position: Optional[Tuple[int, int]] = None) -> str:
    """
    THIS CHECKPOINT, BEFORE YOU (sequential captains): what the captains of
    this side who decided before this one ordered at this checkpoint, in the
    FRIENDLIES / FLEET NET forms (captain.peer_turn_summary). Facts only.
    """
    n, of = position or (len(peers) + 1, None)
    where = f"you decide {n} of {of}" if of else f"you decide {n}"
    if not peers:
        return (f"THIS CHECKPOINT: {where}, first; the captains after you see your signals, "
                "target, launches and maneuver before they decide. All orders apply together.")
    lines = [f"THIS CHECKPOINT, BEFORE YOU ({where}; their orders apply with yours, not before):"]
    for p in peers:
        parts = []
        m = p.get("maneuver")
        if m:
            text = _maneuver_text(m)
            if m.get("target_name"):
                text += f" -> {m['target_name']}"
            if m.get("evade"):
                text += f", evade {m['evade']}"
            parts.append(text)
        else:
            parts.append(f"no maneuver call (keeps {p['keeps']})" if p.get("keeps")
                         else "no maneuver call (coasts)")
        if p.get("target"):
            parts.append(f"target {p['target']}")
        for launch in p.get("launches") or []:
            text = (f"launched {launch['count']} torpedo{'es' if launch['count'] != 1 else ''} "
                    f"at {launch['target']} ({launch['profile']}")
            if launch.get("eta_s") is not None:
                text += f", impact ~{launch['eta_s']:.0f} s after launch"
            parts.append(text + ")")
        lines.append(f"  {ship_ref(p.get('name'), p.get('ship_id'))}: " + " | ".join(parts))
        for sig in p.get("signals") or []:
            to = str(sig.get("to") or "ALL")
            item = {"sender_name": p.get("name"), "sender_id": p.get("ship_id"),
                    "channel": "fleet_net" if to.upper() == "ALL" else "direct",
                    "text": f"[{sig.get('kind') or 'FREE'}] {sig.get('text') or ''}",
                    "sent_t": p.get("t"), "structured": {"eta_s": sig.get("eta_s")}}
            lines.append("  " + _comms_line(item))
    return "\n".join(lines)


def build_captain_turn(
    captain_name: str,
    ship_name: str,
    ship_status: Dict[str, Any],
    tactical_status: Dict[str, Any],
    ship_type: Optional[str] = None,
    fleet_data: Optional[Dict[str, Any]] = None,
    decision_interval_s: float = 30.0,
    received_messages: Optional[str] = None,
    decision_history: Optional[str] = None,
    message_history: Optional[str] = None,
    battle_summary: Optional[str] = None,
    shot_history: Optional[str] = None,
    recent_hits: Optional[str] = None,
    decision_number: Optional[int] = None,
    lost_turn: Optional[str] = None,
    range_control: Optional[str] = None,
    merge_warnings: Optional[List[str]] = None,
    orders: Optional[str] = None,
    comms: Optional[List[Dict[str, Any]]] = None,
    own_faction: Optional[str] = None,
    captain_log: Optional[str] = None,
    execution_feedback: Optional[str] = None,
    tool_errors: Optional[str] = None,
    tool_names: Optional[Iterable[str]] = None,
    compact: bool = False,
    peer_turns: Optional[List[Dict[str, Any]]] = None,
    peer_turn_position: Optional[Tuple[int, int]] = None,
    battle_clock: Optional[Tuple[int, Dict[str, Any]]] = None,
    objective_line: str = "",
    **_ignored: Any,
) -> str:
    """
    The volatile per-checkpoint turn, in the order a captain needs it:
    who/when, MY SHIP, THREATS TO ME, ENEMIES (+ fire solutions), FRIENDLIES,
    RANGE CONTROL, ORDERS, FLEET NET / ENEMY TRANSMISSIONS, then history,
    log and engine feedback. Every section is optional so test doubles and
    1v1 duels render cleanly.
    """
    sim_time = tactical_status.get("sim_time", 0.0)
    has_guns = ship_has_guns(ship_type, fleet_data)
    names = set(tool_names or ())
    has_torps = ("launch_torpedo" in names) or (ship_status.get("torpedoes_remaining") is not None)
    sections = []
    header = [f"{CAPTAIN_TURN_MARKER}{sim_time:.0f}s) ==="]
    who = strip_captain_title(captain_name)
    following = f"next decision T+{sim_time + decision_interval_s:.0f}."
    clock_line = None
    if battle_clock and battle_clock[1] and battle_clock[0]:
        # fleet_intel.battle_clock, as the admiral's header states it.
        cp, clock = battle_clock
        end = float(clock["end_s"])
        if cp >= clock["checkpoints"] or sim_time + decision_interval_s >= end - 1e-6:
            following = (f"no later decision: the battle ends at T+{end:.0f}." if end > sim_time + 1e-6
                         else "the battle ends now: these orders are not flown.")
        clock_line = (f"BATTLE CLOCK: checkpoint {cp} of {clock['checkpoints']}, "
                      f"battle ends at T+{end:.0f}s.")
    header.append(
        f"You are Captain {who}, commanding {ship_name}."
        + (f" Decision {decision_number}: your" if decision_number else " Your")
        + f" orders lock for {decision_interval_s:g} s; {following}")
    if clock_line:
        header.append(clock_line)
        from .fleet_intel import long_turn_text
        long_turn = long_turn_text(decision_interval_s, battle_clock[1])
        if long_turn:
            header.append(long_turn)
    if objective_line:
        header.append(objective_line)
    sections.append("\n".join(header))
    if lost_turn:
        sections.append(lost_turn)
    sections.append(format_my_ship(captain_name, ship_name, ship_type, ship_status, tactical_status,
                                   fleet_data, decision_interval_s, recent_hits))
    sections.append(format_threats_to_me(tactical_status, merge_warnings, decision_interval_s))
    sections.append(format_enemy_contacts(tactical_status.get("enemies", []), fleet_data,
                                          has_guns=has_guns, has_torpedoes=has_torps,
                                          decision_interval_s=decision_interval_s,
                                          compact_turn=compact))
    sections.append(format_friendlies(tactical_status.get("friendlies", []),
                                      tactical_status.get("pd_umbrella"), compact=compact,
                                      ordered_targets=tactical_status.get("ordered_targets")))
    if range_control:
        sections.append(range_control)
    if orders:
        sections.append(orders)
    comms_text = format_comms(comms, own_faction)
    if comms_text:
        sections.append(comms_text)
    if peer_turns is not None:
        sections.append(format_peer_turns(peer_turns, peer_turn_position))
    if received_messages:
        # Legacy free-text form: the sender's side is unknown here, so it is
        # NOT labelled as enemy traffic.
        sections.append(f"MESSAGES RECEIVED:\n{received_messages}")
    history = [h for h in (battle_summary, shot_history if has_guns else None,
                           decision_history, captain_log, message_history) if h]
    if history:
        sections.append("\n\n".join(history))
    if execution_feedback:
        sections.append(execution_feedback)
    if tool_errors:
        sections.append(tool_errors)
    actions = ["set_maneuver/set_heading"]
    if has_guns:
        actions.append("set_weapons_order")
    if has_torps:
        actions.append("launch_torpedo")
    actions.append("set_primary_target")
    sections.append(
        f"DECISION POINT {decision_number or 1}. Your orders, Captain: tool calls "
        f"({', '.join(actions)}); words alone do nothing.")
    return "\n\n".join(s for s in sections if s)


def build_captain_prompt(**kwargs: Any) -> str:
    """
    Complete captain prompt as one string: cached doctrine + volatile turn.

    Accepts the build_captain_turn / build_captain_doctrine keyword
    arguments (captain_name, ship_name, ship_status, tactical_status,
    personality, personality_text, ship_type, fleet_data, notebook_text,
    decision_interval_s, history strings, orders, comms, ...).
    """
    system, turn = _captain_parts(**kwargs)
    return system + "\n\n" + turn


def _captain_parts(**kwargs: Any) -> Tuple[str, str]:
    kwargs.setdefault("ship_status", {})
    kwargs.setdefault("tactical_status", {})
    kwargs.setdefault("captain_name", "Captain")
    kwargs.setdefault("ship_name", "Ship")
    system = build_captain_doctrine(**kwargs).strip()
    turn = build_captain_turn(**kwargs).strip()
    return system, turn


def build_captain_messages(**kwargs: Any) -> List[Dict[str, str]]:
    """
    The captain request as a cacheable system prompt plus a volatile user turn.

    The system prompt is the doctrine alone (no name, no per-checkpoint
    state), byte-identical across checkpoints so the provider serves it from
    cache; everything that changes lives in the user turn.

    Accepts the same keyword arguments as build_captain_prompt().
    """
    system, turn = _captain_parts(**kwargs)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": turn},
    ]

__all__ = ['COMMS_ITEM_MAX_CHARS', 'COMPACT_SOLUTION_CONTACTS', 'ENEMY_TRANSMISSIONS_MAX_ITEMS', 'FLEET_NET_MAX_ITEMS', 'FRIENDLY_CHANNELS', 'FULL_SOLUTION_CONTACTS', 'HEAT_OUTLOOK_SHOW_S', '_TORPEDO_VERDICT_RANK', '_arcs_note', '_armor_vs_torpedo_line', '_body_words', '_captain_parts', '_captain_secondary_options', '_comms_line', '_end_battle_line', '_enemy_threat_text', '_expected_gj', '_friendly_doing', '_friendly_line', '_full_solution_indices', '_group_forecasts', '_gun_label', '_heat_lines', '_maneuver_text', '_pd_saturation', '_pd_saturation_line', '_rate', '_torpedo_threat_line', '_vec', '_weapons_line', 'build_captain_doctrine', 'build_captain_messages', 'build_captain_prompt', 'build_captain_turn', 'build_personality_prompt', 'build_personality_selection_prompt', 'format_comms', 'format_enemy_contacts', 'format_friendlies', 'format_my_ship', 'format_peer_turns', 'format_threats_to_me', 'is_friendly_comms', 'ship_ref', 'strip_captain_title']

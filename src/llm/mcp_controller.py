"""
MCP Controller - Replaces LLMAdmiral for MCP-controlled fleets.

Key design: MCP receives admiral-level visibility (full friendly ship data,
observable enemy data) but issues captain-level commands directly to ships,
bypassing AI captains entirely.
"""

import asyncio
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, TYPE_CHECKING

from .mcp_state import (
    get_mcp_state,
    MCPBattleState,
    MCPCommand,
    MCPCommandType,
)
from .mcp_chat import AdmiralChat, ChatMessage
from .admiral import (
    AdmiralSnapshot,
    FriendlyShipSnapshot,
    EnemyShipSnapshot,
    ProjectileSnapshot,
)

if TYPE_CHECKING:
    from .captain import LLMCaptain



def _crew_state(ship):
    """drive_plume.crew_state (works for both import styles)."""
    try:
        from ..drive_plume import crew_state
    except ImportError:
        from drive_plume import crew_state
    return crew_state(ship)


def _arcs_status_lines(simulation, ship):
    """Weapon-arc state lines (src/llm/arcs_status.py): what bears, what unmasks."""
    from .arcs_status import arcs_status_lines
    try:
        return arcs_status_lines(simulation, ship)
    except Exception:  # noqa: BLE001 - advisory only
        return []


def _plume_status_lines(simulation, ship):
    """drive_plume.plume_status_lines (works for both import styles)."""
    try:
        from ..drive_plume import plume_status_lines
    except ImportError:
        from drive_plume import plume_status_lines
    return plume_status_lines(simulation, ship)


def _damaged_fitting_lines(ship):
    """battle_damage.damaged_fitting_lines (works for both import styles)."""
    try:
        from ..battle_damage import damaged_fitting_lines
    except ImportError:  # imported as a top-level module
        from battle_damage import damaged_fitting_lines
    return damaged_fitting_lines(ship)

def _thermal_outlook(ship: Any) -> Optional[Dict[str, Any]]:
    """Heat outlook (rates, time to 100% / meltdown, radiator health) for MCP clients."""
    thermal = getattr(ship, 'thermal_system', None)
    if thermal is None or not hasattr(thermal, 'outlook'):
        return None
    try:
        from ..thermal import (HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
                               REACTOR_MELTDOWN_HEAT_FRACTION)
    except ImportError:  # pragma: no cover - script-style imports
        from thermal import (HEAT_GUN_HOLD_FRACTION, HEAT_AUTO_EXTEND_FRACTION,
                             REACTOR_MELTDOWN_HEAT_FRACTION)
    out = thermal.outlook()
    out["ladder_pct"] = {
        "guns_hold": HEAT_GUN_HOLD_FRACTION * 100.0,
        "radiators_forced": HEAT_AUTO_EXTEND_FRACTION * 100.0,
        "reactor_meltdown": REACTOR_MELTDOWN_HEAT_FRACTION * 100.0,
    }
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}


def _radiators_extended(ship: Any) -> bool:
    """
    Report whether any radiator is actually extended.

    Derived from the thermal system (same as captain.py) rather than from a
    shadow flag written by set_radiators: radiators can be destroyed, and
    extend_all() only extends the survivors, so a written flag can disagree
    with the simulation.
    """
    thermal = getattr(ship, 'thermal_system', None)
    if not thermal or not getattr(thermal, 'radiators', None):
        return False
    # Damaged-but-deployed panels count as extended (they still reject heat).
    return thermal.radiators.any_extended


def _select_display_weapon(ship: Any):
    """
    Pick the weapon whose firing solution is shown to the commander.

    Prefers an operational spinal mount (the ship's main gun), then any
    operational non-PD weapon. Returns (slot, weapon_state) or (None, None).
    """
    spinal = None
    turret = None
    for slot, weapon_state in getattr(ship, 'weapons', {}).items():
        if slot.startswith("pd_"):
            continue
        if not getattr(weapon_state, 'is_operational', True):
            continue
        weapon = getattr(weapon_state, 'weapon', None)
        if weapon is None:
            continue
        if weapon.is_turreted:
            if turret is None:
                turret = (slot, weapon_state)
        elif spinal is None:
            spinal = (slot, weapon_state)
    chosen = spinal or turret
    return chosen if chosen else (None, None)


def compute_hit_probability(shooter: Any, target: Any, simulation: Any = None) -> Dict[str, Any]:
    """
    Compute the hit probability the simulation would use to resolve a shot.

    With ``simulation`` this is CombatSimulation.gun_firing_solution - the
    number that actually gates the shot (FIRE_WHEN_OPTIMAL), target motion
    and dodging included - instead of an ad-hoc distance curve. Without it
    only the round's conversion (dispersion) part can be computed, which is
    an upper bound: it assumes the target is still where the round was aimed.

    Returns:
        Dict with "hit_chance" (percent, 0-100), "weapon_slot" and
        "muzzle_velocity_kps"; hit_chance is 0.0 when no weapon can fire.
    """
    from ..firecontrol import calculate_hit_probability
    from ..geometry import ShipGeometry

    result = {"hit_chance": 0.0, "weapon_slot": None, "muzzle_velocity_kps": None}
    if shooter is None or target is None:
        return result

    slot, weapon_state = _select_display_weapon(shooter)
    if weapon_state is None:
        return result

    muzzle_velocity_kps = weapon_state.weapon.muzzle_velocity_kps
    result["weapon_slot"] = slot
    result["muzzle_velocity_kps"] = muzzle_velocity_kps

    if simulation is not None and hasattr(simulation, "gun_firing_solution"):
        solution = simulation.gun_firing_solution(shooter, target, weapon_state)
        result["hit_chance"] = 100.0 * solution.hit_probability if solution.can_fire else 0.0
        return result

    target_geometry = getattr(target, 'geometry', None)
    if not target_geometry:
        # Same fallback the simulation uses when a ship has no geometry.
        # ShipGeometry's fields are length/radius/nose_cone/engine_section - the
        # beam_m/nose_section_length/tail_section_length spelling raised TypeError,
        # so this "fallback" crashed instead of degrading.
        target_geometry = ShipGeometry(
            length_m=100.0,
            radius_m=12.5,
            nose_cone_length_m=20.0,
            engine_section_length_m=20.0,
        )

    # Evasion test mirrors CombatSimulation.gun_firing_solution (accepts the
    # legacy 'EVADE' spelling too).
    maneuver = getattr(target, 'current_maneuver', None)
    is_evading = (
        maneuver is not None
        and hasattr(maneuver, 'maneuver_type')
        and maneuver.maneuver_type.name in ('EVADE', 'EVASIVE')
    )

    solution = calculate_hit_probability(
        shooter_position=shooter.position,
        shooter_velocity=shooter.velocity,
        target_position=target.position,
        target_velocity=target.velocity,
        target_geometry=target_geometry,
        target_forward=target.forward,
        muzzle_velocity_kps=muzzle_velocity_kps,
        target_is_evading=is_evading,
    )

    result["hit_chance"] = 100.0 * solution.hit_probability if solution.can_fire else 0.0
    return result


def _ship_display_name(simulation: Any, ship_id: Optional[str]) -> str:
    """A ship's display name (set as ship.name by the battle runner), else its id."""
    ship = simulation.get_ship(ship_id) if ship_id else None
    return (getattr(ship, 'name', None) or getattr(ship, 'ship_name', None)
            or ship_id or 'Unknown')


@dataclass
class MCPControllerConfig:
    """Configuration for an MCP-controlled fleet."""
    faction: str
    name: str = "MCP Commander"
    command_timeout: float = 60.0  # Seconds to wait for MCP client


class MCPController:
    """
    Controller for MCP-controlled fleets.

    Replaces LLMAdmiral when a fleet is controlled via MCP.
    Provides admiral-level visibility but accepts captain-level commands.
    """

    def __init__(
        self,
        config: MCPControllerConfig,
        fleet_data: Dict[str, Any],
        chat: Optional[AdmiralChat] = None,
    ):
        """
        Initialize MCP controller.

        Args:
            config: Controller configuration
            fleet_data: Ship specifications from fleet_ships.json
            chat: Shared chat system (optional)
        """
        self.config = config
        self.faction = config.faction
        self.fleet_data = fleet_data
        self.chat = chat or AdmiralChat()

        # Get shared state singleton
        self._state = get_mcp_state()
        self._state.register_faction(self.faction)

        # State tracking
        self.decision_count = 0
        self.has_proposed_draw = False
        self.has_accepted_draw = False
        self.has_surrendered = False

        # Battle progress, published to the MCP client in every state snapshot.
        # The battle runner owns these: the HTTP loop never calls get_commands(),
        # so they cannot be derived from decision_count alone.
        self.checkpoint_number = 0
        self.is_battle_active = True
        self.enemy_proposed_draw = False

        # Pending message to enemy (via chat system)
        self._pending_enemy_message: Optional[str] = None

        # Engine verdicts on the last applied commands (record_command_results)
        self.command_feedback: List[Dict[str, Any]] = []

        # Ship mappings
        self._ship_id_to_name: Dict[str, str] = {}
        self._ship_name_to_id: Dict[str, str] = {}

    @property
    def name(self) -> str:
        """Get controller name."""
        return self.config.name

    def record_command_results(self, results: Dict[str, Any], timestamp: float) -> None:
        """
        Keep what apply_mcp_commands_to_simulation made of this checkpoint's
        commands for the next state snapshot (MCPBattleState.command_feedback):
        every rejected command with its reason, and every applied one that
        carries engine notes. Rejections used to reach only the server
        console, so an MCP commander never learned an order was dropped.
        """
        feedback: List[Dict[str, Any]] = []
        for entry in results.get("errors") or []:
            feedback.append({"t": timestamp, "status": "rejected",
                             "command": entry.get("command"), "ship_id": entry.get("ship_id"),
                             "error": entry.get("error")})
        for entry in results.get("applied") or []:
            if entry.get("notes"):
                feedback.append({"t": timestamp, "status": "applied",
                                 "command": entry.get("command"), "ship_id": entry.get("ship_id"),
                                 "notes": list(entry["notes"])})
        self.command_feedback = feedback

    def set_ship_mapping(self, name_to_id: Dict[str, str]) -> None:
        """Set the mapping from ship names to IDs."""
        self._ship_name_to_id = name_to_id
        self._ship_id_to_name = {v: k for k, v in name_to_id.items()}

    def set_battle_progress(
        self,
        checkpoint_number: int,
        is_battle_active: bool,
        enemy_proposed_draw: bool = False,
    ) -> None:
        """
        Publish battle progress to the MCP client.

        Called by the battle runner before each state update so the client can
        see the turn number, whether the battle is still running, and whether
        the enemy has a draw proposal outstanding.
        """
        self.checkpoint_number = checkpoint_number
        self.is_battle_active = is_battle_active
        self.enemy_proposed_draw = enemy_proposed_draw

    def build_state_for_mcp(
        self,
        simulation: Any,
        captains: List['LLMCaptain'],
    ) -> MCPBattleState:
        """
        Build battle state for MCP consumption.

        Converts simulation state to MCPBattleState format.

        Args:
            simulation: Combat simulation instance
            captains: List of friendly captains (for reference, not control)

        Returns:
            MCPBattleState ready for MCP client
        """
        # Build friendly ship data
        friendly_ships = []
        for captain in captains:
            ship_id = getattr(captain, 'ship_id', None)
            if not ship_id:
                continue
            ship = simulation.get_ship(ship_id)
            if (ship and not ship.is_destroyed and not getattr(ship, "is_dying", False)
                    and not getattr(ship, "is_surrendered", False)):
                ship_data = self._build_friendly_ship_data(ship, captain, simulation)
                friendly_ships.append(ship_data)

        # Build enemy ship data
        enemy_ships = []
        if captains:
            first_ship_id = getattr(captains[0], 'ship_id', None)
            if first_ship_id:
                for enemy in simulation.get_enemy_ships(first_ship_id):
                    if not enemy.is_destroyed:
                        enemy_data = self._build_enemy_ship_data(enemy, friendly_ships, simulation)
                        enemy_ships.append(enemy_data)

        # Build projectile data
        projectiles = self._build_projectile_data(simulation)

        # Build torpedo data
        torpedoes = self._build_torpedo_data(simulation, friendly_ships)

        # Get chat history
        chat_history = self.chat.get_recent_history(self.faction)

        # Build fleet summary
        ship_types = [s.get("ship_type", "unknown") for s in friendly_ships]
        type_counts = {}
        for t in ship_types:
            type_counts[t] = type_counts.get(t, 0) + 1
        summary_parts = [f"{count} {stype.title()}" for stype, count in type_counts.items()]
        fleet_summary = f"{len(friendly_ships)} ships: {', '.join(summary_parts)}"

        # Range control: the same precomputed headings an LLM admiral sees.
        from .range_control import mcp_range_control
        own_ships = [simulation.get_ship(s["ship_id"]) for s in friendly_ships]
        try:
            range_control = mcp_range_control(simulation, [s for s in own_ships if s is not None])
        except Exception:  # advisory only
            range_control = {}

        return MCPBattleState(
            range_control=range_control,
            timestamp=simulation.current_time,
            faction=self.faction,
            friendly_ships=friendly_ships,
            enemy_ships=enemy_ships,
            projectiles=projectiles,
            torpedoes=torpedoes,
            chat_history=chat_history,
            fleet_summary=fleet_summary,
            is_battle_active=self.is_battle_active,
            checkpoint_number=self.checkpoint_number,
            enemy_proposed_draw=self.enemy_proposed_draw,
            command_feedback=list(self.command_feedback),
        )

    def _build_friendly_ship_data(
        self,
        ship: Any,
        captain: 'LLMCaptain',
        simulation: Any,
    ) -> Dict[str, Any]:
        """Build detailed data for a friendly ship (same info captains see)."""
        # Get ship capabilities from fleet data
        ship_spec = self.fleet_data.get("ships", {}).get(captain.config.ship_type, {})
        performance = ship_spec.get("performance", {})

        # Position in km
        pos = ship.position
        pos_km = {"x": pos.x / 1000, "y": pos.y / 1000, "z": pos.z / 1000}

        # Velocity
        vel = ship.velocity
        vel_vector = {"x": vel.x / 1000, "y": vel.y / 1000, "z": vel.z / 1000}
        vel_kps = vel.magnitude / 1000

        # Ship forward vector (for firing arc calculations)
        forward = {"x": ship.forward.x, "y": ship.forward.y, "z": ship.forward.z}

        # Weapons status - detailed like captains see
        weapons_ready = []
        weapons_cooling = []
        weapons_destroyed = []
        weapons_detailed = {}
        if hasattr(ship, 'weapons'):
            for slot, weapon in ship.weapons.items():
                if slot.startswith("pd_"):
                    continue
                weapon_info = {
                    "slot": slot,
                    "is_turreted": weapon.weapon.is_turreted if hasattr(weapon, 'weapon') else False,
                    "operational": weapon.is_operational if hasattr(weapon, 'is_operational') else True,
                    "ready": weapon.cooldown_remaining <= 0,
                    "cooldown_remaining": weapon.cooldown_remaining,
                }
                health = getattr(weapon, 'mount_health', 100.0)
                if isinstance(health, (int, float)) and health < 100.0:
                    try:
                        from ..battle_damage import mount_cooldown_factor
                    except ImportError:  # imported as a top-level module
                        from battle_damage import mount_cooldown_factor
                    weapon_info["mount_health_pct"] = round(health, 1)
                    weapon_info["cycle_factor"] = round(mount_cooldown_factor(health), 2)
                crew_factor = getattr(weapon, 'crew_cycle_factor', 1.0)
                if isinstance(crew_factor, (int, float)) and crew_factor > 1.0:
                    # Impaired crew (plume radiation): combined cycle factor.
                    weapon_info["crew_cycle_factor"] = round(crew_factor, 2)
                    weapon_info["cycle_factor"] = round(
                        weapon_info.get("cycle_factor", 1.0) * crew_factor, 2)
                weapons_detailed[slot] = weapon_info

                if hasattr(weapon, 'is_operational') and not weapon.is_operational:
                    weapons_destroyed.append(slot)
                elif weapon.cooldown_remaining <= 0:
                    weapons_ready.append(slot)
                else:
                    weapons_cooling.append({
                        "slot": slot,
                        "cooldown_remaining": weapon.cooldown_remaining,
                    })

        # Armor status per section (like captains see)
        from ..combat import HitLocation
        armor_status = {
            "nose": {"thickness_cm": 0, "damage_percent": 0},
            "lateral": {"thickness_cm": 0, "damage_percent": 0},
            "tail": {"thickness_cm": 0, "damage_percent": 0},
        }
        if hasattr(ship, 'armor') and ship.armor:
            for section_name, location in [("nose", HitLocation.NOSE), ("lateral", HitLocation.LATERAL), ("tail", HitLocation.TAIL)]:
                section = ship.armor.get_section(location)
                if section:
                    armor_status[section_name] = {
                        "thickness_cm": section.thickness_cm,
                        "damage_percent": section.damage_percent,
                    }

        # Module damage status (only damaged/destroyed modules, like captains see)
        damaged_modules = {}
        if hasattr(ship, 'module_layout') and ship.module_layout:
            for module in ship.module_layout.get_all_modules():
                if module.health_percent < 100:
                    damaged_modules[module.name] = {
                        "health_percent": module.health_percent,
                        "operational": module.is_functional,
                        "destroyed": module.is_destroyed,
                        "type": module.module_type.value,
                    }

        # Combat statistics (like captains see)
        combat_stats = {
            "shots_fired": ship.shots_fired if hasattr(ship, 'shots_fired') else 0,
            "hits_scored": ship.hits_scored if hasattr(ship, 'hits_scored') else 0,
            "damage_dealt_gj": ship.damage_dealt_gj if hasattr(ship, 'damage_dealt_gj') else 0,
            "damage_taken_gj": ship.damage_taken_gj if hasattr(ship, 'damage_taken_gj') else 0,
        }

        # Get targeting info
        targeted_by = []
        for enemy in simulation.get_enemy_ships(ship.ship_id):
            if hasattr(enemy, 'primary_target_id') and enemy.primary_target_id == ship.ship_id:
                targeted_by.append(getattr(enemy, 'name', None) or enemy.ship_id)

        # Current maneuver
        maneuver_str = "MAINTAIN"
        if hasattr(ship, 'current_maneuver') and ship.current_maneuver:
            maneuver_str = ship.current_maneuver.maneuver_type.name

        # Heatsink capacity
        heatsink_capacity = 0
        if getattr(ship, 'thermal_system', None):
            heatsink_capacity = ship.thermal_system.heatsink.capacity_gj
        elif hasattr(ship, 'heatsink_capacity_gj'):
            heatsink_capacity = ship.heatsink_capacity_gj
        elif hasattr(ship, 'thermal') and ship.thermal:
            heatsink_capacity = ship.thermal.heatsink_capacity_gj if hasattr(ship.thermal, 'heatsink_capacity_gj') else 0

        return {
            "ship_id": ship.ship_id,
            "ship_name": getattr(ship, 'name', None) or ship.ship_id,
            "ship_type": captain.config.ship_type,
            "captain_name": captain.config.name,
            "position_km": pos_km,
            "velocity_kps": vel_kps,
            "velocity_vector": vel_vector,
            "forward_vector": forward,
            "hull_integrity": ship.hull_integrity,  # Already a percentage (0-100)
            "delta_v_remaining": ship.remaining_delta_v_kps,
            "heat_percent": ship.heat_percent if hasattr(ship, 'heat_percent') else 0,
            "heatsink_capacity_gj": heatsink_capacity,
            "thermal": _thermal_outlook(ship),
            "max_acceleration_g": performance.get("combat_acceleration_g", 2.0),
            "max_delta_v": performance.get("delta_v_kps", 500),
            # Armor (per section)
            "armor": armor_status,
            # Weapons (detailed)
            "weapons": weapons_detailed,
            "weapons_ready": weapons_ready,
            "weapons_cooling": weapons_cooling,
            "weapons_destroyed": weapons_destroyed,
            # Damaged-but-working fittings (guns, tubes, PD), one line each
            "damaged_fittings": _damaged_fitting_lines(ship),
            # Drive plume wash warnings (whose exhaust this ship is in, which
            # friendlies its own exhaust reaches), one line each
            "plume_wash": _plume_status_lines(simulation, ship),
            # Weapon arcs (src/llm/arcs_status.py): which gun mounts bear on
            # the primary target, slew times, the roll that unmasks the rest,
            # PD turrets bearing on the nearest hostile torpedo; one line each
            "weapon_arcs": _arcs_status_lines(simulation, ship),
            # Crew radiation state: "fit" | "impaired" (weapons cycle slower) |
            # "incapacitated" (commands to this ship are rejected)
            "crew_state": _crew_state(ship),
            "crew_dose_sv": round(float(getattr(ship, "crew_dose_sv", 0.0) or 0.0), 2),
            "can_execute_orders": _crew_state(ship) != "incapacitated",
            # Modules
            "damaged_modules": damaged_modules,
            # Combat stats
            "combat_stats": combat_stats,
            # Current state
            "current_maneuver": maneuver_str,
            "burn_mode": getattr(getattr(ship, "current_maneuver", None), "burn_mode", None),
            "applied_throttle": getattr(ship, "applied_throttle", 0.0),
            "current_target": ship.primary_target_id if hasattr(ship, 'primary_target_id') else None,
            "radiators_extended": _radiators_extended(ship),
            "targeted_by": targeted_by,
        }

    def _build_enemy_ship_data(
        self,
        ship: Any,
        friendly_ships: List[Dict[str, Any]],
        simulation: Any,
    ) -> Dict[str, Any]:
        """Build observable data for an enemy ship (same info captains see about enemies)."""
        pos = ship.position
        pos_km = {"x": pos.x / 1000, "y": pos.y / 1000, "z": pos.z / 1000}

        vel = ship.velocity
        vel_vector = {"x": vel.x / 1000, "y": vel.y / 1000, "z": vel.z / 1000}
        vel_kps = vel.magnitude / 1000

        # Find closest friendly and calculate relative info
        min_dist = float('inf')
        closing_rate = 0.0
        closest_friendly_id = None
        closest_friendly_forward = None
        relative_position = {"x": 0, "y": 0, "z": 0}
        relative_velocity = {"x": 0, "y": 0, "z": 0}

        for friendly in friendly_ships:
            f_pos = friendly["position_km"]
            dx = pos_km["x"] - f_pos["x"]
            dy = pos_km["y"] - f_pos["y"]
            dz = pos_km["z"] - f_pos["z"]
            dist = (dx*dx + dy*dy + dz*dz) ** 0.5

            if dist < min_dist:
                min_dist = dist
                closest_friendly_id = friendly["ship_id"]
                closest_friendly_forward = friendly.get("forward_vector")
                relative_position = {"x": dx, "y": dy, "z": dz}
                f_vel = friendly["velocity_vector"]
                dvx = vel_vector["x"] - f_vel["x"]
                dvy = vel_vector["y"] - f_vel["y"]
                dvz = vel_vector["z"] - f_vel["z"]
                relative_velocity = {"x": dvx, "y": dvy, "z": dvz}
                if dist > 0:
                    closing_rate = -(dx*dvx + dy*dvy + dz*dvz) / dist

        # Hull integrity (actual - like captains see, already 0-100%)
        hull_percent = ship.hull_integrity if hasattr(ship, 'hull_integrity') else 100

        # Armor damage per section (actual - like captains see)
        from ..combat import HitLocation
        armor_damage = {
            "nose_damage_pct": 0,
            "lateral_damage_pct": 0,
            "tail_damage_pct": 0,
        }
        if hasattr(ship, 'armor') and ship.armor:
            nose = ship.armor.get_section(HitLocation.NOSE)
            lateral = ship.armor.get_section(HitLocation.LATERAL)
            tail = ship.armor.get_section(HitLocation.TAIL)
            if nose:
                armor_damage["nose_damage_pct"] = nose.damage_percent
            if lateral:
                armor_damage["lateral_damage_pct"] = lateral.damage_percent
            if tail:
                armor_damage["tail_damage_pct"] = tail.damage_percent

        # Calculate angle from closest friendly's nose to this enemy
        angle_deg = 0.0
        if closest_friendly_forward and min_dist > 0:
            # Normalize relative position
            import math
            rel_mag = math.sqrt(relative_position["x"]**2 + relative_position["y"]**2 + relative_position["z"]**2)
            if rel_mag > 0:
                rel_norm = {
                    "x": relative_position["x"] / rel_mag,
                    "y": relative_position["y"] / rel_mag,
                    "z": relative_position["z"] / rel_mag,
                }
                # Dot product with forward vector
                dot = (closest_friendly_forward["x"] * rel_norm["x"] +
                       closest_friendly_forward["y"] * rel_norm["y"] +
                       closest_friendly_forward["z"] * rel_norm["z"])
                # Clamp to [-1, 1] to avoid math domain error
                dot = max(-1.0, min(1.0, dot))
                angle_deg = math.degrees(math.acos(dot))

        # Hit chance from the real fire-control model (dispersion, flight
        # time, aspect, closing rate, and where his maneuvering and dodging
        # can take him before the round arrives) - the same call that gates
        # the shot. The previous linear "1 - d/1500" curve reported 2-6x the
        # true value and had no relation to what the weapons actually do.
        hit_chance = 0.0
        hit_chance_weapon = None
        shooter = simulation.get_ship(closest_friendly_id) if closest_friendly_id else None
        if shooter is not None:
            solution = compute_hit_probability(shooter, ship, simulation)
            hit_chance = solution["hit_chance"]
            hit_chance_weapon = solution["weapon_slot"]

        # Combat statistics (like captains see)
        combat_stats = {
            "shots_fired": ship.shots_fired if hasattr(ship, 'shots_fired') else 0,
            "hits_scored": ship.hits_scored if hasattr(ship, 'hits_scored') else 0,
            "damage_dealt_gj": ship.damage_dealt_gj if hasattr(ship, 'damage_dealt_gj') else 0,
            "damage_taken_gj": ship.damage_taken_gj if hasattr(ship, 'damage_taken_gj') else 0,
        }

        # Check if enemy has us targeted
        has_friendly_targeted = False
        targeting_friendly_id = None
        if hasattr(ship, 'primary_target_id') and ship.primary_target_id:
            for friendly in friendly_ships:
                if ship.primary_target_id == friendly["ship_id"]:
                    has_friendly_targeted = True
                    targeting_friendly_id = friendly["ship_id"]
                    break

        # Get enemy ship capabilities from fleet data (if available)
        ship_type = ship.ship_type if hasattr(ship, 'ship_type') else "unknown"
        ship_spec = self.fleet_data.get("ships", {}).get(ship_type, {})
        performance = ship_spec.get("performance", {})

        return {
            "ship_id": ship.ship_id,
            "ship_name": getattr(ship, 'name', None) or ship.ship_id,
            "ship_type": ship_type,
            "ship_class": ship_type.title() if ship_type != "unknown" else "Unknown",
            "position_km": pos_km,
            "velocity_kps": vel_kps,
            "velocity_vector": vel_vector,
            # Distance and closing info
            "distance_from_closest_friendly_km": min_dist,
            "distance_km": min_dist,  # Alias for compatibility
            "closing_rate_kps": closing_rate,
            "relative_position": relative_position,
            "relative_velocity": relative_velocity,
            # Firing solution
            "angle_deg": angle_deg,
            "hit_chance": hit_chance,
            "hit_chance_shooter_id": closest_friendly_id,
            "hit_chance_weapon_slot": hit_chance_weapon,
            # Condition (actual values - like captains see)
            "hull_percent": hull_percent,
            "armor": armor_damage,
            # Combat stats
            "combat_stats": combat_stats,
            # Targeting
            "has_friendly_targeted": has_friendly_targeted,
            "targeting_friendly_id": targeting_friendly_id,
            # Capabilities (from ship class data)
            "max_acceleration_g": performance.get("combat_acceleration_g"),
            "max_delta_v": performance.get("delta_v_kps"),
        }

    def _build_projectile_data(self, simulation: Any) -> List[Dict[str, Any]]:
        """Build data for projectiles in flight (enhanced like captains see)."""
        import math
        projectiles = []

        for proj in simulation.projectiles:
            if hasattr(proj, 'target_ship_id') and proj.target_ship_id:
                target = simulation.get_ship(proj.target_ship_id)
                if target:
                    # Position and distance
                    proj_pos = proj.projectile.position if hasattr(proj.projectile, 'position') else proj.position
                    proj_vel = proj.projectile.velocity if hasattr(proj.projectile, 'velocity') else proj.velocity

                    dist_m = (target.position - proj_pos).magnitude
                    dist_km = dist_m / 1000

                    # Calculate ETA based on approach speed
                    to_target = (target.position - proj_pos).normalized()
                    approach_speed = proj_vel.dot(to_target) if hasattr(proj_vel, 'dot') else proj_vel.magnitude
                    eta = dist_m / approach_speed if approach_speed > 0 else 999

                    # Infer weapon type from speed (like captains do)
                    proj_speed_kps = proj_vel.magnitude / 1000
                    weapon_type = "Spinal" if proj_speed_kps > 8 else "Turret"

                    # Get source ship name
                    source_name = _ship_display_name(simulation, proj.source_ship_id)

                    # Calculate bearing to target (what direction it's coming from)
                    bearing = self._calculate_bearing(target, proj_pos, proj_vel)

                    # Damage
                    damage_gj = proj.projectile.kinetic_energy_gj if hasattr(proj.projectile, 'kinetic_energy_gj') else 0

                    projectiles.append({
                        "source_ship": proj.source_ship_id,
                        "source_name": source_name,
                        "target_ship": proj.target_ship_id,
                        "weapon_type": weapon_type,
                        "distance_km": dist_km,
                        "eta_seconds": eta,
                        "damage_gj": damage_gj,
                        "bearing": bearing,
                        "speed_kps": proj_speed_kps,
                    })

        # Sort by ETA
        projectiles.sort(key=lambda p: p["eta_seconds"])
        return projectiles

    def _calculate_bearing(self, ship: Any, proj_pos: Any, proj_vel: Any) -> str:
        """Calculate bearing from ship's perspective (like captains do)."""
        import math

        # Vector from ship to projectile
        to_proj = proj_pos - ship.position
        if to_proj.magnitude < 1:
            return "IMPACT"

        to_proj_norm = to_proj.normalized()

        # Ship's orientation vectors
        forward = ship.forward
        # Assume +Y is "up" for the ship, calculate right vector
        up = getattr(ship, 'up', None)
        if up is None:
            # Default up vector
            from ..physics import Vector3D
            up = Vector3D(0, 0, 1)
        right = forward.cross(up).normalized()

        # Project onto ship's reference frame
        forward_comp = to_proj_norm.dot(forward)  # +1 = nose, -1 = tail
        right_comp = to_proj_norm.dot(right)      # +1 = starboard, -1 = port
        up_comp = to_proj_norm.dot(up)            # +1 = dorsal, -1 = ventral

        # Determine primary direction
        if abs(forward_comp) > 0.7:
            if forward_comp > 0:
                base = "NOSE"
            else:
                base = "TAIL"
        else:
            if abs(right_comp) > abs(up_comp):
                base = "STARBOARD" if right_comp > 0 else "PORT"
            else:
                base = "DORSAL" if up_comp > 0 else "VENTRAL"

        # Add qualifier for oblique angles
        if abs(forward_comp) < 0.7 and abs(forward_comp) > 0.3:
            if forward_comp > 0:
                base = base + "-FWD"
            else:
                base = base + "-AFT"

        # Add threat level based on angle
        if abs(forward_comp) > 0.8:
            qualifier = "(frontal)" if forward_comp > 0 else "(rear)"
        elif abs(forward_comp) < 0.3:
            qualifier = "(flank)"
        else:
            qualifier = "(oblique)"

        return f"{base} {qualifier}"

    def _build_torpedo_data(
        self,
        simulation: Any,
        friendly_ships: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Build data for torpedo threats targeting our ships."""
        torpedoes = []
        friendly_ids = {s["ship_id"] for s in friendly_ships}

        if hasattr(simulation, 'torpedoes') and simulation.torpedoes:
            for torp_flight in simulation.torpedoes:
                torp = torp_flight.torpedo
                # Only include torpedoes targeting our ships
                if torp.target_id in friendly_ids and not torp_flight.is_disabled:
                    # Get target ship info
                    target_ship = simulation.get_ship(torp.target_id)
                    if target_ship:
                        dist_km = (torp.position - target_ship.position).magnitude / 1000

                        # Calculate ETA
                        to_target = (target_ship.position - torp.position).normalized()
                        approach_speed = torp.velocity.dot(to_target) if hasattr(torp.velocity, 'dot') else torp.velocity.magnitude
                        eta = (target_ship.position - torp.position).magnitude / approach_speed if approach_speed > 0 else 999

                        # Source: the launcher is on the TorpedoInFlight
                        # record, not on the Torpedo physics object (reading
                        # it there made every source "Unknown").
                        source_id = torp_flight.source_ship_id or 'Unknown'

                        torpedoes.append({
                            "target_ship": torp.target_id,
                            "source_ship": source_id,
                            "source_name": _ship_display_name(simulation, source_id),
                            "distance_km": dist_km,
                            "eta_seconds": eta,
                            "speed_kps": torp.velocity.magnitude / 1000 if hasattr(torp, 'velocity') else 0,
                        })

        # Sort by ETA
        torpedoes.sort(key=lambda t: t["eta_seconds"])
        return torpedoes

    def update_battle_state(
        self,
        simulation: Any,
        captains: List['LLMCaptain'],
    ) -> None:
        """
        Update the shared state with current battle snapshot.

        Called by battle runner before waiting for MCP commands.

        Args:
            simulation: Combat simulation instance
            captains: List of friendly captains
        """
        state = self.build_state_for_mcp(simulation, captains)
        self._state.update_state(self.faction, state)

    async def get_commands(
        self,
        simulation: Any,
        captains: List['LLMCaptain'],
        timeout: Optional[float] = None,
    ) -> List[MCPCommand]:
        """
        Wait for and retrieve commands from MCP client.

        Args:
            simulation: Combat simulation instance
            captains: List of friendly captains
            timeout: Override default timeout

        Returns:
            List of commands from MCP client
        """
        # Update state for MCP client to read
        self.update_battle_state(simulation, captains)

        # Clear ready flag for this turn
        self._state.clear_ready(self.faction)

        # Wait for MCP client to signal ready
        timeout = timeout or self.config.command_timeout
        ready = await self._state.wait_for_ready(self.faction, timeout)

        if not ready:
            print(f"[MCPController] Warning: {self.faction} timed out waiting for commands")

        # Get pending commands
        commands = self._state.get_pending_commands(self.faction)

        # Process fleet-level control commands (message / draw / surrender)
        self.process_control_commands(commands, simulation.current_time)

        self.decision_count += 1
        self.checkpoint_number = self.decision_count
        return commands

    def process_control_commands(
        self,
        commands: List[MCPCommand],
        current_time: float,
    ) -> List[Dict[str, Any]]:
        """
        Apply fleet-level control commands (SEND_MESSAGE / PROPOSE_DRAW / SURRENDER).

        These are *not* handled by apply_mcp_commands_to_simulation (they are
        controller state, not simulation state), so every battle loop that
        consumes MCP commands must call this or the tools become silent no-ops.

        Args:
            commands: Commands pulled from the shared state this turn.
            current_time: Simulation time, used to timestamp chat messages.

        Returns:
            List of dicts describing what was applied.
        """
        applied: List[Dict[str, Any]] = []
        for cmd in commands:
            if cmd.command_type == MCPCommandType.SEND_MESSAGE:
                content = cmd.parameters.get("content", "")
                if content:
                    # "all": the enemy captains hear it too, not only their admiral
                    # (routed by LLMBattleRunner._bridge_mcp_messages).
                    recipient = str(cmd.parameters.get("recipient") or "enemy").lower()
                    self.chat.send_message(self.faction, content, current_time,
                                           recipient="all" if recipient == "all" else "enemy")
                    applied.append({"command": "send_message", "content": content})
            elif cmd.command_type == MCPCommandType.PROPOSE_DRAW:
                if cmd.parameters.get("accept"):
                    self.has_accepted_draw = True
                    applied.append({"command": "accept_fleet_draw"})
                else:
                    self.has_proposed_draw = True
                    applied.append({"command": "propose_fleet_draw"})
            elif cmd.command_type == MCPCommandType.SURRENDER:
                self.has_surrendered = True
                applied.append({"command": "surrender_fleet"})
        return applied

    def receive_enemy_message(self, message: str) -> None:
        """
        Receive a message from enemy admiral.

        Messages are stored in chat history and will be visible in next state update.

        Args:
            message: Message content
        """
        # Enemy messages are already added to chat by the sender
        # This method exists for API compatibility with LLMAdmiral
        pass

    def get_pending_message(self) -> Optional[str]:
        """
        Get and clear pending message to enemy.

        Returns:
            Message content or None
        """
        msg = self._pending_enemy_message
        self._pending_enemy_message = None
        return msg


def expand_fleet_heading_commands(commands, simulation, faction):
    """
    set_maneuver with ship_id "all" (any range_control.FLEET_ALIASES name):
    HEADING -> one HEADING per live own ship, throttle matched to the slowest
    hull and a common burn start (range_control.formation_heading_maneuvers),
    so the formation holds; toward_point / toward_ship become the heading from
    the fleet centre (maneuver_orders.fleet_heading_vector). Any other
    maneuver -> the same order for every live own ship. Other commands pass
    through unchanged.
    """
    from .range_control import is_fleet_alias, formation_heading_maneuvers
    from .maneuver_orders import ManeuverArgError, enum_token, fleet_heading_vector
    out = []
    for cmd in commands:
        if cmd.command_type != MCPCommandType.SET_MANEUVER or not is_fleet_alias(cmd.ship_id):
            out.append(cmd)
            continue
        own = [s for s in simulation.get_ships_by_faction(faction)
               if not s.is_destroyed and not getattr(s, "is_dying", False)
               and not getattr(s, "is_surrendered", False)]
        if (str(cmd.parameters.get("maneuver_type", "")).upper() != "HEADING"
                or enum_token(cmd.parameters.get("burn_mode", "")).lower() == "continuous"):
            for ship in own:
                out.append(MCPCommand(
                    command_type=MCPCommandType.SET_MANEUVER, ship_id=ship.ship_id,
                    parameters=dict(cmd.parameters), timestamp=cmd.timestamp))
            continue
        params = dict(cmd.parameters)
        try:
            if params.get("toward_point") or params.get("toward_ship"):
                params["heading_direction"] = fleet_heading_vector(simulation, own, params)
                params.pop("toward_point", None)
                params.pop("toward_ship", None)
            maneuvers = formation_heading_maneuvers(
                simulation, own, params.get("heading_direction"),
                float(params.get("throttle", 1.0) or 0.0))
        except (TypeError, ValueError, ManeuverArgError):
            out.append(cmd)  # rejected downstream with a clear error
            continue
        for sid, m in maneuvers.items():
            out.append(MCPCommand(
                command_type=MCPCommandType.SET_MANEUVER, ship_id=sid,
                parameters={**params, "throttle": m.throttle,
                            "heading_direction": m.heading_direction,
                            "burn_start_time": m.burn_start_time, "formation": True},
                timestamp=cmd.timestamp))
    return out


def apply_mcp_commands_to_simulation(commands, simulation, faction):
    """Record human/MCP intent and route execution through the shared ledger."""
    from ..replay_evidence import json_value
    from ..simulation import SimulationEventType
    commands = expand_fleet_heading_commands(commands, simulation, faction)
    recorder = getattr(simulation, 'recorder', None)
    if recorder:
        for sid in dict.fromkeys(c.ship_id for c in commands if c.ship_id):
            own = [c for c in commands if c.ship_id == sid]
            event = recorder.record(simulation.current_time, 'captain_decision', sid,
                captain_name='MCP Commander', model='mcp', faction=faction,
                commands=json_value(own), tool_calls=[],
                execution_snapshot_ref=recorder.asset(simulation.get_battle_snapshot(sid)),
                input_availability='External MCP model input is not available to this server')
            simulation.evidence.decisions[sid] = event.event_id
    results = {'applied': [], 'errors': []}
    for cmd in commands:
        # Some MCP commands act directly (retarget, radiator, primary target).
        direct = cmd.command_type.value in ('set_primary_target', 'set_radiators', 'retarget_torpedo')
        if direct and hasattr(simulation, 'evidence'):
            cid = simulation.evidence.begin(cmd.ship_id, cmd)
            with simulation.evidence.using([cid]):
                simulation._command_status(cmd.ship_id, cid, 'issued')
                one = _apply_mcp_commands([cmd], simulation, faction)
                simulation._command_status(cmd.ship_id, cid, 'accepted' if one['applied'] else 'rejected',
                                           '; '.join(e['error'] for e in one['errors']) or None)
            if one['applied'] and cmd.command_type.value == 'set_primary_target':
                simulation.evidence.bind(cmd.ship_id, 'target', cid)
        else:
            one = _apply_mcp_commands([cmd], simulation, faction)
        for key in results:
            results[key].extend(one[key])
    return results


def _apply_mcp_commands(
    commands: List[MCPCommand],
    simulation: Any,
    faction: str,
) -> Dict[str, Any]:
    """
    Apply MCP commands to the simulation.

    Converts MCP commands to simulation-level actions.

    Args:
        commands: List of MCP commands
        simulation: Combat simulation instance
        faction: Faction issuing commands

    Returns:
        Dict with results/errors for each command
    """
    from ..simulation import ManeuverType, Maneuver

    results = {"applied": [], "errors": []}

    for cmd in commands:
        try:
            if cmd.command_type in (
                MCPCommandType.SET_MANEUVER, MCPCommandType.SET_WEAPONS_ORDER,
                MCPCommandType.SET_PRIMARY_TARGET, MCPCommandType.SET_RADIATORS,
                MCPCommandType.LAUNCH_TORPEDO,
            ):
                ship = simulation.get_ship(cmd.ship_id)
                if not ship:
                    raise ValueError("Ship not found")
                if ship.faction != faction:
                    raise ValueError("Ship is not owned by the issuing faction")
                if ship.is_destroyed or getattr(ship, "is_dying", False) or getattr(ship, "is_surrendered", False):
                    raise ValueError("Ship is destroyed, dying, or surrendered")
                if getattr(ship, "crew_incapacitated", False) is True:
                    raise ValueError(
                        "Crew incapacitated by plume radiation "
                        f"({getattr(ship, 'crew_dose_sv', 0.0):.1f} Sv): the ship cannot execute orders")
            if cmd.command_type == MCPCommandType.SET_MANEUVER:
                ship = simulation.get_ship(cmd.ship_id)
                if ship:
                    # Convert maneuver type string to enum
                    maneuver_type_str = cmd.parameters.get("maneuver_type", "MAINTAIN")
                    if maneuver_type_str == "EVADE":
                        maneuver_type_str = "EVASIVE"
                    maneuver_type = ManeuverType[maneuver_type_str]

                    # Get heading direction if provided (for HEADING maneuver)
                    heading_direction = cmd.parameters.get("heading_direction")
                    target_id = cmd.parameters.get("target_id")

                    # Optional parameters (standoff, hold range, evade, toward
                    # point/ship, target by name): none given -> exactly the
                    # maneuver this command always built.
                    from .maneuver_orders import (
                        MCP_MANEUVER_OPTIONS, ManeuverArgError, mcp_maneuver_fields)
                    extras, notes = {}, []
                    if (maneuver_type in (ManeuverType.HOLD_RANGE, ManeuverType.EVASIVE)
                            or any(cmd.parameters.get(k) not in (None, "")
                                   for k in MCP_MANEUVER_OPTIONS)
                            or (target_id and simulation.get_ship(target_id) is None)
                            or (not target_id and maneuver_type in (
                                ManeuverType.INTERCEPT, ManeuverType.PADLOCK))):
                        try:
                            target_id, heading_direction, extras, notes = mcp_maneuver_fields(
                                simulation, cmd.ship_id, maneuver_type, cmd.parameters)
                        except ManeuverArgError as e:
                            raise ValueError(str(e))

                    # Create maneuver (same format as LLM captains)
                    maneuver = Maneuver(
                        maneuver_type=maneuver_type,
                        start_time=simulation.current_time,
                        duration=simulation.decision_interval,
                        throttle=cmd.parameters.get("throttle", 1.0),
                        target_id=target_id,
                        heading_direction=heading_direction,
                        burn_start_time=cmd.parameters.get("burn_start_time"),
                        **extras,
                    )
                    # Use inject_command for consistency with LLM captain flow
                    if not simulation.inject_command(cmd.ship_id, maneuver):
                        raise ValueError("Simulation rejected the maneuver")
                    applied = {
                        "command": "set_maneuver",
                        "ship_id": cmd.ship_id,
                        "maneuver": maneuver_type_str,
                        "heading_direction": heading_direction,
                    }
                    if maneuver.burn_mode:
                        applied["burn_mode"] = maneuver.burn_mode
                    if notes:
                        applied["notes"] = notes
                    results["applied"].append(applied)
                else:
                    results["errors"].append({
                        "command": "set_maneuver",
                        "ship_id": cmd.ship_id,
                        "error": "Ship not found",
                    })

            elif cmd.command_type == MCPCommandType.SET_WEAPONS_ORDER:
                ship = simulation.get_ship(cmd.ship_id)
                if ship:
                    from ..firecontrol import WeaponsCommand, WeaponsOrder

                    spinal_mode_str = cmd.parameters.get("spinal_mode")
                    turret_mode_str = cmd.parameters.get("turret_mode")
                    # Deliberately NOT snapshotting ship.primary_target_id here.
                    # ship.weapons_orders is never cleared, and the fire loop
                    # prefers order.target_id over the ship's live primary
                    # target - so a baked-in id would make later
                    # set_primary_target calls silently ineffective.
                    target_id = None

                    max_range_km = cmd.parameters.get("max_range_km")
                    min_hit_probability = cmd.parameters.get("min_hit_probability")
                    order_kwargs = {}
                    if max_range_km is not None:
                        order_kwargs["max_range_km"] = float(max_range_km)
                    if min_hit_probability is not None:
                        order_kwargs["min_hit_probability"] = float(min_hit_probability)

                    applied_modes = []
                    orders = []

                    def _reject_missing_range(mode_str: str, which: str) -> bool:
                        """FIRE_AT_RANGE with no range can never fire (range <= 0)."""
                        if mode_str != "FIRE_AT_RANGE":
                            return False
                        if order_kwargs.get("max_range_km", 0.0) > 0:
                            return False
                        results["errors"].append({
                            "command": "set_weapons_order",
                            "ship_id": cmd.ship_id,
                            "error": (
                                f"{which}_mode=FIRE_AT_RANGE requires max_range_km > 0 "
                                f"(weapons would never fire otherwise)"
                            ),
                        })
                        return True

                    # Build spinal weapons orders (non-turreted weapons)
                    if spinal_mode_str and hasattr(ship, 'weapons') and not _reject_missing_range(spinal_mode_str, "spinal"):
                        try:
                            weapons_cmd = WeaponsCommand[spinal_mode_str]
                            # Find spinal (non-turreted) weapon slots
                            for slot, weapon_state in ship.weapons.items():
                                if slot.startswith("pd_"):
                                    continue  # Skip point defense
                                # Check weapon's is_turreted property
                                if hasattr(weapon_state, 'weapon') and not weapon_state.weapon.is_turreted:
                                    orders.append(WeaponsOrder(
                                        command=weapons_cmd,
                                        weapon_slot=slot,
                                        target_id=target_id,
                                        **order_kwargs,
                                    ))
                            applied_modes.append(f"spinal={spinal_mode_str}")
                        except KeyError:
                            results["errors"].append({
                                "command": "set_weapons_order",
                                "ship_id": cmd.ship_id,
                                "error": f"Invalid spinal_mode: {spinal_mode_str}",
                            })

                    # Build turret weapons orders (turreted weapons)
                    if turret_mode_str and hasattr(ship, 'weapons') and not _reject_missing_range(turret_mode_str, "turret"):
                        try:
                            weapons_cmd = WeaponsCommand[turret_mode_str]
                            # Find turreted weapon slots
                            for slot, weapon_state in ship.weapons.items():
                                if slot.startswith("pd_"):
                                    continue  # Skip point defense
                                # Check weapon's is_turreted property
                                if hasattr(weapon_state, 'weapon') and weapon_state.weapon.is_turreted:
                                    orders.append(WeaponsOrder(
                                        command=weapons_cmd,
                                        weapon_slot=slot,
                                        target_id=target_id,
                                        **order_kwargs,
                                    ))
                            applied_modes.append(f"turret={turret_mode_str}")
                        except KeyError:
                            results["errors"].append({
                                "command": "set_weapons_order",
                                "ship_id": cmd.ship_id,
                                "error": f"Invalid turret_mode: {turret_mode_str}",
                            })

                    # Use inject_command with same format as LLM captains
                    if orders:
                        accepted = simulation.inject_command(cmd.ship_id, {
                            "type": "weapons_orders",
                            "orders": orders,
                        })
                        if not accepted:
                            raise ValueError("Simulation rejected the weapons order")
                        results["applied"].append({
                            "command": "set_weapons_order",
                            "ship_id": cmd.ship_id,
                            "modes": applied_modes,
                            "orders_count": len(orders),
                        })
                else:
                    results["errors"].append({
                        "command": "set_weapons_order",
                        "ship_id": cmd.ship_id,
                        "error": "Ship not found",
                    })

            elif cmd.command_type == MCPCommandType.SET_PRIMARY_TARGET:
                ship = simulation.get_ship(cmd.ship_id)
                if ship:
                    target_id = cmd.parameters.get("target_id")
                    if target_id == "NONE" or target_id is None:
                        ship.primary_target_id = None
                        results["applied"].append({
                            "command": "set_primary_target",
                            "ship_id": cmd.ship_id,
                            "target_id": "NONE",
                        })
                    else:
                        # Validate: an unknown/dead/friendly id silently disables
                        # every gun on the ship (the fire loop just skips it).
                        valid_targets = [
                            e.ship_id for e in simulation.get_enemy_ships(cmd.ship_id)
                            if not e.is_destroyed
                        ]
                        if target_id not in valid_targets:
                            results["errors"].append({
                                "command": "set_primary_target",
                                "ship_id": cmd.ship_id,
                                "error": (
                                    f"Unknown or invalid target '{target_id}'. "
                                    f"Valid enemy targets: {valid_targets}"
                                ),
                            })
                        else:
                            ship.primary_target_id = target_id
                            results["applied"].append({
                                "command": "set_primary_target",
                                "ship_id": cmd.ship_id,
                                "target_id": target_id,
                            })
                else:
                    results["errors"].append({
                        "command": "set_primary_target",
                        "ship_id": cmd.ship_id,
                        "error": "Ship not found",
                    })

            elif cmd.command_type == MCPCommandType.SET_RADIATORS:
                ship = simulation.get_ship(cmd.ship_id)
                if ship:
                    from .tools import radiator_command_from_args
                    params = dict(cmd.parameters or {})
                    if "extend" not in params and "mode" not in params:
                        params["extend"] = True
                    rad_cmd = radiator_command_from_args(params)
                    # Through the engine's command path, so MCP gets the same
                    # rules as captains: events are logged, 'auto' mode is
                    # handed to the rule layer, and a retract at >= 100% heat
                    # is refused. No shadow flag: state reports the thermal
                    # system's real state.
                    if ship.thermal_system and ship.thermal_system.radiators:
                        panels = ship.thermal_system.radiators.radiators.values()
                        before = [p.state for p in panels]
                        accepted = simulation.inject_command(ship.ship_id, rad_cmd)
                        moved = sum(1 for p, b in zip(panels, before) if p.state != b)
                        results["applied"].append({
                            "command": "set_radiators",
                            "ship_id": cmd.ship_id,
                            "extend": rad_cmd.get("extend"),
                            "mode": rad_cmd.get("mode", "manual"),
                            "accepted": bool(accepted),
                            "radiators_affected": moved,
                            "radiators_extended": _radiators_extended(ship),
                            **({} if accepted else {
                                "note": "refused: radiators are forced out at >= 100% heat"}),
                        })
                    else:
                        results["errors"].append({
                            "command": "set_radiators",
                            "ship_id": cmd.ship_id,
                            "error": "Ship has no thermal system / radiators",
                        })
                else:
                    results["errors"].append({
                        "command": "set_radiators",
                        "ship_id": cmd.ship_id,
                        "error": "Ship not found",
                    })

            elif cmd.command_type == MCPCommandType.LAUNCH_TORPEDO:
                ship = simulation.get_ship(cmd.ship_id)
                if ship:
                    target_id = cmd.parameters.get("target_id")
                    # The simulation already supports torpedo launches; this
                    # used to be a TODO that reported success without firing.
                    launch = {"type": "launch_torpedo", "target_id": target_id}
                    if cmd.parameters.get("profile"):
                        launch["profile"] = cmd.parameters["profile"]
                    launched = simulation.inject_command(cmd.ship_id, launch)
                    if launched:
                        results["applied"].append({
                            "command": "launch_torpedo",
                            "ship_id": cmd.ship_id,
                            "target_id": target_id,
                        })
                    else:
                        results["errors"].append({
                            "command": "launch_torpedo",
                            "ship_id": cmd.ship_id,
                            "target_id": target_id,
                            "error": (
                                "Torpedo launch failed (no launcher, launcher "
                                "reloading/empty, or invalid target)"
                            ),
                        })
                else:
                    results["errors"].append({
                        "command": "launch_torpedo",
                        "ship_id": cmd.ship_id,
                        "error": "Ship not found",
                    })

            # SEND_MESSAGE, PROPOSE_DRAW and SURRENDER are controller state, not
            # simulation state: they are applied by
            # MCPController.process_control_commands(). READY is consumed by the
            # battle loop's ready-flag handling.

        except Exception as e:
            results["errors"].append({
                "command": cmd.command_type.value,
                "ship_id": cmd.ship_id,
                "error": str(e),
            })

    return results

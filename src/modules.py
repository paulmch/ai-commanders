"""
Module layout system for the AI Commanders space battle simulator.

This module implements internal ship module systems, their positioning within
the ship structure, and damage propagation mechanics for space combat simulations.

Modules are organized in layers from nose to tail, with critical systems
(reactor, bridge) positioned in protected center locations.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

from .combat import HitLocation, HitResult


class ModuleType(Enum):
    """Types of ship modules with their functional roles."""
    SENSOR = "sensor"
    BRIDGE = "bridge"
    REACTOR = "reactor"
    ENGINE = "engine"
    WEAPON = "weapon"
    CARGO = "cargo"
    CREW = "crew"
    FUEL_TANK = "fuel_tank"
    MAGAZINE = "magazine"
    ARMOR = "armor"  # Armored bulkheads that protect critical modules
    HULL = "hull"  # Hull compartments - structural sections that absorb damage


# Critical module types that can cause catastrophic damage if destroyed
CRITICAL_MODULE_TYPES: set[ModuleType] = {ModuleType.REACTOR, ModuleType.BRIDGE}


@dataclass
class ModulePosition:
    """
    3D position of a module within the ship structure (body frame).

    Attributes:
        layer_index: Depth layer from nose (0 = nose, higher = toward tail).
        lateral_offset: Lateral offset from ship centerline in meters.
            Positive = starboard (+right), negative = port (-right), 0 = centerline.
        vertical_offset: Vertical offset from ship centerline in meters.
            Positive = dorsal (+up), negative = ventral (-up), 0 = centerline.
        axial_offset: Fine axial offset within the layer in meters.
            Positive = toward bow (+fwd), negative = toward stern (-fwd).
    """
    layer_index: int
    lateral_offset: float = 0.0
    vertical_offset: float = 0.0
    axial_offset: float = 0.0

    def distance_from_center(self) -> float:
        """
        Calculate radial distance from the ship's central axis (meters).
        """
        return math.hypot(self.lateral_offset, self.vertical_offset)


@dataclass
class Module:
    """
    Represents an internal ship module with health and damage mechanics.

    Attributes:
        name: Display name of the module.
        module_type: Type of module (sensor, bridge, reactor, etc.).
        health_percent: Current health from 0 to 100.
        armor_rating: Internal armor/shielding protection factor (0.0 to 1.0).
        position: Position within the ship (layer and lateral offset).
        size_m2: Cross-sectional area in square meters.
        is_critical: Whether destruction causes catastrophic ship damage.
    """
    name: str
    module_type: ModuleType
    health_percent: float = 100.0
    armor_rating: float = 0.0
    position: ModulePosition = field(default_factory=lambda: ModulePosition(0))
    size_m2: float = 10.0
    is_critical: bool | None = None  # None = auto-detect from module type
    # Space-filling 3D compartment bounding box in ship body meters
    # (x=+bow, y=+starboard, z=+dorsal), computed by ModuleLayout.pack_3d_volumes().
    box_center: Optional[tuple[float, float, float]] = None
    box_half_extents: Optional[tuple[float, float, float]] = None

    def __post_init__(self) -> None:
        """Set is_critical based on module type if not explicitly set."""
        if self.is_critical is None:
            # Auto-detect based on module type
            self.is_critical = self.module_type in CRITICAL_MODULE_TYPES

    @property
    def is_destroyed(self) -> bool:
        """Check if the module has been destroyed."""
        return self.health_percent <= 0.0

    @property
    def is_functional(self) -> bool:
        """Check if the module is still functional (health > 25%)."""
        return self.health_percent > 25.0

    @property
    def effectiveness(self) -> float:
        """
        Calculate module effectiveness based on health.

        Returns:
            Effectiveness multiplier from 0.0 to 1.0.
        """
        if self.health_percent <= 0:
            return 0.0
        if self.health_percent >= 100:
            return 1.0
        # Linear degradation below 100%
        return self.health_percent / 100.0

    def damage(self, energy_gj: float) -> float:
        """
        Apply damage to this module.

        Args:
            energy_gj: Incoming damage energy in gigajoules.

        Returns:
            Remaining energy that passes through to the next layer (GJ).
        """
        if energy_gj <= 0 or self.is_destroyed:
            return energy_gj

        # Internal armor/shielding attenuates the energy that actually couples
        # into the module. Without this, armor_rating was dead data: the armored
        # bulkheads the layouts place around the bridge and reactor were exactly
        # as fragile as an unarmored cargo bay. The blocked fraction is not
        # destroyed - it keeps travelling to the next module, which mirrors
        # src.damage.Module.take_damage / damage_resistance.
        armor_rating = min(max(self.armor_rating, 0.0), 1.0)
        effective_energy = energy_gj * (1.0 - armor_rating)

        # Calculate health damage
        # 1 GJ can vaporize ~90cm of armor - it should wreck a module
        # 2 GJ destroys a module completely
        damage_per_gj = 50.0  # 50% per GJ - 2 GJ kills a module
        health_damage = effective_energy * damage_per_gj

        # Apply damage - module absorbs energy until destroyed
        old_health = self.health_percent
        self.health_percent = max(0.0, self.health_percent - health_damage)

        # Calculate energy absorbed (proportional to health lost)
        actual_health_lost = old_health - self.health_percent
        energy_absorbed = actual_health_lost / damage_per_gj

        # Remaining energy passes through to next module
        remaining_energy = max(0.0, energy_gj - energy_absorbed)

        return remaining_energy

    def repair(self, amount_percent: float) -> None:
        """
        Repair the module by a given percentage.

        Args:
            amount_percent: Amount to repair (0 to 100).
        """
        self.health_percent = min(100.0, self.health_percent + amount_percent)

    def __str__(self) -> str:
        status = "DESTROYED" if self.is_destroyed else f"{self.health_percent:.0f}%"
        crit_marker = " [CRITICAL]" if self.is_critical else ""
        return f"{self.name} ({self.module_type.value}): {status}{crit_marker}"


@dataclass
class ModuleLayer:
    """
    A layer of modules at a specific depth in the ship.

    Attributes:
        layer_index: Depth index from nose (0 = nose).
        modules: List of modules at this layer.
        depth_m: Physical depth of this layer in meters.
    """
    layer_index: int
    modules: list[Module] = field(default_factory=list)
    depth_m: float = 10.0

    def add_module(self, module: Module) -> None:
        """Add a module to this layer."""
        module.position = ModulePosition(
            self.layer_index,
            module.position.lateral_offset,
            module.position.vertical_offset,
            module.position.axial_offset,
        )
        self.modules.append(module)

    def get_modules_at_offset(self, lateral_offset: float, tolerance: float = 5.0) -> list[Module]:
        """
        Get modules near a specific lateral offset.

        Args:
            lateral_offset: Target lateral position in meters.
            tolerance: How far from target to include modules.

        Returns:
            List of modules within tolerance of the lateral offset.
        """
        return [
            m for m in self.modules
            if abs(m.position.lateral_offset - lateral_offset) <= tolerance
        ]

    def get_centerline_modules(self) -> list[Module]:
        """Get modules on or near the ship's centerline."""
        return self.get_modules_at_offset(0.0)

    @property
    def total_cross_section_m2(self) -> float:
        """Calculate total cross-sectional area of all modules in this layer."""
        return sum(m.size_m2 for m in self.modules)


class ModuleLayout:
    """
    Complete module layout for a ship, organized by layers from nose to tail.

    This class manages the internal structure of a ship, handling damage
    propagation through layers and providing methods to query module positions.
    """

    def __init__(
        self,
        ship_type: str = "unknown",
        ship_length_m: float = 100.0,
        hull_radius_m: Optional[float] = None,
    ):
        """
        Initialize an empty module layout.

        Args:
            ship_type: Type identifier for this ship class.
            ship_length_m: Total ship length in meters.
            hull_radius_m: Hull cross-section radius in meters (defaults to
                0.12 * ship_length_m, matching src/impact_physics.py).
        """
        self.ship_type = ship_type
        self.ship_length_m = ship_length_m
        self.hull_radius_m = (
            float(hull_radius_m)
            if hull_radius_m is not None and hull_radius_m > 0.5
            else max(4.0, ship_length_m * 0.12)
        )
        self.layers: list[ModuleLayer] = []
        self._module_cache: dict[str, Module] = {}
        self._volumes_packed: bool = False

    def add_layer(self, layer: ModuleLayer) -> None:
        """
        Add a layer to the ship layout.

        Args:
            layer: The module layer to add.
        """
        self.layers.append(layer)
        self._volumes_packed = False
        # Update cache with new modules
        for module in layer.modules:
            self._module_cache[module.name] = module

    def get_module_by_name(self, name: str) -> Optional[Module]:
        """
        Find a module by its name.

        Args:
            name: The module name to search for.

        Returns:
            The module if found, None otherwise.
        """
        return self._module_cache.get(name)

    def get_modules_at_layer(self, layer_index: int) -> list[Module]:
        """
        Get all modules at a specific layer depth.

        Args:
            layer_index: The layer index (0 = nose).

        Returns:
            List of modules at that layer, empty if layer doesn't exist.
        """
        if 0 <= layer_index < len(self.layers):
            return list(self.layers[layer_index].modules)
        return []

    def get_all_modules(self) -> list[Module]:
        """
        Get all modules in the ship.

        Returns:
            List of all modules across all layers.
        """
        return list(self._module_cache.values())

    def get_critical_modules(self) -> list[Module]:
        """
        Get all critical modules (reactor, bridge).

        Returns:
            List of critical modules.
        """
        return [m for m in self._module_cache.values() if m.is_critical]

    def get_modules_by_type(self, module_type: ModuleType) -> list[Module]:
        """
        Get all modules of a specific type.

        Args:
            module_type: The type of modules to find.

        Returns:
            List of matching modules.
        """
        return [m for m in self._module_cache.values() if m.module_type == module_type]

    def get_modules_in_cone(
        self,
        entry_point: HitLocation,
        angle_deg: float,
        direction_vector: tuple[float, float, float] = (0.0, 0.0, 1.0),
        ship_right: Optional[tuple[float, float, float]] = None,
        entry_layer_index: Optional[int] = None,
        entry_pos_body: Optional[tuple[float, float, float]] = None,
        travel_dir_body: Optional[tuple[float, float, float]] = None,
    ) -> list[Module]:
        """
        Get modules that would be hit by a damage cone from an entry point.

        When ``entry_pos_body`` and ``travel_dir_body`` are supplied (in the
        ship's body frame: x=+fwd/bow, y=+right/starboard, z=+up/dorsal),
        projects a true 3D ray-oriented penetration cone from the exact hull
        strike point along the projectile's internal trajectory — so oblique
        nose/tail shots rake diagonally out the far flank, port hits strike
        port bulkheads before the centerline, and dorsal/ventral hits punch
        vertically through the struck axial station.

        Without ``entry_pos_body`` / ``travel_dir_body``, falls back to the
        legacy section-based cone (nose/tail/lateral) for backward compatibility.
        """
        num_layers = len(self.layers)

        # Convert angle to radians for calculations
        angle_rad = math.radians(angle_deg)
        cone_spread_factor = math.tan(angle_rad)

        if entry_pos_body is not None and travel_dir_body is not None:
            return self._ray_modules_in_cone(
                entry_pos_body, travel_dir_body, cone_spread_factor
            )

        if entry_point == HitLocation.LATERAL:
            return self._lateral_modules_in_cone(
                cone_spread_factor, direction_vector, ship_right, entry_layer_index
            )

        affected_modules: list[tuple[float, float, Module]] = []

        if entry_point == HitLocation.NOSE:
            # Nose hits travel from front to back
            layer_range = range(num_layers)
            axial_sign = -1.0  # +axial_offset (Forward bulkhead) is closer to nose
        else:  # TAIL
            # Tail hits travel from back to front - engine first, then forward
            layer_range = range(num_layers - 1, -1, -1)
            axial_sign = 1.0   # -axial_offset (Aft bulkhead) is closer to tail

        for i, layer_idx in enumerate(layer_range):
            layer = self.layers[layer_idx]
            distance_from_entry = (i + 1) * layer.depth_m

            # Cone widens with distance
            cone_radius = distance_from_entry * cone_spread_factor

            for module in layer.modules:
                # For nose/tail hits, all centerline and nearby modules can be hit
                radial_distance = module.position.distance_from_center()
                if radial_distance <= cone_radius + (module.size_m2 ** 0.5):
                    sub_depth = axial_sign * module.position.axial_offset
                    affected_modules.append((distance_from_entry, sub_depth, module))

        # Sort by depth into the ship (closer layers first; within a layer,
        # forward/aft citadel bulkheads shield the core module).
        affected_modules.sort(key=lambda x: (x[0], x[1]))
        return [m for _, _, m in affected_modules]

    def _lateral_modules_in_cone(
        self,
        cone_spread_factor: float,
        direction_vector: tuple[float, float, float],
        ship_right: Optional[tuple[float, float, float]],
        entry_layer_index: Optional[int]
    ) -> list[Module]:
        """
        Resolve the module path for a hit entering through the ship's flank.

        The projectile crosses the hull at one axial station and then travels
        *laterally* through the ship, so the natural ordering is a 2-D path
        distance in the ship's own frame: how far it has burrowed sideways from
        the entry side, combined with how far the widening cone has spread fore
        and aft of the entry station.

        The previous implementation centred the cone on
        ``direction_vector[0] * 10.0`` - the WORLD-frame X component of the
        projectile velocity - and compared it against ship-local lateral offsets
        in metres. Two identical hits on an identical ship returned different
        module sets purely because the engagement happened along a different
        world axis (e.g. a +X shot hit only port modules and missed the bridge
        entirely, a +Z shot hit both sides). It also sorted by lateral offset
        alone, so the axial layer played no role whatsoever.
        """
        num_layers = len(self.layers)
        if num_layers == 0:
            return []

        # Lateral hits can only affect the middle ~50% of the ship: a projectile
        # entering from the side cannot physically reach the extreme nose
        # (spinal weapon) or the extreme tail (engine nozzles).
        skip_nose_layers = max(1, num_layers // 4)
        skip_tail_layers = max(1, num_layers // 4)
        start_layer = skip_nose_layers
        end_layer = num_layers - skip_tail_layers
        if end_layer <= start_layer:
            start_layer, end_layer = 0, num_layers

        # If the caller does not know WHERE along the flank the hit landed, we
        # must not invent a station: pinning it to the middle layer would mean
        # lateral fire could never reach the bridge or reactor of any ship. With
        # the station unknown every laterally-reachable layer stays a candidate
        # and ordering is purely by how deep the projectile has to burrow.
        entry_layer: Optional[int] = None
        if entry_layer_index is not None:
            entry_layer = min(max(entry_layer_index, start_layer), end_layer - 1)

        # Hull half-width, inferred from how far out the outermost module sits.
        half_width = 0.0
        for layer_idx in range(start_layer, end_layer):
            for module in self.layers[layer_idx].modules:
                half_width = max(half_width, abs(module.position.lateral_offset))

        # Which flank did it come in on? Project the impact direction onto the
        # ship's starboard axis: travelling toward starboard means it entered
        # through the port (negative-offset) side.
        entry_offset: Optional[float] = None
        if ship_right is not None and half_width > 0.0:
            projection = sum(d * r for d, r in zip(direction_vector, ship_right))
            if abs(projection) > 1e-6:
                entry_offset = -math.copysign(half_width, projection)

        affected_modules: list[tuple[float, Module]] = []
        for layer_idx in range(start_layer, end_layer):
            layer = self.layers[layer_idx]
            if entry_layer is None:
                axial_distance = 0.0
            else:
                axial_distance = abs(layer_idx - entry_layer) * layer.depth_m

            for module in layer.modules:
                if entry_offset is not None:
                    # Distance the projectile must burrow to reach this module
                    lateral_path = abs(module.position.lateral_offset - entry_offset)
                else:
                    # Side unknown: treat both flanks as equally near, so outer
                    # modules shield the centreline (which is what the armored
                    # bulkheads in the layouts are there to do).
                    lateral_path = half_width - abs(module.position.lateral_offset)
                lateral_path = max(lateral_path, 0.0)

                # The cone widens as it penetrates, so it reaches further
                # fore/aft the deeper into the ship it gets.
                cone_radius = lateral_path * cone_spread_factor
                if axial_distance <= cone_radius + (module.size_m2 ** 0.5):
                    path_distance = math.hypot(lateral_path, axial_distance)
                    affected_modules.append((path_distance, module))

        # Near-side modules at the entry station first; far-side and off-station
        # modules later.
        affected_modules.sort(key=lambda x: x[0])
        return [m for _, m in affected_modules]

    @staticmethod
    def _hull_radius_scale(u_axial: float) -> float:
        """
        Cross-section radius multiplier at normalized axial station u in [-1, +1]
        (-1 = stern nozzle ring, +1 = bow tip), matching the 3D cutaway hull.
        """
        if u_axial > 0.78:
            t = min(1.0, (u_axial - 0.78) / 0.22)
            return max(0.32, 1.0 - 0.68 * t)
        if u_axial < -0.78:
            t = min(1.0, (-0.78 - u_axial) / 0.22)
            return max(0.62, 1.0 - 0.38 * t)
        return 1.0

    @staticmethod
    def _partition_rect_bsp(
        modules: list[Module],
        y0: float,
        y1: float,
        z0: float,
        z1: float,
        x_center: float,
        hx: float,
    ) -> None:
        """
        Recursively tile the 2D cross-section rectangle [y0, y1] x [z0, z1]
        with flush, non-overlapping 3D compartment boxes weighted by size_m2,
        leaving zero empty air space.
        """
        n = len(modules)
        if n == 0:
            return
        if n == 1:
            m = modules[0]
            m.box_center = (x_center, 0.5 * (y0 + y1), 0.5 * (z0 + z1))
            m.box_half_extents = (hx, max(0.25, 0.5 * (y1 - y0)), max(0.25, 0.5 * (z1 - z0)))
            return

        ys = [float(m.position.lateral_offset) for m in modules]
        zs = [float(m.position.vertical_offset) for m in modules]
        y_spread = max(ys) - min(ys)
        z_spread = max(zs) - min(zs)
        w_y = y1 - y0
        w_z = z1 - z0

        # Choose split axis: dominant coordinate spread, tie-breaking by wider rect side
        if abs(y_spread - z_spread) > 1e-3:
            split_y = y_spread > z_spread
        else:
            split_y = w_y >= w_z

        if split_y:
            ordered = sorted(
                modules,
                key=lambda m: (float(m.position.lateral_offset), float(m.position.vertical_offset), m.name),
            )
        else:
            ordered = sorted(
                modules,
                key=lambda m: (float(m.position.vertical_offset), float(m.position.lateral_offset), m.name),
            )

        mid = n // 2
        left = ordered[:mid]
        right = ordered[mid:]
        lo, hi = (y0, y1) if split_y else (z0, z1)
        c_left = float(left[-1].position.lateral_offset if split_y else left[-1].position.vertical_offset)
        c_right = float(right[0].position.lateral_offset if split_y else right[0].position.vertical_offset)
        if abs(c_right - c_left) > 1e-3:
            # Split right between the neighboring modules' real 3D coordinates
            # (clamped to keep every compartment well-proportioned inside [lo, hi]).
            margin = 0.18 * (hi - lo)
            split_at = min(hi - margin, max(lo + margin, 0.5 * (c_left + c_right)))
        else:
            w_left = sum(max(1.0, float(m.size_m2)) for m in left)
            w_right = sum(max(1.0, float(m.size_m2)) for m in right)
            frac = min(0.80, max(0.20, w_left / max(1e-6, w_left + w_right)))
            split_at = lo + (hi - lo) * frac

        if split_y:
            ModuleLayout._partition_rect_bsp(left, y0, split_at, z0, z1, x_center, hx)
            ModuleLayout._partition_rect_bsp(right, split_at, y1, z0, z1, x_center, hx)
        else:
            ModuleLayout._partition_rect_bsp(left, y0, y1, z0, split_at, x_center, hx)
            ModuleLayout._partition_rect_bsp(right, y0, y1, split_at, z1, x_center, hx)

    def pack_3d_volumes(self) -> None:
        """
        Compute space-filling 3D compartment boxes (box_center, box_half_extents)
        for every module so adjacent layers and compartments tile 100% of the
        hull's interior volume with zero dead air space.
        """
        if not self.layers:
            self._volumes_packed = True
            return

        total_length = sum(layer.depth_m for layer in self.layers)
        if total_length <= 0.0:
            self._volumes_packed = True
            return
        half_l = total_length * 0.5
        base_r = max(4.0, self.hull_radius_m)

        cum_depth = 0.0
        for layer in self.layers:
            depth = max(0.5, float(layer.depth_m))
            hx = 0.5 * depth
            x_layer = half_l - (cum_depth + hx)
            cum_depth += depth
            u_axial = x_layer / half_l
            r_loc = base_r * self._hull_radius_scale(u_axial)

            mods = layer.modules
            if not mods:
                continue

            armors = [m for m in mods if m.module_type == ModuleType.ARMOR]
            non_armors = [m for m in mods if m.module_type != ModuleType.ARMOR]
            cores = [m for m in non_armors if m.module_type in (ModuleType.BRIDGE, ModuleType.REACTOR)]

            if armors and len(cores) == 1:
                # Armored citadel layer: core enclosed tightly on all 6 sides by
                # thick flush armored bulkheads out to the hull skin (and any
                # extra bays packed flush into the dorsal band).
                core = cores[0]
                extras = [m for m in non_armors if m is not core]
                if extras:
                    z_top_cit = 0.62 * r_loc
                    self._partition_rect_bsp(extras, -r_loc, r_loc, z_top_cit, r_loc, x_layer, hx)
                else:
                    z_top_cit = r_loc

                z_bot_cit = -r_loc
                wall_x = max(0.35, 0.14 * depth)
                core_hx = max(0.35, hx - wall_x)
                wall_r = max(0.4, 0.22 * r_loc)
                core_hy = max(0.4, r_loc - wall_r)
                core_hz_pos = max(0.4, z_top_cit - wall_r)
                core_hz_neg = max(0.4, r_loc - wall_r)
                core_cz = 0.5 * (core_hz_pos - core_hz_neg)
                core_hz = 0.5 * (core_hz_pos + core_hz_neg)

                core.box_center = (x_layer, 0.0, core_cz)
                core.box_half_extents = (core_hx, core_hy, core_hz)

                for bh in armors:
                    nx = float(bh.position.axial_offset)
                    ny = float(bh.position.lateral_offset)
                    nz = float(bh.position.vertical_offset)
                    if abs(ny) >= abs(nz) and abs(ny) >= abs(nx):
                        if ny < 0.0:  # Port (-y)
                            y0_b, y1_b = -r_loc, -core_hy
                        else:  # Starboard (+y)
                            y0_b, y1_b = core_hy, r_loc
                        bh.box_center = (x_layer, 0.5 * (y0_b + y1_b), 0.5 * (z_bot_cit + z_top_cit))
                        bh.box_half_extents = (core_hx, max(0.2, 0.5 * (y1_b - y0_b)), 0.5 * (z_top_cit - z_bot_cit))
                    elif abs(nz) >= abs(nx):
                        if nz > 0.0:  # Dorsal (+z)
                            z0_b, z1_b = core_hz_pos, z_top_cit
                        else:  # Ventral (-z)
                            z0_b, z1_b = z_bot_cit, -core_hz_neg
                        bh.box_center = (x_layer, 0.0, 0.5 * (z0_b + z1_b))
                        bh.box_half_extents = (core_hx, core_hy, max(0.2, 0.5 * (z1_b - z0_b)))
                    else:
                        if nx > 0.0:  # Forward (+x)
                            x0_b, x1_b = x_layer + core_hx, x_layer + hx
                        else:  # Aft (-x)
                            x0_b, x1_b = x_layer - hx, x_layer - core_hx
                        bh.box_center = (0.5 * (x0_b + x1_b), 0.0, 0.5 * (z_bot_cit + z_top_cit))
                        bh.box_half_extents = (max(0.2, 0.5 * (x1_b - x0_b)), r_loc, 0.5 * (z_top_cit - z_bot_cit))
            else:
                # Regular layer: 2D BSP tiles 100% of [-r_loc, +r_loc]^2 flush
                self._partition_rect_bsp(mods, -r_loc, r_loc, -r_loc, r_loc, x_layer, hx)

        self._volumes_packed = True

    @staticmethod
    def _ray_aabb_cone_hit(
        ex: float,
        ey: float,
        ez: float,
        dx: float,
        dy: float,
        dz: float,
        cx: float,
        cy: float,
        cz: float,
        hx: float,
        hy: float,
        hz: float,
        cone_spread_factor: float,
    ) -> Optional[tuple[float, float]]:
        """
        Intersect a 3D ray+expanding-cone from (ex, ey, ez) along unit (dx, dy, dz)
        against an axis-aligned compartment box [c-h, c+h].

        Returns (s_hit, perp_dist) if the ray or expanding cone intersects the
        compartment, else None. Direct ray piercings return perp_dist = 0.0 and
        exact slab entry depth s_hit >= 0.
        """
        # 1. Exact slab test for direct ray intersection through the box
        t_min = -1e9
        t_max = 1e9
        for e_c, d_c, c_c, h_c in ((ex, dx, cx, hx), (ey, dy, cy, hy), (ez, dz, cz, hz)):
            lo = c_c - h_c
            hi = c_c + h_c
            if abs(d_c) < 1e-9:
                if e_c < lo or e_c > hi:
                    t_min = 1e9
                    break
            else:
                inv = 1.0 / d_c
                t1 = (lo - e_c) * inv
                t2 = (hi - e_c) * inv
                if t1 > t2:
                    t1, t2 = t2, t1
                if t1 > t_min:
                    t_min = t1
                if t2 < t_max:
                    t_max = t2
        if t_max >= max(0.0, t_min) and t_min < 1e8:
            return (max(0.0, t_min), 0.0)

        # 2. Expanding cone test: closest point on box to ray at box's projected s
        s_c = (cx - ex) * dx + (cy - ey) * dy + (cz - ez) * dz
        # Exact projected half-extent of the AABB along the ray direction
        h_ray = abs(dx) * hx + abs(dy) * hy + abs(dz) * hz
        if s_c < -h_ray:
            return None
        s_eval = max(0.0, s_c)
        qx = ex + s_eval * dx
        qy = ey + s_eval * dy
        qz = ez + s_eval * dz
        # Exact Euclidean distance from point Q on ray to the AABB
        rx = max(0.0, abs(qx - cx) - hx)
        ry = max(0.0, abs(qy - cy) - hy)
        rz = max(0.0, abs(qz - cz) - hz)
        perp = math.sqrt(rx * rx + ry * ry + rz * rz)
        cone_radius = s_eval * cone_spread_factor
        if perp <= cone_radius:
            s_entry = max(0.0, s_c - h_ray)
            return (s_entry, perp)
        return None

    def _ray_modules_in_cone(
        self,
        entry_pos_body: tuple[float, float, float],
        travel_dir_body: tuple[float, float, float],
        cone_spread_factor: float,
        max_depth_m: Optional[float] = None,
    ) -> list[Module]:
        """
        True 3D body-frame ray-cone intersection against space-filling internal
        compartment boxes.

        Body frame convention: x = +bow/forward (m), y = +starboard/right (m),
        z = +dorsal/up (m). Every module owns a flush 3D bounding box tiling the
        hull envelope so no penetrating ray slips through empty air space.
        """
        if not self.layers:
            return []
        if not self._volumes_packed:
            self.pack_3d_volumes()

        dx, dy, dz = travel_dir_body
        d_mag = math.sqrt(dx * dx + dy * dy + dz * dz)
        if d_mag < 1e-9:
            return []
        dx, dy, dz = dx / d_mag, dy / d_mag, dz / d_mag
        ex, ey, ez = entry_pos_body

        affected: list[tuple[float, float, str, Module]] = []
        nearest_fallback: Optional[tuple[float, float, str, Module]] = None

        for layer in self.layers:
            for module in layer.modules:
                if module.box_center is None or module.box_half_extents is None:
                    continue
                cx, cy, cz = module.box_center
                hx, hy, hz = module.box_half_extents

                # Planar armored citadel bulkheads oriented nearly parallel to the
                # ray (e.g. bow-to-stern shot along centerline passing beside the
                # port/stbd/dorsal/ventral walls) only engage if the ray directly
                # pierces them or cones into their face.
                if module.module_type == ModuleType.ARMOR:
                    nx = float(module.position.axial_offset)
                    ny = float(module.position.lateral_offset)
                    nz = float(module.position.vertical_offset)
                    n_mag = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if n_mag > 1e-6:
                        cos_inc = abs((dx * nx + dy * ny + dz * nz) / n_mag)
                        if cos_inc < 0.25:
                            # Only include parallel wall if ray directly pierces its slab
                            hit_direct = self._ray_aabb_cone_hit(
                                ex, ey, ez, dx, dy, dz, cx, cy, cz, hx, hy, hz, 0.0
                            )
                            if hit_direct is None:
                                continue

                hit = self._ray_aabb_cone_hit(
                    ex, ey, ez, dx, dy, dz, cx, cy, cz, hx, hy, hz, cone_spread_factor
                )
                if hit is not None:
                    s_hit, perp = hit
                    if max_depth_m is None or s_hit <= max_depth_m:
                        # Direct piercings (perp == 0) sort ahead of peripheral
                        # cone grazes at the same depth, preserving near-side
                        # bulkhead -> core -> far-side ordering.
                        affected.append((s_hit, perp, module.name, module))

                s_c = max(0.0, (cx - ex) * dx + (cy - ey) * dy + (cz - ez) * dz)
                qx, qy, qz = ex + s_c * dx, ey + s_c * dy, ez + s_c * dz
                perp_fb = math.sqrt(
                    max(0.0, abs(qx - cx) - hx) ** 2
                    + max(0.0, abs(qy - cy) - hy) ** 2
                    + max(0.0, abs(qz - cz) - hz) ** 2
                )
                cand = (perp_fb, s_c, module.name, module)
                if nearest_fallback is None or cand < nearest_fallback:
                    nearest_fallback = cand

        if not affected and nearest_fallback is not None:
            return [nearest_fallback[3]]

        affected.sort(key=lambda item: (item[0], item[1], item[2]))
        return [item[3] for item in affected]

    def apply_3d_penetration_and_spall(
        self,
        entry_point: HitLocation,
        remaining_energy_gj: float,
        primary_cone_deg: float,
        entry_pos_body: tuple[float, float, float],
        travel_dir_body: tuple[float, float, float],
        direction_vector: tuple[float, float, float] = (0.0, 0.0, 1.0),
        ship_right: Optional[tuple[float, float, float]] = None,
        entry_layer_index: Optional[int] = None,
        spall_factor: float = 0.25,
        spall_cone_deg: float = 45.0,
        kinetic_dissipation_per_m: float = 0.005,
        spall_dissipation_per_m: float = 0.03,
        secondary_shrapnel_factor: float = 0.18,
    ) -> tuple[list[tuple[Module, float, bool]], float]:
        """
        Propagate a penetrating hit through space-filling 3D internal modules
        with realistic primary ray penetration, wide-angle breach spalling, and
        module-destruction secondary fragmentation.

        Returns:
            (events, residual_energy_gj) where events is a list of
            (module, energy_applied_gj, destroyed_now) tuples in damage order
            and residual_energy_gj is leftover penetrator energy exiting the
            far side of the hull.
        """
        if remaining_energy_gj <= 0.05 or not self.layers:
            return [], max(0.0, remaining_energy_gj)
        if not self._volumes_packed:
            self.pack_3d_volumes()

        initial_energy = float(remaining_energy_gj)
        # Split energy budget: primary kinetic penetrator keeps the bulk while
        # armor/hull breach spalling sprays superheated fragments in a 45° cone
        # right behind the breach (matching src/damage.py SPALLING_ENERGY_FACTOR).
        spall_budget = initial_energy * max(0.0, min(0.45, spall_factor))
        primary_energy = initial_energy

        primary_mods = self.get_modules_in_cone(
            entry_point=entry_point,
            angle_deg=primary_cone_deg,
            direction_vector=direction_vector,
            ship_right=ship_right,
            entry_layer_index=entry_layer_index,
            entry_pos_body=entry_pos_body,
            travel_dir_body=travel_dir_body,
        )

        ex, ey, ez = entry_pos_body
        dx, dy, dz = travel_dir_body
        d_mag = math.sqrt(dx * dx + dy * dy + dz * dz) or 1.0
        dx, dy, dz = dx / d_mag, dy / d_mag, dz / d_mag

        damage_log: dict[str, tuple[Module, float, bool]] = {}

        def _record(mod: Module, applied: float, destroyed_now: bool) -> None:
            if applied <= 1e-6 and not destroyed_now:
                return
            prev = damage_log.get(mod.name)
            if prev is None:
                damage_log[mod.name] = (mod, applied, destroyed_now)
            else:
                damage_log[mod.name] = (mod, prev[1] + applied, prev[2] or destroyed_now)

        def _depth_m(mod: Module) -> float:
            if mod.box_center is None:
                return 0.0
            cx, cy, cz = mod.box_center
            return max(0.0, (cx - ex) * dx + (cy - ey) * dy + (cz - ez) * dz)

        # 1. Primary penetration ray through every compartment in the 3D cone
        #    (no artificial 2-module cap: stops only when energy is expended or
        #    the penetrator punches out the far side of the hull).
        prev_depth = 0.0
        for mod in primary_mods:
            if primary_energy < 0.05:
                break
            if mod.is_destroyed:
                continue
            cur_depth = _depth_m(mod)
            step_m = max(0.0, cur_depth - prev_depth)
            if step_m > 0.0 and kinetic_dissipation_per_m > 0.0:
                primary_energy *= math.exp(-kinetic_dissipation_per_m * step_m)
            prev_depth = max(prev_depth, cur_depth)
            if primary_energy < 0.05:
                break

            was_alive = not mod.is_destroyed
            e_before = primary_energy
            primary_energy = mod.damage(primary_energy)
            applied = e_before - primary_energy
            destroyed_now = was_alive and mod.is_destroyed
            _record(mod, applied, destroyed_now)

            # Module-destruction secondary shrapnel splashes surviving sibling
            # compartments in the same axial layer.
            if destroyed_now and secondary_shrapnel_factor > 0.0 and applied > 0.05:
                li = mod.position.layer_index
                if 0 <= li < len(self.layers):
                    siblings = [
                        s for s in self.layers[li].modules
                        if s is not mod and not s.is_destroyed
                    ]
                    if siblings:
                        shrap_total = applied * secondary_shrapnel_factor
                        share = shrap_total / len(siblings)
                        if share >= 0.02:
                            for sib in siblings:
                                s_alive = not sib.is_destroyed
                                s_rem = sib.damage(share)
                                _record(sib, share - s_rem, s_alive and sib.is_destroyed)

        # 2. Breach-entry 45° spalling cone: superheated armor & hull fragments
        #    shred compartments immediately behind the entry breach.
        if spall_budget >= 0.05:
            spall_reach_m = min(30.0, max(12.0, self.hull_radius_m * 1.6))
            spall_mods = self._ray_modules_in_cone(
                entry_pos_body,
                travel_dir_body,
                math.tan(math.radians(spall_cone_deg)),
                max_depth_m=spall_reach_m,
            )
            live_spall = [m for m in spall_mods if not m.is_destroyed]
            if live_spall:
                weights = [
                    math.exp(-spall_dissipation_per_m * _depth_m(m))
                    for m in live_spall
                ]
                w_sum = sum(weights) or 1.0
                for mod, w in zip(live_spall, weights):
                    frag_e = spall_budget * (w / w_sum)
                    if frag_e < 0.02:
                        continue
                    was_alive = not mod.is_destroyed
                    rem = mod.damage(frag_e)
                    _record(mod, frag_e - rem, was_alive and mod.is_destroyed)

        return list(damage_log.values()), max(0.0, primary_energy)

    def apply_penetrating_damage(
        self,
        hit_result: HitResult,
        spread_angle_deg: float = 15.0
    ) -> list[tuple[Module, float]]:
        """
        Apply penetrating damage from a HitResult to internal modules.

        Args:
            hit_result: The combat hit result with penetration information.
            spread_angle_deg: Damage spread angle in degrees.

        Returns:
            List of (module, damage_dealt) tuples for affected modules.
        """
        if not hit_result.penetrated or hit_result.remaining_damage_gj <= 0:
            return []

        if hit_result.location is None:
            return []

        # Get modules in the damage cone
        affected_modules = self.get_modules_in_cone(
            hit_result.location,
            spread_angle_deg
        )

        damage_results: list[tuple[Module, float]] = []
        remaining_energy = hit_result.remaining_damage_gj

        for module in affected_modules:
            if remaining_energy <= 0:
                break

            old_health = module.health_percent
            remaining_energy = module.damage(remaining_energy)
            damage_dealt = old_health - module.health_percent

            if damage_dealt > 0:
                damage_results.append((module, damage_dealt))

        return damage_results

    @property
    def total_layers(self) -> int:
        """Get the total number of layers in the ship."""
        return len(self.layers)

    @property
    def ship_integrity_percent(self) -> float:
        """
        Calculate overall ship structural integrity based on module health.

        Returns:
            Overall integrity percentage (0-100).
        """
        if not self._module_cache:
            return 100.0

        total_health = sum(m.health_percent for m in self._module_cache.values())
        return total_health / len(self._module_cache)

    @property
    def has_critical_damage(self) -> bool:
        """Check if any critical modules are destroyed."""
        return any(m.is_destroyed for m in self.get_critical_modules())

    def __str__(self) -> str:
        lines = [f"ModuleLayout: {self.ship_type} ({self.total_layers} layers)"]
        for layer in self.layers:
            lines.append(f"  Layer {layer.layer_index}:")
            for module in layer.modules:
                lines.append(f"    - {module}")
        return "\n".join(lines)

    @classmethod
    def from_ship_type(cls, ship_type: str, fleet_data: dict) -> ModuleLayout:
        """
        Create a module layout from ship type using fleet data.

        This factory method creates an appropriate default layout based on
        the ship class, positioning critical modules in protected locations.

        Args:
            ship_type: Ship type identifier (e.g., 'corvette', 'destroyer').
            fleet_data: The loaded fleet data dictionary.

        Returns:
            A configured ModuleLayout for the ship type.

        Raises:
            KeyError: If ship_type is not found in fleet_data.
        """
        ships = fleet_data.get("ships", {})
        if ship_type not in ships:
            raise KeyError(f"Ship type '{ship_type}' not found in fleet data")

        ship_data = ships[ship_type]
        hull_data = ship_data.get("hull", {})
        ship_length = hull_data.get("length_m", 100.0)
        crew_count = hull_data.get("crew", 20)

        # Determine layout based on ship class
        layout_factory = _SHIP_LAYOUT_FACTORIES.get(
            ship_type,
            _SHIP_LAYOUT_FACTORIES.get(hull_data.get("type"), _create_default_layout)
        )

        layout = layout_factory(ship_type, ship_data, ship_length, crew_count)
        layout.pack_3d_volumes()
        return layout


def _add_citadel_bulkheads(
    layer: ModuleLayer,
    prefix: str,
    radial_offset_m: float,
    layer_depth_m: float,
    armor_rating: float,
    size_m2: float,
) -> None:
    """
    Wrap a critical centerline compartment (Bridge or Reactor) in armored
    bulkheads on all 6 sides: Port (-y), Starboard (+y), Dorsal (+z),
    Ventral (-z), Forward (+x), and Aft (-x).
    """
    li = layer.layer_index
    ax = layer_depth_m * 0.42
    specs = (
        ("Port", -radial_offset_m, 0.0, 0.0),
        ("Starboard", radial_offset_m, 0.0, 0.0),
        ("Dorsal", 0.0, radial_offset_m, 0.0),
        ("Ventral", 0.0, -radial_offset_m, 0.0),
        ("Forward", 0.0, 0.0, ax),
        ("Aft", 0.0, 0.0, -ax),
    )
    for face, lat, vert, axial in specs:
        layer.add_module(Module(
            name=f"{prefix} Armored Bulkhead {face}",
            module_type=ModuleType.ARMOR,
            armor_rating=armor_rating,
            position=ModulePosition(li, lat, vert, axial),
            size_m2=size_m2,
        ))


def _create_corvette_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create a 6-layer 3D corvette (torpedo boat) layout (65 m).

    Nose to tail:
    - L0: Primary Sensor Array + Torpedo Launcher Bay (bow)
    - L1: Forward Hull Section + Torpedo Magazine
    - L2: Command Bridge (midships center) + 6-side Bridge Bulkheads + Crew Quarters
    - L3: Main Fuel Tank + Reserve Fuel Tank + PD Laser Dorsal
    - L4: Main Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L5: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 6

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Primary Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.1,
        position=ModulePosition(0, 0.0, 2.0),
        size_m2=14.0
    ))
    layer0.add_module(Module(
        name="Torpedo Launcher Bay",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(0, 0.0, -2.0),
        size_m2=18.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.25,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=24.0
    ))
    layer1.add_module(Module(
        name="Torpedo Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.15,
        position=ModulePosition(1, 0.0, -3.5),
        size_m2=16.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.3,
        position=ModulePosition(2, 0.0, 0.0),
        size_m2=18.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer2, "Bridge", 4.5, layer_depth, armor_rating=0.35, size_m2=10.0)
    layer2.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.1,
        position=ModulePosition(2, 0.0, 3.0),
        size_m2=14.0
    ))
    layout.add_layer(layer2)

    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, 0.0),
        size_m2=24.0
    ))
    layer3.add_module(Module(
        name="Reserve Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, -3.5),
        size_m2=14.0
    ))
    layer3.add_module(Module(
        name="PD Laser Dorsal",
        module_type=ModuleType.WEAPON,
        armor_rating=0.1,
        position=ModulePosition(3, 0.0, 5.0),
        size_m2=8.0
    ))
    layout.add_layer(layer3)

    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Main Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.4,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=28.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer4, "Reactor", 4.5, layer_depth, armor_rating=0.4, size_m2=11.0)
    layout.add_layer(layer4)

    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.2,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=38.0
    ))
    layout.add_layer(layer5)

    return layout


def _create_destroyer_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create an 8-layer 3D destroyer layout (125 m).

    Nose to tail:
    - L0: Spinal Coiler Mount (bow)
    - L1: Forward Hull Section + Main Magazine + Dorsal Turret Mount (+z)
    - L2: Primary Sensor Array (+z) + Targeting Computer (-z) + Crew Quarters (port/stbd)
    - L3: Command Bridge (center) + 6-side Bridge Bulkheads
    - L4: Central Hull Section + PD Laser Dorsal (+z) + PD Laser Ventral (-z)
    - L5: Main Fuel Tank + Reserve Fuel Tank + Secondary Reactor
    - L6: Main Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L7: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 8

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Spinal Coiler Mount",
        module_type=ModuleType.WEAPON,
        armor_rating=0.2,
        position=ModulePosition(0, 0.0, 0.0),
        size_m2=35.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.3,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=40.0
    ))
    layer1.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.2,
        position=ModulePosition(1, 0.0, -2.0),
        size_m2=28.0
    ))
    layer1.add_module(Module(
        name="Dorsal Turret Mount",
        module_type=ModuleType.WEAPON,
        armor_rating=0.2,
        position=ModulePosition(1, 0.0, 7.0),
        size_m2=16.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Primary Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.12,
        position=ModulePosition(2, 0.0, 6.0),
        size_m2=18.0
    ))
    layer2.add_module(Module(
        name="Targeting Computer",
        module_type=ModuleType.SENSOR,
        armor_rating=0.15,
        position=ModulePosition(2, 0.0, -6.0),
        size_m2=12.0
    ))
    layer2.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.12,
        position=ModulePosition(2, 5.0, 0.0),
        size_m2=24.0
    ))
    layer2.add_module(Module(
        name="Forward Cargo Bay",
        module_type=ModuleType.CARGO,
        armor_rating=0.12,
        position=ModulePosition(2, -5.0, 0.0),
        size_m2=24.0
    ))
    layout.add_layer(layer2)

    # Layer 3: Command Bridge Citadel (geometric center, 6-side bulkheads)
    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.35,
        position=ModulePosition(3, 0.0, 0.0),
        size_m2=25.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer3, "Bridge", 8.0, layer_depth, armor_rating=0.5, size_m2=16.0)
    layout.add_layer(layer3)

    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.3,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=42.0
    ))
    layer4.add_module(Module(
        name="PD Laser Dorsal",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(4, 0.0, 8.0),
        size_m2=10.0
    ))
    layer4.add_module(Module(
        name="PD Laser Ventral",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(4, 0.0, -8.0),
        size_m2=10.0
    ))
    layout.add_layer(layer4)

    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=40.0
    ))
    layer5.add_module(Module(
        name="Reserve Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(5, -5.5, 0.0),
        size_m2=20.0
    ))
    layer5.add_module(Module(
        name="Secondary Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.3,
        position=ModulePosition(5, 5.5, 0.0),
        size_m2=20.0,
        is_critical=False
    ))
    layout.add_layer(layer5)

    # Layer 6: Main Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Main Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.45,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=48.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer6, "Reactor", 8.0, layer_depth, armor_rating=0.55, size_m2=18.0)
    layout.add_layer(layer6)

    layer7 = ModuleLayer(7, depth_m=layer_depth)
    layer7.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.25,
        position=ModulePosition(7, 0.0, 0.0),
        size_m2=60.0
    ))
    layout.add_layer(layer7)

    return layout


def _create_dreadnought_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create a 12-layer 3D dreadnought / siege dreadnought layout (275 m).

    Nose to tail:
    - L0: Spinal Coiler Mount (bow)
    - L1: Forward Hull Section
    - L2: Magazine Forward + Heavy Coilgun Battery A (+z) & B (-z)
    - L3: Heavy Coilgun Battery C (+y) & D (-y) + Long Range Sensor Array (+z) + Fire Control Radar (-z)
    - L4: Heavy Coilgun Battery E (+z) + Coilgun Battery F (-z) + Combat Information Center
    - L5: Command Bridge (geometric center) + 6-side Bridge Bulkheads
    - L6: Central Hull Section + Main Magazine + Missile Magazine
    - L7: Main Cargo Bay + Crew Quarters A (+y) & B (-y)
    - L8: Aft Hull Section + Point Defense Array
    - L9: Main Fuel Tank + Reserve Fuel Tank A (+y) & B (-y) + Secondary Reactor (+z)
    - L10: Main Fusion Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L11: Main Engine Assembly + Maneuvering Thrusters
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 12

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Spinal Coiler Mount",
        module_type=ModuleType.WEAPON,
        armor_rating=0.3,
        position=ModulePosition(0, 0.0, 0.0),
        size_m2=60.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.45,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=80.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Magazine Forward",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.28,
        position=ModulePosition(2, 0.0, 0.0),
        size_m2=36.0
    ))
    layer2.add_module(Module(
        name="Heavy Coilgun Battery A",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, 12.0),
        size_m2=35.0
    ))
    layer2.add_module(Module(
        name="Heavy Coilgun Battery B",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, -12.0),
        size_m2=35.0
    ))
    layout.add_layer(layer2)

    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Heavy Coilgun Battery C",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(3, 12.0, 0.0),
        size_m2=35.0
    ))
    layer3.add_module(Module(
        name="Heavy Coilgun Battery D",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(3, -12.0, 0.0),
        size_m2=35.0
    ))
    layer3.add_module(Module(
        name="Long Range Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, 10.0),
        size_m2=28.0
    ))
    layer3.add_module(Module(
        name="Fire Control Radar",
        module_type=ModuleType.SENSOR,
        armor_rating=0.2,
        position=ModulePosition(3, 0.0, -10.0),
        size_m2=18.0
    ))
    layout.add_layer(layer3)

    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Combat Information Center",
        module_type=ModuleType.SENSOR,
        armor_rating=0.4,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=24.0
    ))
    layer4.add_module(Module(
        name="Heavy Coilgun Battery E",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(4, 0.0, 12.0),
        size_m2=35.0
    ))
    layer4.add_module(Module(
        name="Coilgun Battery F",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(4, 0.0, -12.0),
        size_m2=28.0
    ))
    layout.add_layer(layer4)

    # Layer 5: Command Bridge Citadel (geometric center, 6-side bulkheads)
    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.5,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=40.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer5, "Bridge", 15.0, layer_depth, armor_rating=0.65, size_m2=30.0)
    layout.add_layer(layer5)

    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.45,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=80.0
    ))
    layer6.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.3,
        position=ModulePosition(6, 9.0, 0.0),
        size_m2=45.0
    ))
    layer6.add_module(Module(
        name="Missile Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.25,
        position=ModulePosition(6, -9.0, 0.0),
        size_m2=30.0
    ))
    layout.add_layer(layer6)

    layer7 = ModuleLayer(7, depth_m=layer_depth)
    layer7.add_module(Module(
        name="Main Cargo Bay",
        module_type=ModuleType.CARGO,
        armor_rating=0.15,
        position=ModulePosition(7, 0.0, -8.0),
        size_m2=55.0
    ))
    layer7.add_module(Module(
        name="Crew Quarters A",
        module_type=ModuleType.CREW,
        armor_rating=0.15,
        position=ModulePosition(7, 8.0, 4.0),
        size_m2=38.0
    ))
    layer7.add_module(Module(
        name="Crew Quarters B",
        module_type=ModuleType.CREW,
        armor_rating=0.15,
        position=ModulePosition(7, -8.0, 4.0),
        size_m2=38.0
    ))
    layout.add_layer(layer7)

    layer8 = ModuleLayer(8, depth_m=layer_depth)
    layer8.add_module(Module(
        name="Aft Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.45,
        position=ModulePosition(8, 0.0, 0.0),
        size_m2=75.0
    ))
    layer8.add_module(Module(
        name="Point Defense Array",
        module_type=ModuleType.WEAPON,
        armor_rating=0.2,
        position=ModulePosition(8, 0.0, 12.0),
        size_m2=24.0
    ))
    layout.add_layer(layer8)

    layer9 = ModuleLayer(9, depth_m=layer_depth)
    layer9.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.2,
        position=ModulePosition(9, 0.0, 0.0),
        size_m2=65.0
    ))
    layer9.add_module(Module(
        name="Reserve Fuel Tank A",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(9, 11.0, 0.0),
        size_m2=30.0
    ))
    layer9.add_module(Module(
        name="Reserve Fuel Tank B",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(9, -11.0, 0.0),
        size_m2=30.0
    ))
    layer9.add_module(Module(
        name="Secondary Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.4,
        position=ModulePosition(9, 0.0, 10.0),
        size_m2=28.0,
        is_critical=False
    ))
    layout.add_layer(layer9)

    # Layer 10: Main Fusion Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer10 = ModuleLayer(10, depth_m=layer_depth)
    layer10.add_module(Module(
        name="Main Fusion Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.55,
        position=ModulePosition(10, 0.0, 0.0),
        size_m2=80.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer10, "Reactor", 15.0, layer_depth, armor_rating=0.68, size_m2=35.0)
    layout.add_layer(layer10)

    layer11 = ModuleLayer(11, depth_m=layer_depth)
    layer11.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.3,
        position=ModulePosition(11, 0.0, 0.0),
        size_m2=100.0
    ))
    layer11.add_module(Module(
        name="Maneuvering Thrusters",
        module_type=ModuleType.ENGINE,
        armor_rating=0.2,
        position=ModulePosition(11, 0.0, -10.0),
        size_m2=25.0
    ))
    layout.add_layer(layer11)

    return layout


def _create_default_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """Create a default layout for unspecified ship types."""
    return _create_destroyer_layout(ship_type, ship_data, ship_length, crew_count)


def _create_frigate_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create a 7-layer 3D frigate layout (100 m).

    Nose to tail:
    - L0: Primary Sensor Array (bow)
    - L1: Forward Hull Section + Main Magazine
    - L2: Coilgun Battery (+z) + PD Laser Dorsal (+z) + PD Laser Ventral (-z)
    - L3: Command Bridge (exact center) + 6-side Bridge Bulkheads + Crew Quarters
    - L4: Central Hull Section + Main Fuel Tank + Reserve Fuel Tank
    - L5: Main Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L6: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 7

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Primary Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.1,
        position=ModulePosition(0, 0.0, 0.0),
        size_m2=18.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.25,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=30.0
    ))
    layer1.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.15,
        position=ModulePosition(1, 0.0, -4.0),
        size_m2=18.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Coilgun Battery",
        module_type=ModuleType.WEAPON,
        armor_rating=0.2,
        position=ModulePosition(2, 0.0, 5.5),
        size_m2=20.0
    ))
    layer2.add_module(Module(
        name="PD Laser Dorsal",
        module_type=ModuleType.WEAPON,
        armor_rating=0.12,
        position=ModulePosition(2, 4.5, 4.5),
        size_m2=8.0
    ))
    layer2.add_module(Module(
        name="PD Laser Ventral",
        module_type=ModuleType.WEAPON,
        armor_rating=0.12,
        position=ModulePosition(2, -4.5, -4.5),
        size_m2=8.0
    ))
    layout.add_layer(layer2)

    # Layer 3: Command Bridge Citadel (exact center of 7 layers, 6-side bulkheads)
    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.3,
        position=ModulePosition(3, 0.0, 0.0),
        size_m2=22.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer3, "Bridge", 6.0, layer_depth, armor_rating=0.4, size_m2=12.0)
    layer3.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.1,
        position=ModulePosition(3, 0.0, -3.5),
        size_m2=18.0
    ))
    layout.add_layer(layer3)

    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.25,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=30.0
    ))
    layer4.add_module(Module(
        name="Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(4, 4.5, 0.0),
        size_m2=24.0
    ))
    layer4.add_module(Module(
        name="Reserve Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(4, -4.5, 0.0),
        size_m2=16.0
    ))
    layout.add_layer(layer4)

    # Layer 5: Main Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Main Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.4,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=35.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer5, "Reactor", 6.0, layer_depth, armor_rating=0.45, size_m2=14.0)
    layout.add_layer(layer5)

    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.2,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=45.0
    ))
    layout.add_layer(layer6)

    return layout


def _create_cruiser_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create a 10-layer 3D gun cruiser / battlecruiser layout (175 m).

    Nose to tail:
    - L0: Spinal Coiler Mount (bow)
    - L1: Forward Hull Section
    - L2: Main Magazine + Coilgun Battery A (+z) + Coilgun Battery B (-z)
    - L3: Primary Sensor Array (+z) + Targeting Sensors (-z) + Crew Quarters
    - L4: Command Bridge (center) + 6-side Bridge Bulkheads
    - L5: Central Hull Section + Cargo Bay
    - L6: PD Laser Dorsal (+z) + PD Laser Ventral (-z) + Aft Hull Section
    - L7: Main Fuel Tank + Reserve Fuel Tank Port (-y) + Reserve Fuel Tank Starboard (+y)
    - L8: Main Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L9: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 10

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Spinal Coiler Mount",
        module_type=ModuleType.WEAPON,
        armor_rating=0.28,
        position=ModulePosition(0, 0.0, 0.0),
        size_m2=45.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=50.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, 0.0),
        size_m2=30.0
    ))
    layer2.add_module(Module(
        name="Coilgun Battery A",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(2, 0.0, 8.5),
        size_m2=25.0
    ))
    layer2.add_module(Module(
        name="Coilgun Battery B",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(2, 0.0, -8.5),
        size_m2=25.0
    ))
    layout.add_layer(layer2)

    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Primary Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, 7.0),
        size_m2=24.0
    ))
    layer3.add_module(Module(
        name="Targeting Sensors",
        module_type=ModuleType.SENSOR,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, -7.0),
        size_m2=14.0
    ))
    layer3.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.12,
        position=ModulePosition(3, 6.0, 0.0),
        size_m2=32.0
    ))
    layout.add_layer(layer3)

    # Layer 4: Command Bridge Citadel (midships center, 6-side bulkheads)
    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.4,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=30.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer4, "Bridge", 10.0, layer_depth, armor_rating=0.55, size_m2=20.0)
    layout.add_layer(layer4)

    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=55.0
    ))
    layer5.add_module(Module(
        name="Cargo Bay",
        module_type=ModuleType.CARGO,
        armor_rating=0.1,
        position=ModulePosition(5, -6.0, 0.0),
        size_m2=32.0
    ))
    layout.add_layer(layer5)

    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Aft Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=48.0
    ))
    layer6.add_module(Module(
        name="PD Laser Dorsal",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, 0.0, 9.0),
        size_m2=10.0
    ))
    layer6.add_module(Module(
        name="PD Laser Ventral",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, 0.0, -9.0),
        size_m2=10.0
    ))
    layout.add_layer(layer6)

    layer7 = ModuleLayer(7, depth_m=layer_depth)
    layer7.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.18,
        position=ModulePosition(7, 0.0, 0.0),
        size_m2=48.0
    ))
    layer7.add_module(Module(
        name="Reserve Fuel Tank Port",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(7, -7.0, 0.0),
        size_m2=24.0
    ))
    layer7.add_module(Module(
        name="Reserve Fuel Tank Starboard",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(7, 7.0, 0.0),
        size_m2=24.0
    ))
    layout.add_layer(layer7)

    # Layer 8: Main Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer8 = ModuleLayer(8, depth_m=layer_depth)
    layer8.add_module(Module(
        name="Main Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.5,
        position=ModulePosition(8, 0.0, 0.0),
        size_m2=60.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer8, "Reactor", 10.0, layer_depth, armor_rating=0.58, size_m2=22.0)
    layout.add_layer(layer8)

    layer9 = ModuleLayer(9, depth_m=layer_depth)
    layer9.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.25,
        position=ModulePosition(9, 0.0, 0.0),
        size_m2=70.0
    ))
    layout.add_layer(layer9)

    return layout


def _create_cruiser_torpedo_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create a dedicated 10-layer 3D torpedo cruiser layout (175 m) matching its
    4x torpedo launcher + 4x PD laser loadout (no phantom spinal/coilguns).

    Nose to tail:
    - L0: Primary Sensor Array (+z) + Targeting Sensors (-z)
    - L1: Forward Hull Section + Torpedo Launcher Bay A (-y) & B (+y)
    - L2: Main Magazine (forward torpedo mag) + Torpedo Launcher Bay C (+z) & D (-z)
    - L3: Aft Torpedo Magazine + Crew Quarters
    - L4: Command Bridge (center) + 6-side Bridge Bulkheads
    - L5: Central Hull Section + Cargo Bay
    - L6: PD Laser Dorsal (+z), Ventral (-z), Port (-y), Starboard (+y)
    - L7: Main Fuel Tank + Reserve Fuel Tanks Port/Starboard
    - L8: Main Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L9: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 10

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Primary Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.18,
        position=ModulePosition(0, 0.0, 4.0),
        size_m2=26.0
    ))
    layer0.add_module(Module(
        name="Targeting Sensors",
        module_type=ModuleType.SENSOR,
        armor_rating=0.18,
        position=ModulePosition(0, 0.0, -4.0),
        size_m2=16.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=46.0
    ))
    layer1.add_module(Module(
        name="Torpedo Launcher Bay A",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(1, -7.5, 0.0),
        size_m2=24.0
    ))
    layer1.add_module(Module(
        name="Torpedo Launcher Bay B",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(1, 7.5, 0.0),
        size_m2=24.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, 0.0),
        size_m2=34.0
    ))
    layer2.add_module(Module(
        name="Torpedo Launcher Bay C",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(2, 0.0, 7.5),
        size_m2=24.0
    ))
    layer2.add_module(Module(
        name="Torpedo Launcher Bay D",
        module_type=ModuleType.WEAPON,
        armor_rating=0.22,
        position=ModulePosition(2, 0.0, -7.5),
        size_m2=24.0
    ))
    layout.add_layer(layer2)

    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Aft Torpedo Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.25,
        position=ModulePosition(3, 0.0, 0.0),
        size_m2=30.0
    ))
    layer3.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.12,
        position=ModulePosition(3, 6.5, 0.0),
        size_m2=30.0
    ))
    layout.add_layer(layer3)

    # Layer 4: Command Bridge Citadel (midships center, 6-side bulkheads)
    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.4,
        position=ModulePosition(4, 0.0, 0.0),
        size_m2=30.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer4, "Bridge", 10.0, layer_depth, armor_rating=0.55, size_m2=20.0)
    layout.add_layer(layer4)

    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=55.0
    ))
    layer5.add_module(Module(
        name="Cargo Bay",
        module_type=ModuleType.CARGO,
        armor_rating=0.1,
        position=ModulePosition(5, -6.0, 0.0),
        size_m2=30.0
    ))
    layout.add_layer(layer5)

    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Aft Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.35,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=45.0
    ))
    layer6.add_module(Module(
        name="PD Laser Dorsal",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, 0.0, 9.0),
        size_m2=10.0
    ))
    layer6.add_module(Module(
        name="PD Laser Ventral",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, 0.0, -9.0),
        size_m2=10.0
    ))
    layer6.add_module(Module(
        name="PD Laser Port",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, -9.0, 0.0),
        size_m2=10.0
    ))
    layer6.add_module(Module(
        name="PD Laser Starboard",
        module_type=ModuleType.WEAPON,
        armor_rating=0.15,
        position=ModulePosition(6, 9.0, 0.0),
        size_m2=10.0
    ))
    layout.add_layer(layer6)

    layer7 = ModuleLayer(7, depth_m=layer_depth)
    layer7.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.18,
        position=ModulePosition(7, 0.0, 0.0),
        size_m2=48.0
    ))
    layer7.add_module(Module(
        name="Reserve Fuel Tank Port",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(7, -7.0, 0.0),
        size_m2=24.0
    ))
    layer7.add_module(Module(
        name="Reserve Fuel Tank Starboard",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(7, 7.0, 0.0),
        size_m2=24.0
    ))
    layout.add_layer(layer7)

    # Layer 8: Main Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer8 = ModuleLayer(8, depth_m=layer_depth)
    layer8.add_module(Module(
        name="Main Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.5,
        position=ModulePosition(8, 0.0, 0.0),
        size_m2=60.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer8, "Reactor", 10.0, layer_depth, armor_rating=0.58, size_m2=22.0)
    layout.add_layer(layer8)

    layer9 = ModuleLayer(9, depth_m=layer_depth)
    layer9.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.25,
        position=ModulePosition(9, 0.0, 0.0),
        size_m2=70.0
    ))
    layout.add_layer(layer9)

    return layout


def _create_battlecruiser_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """Create a 10-layer 3D battlecruiser layout (175 m)."""
    return _create_cruiser_layout(ship_type, ship_data, ship_length, crew_count)


def _create_battleship_layout(
    ship_type: str,
    ship_data: dict,
    ship_length: float,
    crew_count: int
) -> ModuleLayout:
    """
    Create an 11-layer 3D battleship layout (200 m).

    Nose to tail:
    - L0: Spinal Coiler Mount (bow)
    - L1: Forward Hull Section
    - L2: Forward Magazine + Heavy Coilgun Battery A (+z) & B (-z)
    - L3: Long Range Sensor Array (+z) + Fire Control Radar (-z) + Heavy Coilgun Battery C (+y) + Coilgun Battery D (-y)
    - L4: Crew Quarters + Point Defense Array
    - L5: Command Bridge (exact center) + 6-side Bridge Bulkheads
    - L6: Central Hull Section + Main Magazine (MAGAZINE)
    - L7: Aft Hull Section + Cargo Bay
    - L8: Main Fuel Tank + Reserve Fuel Tanks Port/Starboard
    - L9: Main Fusion Reactor (adjacent to drive) + 6-side Reactor Bulkheads
    - L10: Main Engine Assembly (stern)
    """
    layout = ModuleLayout(ship_type, ship_length)
    layer_depth = ship_length / 11

    layer0 = ModuleLayer(0, depth_m=layer_depth)
    layer0.add_module(Module(
        name="Spinal Coiler Mount",
        module_type=ModuleType.WEAPON,
        armor_rating=0.3,
        position=ModulePosition(0, 0.0, 0.0),
        size_m2=55.0
    ))
    layout.add_layer(layer0)

    layer1 = ModuleLayer(1, depth_m=layer_depth)
    layer1.add_module(Module(
        name="Forward Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.4,
        position=ModulePosition(1, 0.0, 0.0),
        size_m2=65.0
    ))
    layout.add_layer(layer1)

    layer2 = ModuleLayer(2, depth_m=layer_depth)
    layer2.add_module(Module(
        name="Forward Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.28,
        position=ModulePosition(2, 0.0, 0.0),
        size_m2=35.0
    ))
    layer2.add_module(Module(
        name="Heavy Coilgun Battery A",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, 9.5),
        size_m2=32.0
    ))
    layer2.add_module(Module(
        name="Heavy Coilgun Battery B",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(2, 0.0, -9.5),
        size_m2=32.0
    ))
    layout.add_layer(layer2)

    layer3 = ModuleLayer(3, depth_m=layer_depth)
    layer3.add_module(Module(
        name="Long Range Sensor Array",
        module_type=ModuleType.SENSOR,
        armor_rating=0.15,
        position=ModulePosition(3, 0.0, 8.5),
        size_m2=28.0
    ))
    layer3.add_module(Module(
        name="Fire Control Radar",
        module_type=ModuleType.SENSOR,
        armor_rating=0.18,
        position=ModulePosition(3, 0.0, -8.5),
        size_m2=16.0
    ))
    layer3.add_module(Module(
        name="Heavy Coilgun Battery C",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(3, 9.5, 0.0),
        size_m2=32.0
    ))
    layer3.add_module(Module(
        name="Coilgun Battery D",
        module_type=ModuleType.WEAPON,
        armor_rating=0.25,
        position=ModulePosition(3, -9.5, 0.0),
        size_m2=26.0
    ))
    layout.add_layer(layer3)

    layer4 = ModuleLayer(4, depth_m=layer_depth)
    layer4.add_module(Module(
        name="Crew Quarters",
        module_type=ModuleType.CREW,
        armor_rating=0.15,
        position=ModulePosition(4, 0.0, -6.0),
        size_m2=45.0
    ))
    layer4.add_module(Module(
        name="Point Defense Array",
        module_type=ModuleType.WEAPON,
        armor_rating=0.2,
        position=ModulePosition(4, 0.0, 9.5),
        size_m2=20.0
    ))
    layout.add_layer(layer4)

    # Layer 5: Command Bridge Citadel (exact center of 11 layers, 6-side bulkheads)
    layer5 = ModuleLayer(5, depth_m=layer_depth)
    layer5.add_module(Module(
        name="Command Bridge",
        module_type=ModuleType.BRIDGE,
        armor_rating=0.48,
        position=ModulePosition(5, 0.0, 0.0),
        size_m2=38.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer5, "Bridge", 12.0, layer_depth, armor_rating=0.6, size_m2=25.0)
    layout.add_layer(layer5)

    layer6 = ModuleLayer(6, depth_m=layer_depth)
    layer6.add_module(Module(
        name="Central Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.4,
        position=ModulePosition(6, 0.0, 0.0),
        size_m2=65.0
    ))
    layer6.add_module(Module(
        name="Main Magazine",
        module_type=ModuleType.MAGAZINE,
        armor_rating=0.28,
        position=ModulePosition(6, 0.0, -7.0),
        size_m2=42.0
    ))
    layout.add_layer(layer6)

    layer7 = ModuleLayer(7, depth_m=layer_depth)
    layer7.add_module(Module(
        name="Aft Hull Section",
        module_type=ModuleType.HULL,
        armor_rating=0.4,
        position=ModulePosition(7, 0.0, 0.0),
        size_m2=60.0
    ))
    layer7.add_module(Module(
        name="Cargo Bay",
        module_type=ModuleType.CARGO,
        armor_rating=0.15,
        position=ModulePosition(7, -7.0, 0.0),
        size_m2=35.0
    ))
    layout.add_layer(layer7)

    layer8 = ModuleLayer(8, depth_m=layer_depth)
    layer8.add_module(Module(
        name="Main Fuel Tank",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.2,
        position=ModulePosition(8, 0.0, 0.0),
        size_m2=60.0
    ))
    layer8.add_module(Module(
        name="Reserve Fuel Tank Port",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(8, -8.5, 0.0),
        size_m2=26.0
    ))
    layer8.add_module(Module(
        name="Reserve Fuel Tank Starboard",
        module_type=ModuleType.FUEL_TANK,
        armor_rating=0.15,
        position=ModulePosition(8, 8.5, 0.0),
        size_m2=26.0
    ))
    layout.add_layer(layer8)

    # Layer 9: Main Fusion Reactor Citadel (immediately forward of drive, 6-side bulkheads)
    layer9 = ModuleLayer(9, depth_m=layer_depth)
    layer9.add_module(Module(
        name="Main Fusion Reactor",
        module_type=ModuleType.REACTOR,
        armor_rating=0.52,
        position=ModulePosition(9, 0.0, 0.0),
        size_m2=70.0,
        is_critical=True
    ))
    _add_citadel_bulkheads(layer9, "Reactor", 12.0, layer_depth, armor_rating=0.62, size_m2=28.0)
    layout.add_layer(layer9)

    layer10 = ModuleLayer(10, depth_m=layer_depth)
    layer10.add_module(Module(
        name="Main Engine Assembly",
        module_type=ModuleType.ENGINE,
        armor_rating=0.28,
        position=ModulePosition(10, 0.0, 0.0),
        size_m2=85.0
    ))
    layout.add_layer(layer10)

    return layout


# Factory mapping for ship types
_SHIP_LAYOUT_FACTORIES = {
    "corvette": _create_corvette_layout,
    "frigate": _create_frigate_layout,
    "destroyer": _create_destroyer_layout,
    "cruiser": _create_cruiser_layout,
    "cruiser_torpedo": _create_cruiser_torpedo_layout,
    "battlecruiser": _create_battlecruiser_layout,
    "battleship": _create_battleship_layout,
    "dreadnought": _create_dreadnought_layout,
}


def load_fleet_data(filepath: str | Path) -> dict:
    """
    Load fleet ship data from a JSON file.

    Args:
        filepath: Path to the fleet_ships.json file.

    Returns:
        Dictionary containing all fleet data.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file is not valid JSON.
    """
    with open(filepath, "r") as f:
        return json.load(f)


def create_module_layout(ship_type: str, fleet_data_path: str | Path) -> ModuleLayout:
    """
    Convenience function to create a module layout for a ship type.

    Args:
        ship_type: Ship type identifier (e.g., 'destroyer', 'dreadnought').
        fleet_data_path: Path to the fleet data JSON file.

    Returns:
        A configured ModuleLayout for the ship type.
    """
    fleet_data = load_fleet_data(fleet_data_path)
    return ModuleLayout.from_ship_type(ship_type, fleet_data)


if __name__ == "__main__":
    # Example usage and validation
    import sys

    data_path = Path(__file__).parent.parent / "data" / "fleet_ships.json"

    if not data_path.exists():
        print(f"Fleet data not found at {data_path}")
        sys.exit(1)

    print("AI Commanders Module Layout System")
    print("=" * 50)

    fleet_data = load_fleet_data(data_path)

    # Create and display layouts for different ship types
    for ship_type in ["corvette", "destroyer", "dreadnought"]:
        print(f"\n{ship_type.upper()} Layout:")
        print("-" * 40)

        layout = ModuleLayout.from_ship_type(ship_type, fleet_data)
        print(f"Total Layers: {layout.total_layers}")
        print(f"Ship Length: {layout.ship_length_m} m")
        print(f"Critical Modules: {[m.name for m in layout.get_critical_modules()]}")

        print("\nLayers:")
        for layer in layout.layers:
            modules_str = ", ".join(m.name for m in layer.modules)
            print(f"  Layer {layer.layer_index}: {modules_str}")

    # Demonstrate damage propagation
    print("\n" + "=" * 50)
    print("Damage Propagation Test (Destroyer)")
    print("-" * 40)

    destroyer_layout = ModuleLayout.from_ship_type("destroyer", fleet_data)
    print(f"Initial integrity: {destroyer_layout.ship_integrity_percent:.1f}%")

    # Simulate a nose hit with penetrating damage
    from .combat import HitResult, HitLocation

    test_hit = HitResult(
        hit=True,
        location=HitLocation.NOSE,
        penetrated=True,
        remaining_damage_gj=5.0
    )

    damage_results = destroyer_layout.apply_penetrating_damage(test_hit, spread_angle_deg=20.0)

    print(f"\nSimulated nose penetration with 5.0 GJ:")
    for module, damage in damage_results:
        print(f"  {module.name}: -{damage:.1f}% health (now {module.health_percent:.1f}%)")

    print(f"\nFinal integrity: {destroyer_layout.ship_integrity_percent:.1f}%")
    print(f"Critical damage: {destroyer_layout.has_critical_damage}")

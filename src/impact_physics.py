"""
Physical impact momentum transfer and exiting-gas breach propulsion.

Every kinetic hit, torpedo strike, hull breach, and magazine cook-off obeys
conservation of linear and angular momentum:
  - Direct impact + hypervelocity crater-ejecta blowback imparts real linear
    delta-v (J / M) and 3D angular velocity stagger (I^-1 (r x J)) onto the
    struck warship. The ship's attitude controller damps the stagger at real
    RCS/thrust-vectoring authority, visibly firing opposing RCS thrusters.
  - A gun pushes the ship that fires it (gun_recoil / apply_recoil) with the
    slug's momentum, at the place of the mount (data/hull_mounts.json): a small
    delta-v, a pitch/yaw kick and a roll kick.
  - Penetrating breaches and magazine cook-offs open exponentially decaying
    gas vents (atmosphere, coolant, cryogenic propellant, or cook-off fire)
    that obey the rocket equation F(t) = -dm/dt * v_e along the outward breach
    normal, applying continuous reaction thrust and off-axis torque (and
    bleeding real propellant mass on fuel-tank breaches).

All lever arms and breach normals are derived purely in the struck ship's body
frame (forward, right, up) without consuming shared RNG draws, preserving exact
180-degree side symmetry in mirror battles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from .combat import HitLocation
    from .physics import Vector3D
except ImportError:  # pragma: no cover - script-style import path
    from combat import HitLocation
    from physics import Vector3D

# Hypervelocity momentum multiplication (projectile momentum + backward ejecta
# plume). Stopped hits eject a dense crater plume backward (beta ~ 1.8); clean
# penetrations transfer projectile momentum plus spall blowback (beta ~ 1.25).
IMPACT_MOMENTUM_BETA_STOPPED = 1.8
IMPACT_MOMENTUM_BETA_PENETRATED = 1.25

# Safety caps on induced spin rate (rad/s) so extreme multi-torpedo barrages
# remain numerically smooth across discrete 0.5-1.0 s integration steps.
MAX_LIVE_SPIN_RAD_S = math.radians(26.0)
MAX_DYING_SPIN_RAD_S = math.radians(34.0)

# Maximum concurrent active gas vents tracked per hull.
MAX_ACTIVE_VENTS = 12

# Physical choked-flow exhaust velocities (m/s) and blowdown time constants (s)
# by gas species (cold cabin air / cryogenic boil-off ~380-600 m/s, superheated
# coolant ~700 m/s, deflagrating magazine cook-off ~1400 m/s).
# Time constants match visualizer/src/DamageTimeline.js (VENT_TAU) so the 3D
# gas plume bleeds down in lockstep with the real physical thrust.
VENT_SPECS: Dict[str, Tuple[float, float]] = {
    # kind: (exhaust_vel_ms, base_tau_s)
    "atmo": (380.0, 16.0),
    "coolant": (700.0, 26.0),
    "fuel": (600.0, 40.0),
    "fire": (1400.0, 9.0),
}


@dataclass
class HullVent:
    """One active hull breach or cook-off jet venting mass into vacuum."""
    kind: str                   # 'atmo' | 'coolant' | 'fuel' | 'fire'
    local_pos: Vector3D         # lever arm in body frame: (fwd, right, up) m
    local_out_dir: Vector3D     # unit outward jet dir in body frame: (fwd, right, up)
    mass_kg: float              # total gas/propellant mass to eject
    exhaust_vel_ms: float       # effective exhaust velocity (m/s)
    tau_s: float                # exponential blowdown time constant (s)
    size: float = 0.6           # normalized 0..1 visual/physical scale
    age_s: float = 0.0          # elapsed seconds since breach opened


@dataclass
class ImpactGeometry:
    """
    Exact 3D hull-surface strike geometry in the target ship's body frame
    (x=fwd, y=right/starboard, z=up/dorsal), derived from the incoming relative
    velocity and optional geometric impact offset.
    """
    local_pos: Vector3D                  # surface strike point (m)
    local_out_dir: Vector3D              # outward surface normal at entry (unit)
    local_dir: Vector3D                  # projectile travel direction into hull (unit)
    axial_frac: float                    # normalized station (-0.5 stern .. +0.5 bow)
    flank: str                           # 'nose'|'tail'|'port'|'starboard'|'dorsal'|'ventral'
    length_m: float                      # hull length used (m)
    radius_m: float                      # hull radius used (m)
    exit_local_pos: Optional[Vector3D] = None
    exit_local_out_dir: Optional[Vector3D] = None

    def entry_layer_index(self, num_layers: int) -> int:
        """Map axial entry point (+L/2 bow .. -L/2 stern) to module layer [0..N-1]."""
        if num_layers <= 1:
            return 0
        from_nose = 0.5 - self.axial_frac  # 0 at bow, 1 at stern
        idx = int(from_nose * num_layers)
        return max(0, min(num_layers - 1, idx))

    @property
    def hit_location(self) -> HitLocation:
        """Map the actual 3D struck hull face to its armor HitLocation."""
        if self.flank == "nose":
            return HitLocation.NOSE
        if self.flank == "tail":
            return HitLocation.TAIL
        return HitLocation.LATERAL

    @property
    def impact_angle_deg(self) -> float:
        """True incidence angle (0..89 deg) from the actual struck surface normal."""
        in_dir = self.local_dir * -1.0
        cos_inc = max(0.0, min(1.0, in_dir.dot(self.local_out_dir)))
        return min(89.0, math.degrees(math.acos(cos_inc)))

    @property
    def lateral_face(self) -> str:
        """Return the radial belt face ('port'|'starboard'|'dorsal'|'ventral') for this impact."""
        if self.flank in ("port", "starboard", "dorsal", "ventral"):
            return self.flank
        for vec in (self.local_out_dir, self.local_pos, self.local_dir * -1.0):
            if math.hypot(vec.y, vec.z) > 1e-6:
                if abs(vec.y) >= abs(vec.z):
                    return "starboard" if vec.y >= 0.0 else "port"
                return "dorsal" if vec.z >= 0.0 else "ventral"
        return "dorsal"

    def visualizer_fields(self) -> Dict[str, Any]:
        """Serialize entry/trajectory geometry in visualizer hull frame [port, dorsal, nose]."""
        half_l = max(self.length_m * 0.5, 1.0)
        rad = max(self.radius_m, 0.5)
        out: Dict[str, Any] = {
            # Normalized hull coords: port (-right/R), dorsal (+up/R), nose (+fwd/(L/2))
            "hit_local_pos": [
                round(max(-1.0, min(1.0, -self.local_pos.y / rad)), 4),
                round(max(-1.0, min(1.0, self.local_pos.z / rad)), 4),
                round(max(-1.0, min(1.0, self.local_pos.x / half_l)), 4),
            ],
            # Unit travel direction INTO the hull in visualizer frame [port, dorsal, nose]
            "hit_local_dir": [
                round(-self.local_dir.y, 4),
                round(self.local_dir.z, 4),
                round(self.local_dir.x, 4),
            ],
            "hit_axial": round(max(-0.48, min(0.48, self.axial_frac)), 4),
            "hit_flank": self.flank,
        }
        return out


def body_basis(
    ship: Any, forward: Optional[Vector3D] = None
) -> Tuple[Vector3D, Vector3D, Vector3D]:
    """Hull axes (forward, starboard, dorsal), including roll to unmask."""
    fwd = ship.forward if forward is None else forward
    if fwd.magnitude < 1e-9:
        fwd = Vector3D(1.0, 0.0, 0.0)
    else:
        fwd = fwd.normalized()
    up_raw = getattr(ship, "up", None)
    if up_raw is None or up_raw.magnitude < 1e-9:
        up_raw = Vector3D(0.0, 0.0, 1.0)
    up_perp = up_raw - fwd * up_raw.dot(fwd)
    if up_perp.magnitude < 1e-6:
        fallback = Vector3D(0.0, 0.0, 1.0) if abs(fwd.z) < 0.9 else Vector3D(0.0, 1.0, 0.0)
        up_perp = fallback - fwd * fallback.dot(fwd)
    up = up_perp.normalized()
    right = fwd.cross(up).normalized()
    # ship.up stays fixed under a roll so navigation can steer independently.
    # Match ShipArcs.set_frame, including between updates of its cached frame.
    # Here +y is starboard, the opposite of the port axis in ShipArcs.
    roll = getattr(getattr(ship, "arcs", None), "roll", 0.0)
    if roll:
        c, s = math.cos(roll), math.sin(roll)
        right, up = right * c - up * s, up * c + right * s
    return fwd, right, up


def body_to_world(ship: Any, local_vec: Vector3D) -> Vector3D:
    """Convert a body-frame vector (x=fwd, y=right, z=up) to world coordinates."""
    fwd, right, up = body_basis(ship)
    return fwd * local_vec.x + right * local_vec.y + up * local_vec.z


def lateral_face_from_world_dir(
    ship: Any,
    outward_dir_world: Vector3D,
    forward: Optional[Vector3D] = None,
) -> str:
    """
    Determine which radial hull face ('port'|'starboard'|'dorsal'|'ventral')
    faces ``outward_dir_world`` (pointing from ship toward threat/source).
    """
    _, right, up = body_basis(ship, forward)
    y = outward_dir_world.dot(right)
    z = outward_dir_world.dot(up)
    if abs(y) >= abs(z):
        return "starboard" if y >= 0.0 else "port"
    return "dorsal" if z >= 0.0 else "ventral"


def ship_mass_kg(ship: Any) -> float:
    """Return current wet mass (kg) of `ship` safely across real/mock states."""
    ks = getattr(ship, "kinematic_state", None)
    if ks is not None:
        m = getattr(ks, "mass_kg", None)
        if isinstance(m, (int, float)) and m > 0.0:
            return float(m)
        dry = float(getattr(ks, "dry_mass_kg", 0.0) or 0.0)
        prop = float(getattr(ks, "propellant_kg", 0.0) or 0.0)
        if dry + prop > 0.0:
            return dry + prop
    m = getattr(ship, "mass_kg", None)
    if isinstance(m, (int, float)) and m > 0.0:
        return float(m)
    return 2_000_000.0


def ship_dimensions_m(ship: Any) -> Tuple[float, float]:
    """Return (length_m, radius_m) of the hull for lever arms and inertia."""
    geom = getattr(ship, "geometry", None)
    if geom is not None:
        length_m = float(getattr(geom, "length_m", 0.0) or 0.0)
        radius_m = float(getattr(geom, "radius_m", 0.0) or 0.0)
        if length_m > 1.0 and radius_m > 0.5:
            return length_m, radius_m
    mass_t = max(500.0, ship_mass_kg(ship) / 1000.0)
    length_m = 60.0 * (mass_t / 2000.0) ** 0.55
    radius_m = length_m * 0.12
    return length_m, radius_m


def ship_moments_of_inertia(ship: Any) -> Tuple[float, float]:
    """Return (I_pitch_yaw, I_roll) in kg*m^2 (cylindrical warship model)."""
    mass_kg = max(1e4, ship_mass_kg(ship))
    length_m, radius_m = ship_dimensions_m(ship)
    i_pitch = mass_kg * (length_m * length_m / 12.0 + radius_m * radius_m / 4.0)
    i_roll = 0.5 * mass_kg * radius_m * radius_m
    return max(i_pitch, 1e6), max(i_roll, 1e5)


def compute_impact_geometry_body(
    ship: Any,
    impact_vel_rel: Vector3D,
    hit_location: HitLocation,
) -> Tuple[Vector3D, Vector3D]:
    """
    Deterministic, 180-degree-side-symmetric impact lever arm and outward
    breach normal in body frame (x=fwd, y=right, z=up).

    Derived purely from the body-frame projection of the incoming velocity so
    mirror-rotated alpha/beta ships receive identical body-frame impulses.
    """
    length_m, radius_m = ship_dimensions_m(ship)
    fwd, right, up = body_basis(ship)

    # Direction pointing back toward the incoming round
    if impact_vel_rel.magnitude > 1e-6:
        in_dir = (impact_vel_rel * -1.0).normalized()
    else:
        in_dir = fwd
    ix = in_dir.dot(fwd)
    iy = in_dir.dot(right)
    iz = in_dir.dot(up)
    trans = math.hypot(iy, iz)

    if hit_location == HitLocation.NOSE:
        x = 0.40 * length_m
        if trans > 0.05:
            scale = min(0.75, trans) * radius_m / trans
            y, z = iy * scale, iz * scale
            out = Vector3D(1.0, iy * 0.35, iz * 0.35).normalized()
        else:
            # Dead head-on: slight dorsal offset (up is Z-mirror symmetric)
            y, z = 0.0, 0.25 * radius_m
            out = Vector3D(1.0, 0.0, 0.15).normalized()
        return Vector3D(x, y, z), out

    if hit_location == HitLocation.TAIL:
        x = -0.40 * length_m
        if trans > 0.05:
            scale = min(0.75, trans) * radius_m / trans
            y, z = iy * scale, iz * scale
            out = Vector3D(-1.0, iy * 0.35, iz * 0.35).normalized()
        else:
            y, z = 0.0, 0.25 * radius_m
            out = Vector3D(-1.0, 0.0, 0.15).normalized()
        return Vector3D(x, y, z), out

    # LATERAL: hit along the flank facing the incoming round
    x_frac = max(-0.35, min(0.35, ix * 1.4))
    if abs(x_frac) < 0.12:
        x_frac = 0.22 if ix >= 0.0 else -0.22
    x = x_frac * length_m
    if trans > 1e-4:
        ry, rz = iy / trans, iz / trans
    else:
        ry, rz = 1.0, 0.0
    pos = Vector3D(x, ry * radius_m, rz * radius_m)
    out = Vector3D(0.12 * (1.0 if ix >= 0.0 else -1.0), ry, rz).normalized()
    return pos, out


def _add_live_spin(ship: Any, d_omega: Vector3D) -> None:
    """Add a world-frame spin change to a live ship's spin vector (capped)."""
    cur_axis = getattr(ship, "angular_axis", None)
    cur_rate = float(getattr(ship, "angular_velocity_rad_s", 0.0) or 0.0)
    cur_vec = cur_axis * cur_rate if (cur_axis is not None and cur_rate > 0.0) else Vector3D.zero()
    new_vec = cur_vec + d_omega
    new_mag = min(MAX_LIVE_SPIN_RAD_S, new_vec.magnitude)
    if new_mag > 1e-9:
        ship.angular_axis = new_vec.normalized()
        ship.angular_velocity_rad_s = new_mag
    else:
        ship.angular_axis = None
        ship.angular_velocity_rad_s = 0.0


def gun_recoil(
    ship: Any,
    slug_kg: float,
    muzzle_velocity_ms: float,
    fire_direction: Vector3D,
    mount_pos: Optional[Sequence[float]] = None,
) -> Tuple[Vector3D, Vector3D]:
    """
    What one shot does to the ship that fires it: (impulse in N s, angular
    impulse about the centre of mass in N m s), both in the world frame.

    The slug leaves with ``slug_kg * muzzle_velocity_ms`` along
    ``fire_direction`` and the ship gets the same momentum the other way, at
    the gun: ``mount_pos`` is the mount in the hull_mounts body frame (x
    forward, y port, z dorsal, metres; a spinal's is its muzzle, where the
    slug is steered off the bore line). Without one the push goes through the
    centre of mass.
    """
    impulse = fire_direction.normalized() * (-slug_kg * muzzle_velocity_ms)
    if mount_pos is None:
        return impulse, Vector3D.zero()
    x, y, z = mount_pos
    lever = body_to_world(ship, Vector3D(x, -y, z))     # body_basis has starboard as y
    return impulse, lever.cross(impulse)


def recoil_motion(
    ship: Any, impulse: Vector3D, angular_impulse: Vector3D
) -> Tuple[Vector3D, Vector3D, float]:
    """(velocity change m/s, pitch/yaw spin change rad/s, both world frame;
    roll rate change rad/s about the nose) a gun_recoil gives the ship."""
    i_pitch, i_roll = ship_moments_of_inertia(ship)
    fwd, _, _ = body_basis(ship)
    along = angular_impulse.dot(fwd)
    return (impulse * (1.0 / max(1e4, ship_mass_kg(ship))),
            (angular_impulse - fwd * along) * (1.0 / i_pitch), along / i_roll)


def apply_recoil(
    ship: Any, impulse: Vector3D, angular_impulse: Vector3D, roll: bool = True
) -> None:
    """
    Apply the summed gun_recoil of one tick's shots to a live ship: velocity,
    the pitch/yaw spin its attitude control then has to brake, and the roll
    rate of the hull (ship.arcs, which never moves the drive axis). ``roll``
    False, or a hull without arcs: nothing flies the roll, that part is dropped.
    """
    dv, d_omega, d_roll = recoil_motion(ship, impulse, angular_impulse)
    ship.kinematic_state.velocity = ship.kinematic_state.velocity + dv
    if d_omega.magnitude > 1e-12:
        _add_live_spin(ship, d_omega)
        ship.recoil_spin = d_omega if ship.recoil_spin is None else ship.recoil_spin + d_omega
    if roll and ship.arcs is not None and abs(d_roll) > 1e-12:
        ship.arcs.roll_rate += d_roll
        ship.recoil_roll += d_roll


def apply_impulse_to_ship(
    ship: Any,
    impulse_world: Vector3D,
    local_pos: Vector3D,
) -> Tuple[float, float]:
    """
    Apply a linear world-frame impulse at body-frame `local_pos` (m), updating
    the ship's velocity and 3D spin vector. Returns (dv_ms, domega_deg_s).
    """
    if getattr(ship, "is_destroyed", False):
        return 0.0, 0.0
    j_mag = impulse_world.magnitude
    if j_mag <= 1e-6:
        return 0.0, 0.0

    mass_kg = max(1e4, ship_mass_kg(ship))
    dv_vec = impulse_world * (1.0 / mass_kg)
    ship.kinematic_state.velocity = ship.kinematic_state.velocity + dv_vec

    # Angular impulse: dL = r x J, converted via principal moments of inertia.
    # For a dying hulk (RCS offline), include full unconstrained roll spin
    # (along_f / i_roll). For a live ship, _rotate_ship_toward budgets pitch/yaw
    # authority across all components of angular_axis, so keep live roll-axis
    # coupling scaled to i_pitch (representing dedicated fast roll-axis RCS
    # damping) so rim hits cannot hijack pitch/yaw steering for 6+ seconds.
    r_world = body_to_world(ship, local_pos)
    d_ang_mom = r_world.cross(impulse_world)
    i_pitch, i_roll = ship_moments_of_inertia(ship)
    fwd, _, _ = body_basis(ship)
    along_f = d_ang_mom.dot(fwd)
    perp = d_ang_mom - fwd * along_f
    if getattr(ship, "is_dying", False):
        d_omega = perp * (1.0 / i_pitch) + fwd * (along_f / i_roll)
    else:
        d_omega = perp * (1.0 / i_pitch) + fwd * (along_f / i_pitch)
    domega_mag = d_omega.magnitude

    if domega_mag > 1e-9:
        if getattr(ship, "is_dying", False):
            cur_axis = getattr(ship, "dying_tumble_axis", None)
            cur_rate = float(getattr(ship, "dying_tumble_rate_rad_s", 0.0) or 0.0)
            cur_vec = cur_axis * cur_rate if (cur_axis is not None and cur_rate > 0.0) else Vector3D.zero()
            new_vec = cur_vec + d_omega
            new_mag = min(MAX_DYING_SPIN_RAD_S, new_vec.magnitude)
            if new_mag > 1e-9:
                ship.dying_tumble_axis = new_vec.normalized()
                ship.dying_tumble_rate_rad_s = new_mag
            else:
                ship.dying_tumble_rate_rad_s = 0.0
        else:
            _add_live_spin(ship, d_omega)

    return dv_vec.magnitude, math.degrees(domega_mag)


def _intersect_hull_cylinder(
    origin: Vector3D,
    direction: Vector3D,
    half_l: float,
    radius_m: float,
) -> Optional[Tuple[Vector3D, Vector3D, Vector3D, Vector3D]]:
    """
    Analytical ray intersection with the finite hull cylinder
    x in [-half_l, +half_l], y^2 + z^2 <= radius_m^2.

    Returns (entry_pos, entry_out_normal, exit_pos, exit_out_normal) or None.
    """
    dx, dy, dz = direction.x, direction.y, direction.z
    ox, oy, oz = origin.x, origin.y, origin.z

    # Axial slab x in [-half_l, +half_l]
    if abs(dx) > 1e-9:
        tx0 = (-half_l - ox) / dx
        tx1 = (half_l - ox) / dx
        t_x_min, t_x_max = (tx0, tx1) if tx0 <= tx1 else (tx1, tx0)
    else:
        if ox < -half_l or ox > half_l:
            return None
        t_x_min, t_x_max = -1e18, 1e18

    # Radial cylinder y^2 + z^2 <= R^2
    a = dy * dy + dz * dz
    if a > 1e-12:
        b = oy * dy + oz * dz
        c = oy * oy + oz * oz - radius_m * radius_m
        disc = b * b - a * c
        if disc < 0.0:
            return None
        sq = math.sqrt(disc)
        t_r_min = (-b - sq) / a
        t_r_max = (-b + sq) / a
    else:
        if oy * oy + oz * oz > radius_m * radius_m:
            return None
        t_r_min, t_r_max = -1e18, 1e18

    t_enter = max(t_x_min, t_r_min)
    t_exit = min(t_x_max, t_r_max)
    if t_enter > t_exit + 1e-9:
        return None

    def _pt_and_normal(t: float, is_cap_x: bool) -> Tuple[Vector3D, Vector3D]:
        p = Vector3D(ox + dx * t, oy + dy * t, oz + dz * t)
        if is_cap_x:
            n = Vector3D(1.0 if p.x >= 0.0 else -1.0, 0.0, 0.0)
        else:
            rm = math.hypot(p.y, p.z)
            if rm > 1e-6:
                n = Vector3D(0.0, p.y / rm, p.z / rm)
            else:
                n = Vector3D(1.0 if p.x >= 0.0 else -1.0, 0.0, 0.0)
        return p, n

    enter_cap = t_x_min >= t_r_min - 1e-6
    exit_cap = t_x_max <= t_r_max + 1e-6
    p_in, n_in = _pt_and_normal(t_enter, enter_cap)
    p_out, n_out = _pt_and_normal(t_exit, exit_cap)
    return p_in, n_in, p_out, n_out


def _classify_flank(pos: Vector3D, normal: Vector3D, half_l: float) -> str:
    """Classify the struck hull face from the actual 3D entry outward normal."""
    if normal.x > 0.7:
        return "nose"
    if normal.x < -0.7:
        return "tail"
    if abs(normal.y) >= abs(normal.z):
        return "starboard" if normal.y >= 0.0 else "port"
    return "dorsal" if normal.z >= 0.0 else "ventral"


def resolve_impact_geometry(
    ship: Any,
    impact_vel_rel: Vector3D,
    hit_location: HitLocation,
    rel_offset_world: Optional[Vector3D] = None,
) -> ImpactGeometry:
    """
    Resolve exact 3D body-frame entry point, outward normal, travel direction,
    and far-side exit point on the struck hull cylinder.

    When `rel_offset_world` (= impact_point - target_pos_at_impact) is given,
    projects the actual flight line into body coordinates and intersects it
    with the physical hull cylinder (smoothly mapping dispersion-gate near
    misses onto the hull silhouette while preserving quadrant & axial station).
    Zero RNG; 100% invariant under 180-degree Z-rotation symmetry.
    """
    length_m, radius_m = ship_dimensions_m(ship)
    half_l = max(length_m * 0.5, 1.0)
    fwd, right, up = body_basis(ship)

    if impact_vel_rel.magnitude > 1e-6:
        v_unit = impact_vel_rel.normalized()
    else:
        v_unit = fwd * -1.0
    local_dir = Vector3D(v_unit.dot(fwd), v_unit.dot(right), v_unit.dot(up)).normalized()

    hit_cyl = None
    # A zero miss distance is a known line through the centre of the hull.
    if rel_offset_world is not None:
        o_body = Vector3D(
            rel_offset_world.dot(fwd),
            rel_offset_world.dot(right),
            rel_offset_world.dot(up),
        )
        # Impact-parameter point on the flight line closest to hull center
        p0 = o_body - local_dir * o_body.dot(local_dir)
        hit_cyl = _intersect_hull_cylinder(p0, local_dir, half_l, radius_m)
        if hit_cyl is None:
            # Dispersion-gate near-miss (within HIT_TOLERANCE_M ~ 500 m):
            # smoothly compress the impact parameter onto the hull cross-section
            # using the dispersion envelope scale (~220 m) so near-misses spread
            # naturally across the hull body instead of piling onto the extreme
            # bow/stern tips, while preserving exact side, quadrant & station.
            ax_scale = max(half_l, 220.0)
            rad_scale = max(radius_m, 180.0)
            px = 0.68 * half_l * math.tanh(p0.x / ax_scale)
            rad0 = math.hypot(p0.y, p0.z)
            if rad0 > 1e-6:
                rad_c = 0.72 * radius_m * math.tanh(rad0 / rad_scale)
                py = p0.y * (rad_c / rad0)
                pz = p0.z * (rad_c / rad0)
            else:
                py, pz = 0.0, 0.0
            hit_cyl = _intersect_hull_cylinder(
                Vector3D(px, py, pz), local_dir, half_l, radius_m
            )

    if hit_cyl is not None:
        p_in, n_in, p_out, n_out = hit_cyl
        axial_frac = max(-0.5, min(0.5, p_in.x / max(length_m, 1.0)))
        flank = _classify_flank(p_in, n_in, half_l)
        return ImpactGeometry(
            local_pos=p_in,
            local_out_dir=n_in,
            local_dir=local_dir,
            axial_frac=axial_frac,
            flank=flank,
            length_m=length_m,
            radius_m=radius_m,
            exit_local_pos=p_out,
            exit_local_out_dir=n_out,
        )

    # Fallback when no spatial offset is available (e.g. proximity hit or unit test)
    p_in, n_in = compute_impact_geometry_body(ship, impact_vel_rel, hit_location)
    exit_cyl = _intersect_hull_cylinder(p_in, local_dir, half_l, radius_m)
    p_out = exit_cyl[2] if exit_cyl is not None else None
    n_out = exit_cyl[3] if exit_cyl is not None else None
    axial_frac = max(-0.5, min(0.5, p_in.x / max(length_m, 1.0)))
    flank = _classify_flank(p_in, n_in, half_l)
    return ImpactGeometry(
        local_pos=p_in,
        local_out_dir=n_in,
        local_dir=local_dir,
        axial_frac=axial_frac,
        flank=flank,
        length_m=length_m,
        radius_m=radius_m,
        exit_local_pos=p_out,
        exit_local_out_dir=n_out,
    )


def apply_impact_momentum(
    ship: Any,
    impact_vel_rel: Vector3D,
    hit_location: HitLocation,
    projectile_mass_kg: float,
    penetrated: bool,
    rel_offset_world: Optional[Vector3D] = None,
    geometry: Optional[ImpactGeometry] = None,
) -> Dict[str, Any]:
    """
    Transfer direct projectile momentum + hypervelocity crater-ejecta blowback
    to `ship`. Returns geometry and scalar telemetry for event logging.
    """
    geom = geometry or resolve_impact_geometry(
        ship, impact_vel_rel, hit_location, rel_offset_world=rel_offset_world
    )
    if projectile_mass_kg <= 0.0 or impact_vel_rel.magnitude <= 1e-6:
        return {
            "dv_ms": 0.0,
            "domega_deg_s": 0.0,
            "local_pos": geom.local_pos,
            "local_out_dir": geom.local_out_dir,
            "geometry": geom,
        }

    beta = IMPACT_MOMENTUM_BETA_PENETRATED if penetrated else IMPACT_MOMENTUM_BETA_STOPPED
    impulse_world = impact_vel_rel * (projectile_mass_kg * beta)
    dv_ms, domega_deg_s = apply_impulse_to_ship(ship, impulse_world, geom.local_pos)
    return {
        "dv_ms": dv_ms,
        "domega_deg_s": domega_deg_s,
        "local_pos": geom.local_pos,
        "local_out_dir": geom.local_out_dir,
        "geometry": geom,
    }


def _classify_vent_kind(
    hit_location: HitLocation,
    destroyed_modules: Optional[Sequence[Any]] = None,
    force_kind: Optional[str] = None,
) -> str:
    """Choose gas species from struck compartments / modules."""
    if force_kind in VENT_SPECS:
        return force_kind
    for mod in (destroyed_modules or ()):
        name = str(getattr(mod, "name", "") or "").lower()
        mtype = str(getattr(mod, "module_type", "") or "").lower()
        if any(k in name or k in mtype for k in ("propellant", "fuel", "tank", "engine", "drive")):
            return "fuel"
        if any(k in name or k in mtype for k in ("radiator", "coolant", "thermal", "heatsink", "heat_sink")):
            return "coolant"
    if hit_location == HitLocation.TAIL:
        return "fuel"
    return "atmo"


def open_breach_vent(
    ship: Any,
    hit_location: HitLocation,
    local_pos: Vector3D,
    local_out_dir: Vector3D,
    energy_gj: float,
    destroyed_modules: Optional[Sequence[Any]] = None,
    force_kind: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Open a physical escaping-gas vent on `ship` and register it in
    `ship.hull_vents`. Returns event metadata for replay/visualizer sync.
    """
    if getattr(ship, "is_destroyed", False) or energy_gj <= 0.1:
        return None

    kind = _classify_vent_kind(hit_location, destroyed_modules, force_kind)
    exhaust_vel_ms, base_tau_s = VENT_SPECS[kind]

    # Normalized breach severity (0.25..1.0) scales both gas mass and duration
    size = min(1.0, max(0.25, 0.25 + 0.75 * math.sqrt(min(energy_gj, 25.0) / 25.0)))
    tau_s = base_tau_s * (0.7 + 0.6 * size)

    # Scale gas mass realistically with ship dry mass (tons)
    dry_t = max(500.0, float(getattr(ship.kinematic_state, "dry_mass_kg", ship_mass_kg(ship))) / 1000.0)
    hull_scale = max(0.6, min(2.5, dry_t / 3000.0))

    if kind == "atmo":
        # One breached pressurized compartment (~500-1,800 m^3 at ~1 atm -> 0.6-2.0 t)
        mass_kg = (600.0 + 1400.0 * size) * hull_scale
    elif kind == "coolant":
        # Flashing thermal loop coolant (1.2-4.0 t)
        mass_kg = (1200.0 + 2800.0 * size) * hull_scale
    elif kind == "fuel":
        # Cryogenic propellant tank rupture: capped at 6% of remaining propellant (3-10 t)
        avail_prop = max(0.0, float(getattr(ship.kinematic_state, "propellant_kg", 0.0) or 0.0))
        if avail_prop < 500.0:
            # Dry tanks: fall back to residual atmosphere breach
            kind = "atmo"
            exhaust_vel_ms, base_tau_s = VENT_SPECS[kind]
            tau_s = base_tau_s * (0.7 + 0.6 * size)
            mass_kg = (500.0 + 1200.0 * size) * hull_scale
        else:
            mass_kg = min(avail_prop * 0.06, (3000.0 + 7000.0 * size) * hull_scale)
    else:  # 'fire' (magazine cook-off venting hot gas/propellant, 1.5-4.5 t)
        mass_kg = (1500.0 + 3000.0 * size) * hull_scale

    vent = HullVent(
        kind=kind,
        local_pos=local_pos,
        local_out_dir=local_out_dir.normalized(),
        mass_kg=mass_kg,
        exhaust_vel_ms=exhaust_vel_ms,
        tau_s=tau_s,
        size=size,
    )
    vents: List[HullVent] = ship.hull_vents
    if len(vents) >= MAX_ACTIVE_VENTS:
        # Evict oldest vent to stay O(1) bounded
        vents.pop(0)
    vents.append(vent)

    # Visualizer hull-local convention is (+X port = -right, +Y dorsal = +up, +Z nose = +fwd).
    length_m, _ = ship_dimensions_m(ship)
    axial_frac = max(-0.48, min(0.48, local_pos.x / max(length_m, 1.0)))
    return {
        "vent_kind": kind,
        "vent_tau_s": round(tau_s, 2),
        "vent_size": round(size, 3),
        "vent_mass_tons": round(mass_kg / 1000.0, 2),
        # Outward normal in visualizer hull frame: [port, dorsal, nose]
        "vent_local_dir": [
            round(-vent.local_out_dir.y, 4),
            round(vent.local_out_dir.z, 4),
            round(vent.local_out_dir.x, 4),
        ],
        "vent_axial": round(axial_frac, 4),
    }


def step_hull_vents(ship: Any, dt: float) -> None:
    """
    Advance all active hull vents on `ship` by `dt`, applying continuous
    exiting-gas reaction thrust and torque (and bleeding fuel mass on 'fuel'
    breaches).
    """
    vents: List[HullVent] = getattr(ship, "hull_vents", None)
    if not vents or dt <= 0.0 or getattr(ship, "is_destroyed", False):
        return

    still_active: List[HullVent] = []
    for vent in vents:
        t0 = vent.age_s
        t1 = t0 + dt
        vent.age_s = t1
        if t0 > 4.5 * vent.tau_s:
            continue
        frac = math.exp(-t0 / vent.tau_s) - math.exp(-t1 / vent.tau_s)
        dm = vent.mass_kg * frac
        if dm <= 1e-3:
            continue

        if vent.kind == "fuel":
            avail = float(getattr(ship.kinematic_state, "propellant_kg", 0.0) or 0.0)
            if avail <= 1e-3:
                continue
            dm = min(dm, avail)
            ship.kinematic_state.propellant_kg = avail - dm
            dry = float(getattr(ship.kinematic_state, "dry_mass_kg", 0.0) or 0.0)
            if dry > 0.0:
                ship.kinematic_state.mass_kg = dry + ship.kinematic_state.propellant_kg

        # Gas shoots out along +out_world -> reaction pushes ship along -out_world
        out_world = body_to_world(ship, vent.local_out_dir)
        impulse_world = out_world * (-dm * vent.exhaust_vel_ms)
        apply_impulse_to_ship(ship, impulse_world, vent.local_pos)

        if t1 <= 4.5 * vent.tau_s:
            still_active.append(vent)

    ship.hull_vents = still_active

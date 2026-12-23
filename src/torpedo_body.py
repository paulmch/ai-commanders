"""
The torpedo as a physical object: what it is built of, what a laser does to it,
and how it flies once something in it is broken.

Layout (Trident, 9.1 m long, 1.2 m across, 3600 kg; stations in metres forward
of the nozzle exit, the same proportions as the viewer's TorpedoModel.js):

    0.0 - 2.2   engine bay      motor, gimbal, aft thruster ring. Bare titanium.
    2.2 - 4.0   aft tank        \\ 2950 kg of metastable hydrogen slush (740 kg/m3),
    4.35 - 6.25 forward tank    / one feed system. White ceramic tile over an
                                aluminium-lithium pressure wall.
    6.25 - 9.1  guidance bay    forward thruster ring, electronics, seeker and the
                                250 kg tungsten rod on the axis. Silvered titanium
                                armour, pointed so that a beam from ahead grazes it.

Heat. A laser beam is an irradiance (W/m2) on the patch it is aimed at. Each lit
patch is a column of material per square metre: the reflective skin takes in a
few per cent until it is hot enough to fail, then the bare metal takes in half,
melts and is blown off. Heat leaks inward all the while. So a weak beam mostly
bounces off, several beams on one patch are worth more than the same beams
spread out, and a beam needs far longer from ahead than from the side.

What gives way:
  guidance   the armour burns through and the beam reaches the electronics, or
             the bay simply soaks up too much heat through its insulation. The
             round is blind, and motor and thrusters stay AS THEY WERE: shut, or
             stuck at the last setting, or opened by a dying valve driver.
  tank       the wall softens under pressure. A wide soft patch on a tank at
             pressure tears open and the fuel goes up; a small one, or a tank
             that has lost pressure, only leaks. A leak pushes the round, turns
             it, and starves motor and thrusters of pressure until they stop. A
             beam that keeps shining into the hole sets the fuel off.
  engine     bay burnt through: the motor is dead.

A round without guidance is a free rigid body (`fly`): stuck thrust, stuck
thrusters and the leak all push and turn it, until it spins itself apart. Then
only the front half with its rod flies on.

Rounds are solid to each other too (CombatSimulation._torpedo_collisions): two
that touch at speed wreck each other, and one whose fuel goes up showers its
neighbours with fragments (`struck`). That is why a ship fires its tubes one
after the other and their motors light one after the other (TUBE_STAGGER_S).

Not modelled: roll (the round holds its roll, so a turret keeps hitting the same
side), fragments against ships (spread over kilometres by the time they arrive),
and a round flying through the exhaust of the one ahead.

Everything here is deterministic except the faults themselves, which roll on the
generator the caller passes in (CombatSimulation._damage_rng). Constants marked
(balance) are tuned with scripts/torpedo_laser_lab.py; the rest are handbook values.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, NamedTuple, Optional, Tuple

try:
    from .physics import Vector3D
except ImportError:  # pragma: no cover - script-style imports
    from physics import Vector3D

STEFAN_BOLTZMANN = 5.670e-8
START_K = 290.0


# =============================================================================
# Materials
# =============================================================================

class Material(NamedTuple):
    name: str
    density: float      # kg/m3
    cp: float           # J/kg K, mean over the range it is heated through
    melt_k: float
    removal_j: float    # J/kg to melt it at melt_k and blow it off
    absorb: float       # share of 1 um light taken in by the bare surface
    emiss: float


TITANIUM = Material("Ti-6Al-4V", 4430.0, 620.0, 1900.0, 600_000.0, 0.50, 0.45)
AL_LI = Material("Al-Li 2195", 2700.0, 950.0, 870.0, 500_000.0, 0.30, 0.15)
CERAMIC = Material("white silica-zirconia tile", 2200.0, 1100.0, 2100.0, 3_000_000.0, 0.10, 0.80)

# Silver under a dielectric stack. New it would reflect 99.9 %; after a launch
# and its own exhaust, 88 %. It blisters off at MIRROR_FAIL_K. (balance)
MIRROR_ABSORB = 0.12
MIRROR_FAIL_K = 950.0
MIRROR_EMISS = 0.05


# =============================================================================
# Layout
# =============================================================================

LENGTH_M = 9.1
RADIUS_M = 0.6
FRONT, TAIL = "front", "tail"          # faces; the four sides are 0..3


class Section(NamedTuple):
    name: str
    aft_m: float
    fore_m: float
    skin: Material
    skin_m: float           # skin thickness (m)
    mirrored: bool

    @property
    def mid_m(self) -> float:
        return 0.5 * (self.aft_m + self.fore_m)


# Armour and tile thickness are (balance).
GUIDANCE = Section("guidance", 6.25, 9.1, TITANIUM, 0.0010, True)
FWD_TANK = Section("fwd_tank", 4.35, 6.25, CERAMIC, 0.0015, False)
AFT_TANK = Section("aft_tank", 2.2, 4.0, CERAMIC, 0.0015, False)
ENGINE = Section("engine", 0.0, 2.2, TITANIUM, 0.0020, False)
SECTIONS: Dict[str, Section] = {s.name: s for s in (GUIDANCE, FWD_TANK, AFT_TANK, ENGINE)}
TANKS = (FWD_TANK.name, AFT_TANK.name)

# A beam from dead ahead meets the pointed nose at a shallow angle: mean sine of
# the angle between beam and skin.
NOSE_SLANT = 0.45
MIN_INCIDENCE = 0.05            # flatter than this a beam only skims the skin

# --- guidance bay ---
INSULATION_W_M2K = 120.0        # skin to electronics
GUIDANCE_HEAT_J_K = 22_000.0    # 25 kg of electronics
GUIDANCE_LIMIT_K = 420.0
CAVITY_ABSORB = 0.9             # light that got in through a hole
# Behind a wrecked guidance bay sits the forward tank's front dome: Al-Li, black
# with soot by then. This much of a beam from ahead gets past the wreckage and
# the rod (8 cm thick) to it. (balance)
WRECK_PASS = 0.8
DOME_ABSORB = 0.4

# --- tanks ---
WALL_M = 0.003
TILE_BOND_W_M2K = 800.0         # tile to wall
WET_WALL_W_M2K = 600.0          # wall to the fuel behind it
FUEL_K = 60.0
TANK_CAPACITY_KG = 1475.0       # each; the forward one empties first
TANK_VOLUME_M3 = 4.2            # both
ULLAGE_MIN_M3 = 0.2             # gas space with full tanks
TANK_PRESSURE_PA = 600_000.0    # nominal; pressures below are shares of it
# Share of the heat reaching the fuel that ends up as pressure at once.
FUEL_FLASH_SHARE = 0.3
RELIEF_PER_S = 0.15             # the relief valve bleeds the excess off this fast
# The cold wall holds this many times the nominal pressure; hot, less and less.
WALL_MARGIN = 2.0
WALL_COLD_K = 400.0
WELD_SCATTER = 0.15             # each round's own wall is this much better or worse
# pressure x sqrt(patch radius / 0.5 m) above which a hole tears on. (balance)
TEAR_LIMIT = 0.8
# Less than this only vents. 10 kg still hold ~0.3 GJ, 75 kg of TNT.
MIN_BLAST_FUEL_KG = 10.0
# Beam energy into an open tank that sets the fuel off: metastable hydrogen only
# needs a hot spot. (balance)
COOK_OFF_J = 3_000_000.0

# --- leak ---
ORIFICE = 0.6
FLASH_PRESSURE = 0.30           # boiling fuel holds this much behind a hole
FLOW_C_M_S = 1600.0             # characteristic velocity of the cold gas
VENT_SPEED_M_S = 1800.0
# Boiling chills the fuel: pressure falls by e for every 1/this share boiled off.
CHILL = 12.0
# Pressure-fed motor and thrusters: full thrust at nominal, nothing below this.
FEED_STOP = 0.15

# --- blown-off skin pushes the round away from the turret ---
ABLATION_SPEED_M_S = 600.0

# --- faults when the guidance dies (balance) ---
STUCK_MAIN_CHANCE = 0.75        # a burning motor stays at its last setting
STUCK_RCS_CHANCE = 0.8          # ... and so does each firing thruster ring
STRAY_MAIN_CHANCE = 0.6         # a cold motor is opened by the dying driver
STRAY_RCS_CHANCE = 0.9          # ... or one thruster ring
STRAY_MAIN_S = (0.3, 4.0)
STRAY_RCS_S = (0.5, 6.0)
GIMBAL_FREEZE_RAD = math.radians(5.0)    # hard over; a steady burn is nearly straight

# --- rounds against each other ---
# A ship's next tube fires, and its next round lights up, this much later: 12 km
# apart at cruise speed.
TUBE_STAGGER_S = 1.0
WRECK_SPEED_M_S = 20.0          # two rounds touching faster than this break up
# 650 kg of wreckage in ~50 g pieces: a round at distance d is hit with
# probability 1 - exp(-(FRAGMENT_M / d)^2).
FRAGMENT_M = 90.0

# --- mass properties: (kg, station m) of the dry round, 650 kg ---
DRY_MASSES = ((140.0, 1.3), (60.0, 3.1), (60.0, 5.3), (140.0, 7.2), (250.0, 7.3))
GIMBAL_M = 1.25
RCS_RINGS_M = (1.9, 6.5)
FLY_SUBSTEP_S = 0.1
SPIN_SUBSTEP_RAD = 0.4
# Spinning this fast the joint between the tanks lets go: the front half then pulls
# on it with ~65 t.
BREAK_SPIN_RAD_S = 25.0
HEAT_SUBSTEP_S = 0.1
FILM_KG_M2 = 0.05               # a skin thinner than this (~15 um) is gone
COLD_K = 340.0                  # a round no warmer than this is left alone
SHOW_K = 350.0                  # the replay draws patches from here up


# =============================================================================
# State
# =============================================================================

@dataclass
class Patch:
    """One heated spot on the skin, per square metre."""
    skin_kg: float                      # skin left (kg/m2)
    skin_k: float = START_K
    wall_k: float = START_K             # tanks: the pressure wall behind the tile
    mirror: bool = False
    holed: bool = False
    radius_m: float = 0.0               # of the hot spot
    flux: float = 0.0                   # this tick's irradiance on the skin (W/m2)
    _flux_r: float = 0.0


@dataclass
class Leak:
    section: str
    side: Any                           # 0..3 or FRONT
    area_m2: float


@dataclass
class Stuck:
    """Motor and thrusters of a round nobody commands any more."""
    throttle: float = 0.0
    gimbal: Tuple[float, float] = (0.0, 0.0)          # body x, y (rad)
    main_s: float = 0.0                               # time left
    rcs: List[Tuple[float, Tuple[float, float], float]] = field(default_factory=list)
    rcs_s: float = 0.0                                # (station, body x/y, level)


class Aim(NamedTuple):
    patch: Tuple[str, Any]
    incidence: float
    fluence: float          # incident J/m2 of beam still needed there


class TorpedoBody:
    """Temperatures, damage and attitude of one round. Costs nothing until a
    beam touches it: patches are created when first lit."""

    def __init__(self, weld: float = 1.0) -> None:
        self.weld = weld
        self.patches: Dict[Tuple[str, Any], Patch] = {}
        self.guidance_k = START_K
        self.pressure = 1.0
        self.flash = FLASH_PRESSURE
        self.leaks: List[Leak] = []
        self.cook_off_j = 0.0
        self.guidance_dead = False
        self.motor_dead = False
        self.cause: Optional[str] = None        # why the guidance died
        self.stuck = Stuck()
        self.nose: Optional[Vector3D] = None
        self.up: Vector3D = Vector3D(0.0, 0.0, 1.0)
        self.omega: Vector3D = Vector3D(0.0, 0.0, 0.0)
        self.broken = False                     # torn in two by its own spin
        self.lit = False

    # ------------------------------------------------------------------ frame

    def point(self, nose: Vector3D) -> None:
        """Turn the body so that its nose points along `nose`, without rolling."""
        self.nose = nose
        up = self.up - nose * self.up.dot(nose)
        if up.magnitude < 1e-3:
            up = Vector3D(0.0, 1.0, 0.0) - nose * nose.y
            if up.magnitude < 1e-3:
                up = Vector3D(1.0, 0.0, 0.0) - nose * nose.x
        self.up = up.normalized()

    def side_normal(self, side: int) -> Vector3D:
        """World normal of side 0..3: up, port of up, down, ..."""
        if side == 0:
            return self.up
        if side == 2:
            return -self.up
        across = self.nose.cross(self.up)
        return across if side == 1 else -across

    def _seen(self, to_turret: Vector3D) -> Tuple[float, float, int]:
        """(cosine off the nose, sine, side facing the turret)."""
        ahead = max(-1.0, min(1.0, to_turret.dot(self.nose)))
        up = to_turret.dot(self.up)
        across = to_turret.dot(self.nose.cross(self.up))
        if abs(up) >= abs(across):
            side = 0 if up >= 0.0 else 2
        else:
            side = 1 if across >= 0.0 else 3
        return ahead, math.sqrt(max(0.0, 1.0 - ahead * ahead)), side

    # -------------------------------------------------------------------- aim

    def aims(self, beams: List[Tuple[Any, Vector3D, float]], fuel_kg: float) -> Dict[Any, Aim]:
        """Where each ship should hold its beams: (ship, direction to it, the
        irradiance all its turrets make there). Beams only add up on the same
        patch, so everybody goes for the one that gives way first under all of
        them together; a ship that cannot see it takes the best it can."""
        seen = [(who, e) + self._seen(to_turret) for who, to_turret, e in beams]
        lit: Dict[Tuple[str, Any], Dict[Any, Tuple[float, float]]] = {}
        for who, e, ahead, sine, side in seen:
            nose = ahead * NOSE_SLANT
            if nose > MIN_INCIDENCE and (not self.guidance_dead or fuel_kg > 0.0):
                lit.setdefault((GUIDANCE.name, FRONT), {})[who] = (nose, e)
            if sine > MIN_INCIDENCE:
                if not self.guidance_dead:
                    lit.setdefault((GUIDANCE.name, side), {})[who] = (sine, e)
                if fuel_kg > 0.0:
                    for name in TANKS:
                        lit.setdefault((name, side), {})[who] = (sine, e)

        def rank(patch: Tuple[str, Any], by: List[Any]) -> Tuple[float, float]:
            flux = add_up(lit[patch][who][0] * lit[patch][who][1] for who in by)
            seconds = self._seconds_left(*patch, flux, fuel_kg)
            return seconds, (flux * seconds if seconds < math.inf else self.fluence_left(*patch))

        ranked = {patch: rank(patch, list(by)) for patch, by in lit.items()}
        order = sorted(ranked, key=lambda patch: ranked[patch])
        out: Dict[Any, Aim] = {}
        for who, e, ahead, sine, side in seen:
            mine = [patch for patch in order if who in lit[patch]]
            if not mine:
                out[who] = Aim((ENGINE.name, side) if sine > ahead else (GUIDANCE.name, FRONT),
                               max(sine, 0.02), math.inf)
                continue
            patch = mine[0]
            need = ranked[patch][1]
            if order and patch != order[0]:
                patch = min(mine, key=lambda q: rank(q, [who]))
                need = rank(patch, [who])[1]
            incidence = lit[patch][who][0]
            out[who] = Aim(patch, incidence, need / incidence)
        return out

    def _seconds_left(self, section: str, face: Any, flux: float, fuel_kg: float) -> float:
        """Time until this patch gives way under a steady flux (W/m2 on the skin),
        with what it loses meanwhile; infinite if it never gets hot enough."""
        spec, p = SECTIONS[section], self.patches.get((section, face))
        if flux <= 0.0:
            return math.inf
        if section in TANKS:
            if p and p.holed:
                return max(0.0, COOK_OFF_J - self.cook_off_j) / (_disc(p.radius_m) * flux)
            soft = self._soft_k()
            wall_k, skin_k = (p.wall_k, p.skin_k) if p else (START_K, START_K)
            skin_kg = p.skin_kg if p else spec.skin.density * spec.skin_m
            mean = 0.5 * (soft + wall_k)
            wall_j = AL_LI.density * WALL_M * AL_LI.cp * max(0.0, soft - wall_k)
            cooled = WET_WALL_W_M2K * (soft - FUEL_K) * self.wetness(section, fuel_kg)
            if skin_kg <= 0.0:
                net = flux * AL_LI.absorb - cooled
                return wall_j / net if net > 0.0 else math.inf
            # Steady tile temperature: taken in = radiated + passed to the wall.
            taken, hot = flux * CERAMIC.absorb, CERAMIC.emiss * STEFAN_BOLTZMANN
            t = min(CERAMIC.melt_k, mean + taken / TILE_BOND_W_M2K)
            for _ in range(3):
                t -= ((hot * t ** 4 + TILE_BOND_W_M2K * (t - mean) - taken)
                      / (4.0 * hot * t ** 3 + TILE_BOND_W_M2K))
            t = min(CERAMIC.melt_k, t)
            net = TILE_BOND_W_M2K * (t - mean) - cooled
            if net <= 0.0:
                return math.inf
            return wall_j / net + skin_kg * CERAMIC.cp * max(0.0, t - skin_k) / taken
        mat, seconds = spec.skin, 0.0
        if not (p and p.holed):
            skin_k, skin_kg = (p.skin_k, p.skin_kg) if p else (START_K, mat.density * spec.skin_m)
            if p.mirror if p else spec.mirrored:
                net = flux * MIRROR_ABSORB - INSULATION_W_M2K * 0.5 * (MIRROR_FAIL_K - START_K)
                if net <= 0.0:
                    return math.inf
                seconds += skin_kg * mat.cp * max(0.0, MIRROR_FAIL_K - skin_k) / net
                skin_k = max(skin_k, MIRROR_FAIL_K)
            loss = (mat.emiss * STEFAN_BOLTZMANN * mat.melt_k ** 4
                    + INSULATION_W_M2K * (mat.melt_k - START_K))
            net = flux * mat.absorb - loss
            if net <= 0.0:
                return math.inf
            seconds += skin_kg * (mat.cp * (mat.melt_k - skin_k) + mat.removal_j) / net
        if section == GUIDANCE.name:
            seconds += self._behind(face) / flux
        return seconds

    def fluence_left(self, section: str, face: Any) -> float:
        """Light (J/m2 square on the skin) that still has to fall on this patch
        until something behind it gives way. Leaves out what the patch loses
        meanwhile, so a weak beam needs more."""
        spec = SECTIONS[section]
        p = self.patches.get((section, face))
        skin_kg = p.skin_kg if p else spec.skin.density * spec.skin_m
        skin_k = p.skin_k if p else START_K
        if section in TANKS:
            wall_k = p.wall_k if p else START_K
            if p and p.holed:
                return max(0.0, COOK_OFF_J - self.cook_off_j) / _disc(p.radius_m)
            wall_j = AL_LI.density * WALL_M * AL_LI.cp * max(0.0, self._soft_k() - wall_k)
            skin_j = skin_kg * spec.skin.cp * max(0.0, self._soft_k() - skin_k)
            return (wall_j + skin_j) / spec.skin.absorb
        need = 0.0
        if not (p and p.holed):
            mat = spec.skin
            if p.mirror if p else spec.mirrored:
                need += skin_kg * mat.cp * max(0.0, MIRROR_FAIL_K - skin_k) / MIRROR_ABSORB
                skin_k = max(skin_k, MIRROR_FAIL_K)
            need += skin_kg * (mat.cp * (mat.melt_k - skin_k) + mat.removal_j) / mat.absorb
        return need + (self._behind(face) if section == GUIDANCE.name else 0.0)

    def _behind(self, face: Any) -> float:
        """Light that has to get in through the open guidance bay: to cook the
        electronics, then to burn through the tank dome behind the wreck."""
        if not self.guidance_dead:
            return (GUIDANCE_HEAT_J_K * max(0.0, GUIDANCE_LIMIT_K - self.guidance_k)
                    / (CAVITY_ABSORB * _disc(RADIUS_M)))
        if face != FRONT:
            return math.inf
        dome = self.patches.get((FWD_TANK.name, FRONT))
        return (AL_LI.density * WALL_M * AL_LI.cp
                * max(0.0, self._soft_k() - (dome.wall_k if dome else START_K))
                / (DOME_ABSORB * WRECK_PASS))

    def damage_fraction(self) -> float:
        """0 untouched .. 1 blind: how far the beams have got with the guidance."""
        if self.guidance_dead:
            return 1.0
        if not self.patches:
            return 0.0
        fresh = TorpedoBody().fluence_left(GUIDANCE.name, FRONT)
        done = [1.0 - self.fluence_left(*key) / fresh
                for key in self.patches if key[0] == GUIDANCE.name]
        soak = (self.guidance_k - START_K) / (GUIDANCE_LIMIT_K - START_K)
        return max(0.0, min(1.0, max(done + [soak])))

    # ------------------------------------------------------------------- heat

    def light(self, to_turret: Vector3D, aim: Aim, irradiance: float, spot_radius_m: float) -> float:
        """Shine one beam on the round for this tick. Returns the power (W) it
        takes in now, for the books. Sections beside the aim point get what of
        the spot falls on them."""
        self.lit = True
        _, sine, side = self._seen(to_turret)
        name, face = aim.patch
        r = min(spot_radius_m, RADIUS_M)
        absorbed = self._shine(name, face, irradiance * aim.incidence, r)
        if sine > 0.05:
            at = SECTIONS[name].mid_m
            for other in SECTIONS.values():
                if other.name == name and face == side:
                    continue
                half = 0.5 * (other.fore_m - other.aft_m) * sine
                gap = abs(other.mid_m - at) * sine - half
                share = min(1.0, (spot_radius_m - gap) / (2.0 * half))
                if share > 0.0:
                    absorbed += self._shine(other.name, side, irradiance * sine * share, r)
        return absorbed

    def _patch(self, section: str, face: Any) -> Patch:
        p = self.patches.get((section, face))
        if p is None:
            spec = SECTIONS[section]
            bare_dome = section in TANKS and face == FRONT
            p = self.patches[(section, face)] = Patch(
                skin_kg=0.0 if bare_dome else spec.skin.density * spec.skin_m,
                mirror=spec.mirrored)
        return p

    def _shine(self, section: str, face: Any, flux: float, radius_m: float) -> float:
        p = self._patch(section, face)
        p.flux += flux
        p._flux_r += flux * radius_m
        skin = SECTIONS[section].skin
        absorb = CAVITY_ABSORB if p.holed else MIRROR_ABSORB if p.mirror else skin.absorb
        return flux * absorb * _disc(radius_m)

    def heat(self, dt: float, torp: Any, rng: Any) -> List[Dict[str, Any]]:
        """Run the heat of this tick's beams (and what is still glowing) through
        the round. Returns what gave way, in order."""
        lit, self.lit = self.lit, False
        out: List[Dict[str, Any]] = []
        if not self.patches or (not lit and self.pressure <= 1.001 and max(
                max(p.skin_k, p.wall_k) for p in self.patches.values()) < COLD_K):
            return out
        # Flux-weighted size of the spot on each patch.
        for p in self.patches.values():
            if p.flux > 0.0:
                p.radius_m = p._flux_r / p.flux
        steps = max(1, math.ceil(dt / HEAT_SUBSTEP_S - 1e-9))
        h = dt / steps
        for _ in range(steps):
            for key in list(self.patches):
                if key[0] in TANKS:
                    self._heat_tank(key, h, torp, out)
                else:
                    self._heat_metal(key, h, torp, rng, out)
                if out and out[-1]["what"] == "explosion":
                    return out
            if self.pressure > 1.0 and not self.leaks:
                self.pressure -= (self.pressure - 1.0) * RELIEF_PER_S * h
        for p in self.patches.values():
            p.flux = p._flux_r = 0.0
        return out

    def _heat_metal(self, key: Tuple[str, Any], h: float, torp: Any, rng: Any,
                    out: List[Dict[str, Any]]) -> None:
        """Titanium skin over the guidance bay or the engine."""
        section, face = key
        p, mat = self.patches[key], SECTIONS[section].skin
        area = _disc(p.radius_m)
        inward = 0.0
        if not p.holed:
            emiss = MIRROR_EMISS if p.mirror else mat.emiss
            k = INSULATION_W_M2K if section == GUIDANCE.name else 0.0
            leak = k * (p.skin_k - self.guidance_k)
            inward = leak * area * h
            p.skin_k = _warm(p.skin_k, p.flux * (MIRROR_ABSORB if p.mirror else mat.absorb) - leak,
                             p.skin_kg * mat.cp, emiss, k, h)
            if p.mirror and p.skin_k >= MIRROR_FAIL_K:
                p.mirror = False
            if p.skin_k > mat.melt_k:
                gone = min(p.skin_kg, (p.skin_k - mat.melt_k) * p.skin_kg * mat.cp / mat.removal_j)
                p.skin_k = mat.melt_k
                p.skin_kg -= gone
                self._recoil(torp, key, gone * area)
                if p.skin_kg <= FILM_KG_M2:
                    p.holed = True
                    out.append({"what": "hole", "section": section, "side": face,
                                "radius_m": p.radius_m})
        elif p.flux > 0.0:
            inward = p.flux * area * CAVITY_ABSORB * h
        else:
            # The rim, as thick as the skin was, glows itself cold.
            p.skin_k = _warm(p.skin_k, 0.0, mat.density * SECTIONS[section].skin_m * mat.cp,
                             mat.emiss, 0.0, h)
        if section == ENGINE.name:
            if p.holed and not self.motor_dead:
                self.motor_dead = True
                self._set_feed(torp)
                out.append({"what": "motor"})
            return
        if not self.guidance_dead:
            self.guidance_k += inward / GUIDANCE_HEAT_J_K
            if self.guidance_k >= GUIDANCE_LIMIT_K:
                burnt = any(q.holed for k, q in self.patches.items() if k[0] == GUIDANCE.name)
                out.append(self.lose_guidance(torp, rng, "burn_through" if burnt else "overheat"))
        elif p.holed and face == FRONT and p.flux > 0.0 and torp.propellant_kg > 0.0:
            # Nothing left in there to stop it: the beam goes on to the tank.
            dome = self._patch(FWD_TANK.name, FRONT)
            dome.flux, dome.radius_m = p.flux * WRECK_PASS, p.radius_m

    def _heat_tank(self, key: Tuple[str, Any], h: float, torp: Any, out: List[Dict[str, Any]]) -> None:
        """Ceramic tile over the pressure wall, fuel behind it."""
        section, face = key
        p = self.patches[key]
        area = _disc(p.radius_m)
        fuel = torp.propellant_kg
        wall_kg = AL_LI.density * WALL_M
        if p.holed:
            if p.flux > 0.0 and fuel > MIN_BLAST_FUEL_KG:
                self.cook_off_j += p.flux * area * h
                if self.cook_off_j >= COOK_OFF_J * self.weld:
                    out.append({"what": "explosion", "section": section, "side": face, "fuel_kg": fuel})
            elif p.flux <= 0.0:
                p.skin_k = _warm(p.skin_k, 0.0, CERAMIC.density * SECTIONS[section].skin_m * CERAMIC.cp,
                                 CERAMIC.emiss, 0.0, h)
                p.wall_k = _warm(p.wall_k, 0.0, wall_kg * AL_LI.cp, AL_LI.emiss, 0.0, h)
            return
        if p.skin_kg > 0.0:
            mat = CERAMIC
            inward = TILE_BOND_W_M2K * (p.skin_k - p.wall_k)
            p.skin_k = _warm(p.skin_k, p.flux * mat.absorb - inward, p.skin_kg * mat.cp,
                             mat.emiss, TILE_BOND_W_M2K, h)
            if p.skin_k > mat.melt_k:
                gone = min(p.skin_kg, (p.skin_k - mat.melt_k) * p.skin_kg * mat.cp / mat.removal_j)
                p.skin_k = mat.melt_k
                p.skin_kg = p.skin_kg - gone if p.skin_kg - gone > FILM_KG_M2 else 0.0
                self._recoil(torp, key, gone * area)
        else:
            inward = p.flux * (DOME_ABSORB if face == FRONT else AL_LI.absorb) - AL_LI.emiss * STEFAN_BOLTZMANN * p.wall_k ** 4
        cooled = WET_WALL_W_M2K * (p.wall_k - FUEL_K) * self.wetness(section, fuel) if p.wall_k > START_K else 0.0
        p.wall_k += (inward - cooled) * h / (wall_kg * AL_LI.cp)
        if cooled > 0.0 and not self.leaks:
            ullage = max(ULLAGE_MIN_M3, TANK_VOLUME_M3 * (1.0 - fuel / (2.0 * TANK_CAPACITY_KG)))
            self.pressure += 0.4 * FUEL_FLASH_SHARE * cooled * area * h / (ullage * TANK_PRESSURE_PA)
        if self.pressure <= 0.0 and fuel <= 0.0 and p.wall_k < AL_LI.melt_k:
            return
        if p.wall_k >= self._soft_k():
            p.holed = True
            tears = self.pressure * math.sqrt(p.radius_m / 0.5) >= TEAR_LIMIT * self.weld
            if tears and fuel > MIN_BLAST_FUEL_KG:
                out.append({"what": "explosion", "section": section, "side": face, "fuel_kg": fuel})
            elif fuel > 0.0:
                self.leaks.append(Leak(section, face, _disc(0.5 * p.radius_m)))
                out.append({"what": "leak", "section": section, "side": face,
                            "radius_m": 0.5 * p.radius_m, "pressure": self.pressure})

    def _soft_k(self) -> float:
        """Wall temperature at which the tank wall gives way at this pressure."""
        strength = min(1.0, self.pressure / (WALL_MARGIN * self.weld))
        return AL_LI.melt_k - strength * (AL_LI.melt_k - WALL_COLD_K)

    @staticmethod
    def wetness(section: str, fuel_kg: float) -> float:
        """Share of this tank's wall with fuel behind it. The forward tank
        feeds the aft one, so it runs dry first."""
        if section == AFT_TANK.name:
            return min(1.0, fuel_kg / TANK_CAPACITY_KG)
        return max(0.0, fuel_kg / TANK_CAPACITY_KG - 1.0)

    def _recoil(self, torp: Any, key: Tuple[str, Any], blown_kg: float) -> None:
        if blown_kg > 0.0 and self.nose is not None:
            away = -self.nose if key[1] == FRONT else -self.side_normal(key[1])
            torp.velocity = torp.velocity + away * (ABLATION_SPEED_M_S * blown_kg / torp.current_mass_kg)

    def glow(self) -> List[List[Any]]:
        """Hot or damaged patches for the replay: [section, side, skin temperature
        (K), state, spot radius (m)]; state 0 skin whole, 1 its mirror or tile is
        gone, 2 burnt through."""
        out = []
        for (section, face), p in self.patches.items():
            bare = p.holed or (not p.mirror if SECTIONS[section].mirrored else p.skin_kg <= 0.0)
            kelvin = p.wall_k if section in TANKS and p.skin_kg <= 0.0 else p.skin_k
            if kelvin >= SHOW_K or bare:
                out.append([section, face, round(kelvin), 2 if p.holed else int(bare),
                            round(p.radius_m, 2)])
        return out

    # ----------------------------------------------------------------- faults

    def lose_guidance(self, torp: Any, rng: Any, cause: str) -> Dict[str, Any]:
        """The electronics are gone. What the motor and the thrusters were doing
        they may go on doing; what was shut may be opened by the dying drivers."""
        self.guidance_dead, self.cause = True, cause
        s = self.stuck = Stuck()
        fuelled = torp.propellant_kg > 0.0 and self.pressure > FEED_STOP
        burning = torp.last_main_throttle > 0.0
        # Always the same number of draws, whatever happens.
        r = [rng.random() for _ in range(10)]
        if fuelled and not self.motor_dead:
            if burning and r[0] < STUCK_MAIN_CHANCE:
                s.throttle, s.main_s = torp.last_main_throttle, math.inf
            elif not burning and r[0] < STRAY_MAIN_CHANCE:
                s.throttle = 0.3 + 0.7 * r[1]
                s.main_s = STRAY_MAIN_S[0] + (STRAY_MAIN_S[1] - STRAY_MAIN_S[0]) * r[2]
            if s.throttle > 0.0:
                off, around = GIMBAL_FREEZE_RAD * r[3] ** 2, 2.0 * math.pi * r[4]
                s.gimbal = (off * math.cos(around), off * math.sin(around))
        if fuelled:
            push = torp.last_rcs_thrust
            level = push.magnitude
            if level > 1e-6 and self.nose is not None:
                across = self.nose.cross(self.up)
                bx, by = push.dot(self.up) / level, push.dot(across) / level
                for station, roll in zip(RCS_RINGS_M, r[5:7]):
                    if roll < STUCK_RCS_CHANCE:
                        s.rcs.append((station, (bx, by), 0.5 * level))
                s.rcs_s = math.inf
            elif r[5] < STRAY_RCS_CHANCE:
                around = 2.0 * math.pi * r[6]
                s.rcs.append((RCS_RINGS_M[int(r[7] * 2.0)], (math.cos(around), math.sin(around)), 0.5))
                s.rcs_s = STRAY_RCS_S[0] + (STRAY_RCS_S[1] - STRAY_RCS_S[0]) * r[8]
        return {"what": "guidance", "cause": cause,
                "stuck_main": round(s.throttle, 2), "stuck_rcs": len(s.rcs)}

    def struck(self, torp: Any, rng: Any) -> List[Dict[str, Any]]:
        """Hit by a fragment somewhere along its length."""
        at, side, bad = LENGTH_M * rng.random(), int(4.0 * rng.random()), rng.random()
        section = next((s for s in SECTIONS.values() if s.aft_m <= at < s.fore_m), AFT_TANK).name
        fuel = torp.propellant_kg
        if section == GUIDANCE.name:
            return [] if self.guidance_dead else [self.lose_guidance(torp, rng, "fragments")]
        if section == ENGINE.name:
            self.motor_dead = True
            self._set_feed(torp)
            return [{"what": "motor"}]
        if fuel > MIN_BLAST_FUEL_KG and bad < 0.5 * self.pressure:
            return [{"what": "explosion", "section": section, "side": side, "fuel_kg": fuel}]
        if fuel <= 0.0:
            return []
        self.leaks.append(Leak(section, side, _disc(0.1)))
        return [{"what": "leak", "section": section, "side": side, "radius_m": 0.1,
                 "pressure": self.pressure}]

    def reach(self, toward: Vector3D) -> float:
        """How far the body sticks out from its middle in a unit direction (m)."""
        return RADIUS_M + 0.5 * LENGTH_M * abs(self.nose.dot(toward))

    def _set_feed(self, torp: Any) -> None:
        feed = max(0.0, min(1.0, (self.pressure - FEED_STOP) / (1.0 - FEED_STOP)))
        torp.rcs_feed = feed
        torp.main_feed = 0.0 if self.motor_dead else feed

    # ----------------------------------------------------------------- flight

    @property
    def loose(self) -> bool:
        """Something still pushes or turns the round."""
        return bool(self.leaks) or self.stuck.throttle > 0.0 or bool(self.stuck.rcs)

    def push_m_s2(self, torp: Any) -> float:
        """Acceleration that motor, thrusters and leaks still give the round."""
        force = (torp.specs.thrust_n * self.stuck.throttle * torp.main_feed
                 + add_up(level for _, _, level in self.stuck.rcs)
                 * torp.specs.rcs_thrust_n * torp.rcs_feed)
        for leak in self.leaks:
            force += (ORIFICE * leak.area_m2 * self.pressure * TANK_PRESSURE_PA
                      / FLOW_C_M_S * VENT_SPEED_M_S)
        return force / torp.current_mass_kg

    def balance(self, fuel_kg: float) -> Tuple[float, float]:
        """(centre of mass station m, transverse moment of inertia kg m2)."""
        aft = min(fuel_kg, TANK_CAPACITY_KG)
        parts = DRY_MASSES + ((aft, AFT_TANK.mid_m), (fuel_kg - aft, FWD_TANK.mid_m))
        mass = add_up(m for m, _ in parts)
        com = add_up(m * x for m, x in parts) / mass
        return com, add_up(m * ((x - com) ** 2 + 0.3) for m, x in parts)

    def _leak_step(self, h: float, torp: Any) -> List[Tuple[Vector3D, float]]:
        """Pressure and fuel lost in h seconds; the push (N, world) at its station."""
        forces = []
        fuel = torp.propellant_kg
        area = add_up(leak.area_m2 for leak in self.leaks)
        if fuel <= 0.0 or self.flash < 0.005:
            self.pressure = 0.0
            self.leaks.clear()
            self._set_feed(torp)
            return forces
        # The gas cushion is gone in well under a second; then boiling fuel holds
        # what pressure there is, and chills itself.
        ullage = max(ULLAGE_MIN_M3, TANK_VOLUME_M3 * (1.0 - fuel / (2.0 * TANK_CAPACITY_KG)))
        rate = ORIFICE * area * 1000.0 / ullage
        self.pressure = self.flash + (self.pressure - self.flash) * math.exp(-rate * h)
        lost = 0.0
        for leak in self.leaks:
            flow = ORIFICE * leak.area_m2 * self.pressure * TANK_PRESSURE_PA / FLOW_C_M_S
            lost += flow * h
            if leak.side == FRONT:
                forces.append((-self.nose * (flow * VENT_SPEED_M_S), SECTIONS[leak.section].mid_m))
            else:
                forces.append((-self.side_normal(leak.side) * (flow * VENT_SPEED_M_S),
                               SECTIONS[leak.section].mid_m))
        self.flash *= math.exp(-CHILL * lost / fuel)
        torp.lose_propellant(min(lost, fuel))
        self._set_feed(torp)
        return forces

    def leak_under_guidance(self, dt: float, torp: Any, rng: Any) -> List[Dict[str, Any]]:
        """A round that still sees flies on with a leak: it is pushed aside,
        loses thrust with the pressure, and loses control once its thrusters
        can no longer hold it straight against the jet."""
        steps = max(1, math.ceil(dt / FLY_SUBSTEP_S - 1e-9))
        h = dt / steps
        for _ in range(steps):
            forces = self._leak_step(h, torp)
            if not forces:
                break
            com, _ = self.balance(torp.propellant_kg)
            turning = Vector3D(0.0, 0.0, 0.0)
            for force, station in forces:
                torp.velocity = torp.velocity + force * (h / torp.current_mass_kg)
                turning = turning + force * (station - com)
            hold = 0.5 * torp.specs.rcs_thrust_n * torp.rcs_feed * (RCS_RINGS_M[1] - RCS_RINGS_M[0])
            if turning.magnitude > hold:
                return [self.lose_guidance(torp, rng, "tumbling")]
        return []

    def fly(self, dt: float, torp: Any) -> List[Dict[str, Any]]:
        """Move a round without guidance: position, velocity, attitude, fuel.
        Returns what gave way."""
        s = self.stuck
        if self.nose is None or not self.loose:
            self._turn(dt)
            torp.position = torp.position + torp.velocity * dt
            return []
        out: List[Dict[str, Any]] = []
        exhaust = torp.specs.exhaust_velocity_kps * 1000.0
        main_sum = 0.0
        rcs_sum = Vector3D(0.0, 0.0, 0.0)
        left = dt
        while left > 1e-9:
            h = min(left, FLY_SUBSTEP_S, SPIN_SUBSTEP_RAD / max(self.omega.magnitude, 1e-6))
            left -= h
            forces = self._leak_step(h, torp) if self.leaks else []
            across = self.nose.cross(self.up)
            burnt = 0.0
            if s.throttle > 0.0:
                thrust = torp.specs.thrust_n * s.throttle * torp.main_feed
                if s.main_s <= 0.0 or thrust <= 0.0 or torp.propellant_kg <= 0.0:
                    s.throttle = 0.0
                else:
                    gx, gy = s.gimbal
                    push = (self.nose + self.up * gx + across * gy).normalized()
                    forces.append((push * thrust, GIMBAL_M))
                    burnt += thrust / exhaust * h
                    main_sum += s.throttle * torp.main_feed * h / dt
                    s.main_s -= h
            if s.rcs:
                if s.rcs_s <= 0.0 or torp.rcs_feed <= 0.0 or torp.propellant_kg <= 0.0:
                    s.rcs.clear()
                for station, (bx, by), level in s.rcs:
                    thrust = torp.specs.rcs_thrust_n * level * torp.rcs_feed
                    push = self.up * bx + across * by
                    forces.append((push * thrust, station))
                    burnt += thrust / exhaust * h
                    rcs_sum = rcs_sum + push * (level * torp.rcs_feed * h / dt)
                s.rcs_s -= h
            com, inertia = self.balance(torp.propellant_kg)
            for force, station in forces:
                torp.velocity = torp.velocity + force * (h / torp.current_mass_kg)
                self.omega = self.omega + self.nose.cross(force) * ((station - com) * h / inertia)
            if burnt > 0.0:
                torp.lose_propellant(min(burnt, torp.propellant_kg))
            self._turn(h)
            torp.position = torp.position + torp.velocity * h
            if self.omega.magnitude > BREAK_SPIN_RAD_S and not self.broken:
                out.append(self._break_up(torp, com))
                s = self.stuck
        # Telemetry for the replay
        if main_sum > 0.0:
            torp.last_main_throttle, torp.last_main_direction = main_sum, self.nose
        torp.last_rcs_thrust = rcs_sum
        return out

    def _break_up(self, torp: Any, com: float) -> Dict[str, Any]:
        """Spun apart at the joint between the tanks. The fuel is gone; what
        still counts is the front half with the tungsten rod in it, let go with
        the speed it was whirling at."""
        spin = self.omega
        torp.velocity = torp.velocity + spin.cross(self.nose) * (GUIDANCE.mid_m - com)
        torp.lose_propellant(torp.propellant_kg)
        self.broken, self.stuck, self.pressure = True, Stuck(), 0.0
        self.leaks.clear()
        self._set_feed(torp)
        return {"what": "breakup", "spin": spin.magnitude}

    def _turn(self, h: float) -> None:
        rate = self.omega.magnitude
        if rate < 1e-6 or self.nose is None:
            return
        axis, angle = self.omega / rate, rate * h
        c, s = math.cos(angle), math.sin(angle)

        def turned(v: Vector3D) -> Vector3D:
            return v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
        self.nose = turned(self.nose).normalized()
        up = turned(self.up)
        self.up = (up - self.nose * up.dot(self.nose)).normalized()


def _warm(k: float, net_w_m2: float, heat_j_m2k: float, emiss: float, conduct: float,
          h: float) -> float:
    """Temperature of a skin after h seconds of net_w_m2 less what it radiates.
    Linearised implicit step: stable however thin the skin has become."""
    glow = emiss * STEFAN_BOLTZMANN * k ** 3
    return k + (net_w_m2 - glow * k) * h / (heat_j_m2k + (4.0 * glow + conduct) * h)


def _disc(radius_m: float) -> float:
    return math.pi * radius_m * radius_m


def add_up(values: Iterable[float]) -> float:
    """sum() without its error compensation, which only Python 3.12 and later
    have: a seeded battle must not depend on the version."""
    total = 0.0
    for value in values:
        total += value
    return total


def guidance_fluence(from_ahead: bool = True) -> float:
    """Light (J/m2 across the beam) that blinds an untouched round."""
    fresh = TorpedoBody()
    if from_ahead:
        return fresh.fluence_left(GUIDANCE.name, FRONT) / NOSE_SLANT
    return fresh.fluence_left(GUIDANCE.name, 0)

"""Unit and integration tests for physical impact momentum and escaping-gas hull vents."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from src import impact_physics
from src.combat import HitLocation
from src.modules import Module, ModuleType, ModulePosition
from src.physics import Vector3D
from src.projectile import KineticProjectile
from src.sim_types import ProjectileInFlight, TorpedoInFlight
from src.torpedo import GuidanceMode, Torpedo, TorpedoSpecs
from src.simulation import (
    CombatSimulation,
    SimulationEventType,
    create_ship_from_fleet_data,
)
from src import battle_damage


FLEET_DATA = json.loads(
    (Path(__file__).resolve().parent.parent / "data" / "fleet_ships.json").read_text()
)


def _make_ship(ship_id: str, ship_type: str = "destroyer", faction: str = "alpha",
               pos=Vector3D.zero(), vel=Vector3D.zero(),
               fwd=Vector3D(1.0, 0.0, 0.0), up=Vector3D(0.0, 0.0, 1.0)):
    ship = create_ship_from_fleet_data(
        ship_id=ship_id,
        ship_type=ship_type,
        faction=faction,
        fleet_data=FLEET_DATA,
        position=pos,
        velocity=vel,
        forward=fwd,
    )
    ship.kinematic_state.up = up
    return ship


def test_linear_momentum_conservation_stopped_vs_penetrated():
    """Stopped impact uses beta=1.8 (ejecta blowback); penetrated uses beta=1.25."""
    s_stop = _make_ship("s1", "destroyer")
    s_pen = _make_ship("s2", "destroyer")
    v_rel = Vector3D(-15000.0, 0.0, 0.0)  # 15 km/s head-on torpedo
    mass_proj = 250.0

    info_stop = impact_physics.apply_impact_momentum(
        s_stop, v_rel, HitLocation.NOSE, mass_proj, penetrated=False
    )
    info_pen = impact_physics.apply_impact_momentum(
        s_pen, v_rel, HitLocation.NOSE, mass_proj, penetrated=True
    )

    expected_stop = (mass_proj * 15000.0 * impact_physics.IMPACT_MOMENTUM_BETA_STOPPED) / s_stop.kinematic_state.mass_kg
    expected_pen = (mass_proj * 15000.0 * impact_physics.IMPACT_MOMENTUM_BETA_PENETRATED) / s_pen.kinematic_state.mass_kg

    assert info_stop["dv_ms"] == pytest.approx(expected_stop, rel=1e-6)
    assert info_pen["dv_ms"] == pytest.approx(expected_pen, rel=1e-6)
    assert s_stop.velocity.x == pytest.approx(-expected_stop, rel=1e-6)
    assert s_pen.velocity.x == pytest.approx(-expected_pen, rel=1e-6)
    assert info_stop["dv_ms"] > info_pen["dv_ms"]


def test_off_center_flank_hit_induces_angular_stagger_and_rcs_damps_it():
    """A forward-starboard torpedo strike spins the hull; RCS brakes it back down."""
    sim = CombatSimulation(time_step=0.5, decision_interval=30.0, seed=42)
    ship = _make_ship("alpha_1", "frigate", pos=Vector3D(0.0, 0.0, 0.0))
    sim.add_ship(ship)

    # Incoming from forward-starboard: rel vel points aft (-x) and port (+y, since fwd=+x, up=+z -> right=-y)
    # Wait: fwd=(1,0,0), up=(0,0,1) -> right = fwd x up = (0,-1,0).
    # Incoming from forward-starboard means coming FROM (+x, -y) heading (-x, +y).
    v_rel = Vector3D(-8000.0, 14000.0, 0.0)
    info = impact_physics.apply_impact_momentum(
        ship, v_rel, HitLocation.LATERAL, 250.0, penetrated=False
    )
    assert info["domega_deg_s"] > 2.0
    initial_spin = ship.angular_velocity_rad_s
    assert initial_spin > math.radians(2.0)

    # Step simulation for 8 seconds; ship's RCS authority should damp the spin
    for _ in range(16):
        sim.step()
    assert ship.angular_velocity_rad_s < initial_spin


def test_hull_vent_rocket_equation_and_fuel_bleed():
    """Exponentially decaying vent integrates to exact rocket impulse and bleeds propellant."""
    ship = _make_ship("alpha_1", "cruiser")
    prop0 = ship.kinematic_state.propellant_kg
    mass0 = ship.kinematic_state.mass_kg

    local_pos = Vector3D(12.0, 6.0, 0.0)       # forward-starboard flank
    local_out = Vector3D(0.0, 1.0, 0.0)        # venting straight out starboard (+right = -Y world)

    meta = impact_physics.open_breach_vent(
        ship, HitLocation.LATERAL, local_pos, local_out, energy_gj=12.0, force_kind="fuel"
    )
    assert meta is not None
    assert meta["vent_kind"] == "fuel"
    assert len(ship.hull_vents) == 1
    vent_mass = ship.hull_vents[0].mass_kg
    v_e = ship.hull_vents[0].exhaust_vel_ms
    tau = ship.hull_vents[0].tau_s

    # Integrate for 5 * tau (virtually full blowdown) with fine dt=0.1s while holding attitude fixed
    # so we can verify exact linear impulse conservation against analytical m*v_e.
    dt = 0.1
    steps = int(math.ceil(5.0 * tau / dt))
    for _ in range(steps):
        impact_physics.step_hull_vents(ship, dt)

    # Vent should have exhausted and pruned itself
    assert len(ship.hull_vents) == 0

    # Propellant bled equals ~98.9% of vent_mass (1 - exp(-4.5))
    bled = prop0 - ship.kinematic_state.propellant_kg
    assert bled == pytest.approx(vent_mass * (1.0 - math.exp(-4.5)), rel=0.02)

    # Reaction thrust pushed ship along -out_world = -right = +Y world
    expected_dv = (bled * v_e) / ((mass0 + ship.kinematic_state.mass_kg) * 0.5)
    assert ship.velocity.y == pytest.approx(expected_dv, rel=0.02)
    assert abs(ship.velocity.x) < 1e-6
    assert abs(ship.velocity.z) < 1e-6
    # Forward-starboard vent pushes forward-port -> yaw spin around +Z
    assert ship.angular_velocity_rad_s > 0.0


def test_dying_ship_inherits_spin_and_continues_venting():
    """Dying hulk inherits live 3D spin and keeps accelerating from active vents."""
    sim = CombatSimulation(time_step=0.5, decision_interval=30.0, seed=7)
    ship = _make_ship("alpha_1", "corvette")
    sim.add_ship(ship)

    # Impart real physical spin and open a hull vent before entering death spiral
    impact_physics.apply_impact_momentum(
        ship, Vector3D(-5000.0, 12000.0, 0.0), HitLocation.LATERAL, 250.0, penetrated=True
    )
    live_axis = ship.angular_axis
    live_rate = ship.angular_velocity_rad_s
    assert live_axis is not None and live_rate > 0.02

    impact_physics.open_breach_vent(
        ship, HitLocation.LATERAL, Vector3D(8.0, 5.0, 0.0), Vector3D(0.0, 1.0, 0.0),
        energy_gj=10.0, force_kind="atmo"
    )
    sim._start_death_spiral(ship, "beta_1")
    assert ship.is_dying
    assert ship.dying_tumble_axis is not None
    assert ship.dying_tumble_axis.dot(live_axis) > 0.99
    assert ship.dying_tumble_rate_rad_s >= live_rate

    v_before = ship.velocity
    for _ in range(4):
        sim.step()
    # Venting gas still pushes the dying hulk
    assert (ship.velocity - v_before).magnitude > 0.01


def test_magazine_cookoff_opens_fire_vent_and_imparts_impulse():
    """Magazine cook-off applies blast impulse and registers a physical 'fire' vent."""
    sim = CombatSimulation(time_step=0.5, decision_interval=30.0, seed=99)
    ship = _make_ship("alpha_1", "cruiser_torpedo")
    sim.add_ship(ship)

    mag = Module(
        name="Torpedo Magazine",
        module_type=ModuleType.MAGAZINE,
        health_percent=0.0,
        position=ModulePosition(layer_index=1, lateral_offset=3.0),
    )
    battle_damage.resolve_magazine_cookoff(sim, ship, mag, "beta_1")

    cook_events = [e for e in sim.events if e.event_type == SimulationEventType.MAGAZINE_COOKOFF]
    assert len(cook_events) == 1
    data = cook_events[0].data
    assert data["secondary_gj"] > 0.0
    assert data["impact_dv_ms"] > 0.0
    assert data["vent_kind"] == "fire"
    assert len(data["vent_local_dir"]) == 3
    assert any(v.kind == "fire" for v in ship.hull_vents)


def test_180_degree_z_rotation_side_symmetry():
    """Mirror alpha/beta ships struck from mirrored directions receive exact mirror impulses."""
    alpha = _make_ship(
        "alpha_1", "destroyer", faction="alpha",
        pos=Vector3D(-10000.0, 0.0, 0.0), fwd=Vector3D(1.0, 0.0, 0.0), up=Vector3D(0.0, 0.0, 1.0)
    )
    beta = _make_ship(
        "beta_1", "destroyer", faction="beta",
        pos=Vector3D(10000.0, 0.0, 0.0), fwd=Vector3D(-1.0, 0.0, 0.0), up=Vector3D(0.0, 0.0, 1.0)
    )

    v_alpha = Vector3D(-12000.0, 5000.0, 1200.0)
    v_beta = Vector3D(12000.0, -5000.0, 1200.0)  # 180-deg Z-rotation of v_alpha

    ia = impact_physics.apply_impact_momentum(alpha, v_alpha, HitLocation.LATERAL, 250.0, penetrated=True)
    ib = impact_physics.apply_impact_momentum(beta, v_beta, HitLocation.LATERAL, 250.0, penetrated=True)

    assert ia["dv_ms"] == pytest.approx(ib["dv_ms"], rel=1e-12)
    assert ia["domega_deg_s"] == pytest.approx(ib["domega_deg_s"], rel=1e-12)
    assert alpha.velocity.x == pytest.approx(-beta.velocity.x, rel=1e-12)
    assert alpha.velocity.y == pytest.approx(-beta.velocity.y, rel=1e-12)
    assert alpha.velocity.z == pytest.approx(beta.velocity.z, rel=1e-12)

    va = impact_physics.open_breach_vent(
        alpha, HitLocation.LATERAL, ia["local_pos"], ia["local_out_dir"], 12.0, force_kind="fuel"
    )
    vb = impact_physics.open_breach_vent(
        beta, HitLocation.LATERAL, ib["local_pos"], ib["local_out_dir"], 12.0, force_kind="fuel"
    )
    assert va == vb

    for _ in range(10):
        impact_physics.step_hull_vents(alpha, 0.5)
        impact_physics.step_hull_vents(beta, 0.5)

    assert alpha.velocity.x == pytest.approx(-beta.velocity.x, rel=1e-12)
    assert alpha.velocity.y == pytest.approx(-beta.velocity.y, rel=1e-12)
    assert alpha.velocity.z == pytest.approx(beta.velocity.z, rel=1e-12)
    assert alpha.kinematic_state.propellant_kg == pytest.approx(
        beta.kinematic_state.propellant_kg, rel=1e-12
    )


def test_ray_cylinder_hit_geometry_entry_and_exit_points():
    """Analytical ray-cylinder intersection resolves exact entry flank, exit point, and layer."""
    ship = _make_ship("alpha_1", "destroyer")  # L=125m, R=15.625m, fwd=+X, right=-Y, up=+Z
    L, R = impact_physics.ship_dimensions_m(ship)

    # Broadside shot from port (+Y world = -right body) hitting forward midships (x=+20m)
    # Travelling toward starboard (-Y world = +right body)
    v_rel = Vector3D(0.0, -10000.0, 0.0)
    offset = Vector3D(20.0, 12.0, 0.0)  # +20m forward, +12m port
    geom = impact_physics.resolve_impact_geometry(
        ship, v_rel, HitLocation.LATERAL, rel_offset_world=offset
    )
    assert geom.flank == "port"
    assert geom.local_pos.x == pytest.approx(20.0, abs=1e-3)
    assert geom.local_pos.y == pytest.approx(-R, abs=1e-3)
    assert geom.exit_local_pos is not None
    assert geom.exit_local_pos.y == pytest.approx(+R, abs=1e-3)
    assert geom.exit_local_pos.x == pytest.approx(20.0, abs=1e-3)
    assert geom.entry_layer_index(8) < 4  # forward half of 8-layer hull

    # Dorsal top-down hit (coming from +Z traveling -Z) at aft station x=-30m
    v_dorsal = Vector3D(0.0, 0.0, -8000.0)
    off_dorsal = Vector3D(-30.0, 0.0, 10.0)
    geom_d = impact_physics.resolve_impact_geometry(
        ship, v_dorsal, HitLocation.LATERAL, rel_offset_world=off_dorsal
    )
    assert geom_d.flank == "dorsal"
    assert geom_d.local_pos.z == pytest.approx(+R, abs=1e-3)
    assert geom_d.exit_local_pos is not None
    assert geom_d.exit_local_pos.z == pytest.approx(-R, abs=1e-3)
    assert geom_d.entry_layer_index(8) >= 5  # aft half


def test_3d_ray_damage_cone_oblique_raking_and_near_side_shielding():
    """3D ray-oriented damage cone hits near-side bulkheads first and rakes along true ray."""
    from src.modules import ModuleLayout
    layout = ModuleLayout.from_ship_type("destroyer", FLEET_DATA)
    L = sum(layer.depth_m for layer in layout.layers)  # 125m
    R = L * 0.125

    # 1. Pure broadside at the Main Reactor layer (layer 6, x = -39.1m, bulkheads at ±8m):
    #    near-side bulkhead must be struck BEFORE centerline & far-side bulkhead
    reactor_x = L * 0.5 - 6.5 * (L / len(layout.layers))
    port_mods = layout.get_modules_in_cone(
        HitLocation.LATERAL,
        angle_deg=20.0,
        entry_pos_body=(reactor_x, -R, 0.0),
        travel_dir_body=(0.0, 1.0, 0.0),
    )
    assert port_mods
    offsets = [m.position.lateral_offset for m in port_mods]
    assert offsets[0] < 0.0  # near-side bulkhead first
    assert offsets == sorted(offsets)  # monotonic near -> centerline -> far

    # 2. Opposite broadside at the same Reactor station: far side first, exact reverse order!
    stbd_mods = layout.get_modules_in_cone(
        HitLocation.LATERAL,
        angle_deg=20.0,
        entry_pos_body=(reactor_x, +R, 0.0),
        travel_dir_body=(0.0, -1.0, 0.0),
    )
    assert stbd_mods
    stbd_offsets = [m.position.lateral_offset for m in stbd_mods]
    assert stbd_offsets[0] > 0.0  # starboard side first
    assert stbd_offsets == sorted(stbd_offsets, reverse=True)

    # 3. Steeply oblique bow-starboard shot exits out the port flank forward of the stern
    #    and therefore must NOT reach the Main Engine at the stern!
    oblique_nose = layout.get_modules_in_cone(
        HitLocation.NOSE,
        angle_deg=15.0,
        entry_pos_body=(L * 0.5, R * 0.4, 0.0),
        travel_dir_body=(-0.707, -0.707, 0.0),
    )
    assert oblique_nose
    assert all("Engine" not in m.name for m in oblique_nose)

    # 4. Dead-on nose shot travels all the way down the spine in bow-to-stern order
    axial_nose = layout.get_modules_in_cone(
        HitLocation.NOSE,
        angle_deg=15.0,
        entry_pos_body=(L * 0.5, 0.0, 0.0),
        travel_dir_body=(-1.0, 0.0, 0.0),
    )
    assert axial_nose
    layers = [m.position.layer_index for m in axial_nose]
    assert layers == sorted(layers)
    assert layers[0] == 0
    assert layers[-1] == len(layout.layers) - 1


def test_ray_cylinder_hit_geometry_is_180_degree_symmetric():
    """Mirrored alpha/beta ships hit at mirrored offsets produce identical body-frame cones."""
    alpha = _make_ship(
        "alpha_1", "cruiser", faction="alpha",
        pos=Vector3D(-10000.0, 0.0, 0.0), fwd=Vector3D(1.0, 0.0, 0.0), up=Vector3D(0.0, 0.0, 1.0)
    )
    beta = _make_ship(
        "beta_1", "cruiser", faction="beta",
        pos=Vector3D(10000.0, 0.0, 0.0), fwd=Vector3D(-1.0, 0.0, 0.0), up=Vector3D(0.0, 0.0, 1.0)
    )
    v_a = Vector3D(-9000.0, 4000.0, -1500.0)
    v_b = Vector3D(9000.0, -4000.0, -1500.0)
    off_a = Vector3D(35.0, -18.0, 7.0)
    off_b = Vector3D(-35.0, 18.0, 7.0)

    ga = impact_physics.resolve_impact_geometry(alpha, v_a, HitLocation.LATERAL, rel_offset_world=off_a)
    gb = impact_physics.resolve_impact_geometry(beta, v_b, HitLocation.LATERAL, rel_offset_world=off_b)

    assert ga.flank == gb.flank
    assert ga.local_pos.x == pytest.approx(gb.local_pos.x, abs=1e-12)
    assert ga.local_pos.y == pytest.approx(gb.local_pos.y, abs=1e-12)
    assert ga.local_pos.z == pytest.approx(gb.local_pos.z, abs=1e-12)
    assert ga.visualizer_fields() == gb.visualizer_fields()

    ma = alpha.module_layout.get_modules_in_cone(
        HitLocation.LATERAL, angle_deg=25.0,
        entry_pos_body=ga.local_pos.to_tuple(),
        travel_dir_body=ga.local_dir.to_tuple(),
    )
    mb = beta.module_layout.get_modules_in_cone(
        HitLocation.LATERAL, angle_deg=25.0,
        entry_pos_body=gb.local_pos.to_tuple(),
        travel_dir_body=gb.local_dir.to_tuple(),
    )
    assert [m.name for m in ma] == [m.name for m in mb]


def test_grazing_side_hit_never_penetrates_via_breached_nose():
    """
    Regression (OCS Sledge-2): when a ship's nose is breached (0 cm) but its
    side armor is intact (43 cm), a round approaching 20 deg off the bow whose
    3D flight line strikes the starboard cylinder wall must hit the starboard
    side panel at ~70 deg grazing obliquity and bounce off — NOT be classified
    as a nose hit and penetrate straight through intact green side armor.
    """
    from src.projectile import Projectile
    from src.sim_types import ProjectileInFlight

    sim = CombatSimulation(time_step=1.0, decision_interval=30.0, seed=7)
    target = _make_ship("beta_2", "dreadnought_siege", faction="beta", pos=Vector3D.zero())
    attacker = _make_ship("alpha_1", "dreadnought", faction="alpha", pos=Vector3D(100_000.0, 0.0, 0.0))
    sim.add_ship(target)
    sim.add_ship(attacker)

    # Breach the nose completely while keeping lateral belt armor 100% intact
    target.armor.get_section(HitLocation.NOSE).thickness_cm = 0.0
    stbd_mid_before = target.armor.get_panel(HitLocation.LATERAL, flank="starboard", axial_frac=0.0).thickness_cm
    assert stbd_mid_before > 30.0

    # Round approaches at 20 deg off bow (+X) from starboard (right = fwd x up = (0,-1,0) for fwd=+X, up=+Z)
    # so travel dir in body frame is (-cos 20, -sin 20, 0) -> world (-cos 20, +sin 20, 0)
    speed = 6500.0
    ang = math.radians(20.0)
    vel = Vector3D(-speed * math.cos(ang), speed * math.sin(ang), 0.0)
    # Impact offset midships on the starboard flank (body y = +R -> world y = -R)
    _, r_m = impact_physics.ship_dimensions_m(target)
    impact_pt_side = Vector3D(0.0, -r_m, 0.0)
    proj = Projectile(position=impact_pt_side, velocity=vel, mass_kg=90.0)
    proj.weapon_slot = "weapon_1"
    pf = ProjectileInFlight(
        projectile=proj,
        projectile_id="proj_graze",
        source_ship_id="alpha_1",
        target_ship_id="beta_2",
        launch_time=0.0,
    )
    sim._resolve_projectile_hit(pf, target, impact_point=impact_pt_side, target_position=Vector3D.zero())

    imp = [e for e in sim.events if e.event_type == SimulationEventType.PROJECTILE_IMPACT][-1]
    assert imp.data["hit_location"] == "lateral"
    assert imp.data["armor_panel"].startswith("starboard_")
    assert imp.data["impact_angle_deg"] >= 65.0
    assert imp.data["penetrated"] is False
    assert imp.data["armor_ablation_cm"] < 1.0

    # Complementary check: a round at the same 20 deg angle striking the nose cap DOES hit the breached nose
    l_m, _ = impact_physics.ship_dimensions_m(target)
    impact_pt_nose = Vector3D(l_m * 0.5, 0.0, 0.0)
    proj2 = Projectile(position=impact_pt_nose, velocity=vel, mass_kg=90.0)
    proj2.weapon_slot = "weapon_1"
    pf2 = ProjectileInFlight(
        projectile=proj2,
        projectile_id="proj_nose",
        source_ship_id="alpha_1",
        target_ship_id="beta_2",
        launch_time=0.0,
    )
    sim._resolve_projectile_hit(pf2, target, impact_point=impact_pt_nose, target_position=Vector3D.zero())
    imp2 = [e for e in sim.events if e.event_type == SimulationEventType.PROJECTILE_IMPACT][-1]
    assert imp2.data["hit_location"] == "nose"
    assert imp2.data["armor_panel"] == "nose"
    assert imp2.data["impact_angle_deg"] == pytest.approx(20.0, abs=1.5)
    assert imp2.data["penetrated"] is True


def test_equal_opposite_impulses_cancel_spin_even_on_a_dying_hull():
    for dying in (False, True):
        ship = _make_ship("test")
        ship.is_dying = dying
        lever = Vector3D(10, 0, 0)
        impulse = Vector3D(0, 100000, 0)
        rate = "dying_tumble_rate_rad_s" if dying else "angular_velocity_rad_s"
        impact_physics.apply_impulse_to_ship(ship, impulse, lever)
        assert getattr(ship, rate) > 0
        impact_physics.apply_impulse_to_ship(ship, impulse * -1, lever)
        assert getattr(ship, rate) == 0
        assert ship.velocity.magnitude == pytest.approx(0)


def test_same_tick_impulse_cannot_rewrite_the_completed_ship_motion(monkeypatch):
    sim = CombatSimulation(time_step=1.0, decision_interval=30.0, seed=7)
    ship = _make_ship("test", vel=Vector3D(20, 0, 0))
    sim.add_ship(ship)
    sim.add_ship(_make_ship("other", faction="beta", pos=Vector3D(100000, 0, 0)))
    initial = ship.position
    observed = []

    def first_pass(dt):
        impact_physics.apply_impulse_to_ship(ship, Vector3D(0, 100000, 0), Vector3D.zero())
        observed.append(ship.position - sim._sweep_velocity(ship) * dt)

    def second_pass(dt):
        observed.append(ship.position - sim._sweep_velocity(ship) * dt)

    monkeypatch.setattr(sim, "_update_projectiles", first_pass)
    monkeypatch.setattr(sim, "_update_torpedoes", second_pass)
    sim.step()
    assert len(observed) == 2
    for start in observed:
        assert start.distance_to(initial) < 1e-8
    assert sim._sweep_velocity(ship).y == ship.velocity.y > 0


def test_cylinder_initial_overlap_tangent_and_moving_sphere_fallback():
    sim = CombatSimulation(seed=19)
    hull = _make_ship("test")
    r = hull.geometry.radius_m
    for end in (Vector3D.zero(), Vector3D(0, r * 2, 0)):
        hit, p, t = sim._check_line_cylinder_intersection(Vector3D.zero(), end, hull)
        assert hit and p.magnitude == 0 and t == 0
    for z, expected in ((r, True), (r + 1e-5, False)):
        hit, _, t = sim._check_line_cylinder_intersection(
            Vector3D(0, -20, z), Vector3D(0, 20, z), hull)
        assert hit == expected
        if hit:
            assert t == pytest.approx(0.5)
    hull.geometry = None
    hit, p, center = sim._check_moving_cylinder_intersection(
        Vector3D(-100, 0, 0), Vector3D(120, 0, 0), hull,
        Vector3D.zero(), Vector3D(20, 0, 0), 0)
    assert hit and p.x == pytest.approx(-45) and center.x == pytest.approx(5)


def test_two_coincident_arrivals_see_the_same_hull_despite_first_impulse(monkeypatch):
    sim = CombatSimulation(time_step=1.0, decision_interval=30.0, seed=7)
    ship = _make_ship("test", vel=Vector3D(20, 0, 0))
    sim.add_ship(ship)
    sim.add_ship(_make_ship("other", faction="beta", pos=Vector3D(100000, 0, 0)))
    monkeypatch.setattr(sim, "_update_point_defense", lambda dt: None)
    for i in range(2):
        proj = KineticProjectile(position=Vector3D(0, -1500, 0),
                                 velocity=Vector3D(20, 2000, 0), mass_kg=10)
        sim.projectiles.append(ProjectileInFlight(str(i), proj, "other", "test"))
    contacts = []

    def impact(flight, hull, point, center):
        contacts.append((point.to_tuple(), center.to_tuple()))
        impact_physics.apply_impulse_to_ship(hull, Vector3D(0, 100000, 0), Vector3D.zero())

    monkeypatch.setattr(sim, "_resolve_projectile_hit_geometric", impact)
    sim.step()
    assert len(contacts) == 2
    assert contacts[0] == contacts[1]
    assert ship.velocity.y > 0


def _incoming(sim, kind, start, velocity):
    if kind == "slug":
        projectile = KineticProjectile(position=start, velocity=velocity, mass_kg=10)
        sim.projectiles.append(ProjectileInFlight("slug", projectile, "source", "target"))
        return projectile, sim._update_projectiles
    torp = Torpedo(specs=TorpedoSpecs(), position=start, velocity=velocity, target_id="target")
    torp.armed = torp.fuel_exhausted = True
    torp.guidance_mode = GuidanceMode.COAST
    sim.torpedoes.append(TorpedoInFlight("torp", torp, "source", is_disabled=kind == "blind"))
    return torp, sim._update_torpedoes


def _contacts(sim):
    return [e for e in sim.events if e.event_type in (
        SimulationEventType.TORPEDO_IMPACT, SimulationEventType.PROJECTILE_IMPACT)]


@pytest.mark.parametrize("kind", ["slug", "torpedo", "blind"])
@pytest.mark.parametrize("dt", [1.0, 6.0])
def test_sweep_enters_moving_rolled_hull_between_samples(kind, dt):
    sim = CombatSimulation(time_step=dt, seed=7)
    sim.current_time = 74
    drift = Vector3D(4000, -250, 500)
    # The ship has already advanced to the end of the tick. Both ends of
    # even the 1 ms slug step straddle the entire width of this destroyer.
    ship = _make_ship("target", pos=drift * dt, vel=drift)
    sim.add_ship(ship)
    sim._arcs_for(ship).roll = math.pi
    r = ship.geometry.radius_m
    p, advance = _incoming(sim, kind, Vector3D(0, -60060, 0), drift + Vector3D(0, 120000, 0))
    advance(dt)
    event, = _contacts(sim)
    t = (60060 - r) / 120000
    expected = drift * t + Vector3D(0, -r, 0)
    assert event.timestamp == 74
    assert event.data["impact_time_s"] == pytest.approx(74 + t)
    assert event.data["impact_position"] == pytest.approx(expected.to_tuple())
    assert p.position.distance_to(expected) < 1e-6
    assert event.data["hit_flank"] == "port"
    assert event.data["hit_local_pos"] == pytest.approx([1, 0, 0])
    assert event.data["hit_local_dir"] == pytest.approx([-1, 0, 0])
    # Damage can be displayed at the correct instant even if a salvo
    # resolves in a different order within this tick.
    damage = [e for e in sim.events if e.event_type == SimulationEventType.MODULE_DAMAGED]
    round_id = "slug" if kind == "slug" else "torp"
    assert damage and all(e.data["ordnance_id"] == round_id for e in damage)
    assert sim.evidence.object_context is None
    assert ship.up.to_tuple() == (0, 0, 1)


@pytest.mark.parametrize("kind", ["slug", "torpedo", "blind"])
def test_receding_shot_never_claims_an_entry_behind_its_start(kind):
    sim = CombatSimulation(time_step=1.0, seed=7)
    sim.add_ship(_make_ship("target"))
    p, advance = _incoming(sim, kind, Vector3D(0, 20, 0), Vector3D(0, 120000, 0))
    advance(1.0)
    assert not _contacts(sim)
    assert p.position.y >= 20


@pytest.mark.parametrize("kind", ["slug", "torpedo", "blind"])
def test_sweep_still_checks_the_side_when_moving_away_from_the_center(kind):
    sim = CombatSimulation(time_step=1.0, seed=7)
    ship = _make_ship("target")
    sim.add_ship(ship)
    # Range is growing, but this angled path enters the forward flank.
    _, advance = _incoming(sim, kind, Vector3D(30, 20, 0), Vector3D(500, -500, 0))
    advance(1.0)
    event, = _contacts(sim)
    r = ship.geometry.radius_m
    assert event.data["impact_time_s"] == pytest.approx((20 - r) / 500)
    assert event.data["impact_position"] == pytest.approx([50 - r, r, 0])


@pytest.mark.parametrize("kind", ["slug", "torpedo", "blind"])
def test_bow_contact_before_tick_of_closest_pass(kind):
    sim = CombatSimulation(time_step=1.0, seed=7)
    ship = _make_ship("target")
    sim.add_ship(ship)
    p, advance = _incoming(sim, kind, Vector3D(1010, 0, 0), Vector3D(-1000, 0, 0))
    advance(1.0)
    event, = _contacts(sim)
    bow = ship.geometry.length_m / 2
    assert event.data["impact_time_s"] == pytest.approx((1010 - bow) / 1000)
    assert p.position.x == pytest.approx(bow)
    assert event.data["hit_local_pos"] == [0, 0, 1]


def test_blinded_round_strikes_first_bow_and_clears_empty_space_above_beam():
    sim = CombatSimulation(seed=7)
    # The central pass is later. The first ship is struck at its bow,
    # outside the area-equivalent radius of the old broadside check.
    sim.add_ship(_make_ship("target", pos=Vector3D(0, 800, 0)))
    sim.add_ship(_make_ship("first", pos=Vector3D(-55, 0, 0)))
    sim.add_ship(_make_ship("clear", pos=Vector3D(0, -800, 20)))
    p, advance = _incoming(sim, "blind", Vector3D(0, -1500, 0), Vector3D(0, 3000, 0))
    advance(1.0)
    event, = _contacts(sim)
    assert event.target_id == "first"
    assert p.position.y == pytest.approx(-sim.get_ship("first").geometry.radius_m)


def test_entering_the_dispersion_gate_does_not_stop_a_slug_a_tick_early():
    sim = CombatSimulation(seed=7)
    ship = _make_ship("target")
    sim.add_ship(ship)
    p, advance = _incoming(sim, "slug", Vector3D(0, -1100, 0), Vector3D(0, 1000, 0))
    advance(1.0)
    assert not _contacts(sim)
    assert p.position.y == pytest.approx(-100)
    sim.current_time += 1
    advance(1.0)
    event, = _contacts(sim)
    assert event.data["impact_time_s"] == pytest.approx((1100 - ship.geometry.radius_m) / 1000)
    assert p.position.y == pytest.approx(-ship.geometry.radius_m)

"""Tests for 3D ship module layouts (citadel bulkheads, reactor aft by drive,
centered bridge, 3D dorsal/ventral placement) and sectioned multi-sided lateral
armor (4 radial faces x 2 bands on small hulls, x 3 bands on large hulls)."""

import json
import math
from pathlib import Path

import pytest

from src.combat import (
    HitLocation,
    LARGE_LATERAL_BANDS,
    LATERAL_FACES,
    SMALL_HULL_TYPES,
    SMALL_LATERAL_BANDS,
    ShipArmor,
    create_ship_armor_from_fleet_data,
)
from src.modules import (
    ModuleType,
    create_module_layout,
)
from src.physics import Vector3D
from src.simulation import CombatSimulation, create_ship_from_fleet_data


FLEET_JSON = Path(__file__).resolve().parent.parent / "data" / "fleet_ships.json"


@pytest.fixture(scope="module")
def fleet_data():
    with FLEET_JSON.open() as fh:
        return json.load(fh)


ALL_SHIP_TYPES = [
    "corvette",
    "frigate",
    "destroyer",
    "cruiser",
    "cruiser_torpedo",
    "battlecruiser",
    "battleship",
    "dreadnought",
    "dreadnought_siege",
]


class Test3DModuleLayouts:
    """Verify every ship class has physically coherent 3D internal layouts."""

    @pytest.mark.parametrize("ship_type", ALL_SHIP_TYPES)
    def test_bridge_centered_and_reactor_next_to_drive(self, fleet_data, ship_type):
        layout = create_module_layout(ship_type, FLEET_JSON)
        bridges = [m for m in layout.get_all_modules() if m.module_type == ModuleType.BRIDGE]
        reactors = [m for m in layout.get_all_modules() if m.module_type == ModuleType.REACTOR]
        engines = [m for m in layout.get_all_modules() if m.module_type == ModuleType.ENGINE]

        assert len(bridges) == 1
        assert len(reactors) >= 1
        assert len(engines) >= 1

        bridge = bridges[0]
        reactor = next(m for m in reactors if "Main" in m.name)
        main_engine = max(engines, key=lambda m: m.position.layer_index)

        # Bridge sits at geometric center (midships, centerline)
        mid_layer = layout.total_layers // 2
        assert abs(bridge.position.layer_index - mid_layer) <= 1
        assert abs(bridge.position.lateral_offset) < 1e-6
        assert abs(bridge.position.vertical_offset) < 1e-6

        # Reactor sits immediately forward of the main engine assembly (layer N-2)
        assert main_engine.position.layer_index == layout.total_layers - 1
        assert reactor.position.layer_index == main_engine.position.layer_index - 1
        assert abs(reactor.position.lateral_offset) < 1e-6
        assert abs(reactor.position.vertical_offset) < 1e-6

    @pytest.mark.parametrize("ship_type", ALL_SHIP_TYPES)
    def test_six_sided_citadel_bulkheads_around_bridge_and_reactor(self, fleet_data, ship_type):
        layout = create_module_layout(ship_type, FLEET_JSON)
        modules_by_name = {m.name: m for m in layout.get_all_modules()}

        for citadel in ("Bridge", "Reactor"):
            for side in ("Port", "Starboard", "Dorsal", "Ventral", "Forward", "Aft"):
                name = f"{citadel} Armored Bulkhead {side}"
                assert name in modules_by_name, f"{ship_type} missing {name}"
                bh = modules_by_name[name]
                assert bh.module_type == ModuleType.ARMOR
                assert bh.armor_rating >= 0.35

            # Verify 3D sign conventions around the core
            assert modules_by_name[f"{citadel} Armored Bulkhead Port"].position.lateral_offset < 0.0
            assert modules_by_name[f"{citadel} Armored Bulkhead Starboard"].position.lateral_offset > 0.0
            assert modules_by_name[f"{citadel} Armored Bulkhead Dorsal"].position.vertical_offset > 0.0
            assert modules_by_name[f"{citadel} Armored Bulkhead Ventral"].position.vertical_offset < 0.0
            assert modules_by_name[f"{citadel} Armored Bulkhead Forward"].position.axial_offset > 0.0
            assert modules_by_name[f"{citadel} Armored Bulkhead Aft"].position.axial_offset < 0.0

    @pytest.mark.parametrize("ship_type", ["corvette", "destroyer", "cruiser", "battleship", "dreadnought"])
    def test_3d_ray_hits_bulkhead_before_core_from_all_six_directions(self, fleet_data, ship_type):
        layout = create_module_layout(ship_type, FLEET_JSON)
        n = layout.total_layers
        half_l = layout.ship_length_m * 0.5
        rad = layout.ship_length_m * 0.125

        for core_type, citadel in ((ModuleType.BRIDGE, "Bridge"), (ModuleType.REACTOR, "Reactor")):
            core = next(
                m for m in layout.get_all_modules()
                if m.module_type == core_type and (core_type != ModuleType.REACTOR or "Main" in m.name)
            )
            layer_x = half_l - (core.position.layer_index + 0.5) * (layout.ship_length_m / n)

            # Test all 6 cardinal incoming rays aimed directly through the core center
            rays = {
                "Port": ((layer_x, -rad, 0.0), (0.0, 1.0, 0.0)),
                "Starboard": ((layer_x, rad, 0.0), (0.0, -1.0, 0.0)),
                "Dorsal": ((layer_x, 0.0, rad), (0.0, 0.0, -1.0)),
                "Ventral": ((layer_x, 0.0, -rad), (0.0, 0.0, 1.0)),
                "Forward": ((half_l, 0.0, 0.0), (-1.0, 0.0, 0.0)),
                "Aft": ((-half_l, 0.0, 0.0), (1.0, 0.0, 0.0)),
            }
            for side, (entry_pos, travel_dir) in rays.items():
                hit_order = [
                    m.name
                    for m in layout.get_modules_in_cone(
                        entry_point=HitLocation.LATERAL,
                        angle_deg=15.0,
                        entry_pos_body=entry_pos,
                        travel_dir_body=travel_dir,
                    )
                ]
                bh_name = f"{citadel} Armored Bulkhead {side}"
                assert bh_name in hit_order, f"{ship_type} {citadel} from {side}: missing {bh_name}"
                assert core.name in hit_order, f"{ship_type} {citadel} from {side}: missing {core.name}"
                assert hit_order.index(bh_name) < hit_order.index(core.name), (
                    f"{ship_type} {citadel} from {side}: {bh_name} must be hit before {core.name}, got {hit_order}"
                )

    def test_cruiser_torpedo_has_dedicated_torpedo_layout(self, fleet_data):
        layout = create_module_layout("cruiser_torpedo", FLEET_JSON)
        names = [m.name for m in layout.get_all_modules()]
        weapons = [m for m in layout.get_all_modules() if m.module_type == ModuleType.WEAPON]
        mags = [m for m in layout.get_all_modules() if m.module_type == ModuleType.MAGAZINE]
        assert any("Torpedo Launcher" in n for n in names)
        assert not any("Spinal" in n or "Coiler" in n for n in names)
        assert len(mags) >= 2
        # 4 torpedo launcher bays + 4 PD lasers = 8 weapon modules
        assert len(weapons) == 8

    def test_heavy_hull_magazines_use_magazine_type(self, fleet_data):
        for ship_type in ("corvette", "battleship", "dreadnought", "dreadnought_siege"):
            layout = create_module_layout(ship_type, FLEET_JSON)
            mags = [m for m in layout.get_all_modules() if m.module_type == ModuleType.MAGAZINE]
            assert len(mags) >= 1, f"{ship_type} should have ModuleType.MAGAZINE modules"


class TestSectionedLateralArmor:
    """Verify multi-sided sectioned lateral armor mechanics and mass conservation."""

    @pytest.mark.parametrize("ship_type", ALL_SHIP_TYPES)
    def test_panel_count_and_exact_mass_conservation(self, fleet_data, ship_type):
        armor = create_ship_armor_from_fleet_data(fleet_data, ship_type)
        expected_bands = SMALL_LATERAL_BANDS if ship_type in SMALL_HULL_TYPES else LARGE_LATERAL_BANDS
        assert armor.lateral_bands == expected_bands
        assert len(armor.lateral_panels) == len(LATERAL_FACES) * len(expected_bands)

        # Compare against legacy monolithic calculation
        ship_spec = fleet_data["ships"][ship_type]
        raw_armor = ShipArmor.from_json(ship_spec["armor"])
        lat = armor.sections[HitLocation.LATERAL]
        expected_total = 0.0
        for loc in (HitLocation.NOSE, HitLocation.LATERAL, HitLocation.TAIL):
            sec = armor.sections[loc]
            expected_total += (sec.area_m2 * (sec.thickness_cm / 100.0) * sec.density) / 1000.0
        assert math.isclose(armor.total_mass_tons(), expected_total, rel_tol=1e-9)
        assert math.isclose(raw_armor.total_mass_tons(), expected_total, rel_tol=1e-9)
        assert all(
            math.isclose(p.thickness_cm, lat.thickness_cm, rel_tol=1e-9)
            for p in armor.lateral_panels.values()
        )

    def test_ablating_one_panel_preserves_other_sides_and_bands(self, fleet_data):
        armor = create_ship_armor_from_fleet_data(fleet_data, "cruiser")
        init_cm = armor.sections[HitLocation.LATERAL].thickness_cm

        # Hit port forward band hard
        key = armor.resolve_panel_key(HitLocation.LATERAL, flank="port", axial_frac=0.35)
        assert key == "port_fwd"
        panel = armor.get_panel(HitLocation.LATERAL, flank="port", axial_frac=0.35)
        panel.apply_energy_damage(energy_gj=120.0, flat_chipping=0.35, impact_area_m2=0.15)
        armor.sync_lateral_aggregate()

        assert panel.thickness_cm < init_cm
        # Other axial bands on port and all other radial faces stay untouched
        for other_key, other_panel in armor.lateral_panels.items():
            if other_key != "port_fwd":
                assert math.isclose(other_panel.thickness_cm, init_cm, rel_tol=1e-9)

        # Aggregate lateral reflects exact mean across all 12 panels
        expected_mean = (panel.thickness_cm + 11.0 * init_cm) / 12.0
        assert math.isclose(
            armor.sections[HitLocation.LATERAL].thickness_cm,
            expected_mean,
            rel_tol=1e-9,
        )
        assert armor.weakest_lateral_panel()[0] == "port_fwd"
        assert armor.get_face_thickness_cm("starboard") == pytest.approx(init_cm)
        assert armor.get_face_thickness_cm("port") < init_cm

    def test_combat_hit_ablates_only_struck_flank_panel(self, fleet_data):
        sim = CombatSimulation(seed=42)
        target = create_ship_from_fleet_data(
            ship_id="beta",
            ship_type="destroyer",
            fleet_data=fleet_data,
            faction="beta",
            position=Vector3D(0.0, 0.0, 0.0),
            velocity=Vector3D(0.0, 0.0, 0.0),
            forward=Vector3D(1.0, 0.0, 0.0),
        )
        shooter = create_ship_from_fleet_data(
            ship_id="alpha",
            ship_type="destroyer",
            fleet_data=fleet_data,
            faction="alpha",
            position=Vector3D(0.0, -50_000.0, 0.0),
            velocity=Vector3D(0.0, 0.0, 0.0),
            forward=Vector3D(0.0, 1.0, 0.0),
        )
        sim.add_ship(shooter)
        sim.add_ship(target)

        init_cm = target.armor.get_section("port_fwd").thickness_cm
        # Shot traveling +Y into port forward quadrant (y = -R, x = +0.25L)
        from src.projectile import Projectile
        from src.sim_types import ProjectileInFlight

        proj = Projectile(
            position=Vector3D(25.0, -10.0, 0.0),
            velocity=Vector3D(0.0, 20_000.0, 0.0),
            mass_kg=50.0,
        )
        proj.weapon_slot = "spinal"
        flight = ProjectileInFlight(
            projectile_id="p_test_1",
            projectile=proj,
            source_ship_id="alpha",
            target_ship_id="beta",
            launch_time=0.0,
            weapon=next(iter(shooter.weapons.values())).weapon,
        )
        sim._resolve_projectile_hit(
            flight,
            target,
            impact_point=Vector3D(25.0, -10.0, 0.0),
            target_position=Vector3D(0.0, 0.0, 0.0),
        )

        # Note: target forward=(1,0,0), up=(0,0,1) -> right = fwd x up = (0,-1,0)
        # Wait: let's verify right = fwd x up = (1,0,0) x (0,0,1) = (0,-1,0)!
        # So y = -10 is along +right (starboard), and y = +10 is along -right (port).
        # Shot moving +Y hits y = -10 -> starboard_fwd!
        assert target.armor.get_section("starboard_fwd").thickness_cm < init_cm
        assert target.armor.get_section("starboard_aft").thickness_cm == pytest.approx(init_cm)
        assert target.armor.get_section("port_fwd").thickness_cm == pytest.approx(init_cm)
        assert target.armor.get_section("dorsal_fwd").thickness_cm == pytest.approx(init_cm)
        assert target.armor.get_section("ventral_fwd").thickness_cm == pytest.approx(init_cm)

        # Impact event carries exact armor_panel key
        imp = next(e for e in sim.events if e.event_type.name == "PROJECTILE_IMPACT")
        assert imp.data["armor_panel"] == "starboard_fwd"


class TestSpaceFillingVolumesAndSpalling:
    """Verify 100% space-filling 3D compartment boxes and 3D breach spalling."""

    @pytest.mark.parametrize("ship_type", ALL_SHIP_TYPES)
    def test_compartments_fill_100_percent_of_hull_volume_with_zero_air_space(self, fleet_data, ship_type):
        layout = create_module_layout(ship_type, FLEET_JSON)
        half_l = layout.ship_length_m * 0.5
        cum = 0.0
        for layer in layout.layers:
            depth = layer.depth_m
            x_c = half_l - (cum + 0.5 * depth)
            cum += depth
            r_loc = layout.hull_radius_m * layout._hull_radius_scale(x_c / half_l)
            env_vol = depth * (2.0 * r_loc) * (2.0 * r_loc)
            mod_vol = 0.0
            for m in layer.modules:
                assert m.box_center is not None and m.box_half_extents is not None
                hx, hy, hz = m.box_half_extents
                assert hx > 0.0 and hy > 0.0 and hz > 0.0
                mod_vol += 8.0 * hx * hy * hz
            assert mod_vol == pytest.approx(env_vol, rel=1e-5), (
                f"{ship_type} L{layer.layer_index} left air space: {mod_vol} vs {env_vol}"
            )

    def test_breached_broadside_spall_cone_damages_multiple_adjacent_compartments(self, fleet_data):
        layout = create_module_layout("dreadnought", FLEET_JSON)
        # Enter starboard midships at (x=0, y=+R, z=0) travelling -Y into the hull
        events, residual = layout.apply_3d_penetration_and_spall(
            entry_point=HitLocation.LATERAL,
            remaining_energy_gj=3.8,
            primary_cone_deg=25.0,
            entry_pos_body=(12.0, layout.hull_radius_m, 0.0),
            travel_dir_body=(0.0, -1.0, 0.0),
            spall_factor=0.25,
            spall_cone_deg=45.0,
        )
        # No artificial 2-module cap: primary ray + 45° breach spall damage >= 3 compartments
        assert len(events) >= 3
        assert sum(e for _, e, _ in events) > 2.5
        assert residual < 3.8

    def test_open_breach_panel_couples_85_percent_of_ke_into_hull(self):
        from src.combat import Armor
        panel = Armor(armor_type="Titanium", thickness_cm=45.0, baryonic_half_cm=15.0, chip_resist=0.3)
        panel.thickness_cm = 0.0
        ablation, to_hull, _ = panel.apply_energy_damage(energy_gj=4.0, flat_chipping=0.35, impact_area_m2=0.15)
        assert ablation == 0.0
        assert to_hull == pytest.approx(3.4, rel=1e-6)

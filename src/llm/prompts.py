"""
System prompts for LLM captains and admirals.

Re-exports the split prompt modules (prompts_shared, prompts_captain,
prompts_admiral) so existing imports remain unchanged.
"""

try:
    from .prompts_shared import *  # noqa: F401,F403
    from .prompts_captain import *  # noqa: F401,F403
    from .prompts_admiral import *  # noqa: F401,F403
    from .. import thermal as _thermal  # noqa: F401
    from .. import combat as _combat  # noqa: F401
    from .. import drive_plume as _plume  # noqa: F401
    from ..pointdefense import (  # noqa: F401
        PDLaser, PD_ABSORPTIVITY, TORPEDO_ELECTRONICS_THRESHOLD_J, full_coupling_range_m,
    )
    from ..torpedo import MIN_CLOSING_SPEED_KPS  # noqa: F401
    from ..power import KINETIC_WEAPON_EFFICIENCY  # noqa: F401
    from .torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT  # noqa: F401
except ImportError:
    from llm.prompts_shared import *  # noqa: F401,F403
    from llm.prompts_captain import *  # noqa: F401,F403
    from llm.prompts_admiral import *  # noqa: F401,F403
    import thermal as _thermal  # noqa: F401
    import combat as _combat  # noqa: F401
    import drive_plume as _plume  # noqa: F401
    from pointdefense import (  # noqa: F401
        PDLaser, PD_ABSORPTIVITY, TORPEDO_ELECTRONICS_THRESHOLD_J, full_coupling_range_m,
    )
    from torpedo import MIN_CLOSING_SPEED_KPS  # noqa: F401
    from power import KINETIC_WEAPON_EFFICIENCY  # noqa: F401
    from llm.torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT  # noqa: F401

__all__ = ['ADMIRAL_DOCTRINE', 'ADMIRAL_DOCTRINE_CORE', 'ADMIRAL_GUN_DOCTRINE', 'ADMIRAL_INTENT_ONLY_MISSION', 'ADMIRAL_PD_DOCTRINE', 'ADMIRAL_RESPONSE_PROMPT', 'ADMIRAL_SHIP_ORDER_DOCTRINE', 'ADMIRAL_STATE_MARKER', 'ADMIRAL_SYSTEM_PROMPT', 'ADMIRAL_TORPEDO_DOCTRINE', 'ADMIRAL_TURN_STATE', 'ADMIRAL_VISION_LEGEND', 'ARMOR_BREACH_REFERENCE', 'CAPTAIN_DOCTRINE', 'CAPTAIN_TURN_MARKER', 'COMMS_ITEM_MAX_CHARS', 'COMPACT_SOLUTION_CONTACTS', 'CROSSFIRE_EXAMPLE_ACCEL_G', 'CROSSFIRE_EXAMPLE_DEG', 'CROSSFIRE_EXAMPLE_RANGE_KM', 'CROSSFIRE_EXAMPLE_TURN_CLASSES', 'CaptainPersonality', 'ENEMY_TRANSMISSIONS_MAX_ITEMS', 'FACING_MEASURED', 'FACING_SPINAL_HITS_TO_KILL', 'FLEET_NET_MAX_ITEMS', 'FRIENDLY_CHANNELS', 'FULL_SOLUTION_CONTACTS', 'GUN_EXCHANGE_BANDS', 'GUN_EXCHANGE_BATTLES', 'GUN_EXCHANGE_BUDGET', 'GUN_EXCHANGE_INSIDE_150_PCT', 'GUN_NOTES', 'GUN_PHYSICS_REFERENCE', 'GUN_RHYTHM_NOTE', 'GUN_TACTICS_BLOCK', 'HEAT_OUTLOOK_SHOW_S', 'MERGE_EXAMPLE_KM', 'MERGE_EXAMPLE_KPS', 'NOSE_HIT_CONE_DEG', 'PD_DWELL_TABLE_KPS', 'PERSONALITY_PRESETS', 'PERSONALITY_SELECTION_PROMPT', 'PROJECTILE_PHYSICS_REFERENCE', 'SHIP_CAPABILITIES_DESTROYER', 'SHIP_CAPABILITIES_TEMPLATE', 'SHIP_STATUS_TEMPLATE', 'SIMULATION_DISCLAIMER', 'TAIL_HIT_CONE_DEG', 'TORPEDO_RHYTHM_NOTE', 'TORPEDO_TACTICS_BLOCK', '_CLASS_LABELS', '_STATUS_ORDER', '_TORPEDO_VERDICT_RANK', '_WEAPON_SHORT_NAMES', '_admiral_parts', '_age', '_arcs_note', '_armor_aspect_block', '_armor_vs_torpedo_line', '_battle_flags', '_blind_cone_text', '_blinded_eta_text', '_body_words', '_captain_parts', '_captain_secondary_options', '_class_line', '_classes_from_snapshot', '_clip', '_comms_line', '_compliance_text', '_end_battle_line', '_enemy_threat_text', '_expected_gj', '_facing_text', '_fmt_minutes', '_format_captain_reports', '_format_engine', '_format_fleet', '_format_forces', '_format_geometry', '_format_headings', '_format_now', '_format_ordnance', '_format_since', '_format_threat_table', '_format_torpedo_economy', '_friendly_doing', '_friendly_line', '_full_solution_indices', '_group_forecasts', '_gun_band_legend', '_gun_cadence_for_prompt', '_gun_label', '_heat_compact', '_heat_lines', '_inbound_lines', '_inbound_rounds', '_is_clarification', '_lbl', '_magazine_line', '_maneuver_text', '_num', '_own_ids', '_pd_saturation', '_pd_saturation_line', '_rate', '_resources_line', '_ship_row', '_solution_text', '_sources', '_span_text', '_standing_plan_section', '_text_attr', '_torpedo_capability_block', '_torpedo_defence_lines', '_torpedo_threat_line', '_tv_turn_time_s', '_type_abbr', '_vec', '_verdict_legend', '_weapons_line', 'armor_from_fleet_data', 'assess_armor_condition', 'build_admiral_messages', 'build_admiral_prompt', 'build_admiral_response_prompt', 'build_admiral_ship_order_messages', 'build_admiral_ship_order_prompt', 'build_admiral_situation_brief', 'build_admiral_static', 'build_captain_doctrine', 'build_captain_messages', 'build_captain_prompt', 'build_captain_turn', 'build_personality_prompt', 'build_personality_selection_prompt', 'build_ship_capabilities', 'build_ship_capabilities_from_fleet', 'build_ship_status_block', 'class_blind_cones', 'class_label', 'class_reference_block', 'crossfire_doctrine_numbers', 'format_admiral_orders_for_captain', 'format_admiral_turn_state', 'format_battlefield_overview', 'format_combat_statistics', 'format_comms', 'format_current_config', 'format_damage_report', 'format_enemy_contacts', 'format_enemy_weapons_summary', 'format_friendlies', 'format_heat_brief', 'format_heat_status', 'format_incoming_projectiles', 'format_my_ship', 'format_peer_turns', 'format_threat_breakdown', 'format_threats_to_me', 'format_torpedo_threats', 'format_weapon_groups_for_prompt', 'format_weapon_status', 'get_ship_turn_time_90deg', 'gun_doctrine_values', 'gun_notes', 'is_friendly_comms', 'measured_hit_rate', 'pd_doctrine_numbers', 'plume_doctrine_line', 'reach_note', 'ship_has_guns', 'ship_ref', 'strip_captain_title', 'thermal_doctrine_block', 'thermal_doctrine_numbers', 'torpedo_launches_per_checkpoint']

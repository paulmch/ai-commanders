"""Admiral doctrine, turn state, and ship-order prompt builders (extracted from prompts.py)."""

from typing import Any, Dict, Iterable, List, Optional, Tuple
import math
import re

try:
    from .prompts_shared import *  # noqa: F401,F403
    from .prompts_captain import *  # noqa: F401,F403
    from .. import thermal as _thermal
    from .. import combat as _combat
    from .. import drive_plume as _plume
    from ..pointdefense import PDLaser, PD_ABSORPTIVITY, TORPEDO_ELECTRONICS_THRESHOLD_J, full_coupling_range_m
    from ..torpedo import MIN_CLOSING_SPEED_KPS
    from ..power import KINETIC_WEAPON_EFFICIENCY
    from .torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT
except ImportError:
    from llm.prompts_shared import *  # noqa: F401,F403
    from llm.prompts_captain import *  # noqa: F401,F403
    import thermal as _thermal
    import combat as _combat
    import drive_plume as _plume
    from pointdefense import PDLaser, PD_ABSORPTIVITY, TORPEDO_ELECTRONICS_THRESHOLD_J, full_coupling_range_m
    from torpedo import MIN_CLOSING_SPEED_KPS
    from power import KINETIC_WEAPON_EFFICIENCY
    from llm.torpedo_doctrine import LAUNCH_FACT, LINK_FACT, PROFILE_FACT

# =============================================================================
# ADMIRAL PROMPTS
# =============================================================================
#
# An admiral request is two messages (build_admiral_messages):
#   system - battle-STATIC text: doctrine composed for the fleets actually in
#            this battle (gun doctrine only for gun fleets, torpedo doctrine
#            only where launchers exist) plus a per-class FORCES table. Byte-
#            stable across checkpoints, so it is a cacheable prefix.
#   user   - the live turn state (format_admiral_turn_state): ranked blocks,
#            one line per item, decisions before reference material.
# Audit references: ADM-01 (ordnance), ADM-04 (geometry), ADM-06 (digest),
# ADM-07 (layout), ADM-10 (doctrine), ADM-11 (caching), ADM-13 (labels).

# Marker separating the stable doctrine from the per-checkpoint fleet snapshot.
# Everything before it is reused verbatim across checkpoints of the same battle,
# so it can serve as a cacheable prefix; everything after it changes every call.
ADMIRAL_STATE_MARKER = "=== FLEET SITUATION ==="

# Stable across the battle -> cacheable prefix. Must precede the live snapshot.
ADMIRAL_DOCTRINE_CORE = """
You are {admiral_name}, Admiral of the {faction} fleet in a space combat simulation.

{mission_block}

{simulation_disclaimer}

=== YOUR ROLE ===

As Admiral, you:
1. Set the overall fleet directive (visible to all captains)
2. {orders_role}
3. Can negotiate with enemy Admiral (if one exists)
4. Control draw proposals for your fleet
5. Keep a STANDING BATTLE PLAN (set_battle_plan): your private cross-checkpoint
   memory. Everything else you see is rebuilt from scratch each checkpoint - the
   plan is the ONLY record of your own intent that survives. Set it early
   (phases + trigger conditions), then each checkpoint either execute the next
   phase or amend it. Directive = this checkpoint's order to captains; standing
   plan = the whole battle's shape, for you alone.

Your captains receive your orders BEFORE they decide. Each files a report
(ACK / DEVIATE / UNABLE, plus what it actually flew and fired) that you see at the
next checkpoint under CAPTAIN REPORTS. They can discuss with you (up to 2
exchanges) before finalizing.

{order_requirements}
=== HOW TO READ THE FLEET SITUATION ===
- "!! NOW" is what needs action THIS checkpoint. Read it first.
- Ranges and closures are measured from YOUR FLEET CENTRE unless a line says
  otherwise; + closing, - opening. Every ship is NAME [ID]; either works in tools.
- ORDNANCE "INBOUND ON YOU" lists only rounds that can hit your hulls: enemy rounds
  homing on them, and any dead (seeker-blinded or dry) torpedo whose straight line
  passes within {wreck_miss_km:.1f} km of one of your hulls in the next
  {wreck_horizon_s:.0f} s (the engine's own collision test). Every other dead round
  is spent - it is not a reason to EVADE.
{verdict_legend}
=== TACTICAL COMMAND REFERENCE ===

MANEUVERS (tell captains which to use):
- INTERCEPT: burn straight at the target; it never brakes, so it ends in a pass at full
  closure (with standoff_km it closes, flips and holds that range)
- EVADE holds throttle and weaves around the initial nose direction by default.
  burn_mode=auto selects the variable-throttle autopilot.
- Fixed headings turn first by default. For an emergency turn use burn_mode=continuous.
  Each ship burns through its turn at the requested throttle without formation matching.
- Auto EVADE: Threat-aware defense - jinks vs guns, RUNS/PRESENTS vs torpedoes. With no threat
  it weaves around the ship's CURRENT course: it never chases and never brakes, so an
  EVADE order does not stop a merge. The evade overlay (evade full/dodge on another
  order) on an order that BURNS keeps the burn and, while rounds are inbound or enemy
  guns are within 400 km, keeps swinging the thrust round a cone 20° off the ordered line
  (~94% of the push stays on it) - a dodge against fire from any bearing; it turns armour
  onto a round it cannot dodge only inside that cone - a round from abeam or astern
  still strikes the flank or tail; turning onto a new heading (or back after a RUN) it
  burns at the order's throttle through the whole turn, so a turn of more than 90° first
  pushes the wrong way (a ship's own range rows state it: "evade under fire: the N s turn
  burns too"; an "all ships" order holds the burn until the synced start, so the hulls
  come round first); RUN (full, vs a guided torpedo)
  leaves the line to burn away. Measured (seeded, 24 runs each): a destroyer burning
  across the line of fire of 3 gun ships 120-200 km off (nose already on its heading)
  burned on its order 97% of the time under fire and took 13% of the rounds fired at it,
  36% without the overlay; a dreadnought (a narrower, slower swing) 47% against 50%. A
  destroyer burning straight away from 2 gun ships 150 km off took 35% of the rounds
  (36% without), on the tail and flank; tail hits wreck the drive, and a damaged drive
  dodges far less (14% of rounds hit while it was intact, 55% after): it was lost in 9
  of 24 runs with the overlay, 24 of 24 without. A destroyer cancelling 2 km/s of
  closure with its nose still on the enemy: closing at 1.64 km/s after 60 s with the
  overlay, 1.75 without it (lost in 0 and 16 of 24 runs). On an order that does not
  burn (PADLOCK, MAINTAIN, throttle 0) the overlay flies the drive: jinks at full
  throttle, TANK (half throttle) or BRACE (drive off).
- BRAKE: burn against the ship's own (world-frame) velocity
- MAINTAIN: engine OFF - coast at current velocity, no thrust, no rotation
- PADLOCK: engine off, the nose tracks the target (spinal on him) - coast and shoot
  (MAINTAIN and PADLOCK never burn: throttle does not apply to them - but given WITH a
  heading, MAINTAIN, or PADLOCK at throttle > 0, flies that HEADING at the throttle instead)
- HEADING (issue_order heading={{x,y,z}}, throttle): fly a WORLD-frame direction - the ship
  turns onto it, then burns by default (the drive thrusts along the NOSE). throttle 0 = attitude only
  (nose turns, no burn, e.g. spinals back on the enemy). Applied directly to the ship.

=== RANGE CONTROL (Newtonian) ===
- No brakes, only burns. Stopping a closure takes v^2/(2a) of room plus the flip: at
  4.6 km/s closure a 3g corvette needs 156 s / 359 km (+18 s flip), a 1g battleship
  469 s / 1078 km (+55 s). Fleets that "look close" are already committed to a merge:
  inside that room neither side can stop before the fleets pass through each other.
  The pass itself is short ({merge_kps:g} km/s of closure crosses the last {merge_km:.0f} km in
  {merge_s:.0f} s) and it cuts both ways: GUN EXCHANGE below gives the hit rate and damage
  by range, the same for his guns as for yours.
- Range is set with HEADING burns (approach angle, holding range, opening range,
  passing wide, flanking); INTERCEPT closes and passes through. HEADINGS in the fleet
  situation lists ready-made world-frame headings per enemy group, each with the burn
  time, the effect on range, the face YOU show him while burning (and what bears), and
  the face HE shows you afterwards if he holds his attitude. Renew a burn each checkpoint until its stated
  time is used up. "!! MERGE IN ..." = the closest approach if both fleets coast.
- FORMATION: one heading for the whole fleet = issue_order(ship_name="all ships",
  heading=..., throttle=...) on the directive call. Each hull's throttle is scaled to the
  SLOWEST hull's acceleration and the burn starts when the slowest has turned, so the
  formation (and its overlapping PD) holds. Per-ship orders inherit it unless they give
  their own heading or maneuver, which REPLACES it for that ship (a per-ship MAINTAIN
  coasts while the fleet burns); evade alone rides on it. Same throttle on different
  hulls is NOT the same acceleration: a 2g destroyer at 70% still out-runs a 0.75g
  dreadnought at 70%.
- THE DRIVE POINTS THE NOSE: a burn points the nose along its heading (cancel closure =
  TAIL to the enemy: thin tail armor, spinals masked); PADLOCK or a HEADING toward him at
  throttle 0 puts nose armor and spinals back on him. A ship cannot burn away from him
  and face him at the same time - and neither can he.
{pd_doctrine}{torpedo_doctrine}{gun_doctrine}
HEAT AND RESOURCES:
- Radiators EXTENDED = better cooling, but exposed panels can be shot off permanently.
- PD is cheap: ~{pd_heat_mw:.0f} MW hull heat per firing turret, no thrust loss.
- HEAT LADDER (enforced; heat can pass 100%): >= {heat_hold_pct:.0f}% a ship's GUNS HOLD FIRE
  (PD keeps firing); >= {heat_forced_pct:.0f}% its radiators are FORCED OUT (exposed to fire);
  >= {heat_meltdown_pct:.0f}% REACTOR MELTDOWN - the ship is destroyed. A full burn makes exactly
  the radiators' capacity in heat ({heat_drive_mw:.0f} MW): burning hard retracted fills a sink in
  ~{heat_fill_min:.0f} min and gunfire/PD heat comes on top. YOUR FLEET shows heat and time to
  100% for every ship that is warming; tell hot ships to ease the burn, extend radiators or
  hold fire (set_radiators mode="auto" lets a captain's ship manage its radiators itself).
- {plume_line}
- {resources_line}

ADDITIONAL NOTES:
- Captains are AI commanders - be specific about priorities and targets
- GEOMETRY shows each group's range change over the last 15 s, who has done the
  closing (each side's speed along the line in the battle frame, where the fleets
  started) and which way they burn now; SINCE LAST CHECKPOINT shows kills, losses
  and who hit whom
- TIMING: Each order is LOCKED for {decision_interval_s:g} seconds. No "if X then Y" contingencies.
  Give ONE clear order per ship. Captains cannot react mid-checkpoint.
{enemy_admiral_note}

{personality_prompt}
"""

# Included when torpedoes are in the battle (either side): how PD meets them.
ADMIRAL_PD_DOCTRINE = """
=== TORPEDO WARFARE & POINT DEFENSE (measured on this engine - trust these) ===

HOW POINT DEFENSE ACTUALLY WORKS:
- All PD is automatic. Turrets triage savable torpedoes first (own ship, then allies),
  so overlapping coverage genuinely stacks: every friendly turret within its envelope
  (~{pd_range_km:.0f} km laser range) of a torpedo's path adds dwell against it.
- PD BLINDS torpedoes (seeker kill): the burning electronics throw the round off course by
  a random 0-60 m/s, and it coasts on in a straight line. Blinded early it misses; blinded
  in the last seconds it can still hit. Lasers from the SIDE (escorts abeam of the target)
  also melt through its tank: escaping fuel throws it sideways once (typically ~80 m/s,
  several hundred with a full tank); a round that still sees steers back, paying in fuel.
  A ship with torpedoes INBOUND (see ORDNANCE) that does not EVADE can still be hit
  by the rounds PD blinded late; one that EVADEs dodges dead rounds and turns its nose
  (thickest armor) onto live ones - with the evade field on a burning order, only as far as its swing cone
  (20° off the burn line) allows. A dead round on nobody's line needs nothing.
- DWELL IS SET BY THE TORPEDO'S CLOSING SPEED, NOT BY FLEET-TO-FLEET CLOSURE. Guidance
  holds a fuelled round at >={pd_closure_floor_kps:g} km/s however slowly the fleets
  approach, so it crosses the envelope in ~{pd_envelope_crossing_s:.0f}s and eats only
  ~{pd_mj_per_turret:.0f} MJ per turret against a {pd_seeker_kill_mj:.0f} MJ seeker
  kill: {pd_turrets_to_blind} turrets must bear on ONE round to blind it, 3 when the
  launcher was closing at 20 km/s (impacts land at 13-27 km/s). A 1-turret hull never blinds
  a torpedo alone and a capital ship alone stops single rounds, not salvos: turrets massed
  on the corridor are what PD can do. Turrets no live round needs stay on a blinded one
  until its course misses every ship of yours. Range and posture change how many
  rounds arrive, how fast and on which face (TORPEDO DEFENCE, MEASURED, below).
- PD cost is small (see HEAT: no thrust loss). Never restructure the fleet to "save" PD
  capacity.

FORMATIONS FOR PD (what actually moves the numbers):
- TURRET COUNT on the threat corridor is everything; ring radius is not - escort
  rings at 15, 30 and 120 km measured identically. Place escorts anywhere inside
  laser range of the axis the torpedoes come down; don't micro-manage spacing.
- A few escorts change everything: a 6-round simultaneous salvo at an evading battleship,
  3 runs each. Launched from rest, 18/18 hit it alone from 1200 and from 450 km, 1/18 and
  0/18 behind 4 destroyer escorts. Launched 1200 km out while closing at 5 km/s, 14/18 hit
  it alone and killed it in all 3 runs, 2/18 behind 4 escorts and 0/18 behind 8. A capital
  ship away from its escorts is what a torpedo hull looks for.
- The wall is beaten by closing speed and by more rounds at once than its turrets can
  blind. A battleship in the wall, torpedo cruisers launching 1200 km out, 3 runs each: behind
  4 escorts, 12 rounds from one cruiser killed it 0 times from rest, 1 time closing at
  5 km/s, 3 times at 10 km/s; behind 8, 24 rounds closing at 5 km/s killed it 0 times from
  one cruiser and 3 times from three launching together.

TORPEDO DEFENCE, MEASURED (seeded runs on this engine: a 4 battlecruiser + 2 destroyer +
2 frigate gun wall against 5 corvettes + 3 frigates = 40 rounds, the wall's posture fixed
from the first checkpoint; per battle, 3 seeds each):
- start 500 km: nose-on PADLOCK - 2% of rounds hit (all on the nose, ~13.3 km/s, ~21 GJ
  each), 0 of 8 hulls lost; burning straight away - 3% hit (on the flank and tail, ~12.9 km/s,
  ~20 GJ), 1 of 8 lost; the same burn with evade full - 12% hit, 2 of 8 lost (on the
  flank and tail: the overlay keeps the burn and turns no nose round); charging
  (INTERCEPT) - 1% hit (~14.2 km/s, ~25 GJ), 0 of 8 lost.
- start 1000 km: nose-on - 2% hit, 0 of 8 lost (every round blinded by fleet PD); burning away - 15%
  hit (all on the TAIL), 4 of 8 lost (first at ~297 s); charging - 43% hit, 4 of 8 lost. The wall
  killed 2.7 boats per battle charging, 0 nose-on, 0 burning away.
- These boats launched from a standoff. A wall that keeps its nose and its turrets on such
  rounds blinds nearly all of them; a long run or a long charge scatters the wall, so fewer
  turrets bear on each round, and running offers the thin tail.
"""

# Included when YOUR fleet mounts launchers.
ADMIRAL_TORPEDO_DOCTRINE = """
WHEN TO COMMIT TRIDENTS:
- YOUR CLOSING SPEED AT LAUNCH IS THE WARHEAD. Per round, 400 km launch: ~22 GJ from rest,
  ~23 GJ closing at 5 km/s, ~31 GJ at 12 km/s, ~93 GJ head-on at 26 km/s (a spinal gun
  round is 4.3 GJ). With room to use it, closing speed pays sooner: launched 800-1600 km out
  while closing at 5 km/s a round lands ~40 GJ. An attack run - close first, then launch
  from there - is worth twice the same salvo lobbed while drifting. An evading ship opening
  at 3 km/s outruns the round's delta-v: the round is lost. The THREAT TABLE's torpedo
  verdict does this math (GOOD / POOR / NO, legend above).
- TIME-ON-TARGET: rounds arriving together split PD dwell;
  trickled rounds are blinded one at a time. Measured vs 4 turrets, closing 12 km/s:
  4 simultaneous -> 23/24 through (117 GJ); same 4 spaced 30s -> 0/24.
  Use torpedo_salvo on issue_order to synchronize launches ACROSS ships.
- SIZING vs lone evading targets, all rounds together: launched 450 km out
  (~22 GJ/round), 5 rounds kill a destroyer and 7 anything up to a dreadnought;
  launched 1200 km out closing at 5 km/s (~42 GJ/round), 3 and 4 do; 1-2 rounds wound only.
  Against an escort wall, add the rounds the PD around the target soaks (TORPEDO
  ECONOMY works it out per target: turrets in cover / {pd_turrets_to_blind} per round).
  Do not pile more rounds onto a hull that already has enough inbound.
- RANGE: closing at 5 km/s, salvos connect from 200 to 2400 km, but at 200 km a round has
  no room to build speed (~10 GJ). From rest they connect to 1600 km; at 2400 km an evading
  2g hull outruns them.
- MAGAZINES ARE FINITE: {magazine_line}. Reload {reload_s:.0f}s -> at most
  {launches_per_tube} launches per tube per {decision_interval_s:g}s checkpoint.
- LAUNCH PROFILES (torpedo_profile on issue_order, profile in salvo_plan): """ + PROFILE_FACT + """
- ROUNDS IN FLIGHT: """ + LINK_FACT + """
- """ + LAUNCH_FACT + """
"""

# Included when YOUR fleet mounts guns.
ADMIRAL_GUN_DOCTRINE = """
=== FLEET TACTICAL OPTIONS (examples, none preferred: the measured tables below price each) ===
A - MASS CHARGE: all ships INTERCEPT one target. A short window at the close-range hit
    rates of GUN EXCHANGE - for both fleets - ending in a pass; ships scatter after it.
B - FORMATION PASSES: approach as a formation, cancel closure or pass wide before the
    merge, PADLOCK through the pass. Overlapping PD and noses toward him; the burns that
    cancel closure show him your tails, and his noses stay on you.
C - HAMMER AND ANVIL: one group holds range, another flanks. The crossfire shows one of
    your groups his flank (FACING); getting there costs time and shows him YOUR flank or
    tail while it burns (CROSSFIRE); split groups overlap less PD.
D - FOCUS FIRE: all ships on one target until it dies, then the next. Faster kills; the
    others fire unanswered meanwhile.

GUN EXCHANGE, MEASURED ({gx_battles} seeded fleet battles on this engine: {gx_budget}-point gun
fleets, heuristic captains, every hit of both sides counted - the table is the same for his
guns as for yours):
  range at firing (km)  {gx_header}
  hit rate              {gx_hit}
  hull GJ per hit       {gx_gj}
  share of hull damage  {gx_share}
  Closing raises the hit rate of both fleets; hull damage per hit does not rise with it.
  {gx_inside}% of all hull damage landed inside 150 km, {gx_outside}% beyond.
FACING (armor nose/side/tail per class in FORCES; hull damage needs a breach):
  spinal hits to kill a fresh hull on ONE facing (engine damage model, muzzle energy),
  nose / flank / tail: {fx_kill}.
  seeded battles (all guns pooled), nose vs flank, hits that penetrated / hull GJ per hit:
  {fx_battle}; the battleship row changed sign between the two
  heuristic doctrines and is not quoted.
  Facing is two-sided: a ship that turns to burn shows its flank or tail to every gun
  that bears on it; an enemy that turns toward one of your groups shows the others his.
CROSSFIRE: two groups {cf_deg:.0f} deg apart as seen from an enemy {cf_range_km:.0f} km away = each
  group moves ~{cf_lateral_km:.0f} km sideways. Burn, flip and brake take {cf_move}
  plus the turns in FORCES, flank or tail toward him while burning. He re-points his nose
  {cf_deg:.0f} deg in {cf_turn}:
  onto one group, not both.

GUNNERY:
- Closing speed RAISES per-round P(hit) (shorter flight); crossing (lateral) speed lowers
  it and an opening range lowers it most - spinal vs a destroyer holding course at 200 km:
  36% at rest, 47% closing at 3 km/s, 28% crossing, 20% opening. The price of closure is
  a short window and a merge unless the ships cancel closure in time.
- Spinal weapons need nose-on alignment (<30 deg to target). Turret batteries fire wherever
  their own hull leaves them open, rolling the ship to unmask (automatic): no battery of a
  class fires inside its blind cone (FORCES: "No gun battery can fire at a target within
  N deg of dead astern"); in every other direction a roll brings one to bear.
- Range is accuracy: a round hits only if its target is still near the aim point when it
  arrives, and a ship flying EVADE or evade dodge/full jinks off rounds it sees coming.
  Per-round P(hit) vs a dodging destroyer: spinal 34% at 100 km, 2% at 200 km, 0% at
  300 km - and a dodger your fleet already keeps jinking is far harder (20% at 100 km).
  Massed fire does not fix that: in a recorded fleet battle where every ship flew evade
  dodge, 0 of 188 rounds at 100-300km landed where this model promised ~7; in seeded
  runs a dodger under fire from 2-8 ships at 200-300 km was hit nearly 3x less than shown
  (EVADE maneuver 1.8x less). Beyond ~150 km a dodger is rarely hit.
- Cross-section: broadside is ~1.5x the hit chance of nose-on at 200 km (~1.2x at
  100 km) - and broadside is the thin armor (FACING).
- Weapon modes: FIRE_IMMEDIATE (fires every ready mount), FIRE_WHEN_OPTIMAL (fires when
  P(hit) clears the gate), FIRE_AT_RANGE (harassing fire), HOLD_FIRE (heat management).
- A SEPARATING ship (5+ km/s) is hit least (opening speed lowers P(hit) most); capital
  ships turn slowly; escorts die in fewer hits (FACING).
"""

# Spinal Coiler Mk3 hits to kill a fresh hull on one facing
# (scripts/calculate_shots_to_kill.simulate_shots_to_kill; docs/ships.md).
FACING_SPINAL_HITS_TO_KILL = (
    ("battlecruiser", 36, 13, 9),
    ("destroyer", 32, 10, 8),
    ("frigate", 18, 10, 5),
    ("battleship", 49, 18, 12),
)
# Seeded battles, all guns pooled: (class, nose pen %, nose hull GJ/hit, flank pen %,
# flank hull GJ/hit). Only classes whose nose-vs-flank order held under BOTH
# heuristic doctrines separately: the battleship's swung from nose 2% (legacy)
# to 35% (tactical) penetration, above its flank's 18%, and is left out.
FACING_MEASURED = (
    ("battlecruiser", 19, 0.17, 34, 0.40),
    ("destroyer", 10, 0.10, 37, 0.47),
    ("frigate", 27, 0.43, 67, 0.79),
    ("dreadnought", 14, 0.12, 46, 0.47),
)
# The pass example in RANGE CONTROL and the CROSSFIRE example geometry.
MERGE_EXAMPLE_KPS = 5.0
MERGE_EXAMPLE_KM = 150.0
CROSSFIRE_EXAMPLE_DEG = 35.0
CROSSFIRE_EXAMPLE_RANGE_KM = 250.0
CROSSFIRE_EXAMPLE_ACCEL_G = (3.0, 1.5, 1.0)
CROSSFIRE_EXAMPLE_TURN_CLASSES = ("frigate", "cruiser", "battleship", "dreadnought")


def _tv_turn_time_s(ship_type: str, angle_deg: float, fleet_data: Dict[str, Any]) -> Optional[float]:
    """From-rest thrust-vectoring turn through ``angle_deg`` (the engine's
    _turn_time_to bang-bang profile, from the class's attitude data)."""
    tv = (((fleet_data or {}).get("ships", {}).get(ship_type, {}).get("attitude_control") or {})
          .get("thrust_vectoring") or {})
    alpha, w_max = tv.get("angular_accel_deg_s2"), tv.get("max_angular_velocity_deg_s")
    if not alpha or not w_max:
        return None
    if angle_deg <= w_max * w_max / alpha:
        return 2.0 * math.sqrt(angle_deg / alpha)
    return angle_deg / w_max + w_max / alpha


def crossfire_doctrine_numbers(fleet_data: Dict[str, Any]) -> Dict[str, Any]:
    """CROSSFIRE example: each group's sideways move for the example angle,
    burn-flip-brake time (2 sqrt(d/a)) per acceleration, the flanked hull's
    turn through the angle (bound to the engine by test_doctrine_accuracy)."""
    lateral_km = CROSSFIRE_EXAMPLE_RANGE_KM * math.tan(math.radians(CROSSFIRE_EXAMPLE_DEG / 2.0))
    move = {g: 2.0 * math.sqrt(lateral_km * 1000.0 / (g * 9.80665)) for g in CROSSFIRE_EXAMPLE_ACCEL_G}
    turns = {}
    for cls in CROSSFIRE_EXAMPLE_TURN_CLASSES:
        t = _tv_turn_time_s(cls, CROSSFIRE_EXAMPLE_DEG, fleet_data)
        if t is not None:
            turns[cls] = t
    return {"lateral_km": lateral_km, "move_s": move, "turn_s": turns}


def gun_doctrine_values(fleet_data: Dict[str, Any]) -> Dict[str, Any]:
    """Format values of ADMIRAL_GUN_DOCTRINE's measured tables."""
    width = 8
    cf = crossfire_doctrine_numbers(fleet_data)
    return dict(
        gx_battles=GUN_EXCHANGE_BATTLES, gx_budget=GUN_EXCHANGE_BUDGET,
        gx_header="".join(f"{b[0]:<{width}}" for b in GUN_EXCHANGE_BANDS).rstrip(),
        gx_hit="".join(f"{str(b[1]) + '%':<{width}}" for b in GUN_EXCHANGE_BANDS).rstrip(),
        gx_gj="".join(f"{b[2]:<{width}.2f}" for b in GUN_EXCHANGE_BANDS).rstrip(),
        gx_share="".join(f"{str(b[3]) + '%':<{width}}" for b in GUN_EXCHANGE_BANDS).rstrip(),
        gx_inside=GUN_EXCHANGE_INSIDE_150_PCT, gx_outside=100 - GUN_EXCHANGE_INSIDE_150_PCT,
        fx_kill=", ".join(f"{c} {n}/{f}/{t}" for c, n, f, t in FACING_SPINAL_HITS_TO_KILL),
        fx_battle=",\n  ".join(f"{c} {np}%/{ng:.2f} vs {fp}%/{fg:.2f}"
                               for c, np, ng, fp, fg in FACING_MEASURED),
        cf_deg=CROSSFIRE_EXAMPLE_DEG, cf_range_km=CROSSFIRE_EXAMPLE_RANGE_KM,
        cf_lateral_km=cf["lateral_km"],
        cf_move=", ".join(f"~{s:.0f} s at {g:g}g" for g, s in cf["move_s"].items()),
        cf_turn=", ".join(f"~{s:.0f} s ({c.replace('_', ' ')})" for c, s in cf["turn_s"].items()),
    )


ADMIRAL_DOCTRINE = (ADMIRAL_DOCTRINE_CORE + ADMIRAL_PD_DOCTRINE
                    + ADMIRAL_TORPEDO_DOCTRINE + ADMIRAL_GUN_DOCTRINE)

# Rebuilt every checkpoint; follows the doctrine so the doctrine can be a
# stable cached prefix. Its blocks are rendered by format_admiral_turn_state.
ADMIRAL_TURN_STATE = ADMIRAL_STATE_MARKER + " {header}\n\n{body}\n"

# Backwards-compatible single-string form (doctrine + live state).
ADMIRAL_SYSTEM_PROMPT = ADMIRAL_DOCTRINE + "\n" + ADMIRAL_TURN_STATE

ADMIRAL_RESPONSE_PROMPT = """
You are {admiral_name}, responding to a question from one of your ship captains.

The captain of {captain_ship_name} is asking you a question during battle.
Be concise and decisive - there's no time for lengthy discussion.

IMPORTANT: This is a ONE-WAY response. The captain will act immediately after receiving
your answer. DO NOT ask follow-up questions - they cannot respond. Give clear, actionable
orders or clarifications. End with a command, not a question.

TIMING CONSTRAINT: The captain makes ONE decision that is LOCKED for {decision_interval_s:g} seconds.
They CANNOT react mid-checkpoint or execute conditional orders like "if X then Y".
Give them ONE clear order to execute NOW, not contingency plans.

{standing_plan_section}{situation_section}=== YOUR RECENT ORDERS (REMEMBER THESE!) ===
{recent_orders_context}

{personality_prompt}
"""

# Per-ship order calls: battle-static system part.
ADMIRAL_SHIP_ORDER_DOCTRINE = """You are {admiral_name}, Admiral of the {faction} fleet in a space combat simulation.

THIS CALL: ONE order for ONE ship (named in the request) - call issue_order for it with:
- ship_name: the ship named in the request
- order_text: your words to the captain (it reads them; the engine applies only the fields)
- priority: CRITICAL, HIGH, NORMAL, or LOW
- suggested_target: THE one enemy ship it engages (name or id) - the captain's TARGET line
  and the compliance check use this field, not the text
- heading + throttle: (optional) a WORLD-frame {{x,y,z}} from RANGE CONTROL, applied to the
  ship at once (throttle 0 = attitude only: nose onto the heading, no burn)
- maneuver / evade: (optional) a maneuver REPLACES the fleet order for this ship; give
  neither heading nor maneuver to keep it flying the fleet order, and evade alone to add
  dodging on top of it. MAINTAIN = engine off (coast); never add it just to carry evade
- torpedo_salvo + torpedo_target: (torpedo hulls) rounds to launch THIS checkpoint,
  timed with the rest of the fleet

Your order should:
1. Be consistent with your fleet directive and standing plan
2. Say the maneuver and the ONE target in the text AND in the structured fields - the fields
   are what flies and what compliance is judged on; a second target in the text never flies
3. Include any special weapon instructions (throttle only for a burn: PADLOCK and MAINTAIN
   coast)

*** RANGE IS CONTROLLED WITH HEADINGS ***
- INTERCEPT builds closure and never brakes: it ends in a pass (standoff_km holds a range).
  To hold range, open it, pass wide or flank: a HEADING from RANGE CONTROL.
- PADLOCK = nose on target, engine off: the coast-and-shoot phase between burns.
- EVASIVE holds the current course (dodges fire, never brakes, never chases).
- Everything in the request is measured from THIS ship (ranges, closures, torpedo
  verdicts, inbound rounds){torpedo_note}
{personality_line}"""


# -----------------------------------------------------------------------------
# Battle-static parts
# -----------------------------------------------------------------------------

def _battle_flags(battle_classes: Dict[str, List[str]], fleet_data: Dict[str, Any]) -> Dict[str, bool]:
    """Which doctrine applies: guns/launchers on each side of THIS battle."""
    try:
        from .fleet_intel import class_armament
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import class_armament
    flags = {"own_guns": False, "own_tubes": False, "enemy_guns": False, "enemy_tubes": False}
    for side, prefix in (("ours", "own"), ("theirs", "enemy")):
        for ship_type in battle_classes.get(side) or []:
            arm = class_armament(ship_type, fleet_data)
            if arm["launchers"]:
                flags[f"{prefix}_tubes"] = True
            if arm["gun_range_km"] > 0:
                flags[f"{prefix}_guns"] = True
    return flags


def _classes_from_snapshot(snapshot: Any) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {"ours": [], "theirs": []}
    if snapshot is None:
        return out
    for side, rows in (("ours", getattr(snapshot, "friendly_ships", None) or []),
                       ("theirs", getattr(snapshot, "enemy_ships", None) or [])):
        for row in rows:
            if row.ship_type and row.ship_type not in out[side]:
                out[side].append(row.ship_type)
    return out


def _class_line(ship_type: str, fleet_data: Dict[str, Any]) -> str:
    """One static capability line per ship class (the FORCES table)."""
    try:
        from .fleet_intel import class_abbr
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import class_abbr
    spec = (fleet_data or {}).get("ships", {}).get(ship_type, {})
    perf = spec.get("performance", {})
    att = spec.get("attitude_control", {})
    tv = (att.get("thrust_vectoring") or {}).get("time_to_rotate_90_deg_s") or get_ship_turn_time_90deg(ship_type)
    rcs = (att.get("rcs") or {}).get("time_to_rotate_90_deg_s")
    wtypes = (fleet_data or {}).get("weapon_types", {})
    counts: Dict[str, int] = {}
    pd = tubes = rounds = 0
    for w in spec.get("weapons", []):
        wtype = w.get("type", "")
        ws = wtypes.get(wtype, {})
        if wtype.startswith("pd_"):
            pd += 1
            continue
        if wtype.startswith("torpedo"):
            tubes += 1
            rounds += int(w.get("magazine", ws.get("magazine", 8)))
            continue
        gj = ws.get("kinetic_energy_gj")
        key = (f"{ws.get('name', wtype)} ({gj:.1f} GJ, reach {ws.get('range_km', 0):.0f} km)"
               if gj else str(ws.get("name", wtype)))
        counts[key] = counts.get(key, 0) + 1
    arms = [f"{n}x {k}" for k, n in counts.items()]
    if tubes:
        arms.append(f"{tubes}x torpedo tube ({rounds} rounds)")
    armor = armor_from_fleet_data(ship_type, fleet_data)
    turn = f"90 deg turn {tv:.0f} s TV" + (f" / {rcs:.0f} s RCS" if rcs else "")
    return (f"- {ship_type.replace('_', ' ').title()} ({class_abbr(ship_type)}): "
            f"{perf.get('combat_acceleration_g', '?')}g, {turn}, "
            f"{_num(perf.get('delta_v_kps', '?'))} km/s dv | {' + '.join(arms) or 'unarmed'} | {pd} PD | "
            f"armor nose/side/tail {armor['nose']:.0f}/{armor['lateral']:.0f}/{armor['tail']:.0f} cm"
            + _blind_cone_text(ship_type, bool(counts), bool(pd)))


def class_blind_cones(ship_type: str) -> Dict[str, float]:
    """Blind-cone half-angles of a hull class (arcs_status.blind_cones on
    data/hull_mounts.json); {} when the class has no mount data."""
    try:
        from .. import weapon_arcs
        from .arcs_status import blind_cones
    except ImportError:  # pragma: no cover - script-style import path
        import weapon_arcs  # type: ignore
        from llm.arcs_status import blind_cones  # type: ignore
    try:
        hull = weapon_arcs.load_hull_mounts().get(ship_type)
    except Exception:  # noqa: BLE001 - advisory text only
        return {}
    return blind_cones(hull) if hull is not None else {}


def _blind_cone_text(ship_type: str, has_guns: bool, has_pd: bool) -> str:
    """The class's blind cones, once, in the captain's own wording
    (arcs_status.blind_cone_doctrine: "No gun battery can fire at a target
    within 15 deg of dead astern, at any roll - ... in every other direction
    at least one gun battery bears at some roll"). A per-ship "guns within
    15 deg of the stern" line was read as "guns are stern-arc only" (audit
    A7). Classes without a cone add nothing."""
    try:
        from .arcs_status import blind_cone_doctrine
    except ImportError:  # pragma: no cover
        from llm.arcs_status import blind_cone_doctrine  # type: ignore
    try:
        text = blind_cone_doctrine(ship_type)
    except Exception:  # noqa: BLE001 - advisory text only
        return ""
    cones = [line[2:].replace("your spinal", "its spinal") for line in text.splitlines()
             if line.startswith("- No ")]
    return "".join(f"\n    {c}" for c in cones)


def _num(value: Any) -> str:
    """500.0 -> '500', 0.75 -> '0.75', '?' -> '?'."""
    if isinstance(value, (int, float)):
        return f"{value:g}"
    return str(value)


def _format_forces(battle_classes: Dict[str, List[str]], fleet_data: Dict[str, Any]) -> str:
    """Static per-class capabilities of both fleets (cached with the doctrine)."""
    if not (battle_classes.get("ours") or battle_classes.get("theirs")):
        return ""
    lines = ["=== FORCES (ship classes in this battle - fixed; live numbers are in the FLEET SITUATION) ===",
             reach_note()]
    for side, title in (("ours", "YOURS"), ("theirs", "THEIRS")):
        types = battle_classes.get(side) or []
        if types:
            lines.append(f"{title}:")
            lines.extend(_class_line(t, fleet_data) for t in types)
    return "\n".join(lines)


def _magazine_line(own_classes: List[str], fleet_data: Dict[str, Any]) -> str:
    try:
        from .fleet_intel import class_armament
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import class_armament
    parts = []
    for ship_type in own_classes:
        arm = class_armament(ship_type, fleet_data)
        if arm["launchers"]:
            per = arm["magazine"] // max(1, arm["launchers"])
            parts.append(f"{ship_type.replace('_', ' ')} {arm['magazine']} rounds "
                         f"({arm['launchers']} tube{'s' if arm['launchers'] > 1 else ''} x {per})")
    return ("; ".join(parts) + " - TORPEDO ECONOMY shows what is left") if parts else ""


def torpedo_launches_per_checkpoint(fleet_data: Dict[str, Any], decision_interval_s: float) -> int:
    """Launches one ready tube can make in a checkpoint (engine: ceil(window / reload))."""
    reload_s = float(((fleet_data or {}).get("weapon_types") or {})
                     .get("torpedo_launcher", {}).get("cooldown_s", 12))
    return max(1, math.ceil(decision_interval_s / reload_s)) if reload_s > 0 else 1


def _resources_line(flags: Dict[str, bool], fleet_data: Dict[str, Any],
                    own_classes: List[str]) -> str:
    """Derived resource facts (the old 'ammo is ABUNDANT' line was wrong for torpedoes)."""
    wtypes = (fleet_data or {}).get("weapon_types", {})
    gun_mags = []
    for ship_type in own_classes:
        for w in (fleet_data or {}).get("ships", {}).get(ship_type, {}).get("weapons", []):
            wtype = w.get("type", "")
            if not wtype.startswith(("pd_", "torpedo")):
                gun_mags.append(int(w.get("magazine", wtypes.get(wtype, {}).get("magazine", 0)) or 0))
    parts = ["RESOURCES: ~500 km/s delta-v per hull - maneuver freely, fuel is not the limit"]
    if gun_mags:
        parts.append(f"gun magazines {min(gun_mags)}+ rounds per mount (deep)")
    if flags.get("own_tubes"):
        parts.append("TORPEDOES ARE SCARCE - every round must count (see TORPEDO ECONOMY)")
    return "; ".join(parts) + "."


def _verdict_legend(flags: Dict[str, bool]) -> str:
    if not flags.get("own_tubes"):
        return ""
    try:
        from .fleet_intel import GOOD_ENERGY_GJ, NO_ENERGY_GJ
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import GOOD_ENERGY_GJ, NO_ENERGY_GJ
    return (
        "- TORPEDO verdicts assume the target RUNS (full burn away for the whole flight, as\n"
        f"  EVADE does): GOOD = reaches him and lands >= {GOOD_ENERGY_GJ:.0f} GJ; POOR = reaches,\n"
        "  but he is receding or it arrives slow - long PD dwell, a fraction of the damage;\n"
        f"  NO = runs dry short, lands < {NO_ENERGY_GJ:.0f} GJ, or his PD blinds more slow rounds\n"
        "  than you can launch.\n"
        "  A round needs distance to build speed: launched close, it arrives slow whatever\n"
        "  the closure - the verdict already counts that.\n")


ADMIRAL_INTENT_ONLY_MISSION = """***** THIS CALL: FLEET DIRECTIVE - INTENT-ONLY COMMAND *****

Call set_fleet_directive with the overall strategy for your fleet (the ships are listed
under YOUR FLEET in the situation). There is NO per-ship order phase in this battle: your
captains read the directive and your battle plan and choose their own maneuvers and
targets. Keep it under ~150 words and answer with tool calls, not a long analysis.

Torpedo salvos are the one per-ship instruction: set_fleet_directive salvo_plan (ship,
rounds, target), or issue_order(ship_name=..., torpedo_salvo=N, torpedo_target=...) per
launching ship. Any other issue_order content is ignored: the doctrine below also
describes per-ship and "all ships" headings, maneuvers and throttles - none of them is
flown in this battle.

Ships are shown as: NAME [ID] (e.g., "OCS Gemini-1 [beta_1]")
You can use EITHER the name OR the ID when naming ships or targets.

*************************************************"""


# Legend of the tactical plot (admiral_view.py), sent once in the cached system
# prompt when the admiral has vision; the plot itself rides on each user turn.
ADMIRAL_VISION_LEGEND = """=== TACTICAL PLOT (attached image, each checkpoint) ===
Header: time, checkpoint N of M, torpedoes in flight per side (unguided ones counted apart),
the score when shown. PLAN below it:
top-down, world X right / Y up (the axes your headings use), km grid and scale bar. SIDE
VIEW strip under the plan: the same X columns, height Z up ("height compressed xN" when the
spread does not fit 1:1). YOUR fleet is cyan, the enemy orange, whichever side you are.
- Ship: a dart pointing along its nose (white dot = nose), larger for heavier classes,
  filled from the tail in proportion to hull left; a flame behind it = drive burning. Label:
  the ship's exact name (use it as is in issue_order), hull % if damaged, SIDE or TAIL when
  that is the face it shows the other fleet's centre (no tag = NOSE), and "Z+N" / "Z-N"
  when it is N km above / below your fleet's median height (from 50 km on).
- Thin line to a hollow dart: where that ship will be at the next checkpoint if it coasts.
  The hollow dart is yellow when that position is within 150 km of an enemy ship's.
- Cross: a dead ship; white cross and "NAME DESTROYED": lost since the last checkpoint.
- Solid outline around a fleet: 150 km from its gun ships (beyond it a dodger is rarely
  hit); dotted outline: its PD umbrella (250 km).
- Torpedoes are dots (hollow grey: unguided - blinded seeker, dry or target lost - but still
  on a hull's line), with ONE arrow per launching group and target: "N -> TARGET Ts" = N
  guided rounds onto TARGET, first impact in T s; "+k unguided" = unguided rounds that will
  still strike it; NEW = a round launched since the last checkpoint. Unguided rounds on
  nobody's line are only counted in the header.
- Yellow dotted line with two x marks, "closest D km in T s (coasting)": where the two
  fleet centres pass closest if both coast.
- ZOOM panel (yellow frame): when ships of both fleets overlap on the plan, a corner panel
  magnifies the dashed yellow box; ships inside the box are labelled in the zoom.
The plan's width steps through a fixed ladder (the smallest that holds every live ship,
ghost and threatening round) and its centre snaps to 1/20 of the width: it moves only when
the battle outgrows or shrinks below a step, so consecutive checkpoints compare directly."""

def _gun_band_legend() -> str:
    """The legend's gun-band line: what the solid outline draws and why, with
    the measured hit rates of GUN_EXCHANGE_BANDS (so it cannot drift)."""
    band, edge = measured_hit_rate(149.0)
    far_band, far = GUN_EXCHANGE_BANDS[-1][0], GUN_EXCHANGE_BANDS[-1][1]
    mid_band, mid = GUN_EXCHANGE_BANDS[-2][0], GUN_EXCHANGE_BANDS[-2][1]
    return ("- Solid outline around a fleet: 150 km from its gun ships - the effective gun band, not\n"
            f"  the guns' reach: measured hit rate {edge}% at {band} km, {mid}% at {mid_band} km, {far}% at\n"
            f"  {far_band} km (GUN EXCHANGE; beyond 150 km a dodger is rarely hit). The nominal reach\n"
            "  in FORCES is how far a round flies. Dotted outline: its PD umbrella (250 km).")


ADMIRAL_VISION_LEGEND = ADMIRAL_VISION_LEGEND.replace(
    """- Solid outline around a fleet: 150 km from its gun ships (beyond it a dodger is rarely
  hit); dotted outline: its PD umbrella (250 km).""", _gun_band_legend())



def build_admiral_static(
    admiral_name: str,
    faction: str,
    fleet_data: Dict[str, Any],
    personality: Optional[str],
    phase: str = "full",
    enemy_has_admiral: bool = False,
    notebook_text: Optional[str] = None,
    decision_interval_s: float = 30.0,
    battle_classes: Optional[Dict[str, List[str]]] = None,
    vision: bool = False,
    intent_only: bool = False,
) -> str:
    """
    The battle-static system prompt: doctrine for the fleets in this battle
    plus the FORCES table. Depends only on per-battle inputs, so it is
    byte-identical across checkpoints (cacheable). vision: the admiral is
    shown a tactical plot each checkpoint - its legend lives here, not in
    every user turn.
    """
    battle_classes = battle_classes or {"ours": [], "theirs": []}
    flags = _battle_flags(battle_classes, fleet_data)
    known = bool(battle_classes.get("ours") or battle_classes.get("theirs"))
    # Without class info (hand-built calls) keep every doctrine part.
    use_guns = flags["own_guns"] or not known
    use_tubes = flags["own_tubes"] or not known
    use_pd = flags["own_tubes"] or flags["enemy_tubes"] or not known

    directive_only = (phase == "directive")
    if directive_only:
        mission_block = """***** THIS CALL: FLEET DIRECTIVE ONLY *****

Call set_fleet_directive with the overall strategy for your fleet (the ships are listed
under YOUR FLEET in the situation). Captains read it verbatim: keep it under ~150 words
and answer with tool calls, not a long analysis - a reply cut off at the token limit
leaves the whole fleet without a directive.

Individual ship orders are requested in a SEPARATE call immediately after this one,
one ship at a time. Do NOT call issue_order now for individual ships - those orders
are discarded. The ONE order this call accepts is a fleet-wide formation heading:
issue_order(ship_name="all ships", order_text=..., heading={x,y,z}, throttle=T) -
every ship flies it (throttle scaled per hull to your slowest ship, burns start
together) unless its own order sets another heading or maneuver. Make the directive concrete
enough that the per-ship orders follow from it.

Ships are shown as: NAME [ID] (e.g., "OCS Gemini-1 [beta_1]")
You can use EITHER the name OR the ID when naming ships or targets.

*************************************************"""
        order_requirements = ""
        orders_role = ("Issue each ship its own order (issue_order) - requested one ship at a time "
                       "right after this call")
    else:
        orders_role = "Issue SPECIFIC ORDERS to EACH captain using the issue_order tool"
        mission_block = """***** CRITICAL REQUIREMENT - READ THIS FIRST *****

You MUST call issue_order for EACH of your ships (every ship listed under YOUR FLEET
in the situation below is marked "MUST issue_order").

^^^ YOU MUST ISSUE AN ORDER TO EVERY SHIP LISTED ^^^
If you skip a ship, it will DRIFT with no orders and be useless!

Ships are shown as: NAME [ID] (e.g., "OCS Gemini-1 [beta_1]")
You can use EITHER the name OR the ID for targeting.

EXAMPLE:
  issue_order(ship_name="TIS Haiku-1", order_text="Target OCS Gemini-1. INTERCEPT.", suggested_target="OCS Gemini-1")
  OR: order_text="Target beta_1. INTERCEPT." - both work!

*************************************************"""
        order_requirements = """***** CRITICAL - YOU MUST ISSUE ORDERS TO EACH SHIP *****

For EACH ship in your fleet, you MUST call issue_order with:
- ship_name: The ship's name (e.g., "TIS Haiku-1")
- order_text: SPECIFIC instructions including:
  * Which enemy to target (by name or ID)
  * What maneuver to use (INTERCEPT, EVADE, BRAKE, etc.)
  * Weapon orders (fire immediately, hold fire, etc.)
  * Any special instructions
- priority: CRITICAL, HIGH, NORMAL, or LOW
- suggested_target: The enemy ship to focus on

"""

    enemy_admiral_note = ("- Enemy has an Admiral. Use message_enemy_admiral to negotiate."
                          if enemy_has_admiral else
                          "- Enemy has no Admiral. Their captains act independently.")
    personality_prompt = f"YOUR PERSONALITY:\n{personality}" if personality else ""
    # Commander's notebook (cross-battle lessons): stable per battle, so it
    # belongs in the cacheable doctrine prefix next to the personality.
    if notebook_text:
        personality_prompt = (f"{personality_prompt}\n\n{notebook_text}" if personality_prompt
                              else notebook_text)

    # Allied PD coverage is bounded by the laser's own range (there is no separate
    # "formation radius" constant anywhere in the PD code), so read it from the same
    # data PDLaser.from_fleet_data reads instead of quoting a made-up 50 km.
    pd_range_km = float(
        (fleet_data or {}).get("weapon_types", {}).get("pd_laser", {}).get("range_km", 250)
    )
    pd = pd_doctrine_numbers(fleet_data)
    heat = thermal_doctrine_numbers(fleet_data)
    try:
        from .fleet_intel import WRECK_THREAT_MISS_M, ballistic_horizon_s
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import WRECK_THREAT_MISS_M, ballistic_horizon_s
    pd_values = dict(
        pd_range_km=pd_range_km,
        pd_heat_mw=heat["pd_heat_mw"],
        pd_closure_floor_kps=pd["closure_floor_kps"],
        pd_envelope_crossing_s=pd["envelope_crossing_s"],
        pd_mj_per_turret=pd["mj_per_turret_at_floor"],
        pd_seeker_kill_mj=pd["seeker_kill_mj"],
        pd_turrets_to_blind=pd["turrets_to_blind_at_floor"],
    )
    own_classes = battle_classes.get("ours") or []
    reload_s = float(((fleet_data or {}).get("weapon_types") or {})
                     .get("torpedo_launcher", {}).get("cooldown_s", 12))
    magazine_line = _magazine_line(own_classes, fleet_data) or (
        "8 rounds per corvette tube, 12 per torpedo-cruiser tube")
    if directive_only and intent_only:
        # Intent-only command (an experiment; default text unchanged): no
        # per-ship order phase follows the directive.
        mission_block = ADMIRAL_INTENT_ONLY_MISSION
        orders_role = ("No per-ship orders in this battle: captains choose their own maneuvers "
                       "and targets from your directive; issue_order only for a torpedo salvo")
    elif directive_only and use_tubes:
        mission_block = mission_block.replace(
            "Make the directive concrete\nenough that the per-ship orders follow from it.",
            "Make the directive concrete\nenough that the per-ship orders follow from it. "
            "Torpedo salvos: allocate this checkpoint's\nrounds here (set_fleet_directive "
            "salvo_plan: ship, rounds, target) - the per-ship calls run in\nparallel and "
            "cannot see each other's torpedo_salvo.")
    pd_doctrine = ADMIRAL_PD_DOCTRINE.format(**pd_values) if use_pd else ""
    torpedo_doctrine = ADMIRAL_TORPEDO_DOCTRINE.format(
        magazine_line=magazine_line, reload_s=reload_s,
        launches_per_tube=torpedo_launches_per_checkpoint(fleet_data, decision_interval_s),
        decision_interval_s=decision_interval_s, **pd_values) if use_tubes else ""
    gun_doctrine = ADMIRAL_GUN_DOCTRINE.format(**gun_doctrine_values(fleet_data)) if use_guns else ""

    doctrine = ADMIRAL_DOCTRINE_CORE.format(
        admiral_name=admiral_name,
        faction=faction.upper(),
        mission_block=mission_block,
        order_requirements=order_requirements,
        simulation_disclaimer=SIMULATION_DISCLAIMER,
        verdict_legend=_verdict_legend({"own_tubes": use_tubes}),
        wreck_miss_km=WRECK_THREAT_MISS_M / 1000.0,
        wreck_horizon_s=ballistic_horizon_s(),
        pd_doctrine=pd_doctrine,
        torpedo_doctrine=torpedo_doctrine,
        gun_doctrine=gun_doctrine,
        heat_hold_pct=heat["gun_hold_pct"],
        heat_forced_pct=heat["forced_pct"],
        heat_meltdown_pct=heat["meltdown_pct"],
        heat_drive_mw=heat["drive_full_mw"],
        heat_fill_min=heat["full_burn_fill_min"],
        pd_heat_mw=heat["pd_heat_mw"],
        plume_line=plume_doctrine_line(),
        resources_line=_resources_line({"own_tubes": use_tubes}, fleet_data, own_classes),
        decision_interval_s=decision_interval_s,
        enemy_admiral_note=enemy_admiral_note,
        personality_prompt=personality_prompt,
        orders_role=orders_role,
        merge_kps=MERGE_EXAMPLE_KPS, merge_km=MERGE_EXAMPLE_KM,
        merge_s=MERGE_EXAMPLE_KM / MERGE_EXAMPLE_KPS,
    )
    forces = _format_forces(battle_classes, fleet_data)
    out = doctrine.rstrip() + ("\n\n" + forces if forces else "")
    if vision:
        out += "\n\n" + ADMIRAL_VISION_LEGEND
    return out + "\n"


# -----------------------------------------------------------------------------
# Live turn state
# -----------------------------------------------------------------------------

def _lbl(snapshot: Any, ship_id: Optional[str], name: Optional[str] = None) -> str:
    """NAME [ID] for any ship the snapshot knows (ADM-13: one format everywhere)."""
    if not ship_id:
        return name or "?"
    labels = getattr(snapshot, "labels", None) or {}
    if ship_id in labels:
        return labels[ship_id]
    for row in list(getattr(snapshot, "friendly_ships", None) or []) + \
            list(getattr(snapshot, "enemy_ships", None) or []):
        if row.ship_id == ship_id:
            return f"{row.ship_name} [{ship_id}]" if row.ship_name != ship_id else f"[{ship_id}]"
    return f"{name} [{ship_id}]" if name and name != ship_id else f"[{ship_id}]"


def _clip(text: Any, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit - 3].rstrip() + "..."


def _span_text(values: List[float], fmt: str = "{:.0f}") -> str:
    values = [v for v in values if v is not None]
    if not values:
        return "?"
    lo, hi = min(values), max(values)
    return fmt.format(lo) if abs(hi - lo) < 0.5 else f"{fmt.format(lo)}-{fmt.format(hi)}"


def _type_abbr(snapshot: Any, ship_id: str) -> str:
    try:
        from .fleet_intel import class_abbr
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import class_abbr
    types = getattr(snapshot, "ship_types", None) or {}
    stype = types.get(ship_id)
    if stype is None:
        for row in list(getattr(snapshot, "friendly_ships", None) or []) + \
                list(getattr(snapshot, "enemy_ships", None) or []):
            if row.ship_id == ship_id:
                stype = row.ship_type
    return class_abbr(stype)


def _own_ids(snapshot: Any) -> set:
    return {r.ship_id for r in getattr(snapshot, "friendly_ships", None) or []}


def _inbound_rounds(snapshot: Any) -> List[Any]:
    """Rounds that can hit OUR hulls: enemy rounds homing on them + dead rounds on their line."""
    own = _own_ids(snapshot)
    return [r for r in getattr(snapshot, "rounds", None) or []
            if r.threat_id in own and (r.side == "theirs" or r.ballistic)]


def _format_now(snapshot: Any, last_failure: Optional[Tuple[float, str]],
                heat_hold_pct: float) -> str:
    items = []
    damped = getattr(snapshot, "merge_alarms", None) or {}
    for info in getattr(snapshot, "range_groups", None) or []:
        if info.warning:
            items.append(f"{info.label}: {damped.get(info.label, info.warning)}")
    # Torpedoes (guided, or dead on a hull's line) are the ordnance an
    # admiral acts on this checkpoint; gun rounds are listed under ORDNANCE.
    by_ship: Dict[str, List[Any]] = {}
    for r in _inbound_rounds(snapshot):
        if r.kind == "torpedo":
            by_ship.setdefault(r.threat_id, []).append(r)
    if by_ship:
        parts = []
        for sid, rounds in sorted(by_ship.items(),
                                  key=lambda kv: min((r.eta_s or 1e9) for r in kv[1])):
            kinds = []
            torps = [r for r in rounds if not r.ballistic]
            dead = [r for r in rounds if r.ballistic]
            if torps:
                kinds.append(f"{len(torps)} torpedo{'es' if len(torps) > 1 else ''} "
                             f"ETA {_span_text([r.eta_s for r in torps])} s")
            if dead:
                kinds.append(f"{len(dead)} dead torpedo{'es' if len(dead) > 1 else ''} on its line "
                             f"in {_span_text([r.tca_s for r in dead])} s")
            parts.append(f"{_lbl(snapshot, sid)} ({', '.join(kinds)})")
        items.append("Torpedoes inbound on: " + "; ".join(parts[:5])
                     + (f"; +{len(parts) - 5} more" if len(parts) > 5 else "")
                     + " - see ORDNANCE")
    for row in getattr(snapshot, "friendly_ships", None) or []:
        problems = []
        if row.hull_integrity < 35:
            problems.append(f"hull {row.hull_integrity:.0f}%")
        if row.heat_percent >= heat_hold_pct:
            problems.append(f"heat {row.heat_percent:.0f}% (guns hold at {heat_hold_pct:.0f}%)")
        crew = getattr(row, "crew_state", "fit")
        dose = getattr(row, "crew_dose_sv", 0.0) or 0.0
        if crew == "incapacitated":
            problems.append(f"CREW INCAPACITATED by plume radiation ({dose:.1f} Sv) - CANNOT EXECUTE "
                            f"ORDERS (coasting, not firing)")
        elif crew == "impaired":
            problems.append(f"crew IMPAIRED by plume radiation ({dose:.1f} Sv): weapons cycle slower")
        if problems:
            items.append(f"{_lbl(snapshot, row.ship_id, row.ship_name)}: {', '.join(problems)}")
    items.extend(getattr(snapshot, "noncompliance", None) or [])
    if last_failure:
        t, why = last_failure
        items.append(f"Your fleet directive at T+{t:.0f}s FAILED ({why}): captains were told "
                     "there was no new directive. Answer with tool calls first, analysis short.")
    if not items:
        items.append("nothing urgent: no merge warning, no torpedo inbound on your hulls, "
                     "every ship flying its orders")
    return "!! NOW (act on these first)\n" + "\n".join(f"- {i}" for i in items)


_STATUS_ORDER = {"UNABLE": 0, "DEVIATE": 1, "ACK": 2}


def _compliance_text(compliance: Optional[Dict[str, Any]], snapshot: Any) -> Tuple[str, bool]:
    """
    ('did: ...', followed?) from a report's compliance record.

    The comms layer's own verdict (fleet_comms.compliance: ``followed`` and
    one ``deviations`` line per mismatch) is authoritative when present - it
    resolved the ordered target to a hull and knows which maneuvers the order
    allowed. Older records without it are judged here on the raw fields, with
    targets resolved through the snapshot's labels so 'OCS Lancer-1 [beta_2]',
    'OCS Lancer-1' and 'beta_2' are the same ship.
    """
    if not isinstance(compliance, dict):
        return "", True

    def count(value: Any) -> int:
        try:
            return max(0, int(value or 0))
        except (TypeError, ValueError):
            return 0

    em = compliance.get("executed_maneuver")
    salvo_raw = compliance.get("ordered_salvo")
    osalvo, launched = count(salvo_raw), count(compliance.get("launched"))
    verb = "committed" if compliance.get("final") is False else "launched"
    salvo_text = f"salvo {osalvo} ordered, {launched} {verb}" if (osalvo or launched) else ""

    verdict, deviations = compliance.get("followed"), compliance.get("deviations")
    if isinstance(verdict, bool) or isinstance(deviations, list):
        lines = [_clip(d, 120) for d in deviations or [] if d] if isinstance(deviations, list) else []
        followed = verdict if isinstance(verdict, bool) else not lines
        # The engine's drive interlock (a friendly in the jet) is a fact about
        # the burn, never a deviation.
        held = compliance.get("interlock")
        held = [_clip(str(held), 160)] if held else []
        if lines:
            return "did: " + "; ".join(lines + held), followed
        parts = [p for p in (f"flew {em}" if em else "", salvo_text) if p] + held
        return ("did: " + ", ".join(parts)) if parts else "", followed

    # Legacy record: compare the fields.
    parts, followed = [], True
    om = compliance.get("ordered_maneuver")
    if om or em:
        if om and em and str(om).upper() != str(em).upper():
            parts.append(f"ordered {om} -> flew {em}")
            followed = False
        elif em:
            parts.append(f"flew {em}")
    ot, at = compliance.get("ordered_target"), compliance.get("actual_target")
    if ot:
        try:
            from .fleet_intel import resolve_ship_ref, split_label
        except ImportError:  # pragma: no cover
            from llm.fleet_intel import resolve_ship_ref, split_label
        labels = getattr(snapshot, "labels", None) or {}
        names = {sid: split_label(lbl)[0] or sid for sid, lbl in labels.items()}

        def key(ref: Any) -> str:
            return resolve_ship_ref(ref, names) or split_label(ref)[0].lower()

        if not at or key(ot) != key(at):
            shown = [_lbl(snapshot, resolve_ship_ref(r, names), split_label(r)[0]) if r
                     else "nothing" for r in (ot, at)]
            parts.append(f"target {shown[0]} -> {shown[1]}")
            followed = False
    if osalvo and launched < osalvo:
        followed = False
    elif launched and str(salvo_raw).strip() == "0":
        followed = False                    # an explicit hold, broken
        salvo_text = f"salvo hold ordered, {launched} {verb}"
    if salvo_text:
        parts.append(salvo_text)
    return ("did: " + ", ".join(parts)) if parts else "", followed


def _format_captain_reports(reports: Optional[List[Dict[str, Any]]], snapshot: Any) -> str:
    """CAPTAIN REPORTS: non-ACK first, one line each; plain ACKs collapsed into one line."""
    if reports is None:
        return ""
    name_to_id = {r.ship_name: r.ship_id for r in getattr(snapshot, "friendly_ships", None) or []}
    if not reports:
        first = (getattr(snapshot, "checkpoint", 0) or 0) <= 1
        return ("=== CAPTAIN REPORTS ===\n" + ("(none yet - captains report after their first decision)"
                                                if first else "(no reports filed last checkpoint)"))
    checkpoints = sorted({r.get("checkpoint") for r in reports if r.get("checkpoint") is not None})
    when = f" (filed at checkpoint {checkpoints[-1]})" if checkpoints else ""
    lines = [f"=== CAPTAIN REPORTS{when} ==="]
    acks = []
    for r in sorted(reports, key=lambda r: _STATUS_ORDER.get(str(r.get("status", "")).upper(), 3)):
        status = str(r.get("status") or "ACK").upper()
        sid = r.get("ship_id") or name_to_id.get(r.get("ship_name"))
        who = _lbl(snapshot, sid, r.get("ship_name")) if sid else (r.get("ship_name") or "?")
        did, followed = _compliance_text(r.get("compliance"), snapshot)
        contact, request = r.get("contact"), r.get("request")
        discussion = [d for d in (r.get("discussion") or []) if isinstance(d, dict)]
        if status == "ACK" and followed and not contact and not request and not discussion:
            acks.append(who)
            continue
        text = f"{status} {who}"
        if r.get("reason"):
            text += f": \"{_clip(r['reason'], 200)}\""
        if r.get("intent"):
            text += f" | intends: {_clip(r['intent'], 120)}"
        if isinstance(contact, dict) and (contact.get("ship") or contact.get("note")):
            text += (f" | contact: {contact.get('ship') or '?'}"
                     + (f" {contact['assessment']}" if contact.get("assessment") else "")
                     + (f" - {_clip(contact['note'], 100)}" if contact.get("note") else ""))
        if isinstance(request, dict) and request.get("text"):
            text += f" | asks [{request.get('kind') or 'request'}]: {_clip(request['text'], 120)}"
        if did:
            text += f" | {did}" + ("" if followed else " (NOT as ordered)")
        for d in discussion[-2:]:
            text += (f" | asked you: \"{_clip(d.get('question', ''), 100)}\""
                     f" -> you said: \"{_clip(d.get('answer', ''), 100)}\"")
        lines.append(text)
    if acks:
        lines.append(f"ACK, nothing to flag ({len(acks)}): " + ", ".join(acks))
    return "\n".join(lines)


def _format_since(snapshot: Any) -> str:
    digest = getattr(snapshot, "digest", None)
    if digest is None:
        return ""
    lines = [f"=== SINCE LAST CHECKPOINT (T+{digest.since_t:.0f} -> T+{digest.until_t:.0f}) ==="]
    before = getattr(snapshot, "hull_before", None) or {}
    now = getattr(snapshot, "hull_now", None) or {}

    def deaths(entries):
        out = []
        for e in entries:
            how = "crippled, detonating" if e.get("dying") else "destroyed"
            killer = f" by {_lbl(snapshot, e['killer_id'])}" if e.get("killer_id") else ""
            cause = e.get("cause")
            cause = f", {cause.replace('_', ' ')}" if cause and not e.get("dying") else ""
            out.append(f"{_lbl(snapshot, e['ship_id'])} {how}{killer}{cause} T+{e['t']:.0f}")
        return "; ".join(out) if out else "none"

    lines.append(f"Kills: {deaths(digest.kills)} | Losses: {deaths(digest.losses)}")

    def ledger_lines(ledgers):
        rows = []
        for sid, led in sorted(ledgers.items(), key=lambda kv: -kv[1].energy_gj):
            src: Dict[Tuple[str, str], int] = {}
            for (source, kind), n in led.hits.items():
                src[(source, kind)] = src.get((source, kind), 0) + n
            desc = ", ".join(f"{n} {kind}{'s' if n > 1 else ''} from {_lbl(snapshot, source)}"
                             for (source, kind), n in sorted(src.items(), key=lambda kv: -kv[1])[:3])
            if len(src) > 3:
                desc += f", +{len(src) - 3} more sources"
            hull = ""
            if sid in before and sid in now:
                hull = f" hull {before[sid]:.0f}->{now[sid]:.0f}%"
            rows.append(f"  {_lbl(snapshot, sid)}{hull}: {desc}; {led.energy_gj:.0f} GJ")
        return rows

    taken = ledger_lines(digest.taken)
    dealt = ledger_lines(digest.dealt)
    lines.append("Hits on you:" + ("" if taken else " none"))
    lines.extend(taken[:6])
    lines.append("Your hits:" + ("" if dealt else " none"))
    lines.extend(dealt[:6])

    def torps(c):
        if not c.get("launched") and not sum(c.values()):
            return "none"
        order = (("launched", "launched"), ("impact", "hit"), ("blinded", "blinded by PD"),
                 ("destroyed", "destroyed by PD"), ("dry", "ran dry"), ("missed", "missed"),
                 ("retargeted", "retargeted"),
                 ("retasked_lost", "re-tasked by the datalink (target lost or surrendered)"),
                 ("retasked_surplus", "re-tasked by the datalink (surplus on their target)"))
        return ", ".join(f"{c[k]} {word}" for k, word in order if c.get(k))

    lines.append(f"Torpedoes - yours: {torps(digest.torps['ours'])} | theirs: {torps(digest.torps['theirs'])}")
    sl = digest.slugs

    def guns(c):
        return f"{c.get('fired', 0)} fired, {c.get('hit', 0)} hit" if c.get("fired") or c.get("hit") else "none"

    if sum(sl["ours"].values()) or sum(sl["theirs"].values()):
        lines.append(f"Gun rounds - yours: {guns(sl['ours'])} | theirs: {guns(sl['theirs'])}")
    return "\n".join(lines)


def _format_geometry(snapshot: Any) -> str:
    groups = getattr(snapshot, "range_groups", None) or []
    centre = getattr(snapshot, "own_centre", None) or {}
    if not groups and not centre:
        return ""
    lines = ["=== GEOMETRY (from your fleet centre; + closing, - opening) ==="]
    if centre:
        x, y, z = centre["pos_km"]
        lines.append(f"You: {centre['n']} ships, centre ({x:.0f},{y:.0f},{z:.0f}) km, "
                     f"{centre['speed_kps']:.1f} km/s toward {centre['direction']}, "
                     f"spread {centre['spread_km']:.0f} km")
    enemies = {e.ship_id: e for e in getattr(snapshot, "enemy_ships", None) or []}
    own_rows = getattr(snapshot, "friendly_ships", None) or []
    own_tubes = any(r.launchers for r in own_rows)
    own_gun_range = max([getattr(r, "gun_range_km", 0.0) or 0.0 for r in own_rows] or [0.0])
    changes = getattr(snapshot, "group_range_change_km", None) or {}
    motion = getattr(snapshot, "group_motion", None) or {}
    burns = getattr(snapshot, "group_burn_g", None) or {}
    opened = set(getattr(snapshot, "groups_opened", None) or [])

    def gun_reach(who: str, reach_km: float, info: Any) -> str:
        if reach_km <= 0:
            return ""
        if info.range_km <= reach_km:
            when = "within it now"
        elif info.closing_kps > 0.05:
            when = f"within it in ~{(info.range_km - reach_km) / info.closing_kps:.0f} s"
        else:
            when = "beyond it, not closing"
        return f"{who} guns' nominal reach {reach_km:.0f} km ({when})"

    def measured(info: Any) -> str:
        band, hit = measured_hit_rate(info.range_km)
        near = GUN_EXCHANGE_BANDS[0]
        return (f"measured hit rate at {info.range_km:.0f} km (the {band} km band) ~{hit}%, "
                f"{near[1]}% at {near[0]} km (GUN EXCHANGE)")

    for info in groups[:4]:
        members = [enemies.get(sid) for sid in info.ship_ids]
        comp = ", ".join(f"{_lbl(snapshot, sid)} {_type_abbr(snapshot, sid)}" for sid in info.ship_ids[:5])
        if len(info.ship_ids) > 5:
            comp += f", +{len(info.ship_ids) - 5}"
        rate = (f"closing {info.closing_kps:.2f} km/s" if info.closing_kps >= 0
                else f"OPENING {-info.closing_kps:.2f} km/s")
        head = f"{info.label} ({comp}): {info.range_km:.0f} km, {rate}"
        if info.label in changes:
            head += f" ({changes[info.label]:+.0f} km in 15 s)"
        if info.label in motion:
            ours, theirs = motion[info.label]
            head += (f" = you {abs(ours) / 1000.0:.1f} km/s {'toward' if ours >= 0 else 'away from'} them"
                     f" + they {abs(theirs) / 1000.0:.1f} {'toward' if theirs >= 0 else 'away from'} you")
        if info.label in burns:
            g = burns[info.label]
            head += ("; they coast" if abs(g) < 0.05 else
                     f"; they burn {'toward you' if g > 0 else 'away'} {abs(g):.1f}g")
        lines.append(head)
        if info.cpa_t_s > 0.5:
            who = f" ({info.cpa_ship})" if info.cpa_ship else ""
            coast = f"if both coast: closest {info.cpa_km:.1f} km{who} in {info.cpa_t_s:.0f} s"
        else:
            coast = "range not closing (closest is now)"
        stop = ""
        if info.closing_kps > 0 and info.stop_s > 0:
            late = info.warning and ("too late" in info.warning or "out-accelerates" in info.warning)
            stop = (f" | your stop {info.stop_km:.0f} km / {info.stop_s:.0f} s at {info.accel_g:.1f}g "
                    f"+{info.flip_s:.0f} s flip" + (" - TOO LATE to brake" if late else ""))
        lines.append(f"  {coast}{stop}")
        reach = []
        their_gun = max([getattr(m, "gun_range_km", 0.0) or 0.0 for m in members if m is not None] or [0.0])
        their_tubes = sum(m.launchers for m in members if m is not None)
        for text in (gun_reach("their", their_gun, info), gun_reach("your", own_gun_range, info)):
            if text:
                reach.append(text)
        if their_gun > 0 or own_gun_range > 0:
            reach.append(measured(info))
        verdicts = [m.solution.verdict for m in members if m is not None and m.solution is not None]
        if own_tubes and verdicts:
            reach.append("your torpedoes: " + ", ".join(
                f"{verdicts.count(v)} {v}" for v in ("GOOD", "POOR", "NO") if verdicts.count(v)))
        if their_tubes:
            reach.append(f"their torpedoes: {their_tubes} tube{'s' if their_tubes > 1 else ''}")
        if reach:
            lines.append("  reach - " + "; ".join(reach))
        if info.label in opened:
            lines.append("  you passed through them since the last checkpoint: the range is now opening")
    if len(groups) > 4:
        lines.append(f"(+{len(groups) - 4} more groups further out)")
    return "\n".join(lines)


def _solution_text(sol: Any) -> str:
    if sol is None:
        return ""
    if sol.verdict == "GOOD":
        return f"GOOD {sol.tof_s:.0f} s ~{sol.energy_gj:.0f} GJ"
    if sol.verdict == "POOR":
        return f"POOR ({sol.reason}) ~{sol.energy_gj:.0f} GJ"
    return f"NO ({sol.reason})"


def _format_threat_table(snapshot: Any) -> str:
    rows = list(getattr(snapshot, "enemy_ships", None) or [])
    if not rows:
        return "=== ENEMY THREAT TABLE ===\nNo enemy ships detected"
    own_tubes = any(r.launchers for r in getattr(snapshot, "friendly_ships", None) or [])
    lines = ["=== ENEMY THREAT TABLE (range/closure from your fleet centre) ==="]
    rows.sort(key=lambda e: e.range_km if e.range_km is not None else e.distance_from_closest_friendly_km)
    for e in rows:
        parts = [f"{_lbl(snapshot, e.ship_id, e.ship_name)} {_type_abbr(snapshot, e.ship_id)}"
                 + (f" {e.accel_g:.1f}g" if e.accel_g else "")]
        if e.range_km is not None:
            parts.append(f"{e.range_km:.0f} km {e.closing_kps:+.1f} km/s")
        face = _facing_text(getattr(e, "facing", None))
        if face:
            parts.append(f"shows you {face}")
        if e.nearest_own_id:
            parts.append(f"nearest {_lbl(snapshot, e.nearest_own_id)} "
                         f"{e.distance_from_closest_friendly_km:.0f} km")
        elif e.range_km is None:
            parts.append(f"nearest hull {e.distance_from_closest_friendly_km:.0f} km "
                         f"{e.closing_rate_kps:+.1f} km/s")
        if e.hull_integrity is not None:
            parts.append(f"hull {e.hull_integrity:.0f}%")
        if e.pd_total:
            parts.append(f"PD {e.pd_operational}/{e.pd_total}")
        enemy_crew = getattr(e, "crew_state", "fit")
        if enemy_crew == "incapacitated":
            parts.append("NOT MANEUVERING, NOT FIRING (crew incapacitated by plume wash)")
        elif enemy_crew == "impaired":
            parts.append("crew impaired by plume wash (slower fire)")
        arms = e.armament or ""
        if e.launchers:
            left = max(0, e.magazine - e.torpedoes_launched)
            arms += f", ~{left}/{e.magazine} rounds left ({e.torpedoes_launched} seen)"
        if arms:
            parts.append(arms)
        if e.targeting_id:
            parts.append(f"aims at {_lbl(snapshot, e.targeting_id)}")
        parts.append(f"dealt {e.dealt_hits} hits {e.dealt_gj:.0f} GJ" if e.dealt_hits else "dealt nothing")
        if own_tubes and e.solution is not None:
            text = f"torpedo {_solution_text(e.solution)}"
            if e.our_rounds_inbound:
                text += f", {e.our_rounds_inbound} of yours inbound"
            parts.append(text)
        lines.append(" | ".join(parts))
    return "\n".join(lines)


def _facing_text(facing: Optional[Dict[str, Any]]) -> str:
    try:
        from .fleet_intel import facing_text
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import facing_text
    return facing_text(facing)


def _sources(snapshot: Any, rs: List[Any]) -> str:
    ids = []
    for r in rs:
        if r.source_id and r.source_id not in ids:
            ids.append(r.source_id)
    text = ", ".join(_lbl(snapshot, sid) for sid in ids[:3])
    return text + (f" +{len(ids) - 3}" if len(ids) > 3 else "")


def _inbound_lines(snapshot: Any, inbound: List[Any], indent: str) -> List[str]:
    """
    Inbound rounds grouped per salvo: one line per (kind, target hull) with the
    shooters named, rather than one line per round (the old list capped at 10
    identical lines hid the rest).
    """
    groups: Dict[Tuple[str, str], List[Any]] = {}
    for r in inbound:
        kind = "dead" if (r.kind == "torpedo" and r.ballistic) else r.kind
        groups.setdefault((kind, r.threat_id), []).append(r)
    order = {"torpedo": 0, "dead": 1, "slug": 2}
    lines = []
    for (kind, target), rs in sorted(groups.items(),
                                     key=lambda kv: (order[kv[0][0]], min(r.eta_s or 1e9 for r in kv[1]))):
        n = len(rs)
        energy = _span_text([r.energy_gj for r in rs])
        if kind == "torpedo":
            inside = [r.nez_inside for r in rs if r.nez_inside is not None]
            nez = ""
            if inside:
                k = sum(1 for v in inside if v)
                nez = (" - inside NEZ: cannot be outrun, auto EVADE presents armor" if k == len(inside)
                       else " - can still be outrun: auto EVADE runs" if k == 0
                       else f" - {k}/{len(inside)} inside NEZ")
            lines.append(f"{indent}{n}x torpedo -> {_lbl(snapshot, target)} from {_sources(snapshot, rs)}: "
                         f"{_span_text([r.range_km for r in rs])} km, ETA {_span_text([r.eta_s for r in rs])} s, "
                         f"~{energy} GJ each{nez}")
        elif kind == "dead":
            states = sorted({r.state for r in rs})
            lines.append(f"{indent}{n}x dead torpedo ({'/'.join(states)}) -> {_lbl(snapshot, target)}: passes "
                         f"{_span_text([r.miss_km for r in rs], '{:.2f}')} km in {_span_text([r.tca_s for r in rs])} s, "
                         f"~{energy} GJ each")
        else:
            weapons = sorted({r.weapon for r in rs})
            lines.append(f"{indent}{n}x {'/'.join(weapons)} -> {_lbl(snapshot, target)} from "
                         f"{_sources(snapshot, rs)}: ETA {_span_text([r.eta_s for r in rs])} s, "
                         f"~{_span_text([r.energy_gj for r in rs], '{:.1f}')} GJ each")
    return lines


def _torpedo_defence_lines(snapshot: Any, only: Optional[str] = None) -> List[str]:
    """fleet_intel.torpedo_defence rendered, one line per targeted ship."""
    data = getattr(snapshot, "torpedo_defence", None) or {}
    if not data:
        return []
    try:
        from .fleet_intel import torpedo_defence_line
    except ImportError:  # pragma: no cover
        from llm.fleet_intel import torpedo_defence_line
    return [torpedo_defence_line(_lbl(snapshot, sid), d) for sid, d in data.items()
            if only is None or sid == only]


def _format_ordnance(snapshot: Any) -> str:
    rounds = list(getattr(snapshot, "rounds", None) or [])
    if not rounds and getattr(snapshot, "digest", None) is None:
        return ""
    lines = ["=== ORDNANCE IN FLIGHT ===", "INBOUND ON YOU (can hit your hulls):"]
    inbound = _inbound_rounds(snapshot)
    lines.extend(_inbound_lines(snapshot, inbound, "  "))
    defence = _torpedo_defence_lines(snapshot)
    if defence:
        lines.append("TORPEDO DEFENCE (per targeted ship; the engine's forecast with PD left out, "
                     "turrets near several targets counted for each):")
        lines.extend(f"  {line}" for line in defence)
    if inbound:
        ships = sorted({r.threat_id for r in inbound}, key=lambda s: (len(s), s))
        lines.append("  Auto EVADE makes the engine dodge (slugs, dead rounds), RUN or PRESENT armor "
                     "(torpedoes) for: " + ", ".join(_lbl(snapshot, s) for s in ships))
    else:
        lines.append("  none - nothing in flight is on course for your hulls; no EVADE needed for ordnance")

    ours = [r for r in rounds if r.side == "ours"]
    guided: Dict[str, List[Any]] = {}
    for r in ours:
        if r.kind == "torpedo" and r.state == "guided":
            guided.setdefault(r.target_id, []).append(r)
    on_course = [r for r in rounds if r.kind == "torpedo" and r.ballistic and r.threat_id
                 and r.threat_id not in _own_ids(snapshot)]
    spent_ours = sum(1 for r in ours if r.kind == "torpedo" and r.ballistic and not r.threat_id)
    spent_theirs = sum(1 for r in rounds if r.side == "theirs" and r.kind == "torpedo"
                       and r.ballistic and not r.threat_id)
    our_slugs = sum(1 for r in ours if r.kind == "slug")
    if guided or on_course or spent_ours or our_slugs:
        lines.append("YOURS:")
    for target, rs in sorted(guided.items(), key=lambda kv: min(r.eta_s or 1e9 for r in kv[1])):
        reach = [r.can_reach for r in rs if r.can_reach is not None]
        fate = ""
        if reach:
            k = sum(1 for v in reach if v)
            fate = (f", {k}/{len(reach)} still catch a runner"
                    + ("" if k == len(reach) else ", the rest run dry first"))
        etas = [r.eta_s for r in rs if r.eta_s is not None]
        when = f"ETA {_span_text(etas)} s" if etas else "not closing yet"
        lines.append(f"  -> {_lbl(snapshot, target)}: {len(rs)} guided, {when}{fate}")
    by_target: Dict[str, List[Any]] = {}
    for r in on_course:
        by_target.setdefault(r.threat_id, []).append(r)
    for target, rs in by_target.items():
        lines.append(f"  {len(rs)} dead round(s) still on course for {_lbl(snapshot, target)} "
                     f"(passes {_span_text([r.miss_km for r in rs], '{:.2f}')} km in "
                     f"{_span_text([r.tca_s for r in rs])} s)")
    if spent_ours or spent_theirs:
        lines.append(f"  spent: {spent_ours} of yours and {spent_theirs} of theirs are dead rounds "
                     "on nobody's line - ignore them")
    if our_slugs:
        lines.append(f"  your gun rounds in flight: {our_slugs}")
    return "\n".join(lines)


def _format_torpedo_economy(snapshot: Any, fleet_data: Dict[str, Any]) -> str:
    own = getattr(snapshot, "friendly_ships", None) or []
    enemies = getattr(snapshot, "enemy_ships", None) or []
    own_tubes = any(r.launchers for r in own)
    their_tubes = sum(e.launchers for e in enemies)
    seen = getattr(snapshot, "enemy_torpedoes_seen", 0) or 0
    if not own_tubes and not their_tubes and not seen:
        return ""
    lines = ["=== TORPEDO ECONOMY ==="]
    interval = getattr(snapshot, "decision_interval_s", 30.0) or 30.0
    if own_tubes:
        remaining, start = getattr(snapshot, "torpedo_magazine", (0, 0))
        per = torpedo_launches_per_checkpoint(fleet_data, interval)
        reload_s = getattr(snapshot, "reload_s", 0.0) or 12.0
        lines.append(f"Yours: {remaining}/{start or remaining} rounds left; "
                     f"{getattr(snapshot, 'launches_available', 0)} launches possible before "
                     f"T+{snapshot.timestamp + interval:.0f}s (reload {reload_s:.0f} s = up to {per} "
                     f"per tube per checkpoint)")
        try:
            from .fleet_intel import kill_rounds_at, turrets_to_blind
        except ImportError:  # pragma: no cover
            from llm.fleet_intel import kill_rounds_at, turrets_to_blind
        floor_k = turrets_to_blind(fleet_data, MIN_CLOSING_SPEED_KPS)
        kill = getattr(snapshot, "kill_rounds", None) or {}
        rank = {"GOOD": 0, "POOR": 1, "NO": 2}
        targets = [e for e in enemies if e.solution is not None and e.solution.verdict != "NO"]
        targets.sort(key=lambda e: (rank.get(e.solution.verdict, 3), e.range_km or 0.0))
        for e in targets[:3]:
            sol = e.solution
            cover = sol.pd_cover if sol.pd_cover is not None else e.pd_operational
            soak = sol.soak if sol.soak is not None else cover // max(1, floor_k)
            # Sized at the doctrine's per-round energy; slow rounds need more.
            to_kill = kill_rounds_at(kill.get(e.ship_id, 6), sol.energy_gj)
            each = (f" at ~{sol.energy_gj:.0f} GJ each"
                    if to_kill != kill.get(e.ship_id, 6) else "")
            need = soak + to_kill
            launch_soak = soak
            if getattr(e, "board_keep", None) is not None:
                # rounds of ours already inbound: the datalink's own board
                # (torpedo_link.need_for on their forecast impact + margin)
                cover, soak, to_kill = e.board_cover, e.board_soak, e.board_kill
                each, need = " (datalink board)", e.board_keep
            margin = (f" + {need - soak - to_kill} margin" if need > soak + to_kill else "")
            text = (f"Salvo vs {_lbl(snapshot, e.ship_id)} ({sol.verdict}): {cover} PD turrets cover it "
                    f"-> ~{soak} soaked + {to_kill} to kill{margin}{each} = {need} together")
            res = getattr(e, "solution_reserve", None)
            if (res is not None and res.reaches and sol.tof_s is not None
                    and res.tof_s is not None):
                res_soak = res.soak if res.soak is not None else launch_soak
                if (abs(res.tof_s - sol.tof_s) >= 1.0 or res_soak != launch_soak
                        or abs((res.energy_gj or 0) - (sol.energy_gj or 0)) >= 1.0):
                    text += (f"; reserve profile if he runs: ~{res.tof_s:.0f} s "
                             f"(sprint ~{sol.tof_s:.0f}), ~{res.energy_gj:.0f} GJ, PD soaks {res_soak}")
            inbound_n = (e.board_rounds if getattr(e, "board_keep", None) is not None
                         else e.our_rounds_inbound)
            more = need - inbound_n
            if inbound_n:
                text += (f"; {inbound_n} of yours already inbound -> "
                         + ("ENOUGH, do not add (overkill)" if more <= 0 else f"{more} more"))
            available = getattr(snapshot, "launches_available", 0) or 0
            if more > available:
                text += f" (you can launch {available} now: not enough to kill through that PD)"
            lines.append(text)
        if not targets:
            lines.append("No target has a GOOD/POOR solution now: hold the magazine "
                         "(re-engage first if the range is opening).")
        lines.append(f"Trickled rounds die: 1-2 rounds into {floor_k}+ turrets are blinded "
                     "one by one - launch together or not at all.")
    if their_tubes or seen:
        left = sum(max(0, e.magazine - e.torpedoes_launched) for e in enemies if e.launchers)
        lines.append(f"Theirs: {seen} launched so far; {their_tubes} tube{'s' if their_tubes != 1 else ''} "
                     f"in their fleet (~{left} rounds left). Inbound ones are under ORDNANCE.")
    else:
        lines.append("Theirs: no torpedo launchers in their fleet - nothing to EVADE from torpedoes.")
    return "\n".join(lines)


def _heat_compact(row: Any) -> str:
    """Heat only when it matters: at >= 50%, or reaching 100% within
    HEAT_OUTLOOK_SHOW_S (the captain's rule) - not '+1 MW: 100% in 5332.8 min'
    on every cold ship (audit A7)."""
    thermal = getattr(row, "thermal", None)
    pct = row.heat_percent
    text = ""
    if thermal:
        t100 = thermal.get("time_to_100_retracted_s")
        warming = (t100 is not None and 0 < t100 < HEAT_OUTLOOK_SHOW_S
                   and thermal.get("net_rate_mw", 0) > 0)
        if pct >= 50 or warming:
            text = f" heat {pct:.0f}%"
            if warming:
                ext = thermal.get("time_to_100_extended_s")
                text += (f" (+{thermal.get('net_rate_mw', 0):.0f} MW: 100% in {_fmt_minutes(t100)} "
                         f"retracted / {_fmt_minutes(ext)} extended)")
        if thermal.get("guns_heat_limited"):
            text += " GUNS HOLDING"
    elif pct >= 50:
        text = f" heat {pct:.0f}%"
    if getattr(row, "radiators_extended", False):
        text += " radiators OUT"
    return text


def _format_fleet(snapshot: Any, phase: str) -> str:
    rows = getattr(snapshot, "friendly_ships", None) or []
    if not rows:
        return "=== YOUR FLEET ===\nFleet status unknown" if snapshot is None else "=== YOUR FLEET ===\n(no ships)"
    hulls = [r.hull_integrity for r in rows]
    heats = [r.heat_percent for r in rows]
    pd_op = sum(r.pd_turrets_operational for r in rows)
    pd_tot = sum(r.pd_turrets_total for r in rows)
    hull_range = _span_text(hulls)
    summary = (f"All: hull {hull_range}%, heat max {max(heats):.0f}%, "
               f"dv >= {min(r.delta_v_remaining for r in rows):.0f} km/s, PD {pd_op}/{pd_tot}")
    if any(r.launchers for r in rows):
        summary += (f", torpedoes {sum(r.torpedoes_remaining for r in rows)} "
                    f"({sum(r.launches_available for r in rows)} launchable now)")
    lines = [f"=== YOUR FLEET ({len(rows)} ships) ===", summary]
    must = " <- MUST issue_order for this ship!" if phase != "directive" else ""
    for r in rows:
        bits = [f"hull {r.hull_integrity:.0f}%"]
        drive = getattr(r, "drive_fraction", 1.0)
        if isinstance(drive, (int, float)) and drive <= 0.0:
            bits.append("DRIVE DEAD (0 g): cannot burn, RCS turns only")
        elif isinstance(drive, (int, float)) and drive < 0.995:
            bits.append(f"drive {drive * 100:.0f}% thrust")
        heat = _heat_compact(r)
        if heat:
            bits.append(heat.strip())
        if r.pd_turrets_total and r.pd_turrets_operational < r.pd_turrets_total:
            bits.append(f"PD {r.pd_turrets_operational}/{r.pd_turrets_total} DEGRADED")
        if r.launchers or r.torpedoes_remaining:
            bits.append(f"torp {r.torpedoes_remaining} ({r.launches_available} now)")
        if r.weapons_destroyed:
            bits.append(f"LOST {', '.join(r.weapons_destroyed)}")
        bits.extend(getattr(r, "fittings_damaged", None) or [])
        bits.extend(getattr(r, "plume_wash", None) or [])
        if r.delta_v_remaining < 300:
            bits.append(f"dv {r.delta_v_remaining:.0f} km/s")
        doing = r.current_maneuver
        if r.current_target:
            doing += f" -> {_lbl(snapshot, r.current_target)}"
        line = (f"{_lbl(snapshot, r.ship_id, r.ship_name)} {_type_abbr(snapshot, r.ship_id)} | "
                f"{' '.join(bits)} | {doing}")
        if r.targeted_by:
            line += f" | aimed at by {', '.join(r.targeted_by)}"
        lines.append(line + must)
    return "\n".join(lines)


def _format_headings(snapshot: Any) -> str:
    text = _text_attr(snapshot, "headings")
    if text:
        return ("=== HEADINGS (world frame, fleet centre: issue_order heading=; the drive "
                "thrusts along the NOSE; him: the face he shows you now->after the move, if "
                "he holds his attitude) ===\n" + text)
    # Hand-built snapshots may carry only the legacy full range-control block.
    return _text_attr(snapshot, "range_control")


def _format_engine(snapshot: Any) -> str:
    notes = getattr(snapshot, "engine_notes", None) or []
    if not notes:
        return ""
    return "=== ENGINE (what your orders became) ===\n" + "\n".join(notes)


def _standing_plan_section(standing_plan: Optional[str], standing_plan_time: float) -> str:
    # Standing battle plan: the admiral's only self-authored memory. Rendered in
    # the volatile turn state (it changes when amended) so the cached doctrine
    # prefix is untouched.
    if standing_plan:
        return (
            f"=== YOUR STANDING BATTLE PLAN (set by you at T+{standing_plan_time:.0f}s) ===\n"
            f"{standing_plan}\n"
            "This is your own plan, echoed back to you. Execute its next phase, or amend it\n"
            "with set_battle_plan if the situation has changed."
        )
    return (
        "=== YOUR STANDING BATTLE PLAN ===\n"
        "(none yet) You have no memory of your own intent between checkpoints except\n"
        "this plan. Call set_battle_plan now - phases plus the conditions that trigger\n"
        "them - so your future self fights the same battle you are planning."
    )


def format_admiral_turn_state(
    snapshot: Any,
    fleet_data: Dict[str, Any],
    phase: str = "full",
    standing_plan: Optional[str] = None,
    standing_plan_time: float = 0.0,
    captain_reports: Optional[List[Dict[str, Any]]] = None,
    last_directive_failure: Optional[Tuple[float, str]] = None,
    received_messages: Optional[List[str]] = None,
    enemy_proposed_draw: bool = False,
    decision_interval_s: float = 30.0,
) -> str:
    """The live, per-checkpoint user turn (everything after ADMIRAL_STATE_MARKER)."""
    heat = thermal_doctrine_numbers(fleet_data)
    if snapshot is not None:
        cp = getattr(snapshot, "checkpoint", 0) or 0
        interval = getattr(snapshot, "decision_interval_s", decision_interval_s) or decision_interval_s
        clock = getattr(snapshot, "clock", None)
        try:
            from .fleet_intel import clock_text
        except ImportError:  # pragma: no cover
            from llm.fleet_intel import clock_text
        until = snapshot.timestamp + interval
        if clock:
            until = min(until, clock["end_s"])
        header = (f"T+{snapshot.timestamp:.0f}s"
                  + (clock_text(snapshot.timestamp, cp, clock) if clock else
                     (f", checkpoint {cp}" if cp else ""))
                  + (f" - these orders run until T+{until:.0f}s" if until > snapshot.timestamp
                     else " - the battle ends now: these orders are not flown"))
        if _text_attr(snapshot, "objective_line"):
            header += "\n" + snapshot.objective_line
        elif getattr(snapshot, "score_line", ""):
            header += "\n" + snapshot.score_line
    else:
        header = "(no live data)"
    blocks = []
    if snapshot is not None:
        blocks.append(_format_now(snapshot, last_directive_failure, heat["gun_hold_pct"]))
        blocks.append(_format_captain_reports(captain_reports, snapshot))
        blocks.append(_format_since(snapshot))
        blocks.append(_format_geometry(snapshot))
        blocks.append(_format_threat_table(snapshot))
        blocks.append(_format_ordnance(snapshot))
        blocks.append(_format_torpedo_economy(snapshot, fleet_data))
    blocks.append(_format_fleet(snapshot, phase))
    if snapshot is not None:
        blocks.append(_format_headings(snapshot))
        blocks.append(_format_engine(snapshot))
    blocks.append(_standing_plan_section(standing_plan, standing_plan_time))

    comms = []
    if received_messages:
        comms.append("=== MESSAGES FROM ENEMY ADMIRAL ===")
        comms.extend(f"  \"{msg}\"" for msg in received_messages)
    if enemy_proposed_draw:
        comms.append("*** ENEMY HAS PROPOSED A DRAW ***")
        comms.append("Use accept_fleet_draw to accept or reject_fleet_draw to refuse "
                     "(a rejection closes the offer and the enemy admiral is told).")
    draw_lines = getattr(snapshot, "draw_lines", None) or [] if snapshot is not None else []
    if draw_lines:
        comms.append("=== DRAW ===")
        comms.extend(draw_lines)
    blocks.append("\n".join(comms))
    body = "\n\n".join(b for b in blocks if b)
    return ADMIRAL_TURN_STATE.format(header=header, body=body)


def _text_attr(obj: Any, name: str) -> str:
    """A string attribute of a snapshot-like object, "" when absent/not text."""
    value = getattr(obj, name, "") if obj is not None else ""
    return value if isinstance(value, str) else ""


def _admiral_parts(
    admiral_name: str,
    faction: str,
    snapshot_t_minus_15: Any,
    snapshot_t_zero: Any,
    personality: Optional[str],
    fleet_data: Dict[str, Any],
    enemy_has_admiral: bool = False,
    enemy_proposed_draw: bool = False,
    received_messages: Optional[List[str]] = None,
    phase: str = "full",
    standing_plan: Optional[str] = None,
    standing_plan_time: float = 0.0,
    notebook_text: Optional[str] = None,
    decision_interval_s: float = 30.0,
    captain_reports: Optional[List[Dict[str, Any]]] = None,
    last_directive_failure: Optional[Tuple[float, str]] = None,
    battle_classes: Optional[Dict[str, List[str]]] = None,
    vision: bool = False,
    intent_only: bool = False,
) -> Tuple[str, str]:
    """(static system text, live turn state)."""
    classes = battle_classes if battle_classes and (battle_classes.get("ours")
                                                    or battle_classes.get("theirs")) \
        else _classes_from_snapshot(snapshot_t_zero)
    static = build_admiral_static(
        admiral_name=admiral_name, faction=faction, fleet_data=fleet_data,
        personality=personality, phase=phase, enemy_has_admiral=enemy_has_admiral,
        notebook_text=notebook_text, decision_interval_s=decision_interval_s,
        battle_classes=classes, vision=vision, intent_only=intent_only)
    live = format_admiral_turn_state(
        snapshot_t_zero, fleet_data, phase=phase, standing_plan=standing_plan,
        standing_plan_time=standing_plan_time, captain_reports=captain_reports,
        last_directive_failure=last_directive_failure, received_messages=received_messages,
        enemy_proposed_draw=enemy_proposed_draw, decision_interval_s=decision_interval_s)
    return static, live


def build_admiral_prompt(
    admiral_name: str,
    faction: str,
    snapshot_t_minus_15: Any,
    snapshot_t_zero: Any,
    personality: Optional[str],
    fleet_data: Dict[str, Any],
    enemy_has_admiral: bool = False,
    enemy_proposed_draw: bool = False,
    received_messages: Optional[List[str]] = None,
    phase: str = "full",  # "full", "directive", or "orders"
    standing_plan: Optional[str] = None,
    standing_plan_time: float = 0.0,
    notebook_text: Optional[str] = None,
    decision_interval_s: float = 30.0,
    captain_reports: Optional[List[Dict[str, Any]]] = None,
    last_directive_failure: Optional[Tuple[float, str]] = None,
    battle_classes: Optional[Dict[str, List[str]]] = None,
) -> str:
    """
    Build the whole admiral prompt as one string (doctrine + turn state).

    LLMAdmiral sends it as two messages (build_admiral_messages): the
    battle-static doctrine/FORCES as the cacheable system prompt and the live
    turn state as the user turn. snapshot_t_minus_15 is accepted for
    compatibility; its information reaches the turn state as each group's
    range change (AdmiralSnapshot.group_range_change_km).

    Args:
        phase: Which call this prompt is for. "directive" asks for the fleet
            directive only (per-ship orders are collected in a later call and any
            issue_order made now is discarded, so the checklist is suppressed);
            "full"/"orders" keep the issue-an-order-for-every-ship requirement.
        captain_reports: captain_report dicts filed at the previous checkpoint
            (rendered as CAPTAIN REPORTS; None omits the block).
        last_directive_failure: (sim time, reason) if the previous checkpoint
            ended without a directive.
        battle_classes: {"ours": [...], "theirs": [...]} ship classes seen this
            battle - picks the doctrine parts and the FORCES table.
    """
    static, live = _admiral_parts(
        admiral_name, faction, snapshot_t_minus_15, snapshot_t_zero, personality, fleet_data,
        enemy_has_admiral=enemy_has_admiral, enemy_proposed_draw=enemy_proposed_draw,
        received_messages=received_messages, phase=phase, standing_plan=standing_plan, standing_plan_time=standing_plan_time,
        notebook_text=notebook_text, decision_interval_s=decision_interval_s,
        captain_reports=captain_reports, last_directive_failure=last_directive_failure,
        battle_classes=battle_classes)
    return static + "\n" + live


def build_admiral_situation_brief(snapshot: Any) -> str:
    """Compact live picture for the admiral's replies to captains."""
    if snapshot is None:
        return ""
    blocks = [_text_attr(snapshot, "objective_line"), _format_geometry(snapshot), _format_threat_table(snapshot)]
    inbound = _format_ordnance(snapshot)
    if inbound:
        blocks.append(inbound.split("\nYOURS:")[0])
    return "\n\n".join(b for b in blocks if b)


def build_admiral_response_prompt(
    admiral_name: str,
    captain_ship_name: str,
    question: str,
    personality: Optional[str],
    recent_decisions: Optional[List[Any]] = None,
    standing_plan: Optional[str] = None,
    decision_interval_s: float = 30.0,
    situation: Optional[str] = None,
) -> str:
    """Build prompt for Admiral responding to captain discussion."""
    # Format recent decisions (up to last 3 checkpoints)
    orders_lines = []

    if recent_decisions:
        for i, decision in enumerate(reversed(recent_decisions)):
            checkpoint_label = "CURRENT" if i == 0 else f"{i} checkpoint(s) ago"
            orders_lines.append(f"--- {checkpoint_label} ---")

            if decision.fleet_directive:
                orders_lines.append(f"FLEET DIRECTIVE: {decision.fleet_directive}")
            elif getattr(decision, "directive_failure", None):
                orders_lines.append(f"FLEET DIRECTIVE: none (the call failed: {decision.directive_failure})")

            if decision.fleet_orders:
                for order in decision.fleet_orders:
                    marker = " <-- THIS CAPTAIN" if order.target_ship_name == captain_ship_name else ""
                    orders_lines.append(f"  -> {order.target_ship_name}: [{order.priority}] {order.order_text}{marker}")
            else:
                orders_lines.append("  (No individual orders issued)")

            orders_lines.append("")

        recent_orders_context = "\n".join(orders_lines)
    else:
        recent_orders_context = "(No orders have been issued yet this battle)"

    personality_prompt = f"YOUR PERSONALITY:\n{personality}" if personality else ""

    standing_plan_section = (
        f"=== YOUR STANDING BATTLE PLAN ===\n{standing_plan}\n\n"
        if standing_plan else ""
    )
    situation_section = (
        f"=== SITUATION AT YOUR LAST CHECKPOINT ===\n{situation}\n\n" if situation else ""
    )

    return ADMIRAL_RESPONSE_PROMPT.format(
        decision_interval_s=decision_interval_s,
        admiral_name=admiral_name,
        captain_ship_name=captain_ship_name,
        standing_plan_section=standing_plan_section,
        situation_section=situation_section,
        recent_orders_context=recent_orders_context,
        personality_prompt=personality_prompt,
    )


def _ship_row(snapshot: Any, ship_id: Optional[str], ship_name: str) -> Any:
    for row in getattr(snapshot, "friendly_ships", None) or []:
        if (ship_id and row.ship_id == ship_id) or row.ship_name == ship_name:
            return row
    return None


def build_admiral_ship_order_messages(
    admiral_name: str,
    ship_name: str,
    ship_type: str,
    captain_name: str,
    fleet_directive: str,
    snapshot: Any,
    personality: Optional[str] = None,
    standing_plan: Optional[str] = None,
    fleet_heading: Any = None,
    ship_id: Optional[str] = None,
    ship_view: Optional[Dict[str, Any]] = None,
    captain_report: Optional[Dict[str, Any]] = None,
    directive_failure: Optional[str] = None,
    previous_directive: Optional[Tuple[float, str]] = None,
    faction: str = "",
    salvo_plan: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, str]]:
    """
    The per-ship order request as [system, user].

    system: battle-static order instructions. user: this checkpoint's plan and
    directive, then the ship in ITS OWN frame - status, its captain's last
    report, rounds inbound on it, every enemy's range/closure/torpedo verdict
    measured from it (not from whichever friendly hull is nearest, R6), and
    its own range-control headings.
    """
    view = ship_view or {}
    row = _ship_row(snapshot, ship_id, ship_name)
    ship_id = ship_id or (row.ship_id if row is not None else None)
    has_tubes = bool(row is not None and (row.launchers or row.torpedoes_remaining))
    torpedo_note = (" - torpedo verdicts: GOOD rounds reach and land hard, POOR rounds arrive slow"
                    " and weak, NO rounds do not reach." if has_tubes else ".")
    system = ADMIRAL_SHIP_ORDER_DOCTRINE.format(
        admiral_name=admiral_name, faction=(faction or "your").upper(),
        torpedo_note=torpedo_note,
        personality_line=f"\nYOUR PERSONALITY: {personality}" if personality else "")

    parts = []
    objective = view.get("objective") or _text_attr(snapshot, "objective_line")
    if objective:
        parts.append(objective)
    if standing_plan:
        parts.append(f"YOUR STANDING BATTLE PLAN (keep this order consistent with it):\n\"{standing_plan}\"")
    if fleet_directive:
        parts.append(f"You have already set the fleet directive:\n\"{fleet_directive}\"")
    else:
        why = f" - the directive call failed ({directive_failure})" if directive_failure else ""
        text = (f"NO FLEET DIRECTIVE THIS CHECKPOINT{why}. Captains are told there is no new "
                "directive, so this order is all the new guidance this ship gets: make it complete.")
        if previous_directive:
            t, prev = previous_directive
            text += (f"\nYour last directive (T+{t:.0f}s - STALE, for your reference only; it was "
                     f"not reissued as this checkpoint's directive): \"{_clip(prev, 400)}\"")
        parts.append(text)
    heading = getattr(fleet_heading, "heading", None)
    if isinstance(heading, dict):
        thr = getattr(fleet_heading, "throttle", 1.0)
        thr = 1.0 if thr is None else thr
        parts.append(
            f"FLEET HEADING IN FORCE (your \"all ships\" order): "
            f"({heading.get('x', 0):+.2f},{heading.get('y', 0):+.2f},{heading.get('z', 0):+.2f}) "
            + (f"attitude only (throttle 0, no burn). {ship_name} flies it"
               if thr <= 0 else
               f"at {thr * 100:.0f}% of the slowest hull. {ship_name} flies it (throttle scaled "
               f"to hold formation)")
            + f" unless you give it its own heading or maneuver now (that REPLACES it; "
            f"MAINTAIN coasts). To keep it and dodge: evade alone"
            + (" (the dodge burns at full throttle)." if thr <= 0 else "."))
    elif getattr(fleet_heading, "maneuver", None):
        from .maneuver_orders import fleet_order_text
        parts.append(
            f"FLEET ORDER IN FORCE (your \"all ships\" order): {fleet_order_text(fleet_heading)}. "
            f"{ship_name} flies it unless you give it its own heading or maneuver now (that "
            f"REPLACES it). To keep it and dodge: evade alone.")

    if salvo_plan:
        mine = salvo_plan.get("mine")
        spread = ", ".join(f"{n} at {t}" for t, n in (salvo_plan.get("by_target") or {}).items())
        line = (f"SALVO ALLOCATION (your directive call, this checkpoint): fleet {salvo_plan.get('total', 0)} "
                f"rounds from {salvo_plan.get('ships', 0)} ship(s) ({spread or 'none'}). ")
        if mine and mine[0]:
            line += (f"{ship_name}: {mine[0]} round(s)" + (f" at {mine[1]}" if mine[1] else "")
                     + " - launched unless this order sets its own torpedo_salvo.")
        else:
            line += f"{ship_name}: none allocated (torpedo_salvo here adds rounds to that total)."
        parts.append(line)
    label = _lbl(snapshot, ship_id, ship_name) if ship_id else ship_name
    if row is not None:
        drive = getattr(row, "drive_fraction", 1.0)
        drive_text = (", DRIVE DEAD (0 g): cannot burn, RCS turns only"
                      if isinstance(drive, (int, float)) and drive <= 0.0 else
                      f", drive {drive * 100:.0f}% thrust" if isinstance(drive, (int, float)) and drive < 0.995
                      else "")
        status = [f"SHIP STATUS - {label} ({ship_type.replace('_', ' ').title()}), captain {captain_name}:",
                  f"  hull {row.hull_integrity:.0f}%{_heat_compact(row)}, dv {row.delta_v_remaining:.0f} km/s, "
                  f"{row.velocity_kps:.1f} km/s, PD {row.pd_turrets_operational}/{row.pd_turrets_total}"
                  + drive_text]
        if row.launchers or row.torpedoes_remaining:
            status.append(f"  torpedoes: {row.torpedoes_remaining} left, "
                          f"{view.get('launches_available', row.launches_available)} launchable before the next checkpoint")
        status.append(f"  weapons: {row.weapons_summary}"
                      + (f" | LOST: {', '.join(row.weapons_destroyed)}" if row.weapons_destroyed else "")
                      + "".join(f" | {d}" for d in (getattr(row, "fittings_damaged", None) or [])))
        status.extend(f"  {w}" for w in (getattr(row, "plume_wash", None) or []))
        doing = row.current_maneuver + (f" -> {_lbl(snapshot, row.current_target)}" if row.current_target else "")
        status.append(f"  now flying: {doing}"
                      + (f" | aimed at by {', '.join(row.targeted_by)}" if row.targeted_by else ""))
        parts.append("\n".join(status))
    else:
        parts.append(f"SHIP STATUS - {label} ({ship_type.title()}), captain {captain_name}")

    if captain_report:
        report = _format_captain_reports([captain_report], snapshot).split("\n", 1)
        body = report[1] if len(report) > 1 else "(empty)"
        if body.startswith("ACK, nothing to flag ("):
            # The fleet block's collapsed-ACK roll call, for one ship.
            body = "ACK - flew its orders, nothing to flag"
        parts.append("ITS CAPTAIN'S LAST REPORT: " + body)
    elif captain_report is None and getattr(snapshot, "checkpoint", 0) and snapshot.checkpoint > 1:
        parts.append("ITS CAPTAIN'S LAST REPORT: none filed")

    inbound = view.get("inbound") or []
    if inbound:
        defence = _torpedo_defence_lines(snapshot, only=ship_id)
        parts.append("INBOUND ON THIS SHIP:\n" + "\n".join(_inbound_lines(snapshot, inbound, "  ")
                                                           + [f"  {d}" for d in defence]))
    elif view:
        parts.append("INBOUND ON THIS SHIP: nothing")

    rows = view.get("enemies") or []
    if rows:
        lines = [f"ENEMIES FROM {label} (nearest first; + closing, - opening):"]
        for e in rows[:8]:
            text = (f"  {_lbl(snapshot, e['id'])} {_type_abbr(snapshot, e['id'])}: {e['range_km']:.0f} km "
                    f"{e['closing_kps']:+.1f} km/s, bearing {e['bearing']}")
            face = _facing_text(e.get("facing"))
            if face:
                text += f", shows it {face}"
            if e.get("solution") is not None:
                text += f" | torpedo {_solution_text(e['solution'])}"
            lines.append(text)
        if len(rows) > 8:
            lines.append(f"  (+{len(rows) - 8} more further out)")
        parts.append("\n".join(lines))
    elif snapshot is not None and getattr(snapshot, "enemy_ships", None):
        # No ship-frame data: say what the numbers are, never pass them off as this ship's.
        lines = ["ENEMY POSITIONS (range to YOUR NEAREST hull, not to this ship):"]
        for enemy in snapshot.enemy_ships:
            pos = enemy.position_km
            lines.append(f"  {_lbl(snapshot, enemy.ship_id, enemy.ship_name)} ({enemy.ship_type}): "
                         f"({pos['x']:.0f}, {pos['y']:.0f}, {pos['z']:.0f}) km, "
                         f"{enemy.distance_from_closest_friendly_km:.0f} km")
        parts.append("\n".join(lines))
    if view.get("range_control"):
        parts.append(view["range_control"])
    parts.append(f"CALL issue_order NOW for {ship_name}.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": "\n\n".join(parts)}]


def build_admiral_ship_order_prompt(
    admiral_name: str,
    ship_name: str,
    ship_type: str,
    captain_name: str,
    fleet_directive: str,
    snapshot: Any,
    personality: Optional[str] = None,
    standing_plan: Optional[str] = None,
    fleet_heading: Any = None,
    **kwargs: Any,
) -> str:
    """Single-string form of build_admiral_ship_order_messages (system + user)."""
    messages = build_admiral_ship_order_messages(
        admiral_name=admiral_name, ship_name=ship_name, ship_type=ship_type,
        captain_name=captain_name, fleet_directive=fleet_directive, snapshot=snapshot,
        personality=personality, standing_plan=standing_plan, fleet_heading=fleet_heading,
        **kwargs)
    return messages[0]["content"] + "\n\n" + messages[1]["content"]


def _age(issued_at: Optional[float], now: Optional[float]) -> str:
    """'issued T+180, this checkpoint' / 'issued T+150, 30 s old'."""
    if issued_at is None:
        return ""
    if now is None or now - issued_at < 1.0:
        return f"issued T+{issued_at:.0f}, this checkpoint"
    return f"issued T+{issued_at:.0f}, {now - issued_at:.0f} s old"


def _is_clarification(order: Any) -> bool:
    return str(getattr(order, "order_text", "")).lstrip().startswith("[CLARIFICATION]")


def format_admiral_orders_for_captain(
    orders: List[Any],
    fleet_directive: Optional[str],
    now: Optional[float] = None,
    checks: Optional[List[Dict[str, Any]]] = None,
    reply_tool: str = "respond_to_orders",
    directive_issued_at: Optional[float] = None,
    previous_directive: Optional[Tuple[str, float]] = None,
    previous_orders: Optional[Tuple[List[Any], float]] = None,
) -> str:
    """
    The ORDERS block of a captain's turn.

    Each order is rendered as fields with its age: priority + verbatim text,
    then engine-resolved lines under it (computed by the captain from live
    state, passed in ``checks`` parallel to ``orders``):
      target  - the named target with the captain's OWN sensor range/closure
      salvo   - SALVO CHECK from a flown torpedo (UNREACHABLE / OVERKILL ...)
      throttle- the text's stated throttle vs the applied order (a MAINTAIN
                under "burn at 50%" coasts: maneuver_orders.order_throttle_conflict)
      engine  - ENGINE ORDER CHECK of the ordered maneuver/heading
      points  - absolute positions quoted in the text, resolved to dir_to
      numbers - distances in the text that disagree with the sensors
      conflict- the order fights a RANGE CONTROL merge warning
    A CLARIFICATION (discuss_with_admiral) supersedes the orders before it;
    those are collapsed instead of left standing next to their correction.
    An empty directive means the admiral issued none THIS checkpoint; the
    last one seen is shown with its age instead.

    The old block closed with ~25 lines of "YOU MUST RESPOND / failing your
    Admiral / call set_weapons_order" boilerplate - the protocol now lives
    in the cached doctrine, and acting on the orders is the acknowledgment.
    """
    checks = list(checks or [])
    lines = ["ORDERS FROM YOUR ADMIRAL" + (f" (T+{now:.0f})" if now is not None else "") + ":"]

    if fleet_directive:
        age = _age(directive_issued_at if directive_issued_at is not None else now, now)
        lines.append(f"  FLEET DIRECTIVE{' (' + age + ')' if age else ''}: {fleet_directive}")
    elif fleet_directive is not None or previous_directive:
        line = "  FLEET DIRECTIVE: (no new fleet directive this checkpoint)"
        if previous_directive:
            text, t = previous_directive
            line += f" - last one ({_age(t, now)}): {text}"
        lines.append(line)

    clar_idx = max((i for i, o in enumerate(orders or []) if _is_clarification(o)), default=-1)
    applied: List[str] = []  # admiral motion the runner already put on the ship
    if orders:
        for i, order in enumerate(orders):
            check = checks[i] if i < len(checks) else {}
            if i < clar_idx and not _is_clarification(order):
                text = " ".join(str(order.order_text).split())
                lines.append(f"  (superseded by the clarification below) [{order.priority}] "
                             f"{text[:80]}{'...' if len(text) > 80 else ''}")
                continue
            marker = "!!!" if order.priority == "CRITICAL" else ("!!" if order.priority == "HIGH" else "")
            issued = getattr(order, "issued_at", None)
            age = _age(issued if issued is not None else now, now)
            note = ""
            if _is_clarification(order) and i > 0:
                note = " - REPLACES the orders above"
            lines.append(f"  {marker}[{order.priority}]{' (' + age + note + ')' if age or note else ''} "
                         f"{order.order_text}")
            if check.get("target"):
                lines.append(f"      >>> TARGET: {check['target']}")
            elif order.suggested_target:
                lines.append(f"      >>> TARGET: {order.suggested_target}")
            also = getattr(order, "text_also_names", None)
            if isinstance(also, list) and also:
                # cmdadm: the structured target is the one the engine and the
                # compliance check apply; the prose named others too.
                lines.append(f"      >>> The order text also names {', '.join(also)}: the TARGET "
                             "above is the ordered one (engine + compliance check).")
            # Coordinated salvo: several ships launching together is how a fleet
            # overwhelms point defense, so state it explicitly rather than
            # leaving it buried in the order prose - and check it can connect.
            salvo = getattr(order, "torpedo_salvo", None)
            if salvo:
                tgt = (getattr(order, "torpedo_target", None) or order.suggested_target)
                at = f" at {tgt}" if tgt else ""
                lines.append(
                    f"      >>> COORDINATED SALVO: launch {salvo} torpedo(es){at} "
                    f"THIS CHECKPOINT, timed with the rest of the fleet.")
                if check.get("salvo"):
                    lines.append(f"          SALVO CHECK: {check['salvo']}")
            heading = getattr(order, "heading", None)
            if isinstance(heading, dict):
                applied.append("HEADING ORDER")
                thr = getattr(order, "applied_throttle", None)
                if thr is None:
                    thr = getattr(order, "throttle", None)
                thr = 1.0 if thr is None else thr
                formation = (" [FORMATION: throttle matched to the slowest hull, burn "
                             "starts with the fleet]" if getattr(order, "formation", False) else "")
                what = ("attitude only - nose onto it, no burn" if thr <= 0
                        else f"at {thr * 100:.0f}% throttle")
                replaced = getattr(order, "replaces_fleet_order", None)
                if isinstance(replaced, str) and replaced:
                    formation += f" - for your ship INSTEAD of the fleet order {replaced}"
                lines.append(
                    f"      >>> HEADING ORDER (ALREADY APPLIED to your ship): "
                    f"({heading.get('x', 0):+.2f},{heading.get('y', 0):+.2f},"
                    f"{heading.get('z', 0):+.2f}) {what}{formation}.")
            # [D maneuver] structured admiral maneuver (AdmiralOrder.maneuver:
            # INTERCEPT with standoff, HOLD_RANGE, ...): ALREADY APPLIED by the
            # runner, or NOT APPLIED with the reason.
            from .maneuver_orders import admiral_maneuver_lines, admiral_order_moves_ship
            lines.extend(admiral_maneuver_lines(order))
            if (getattr(order, "maneuver", None) and not isinstance(heading, dict)
                    and admiral_order_moves_ship(order)):
                applied.append("MANEUVER ORDER")
            if check.get("throttle"):
                lines.append(f"      !! ORDER TEXT vs APPLIED: {check['throttle']}")
            if check.get("engine"):
                lines.append(f"      >>> ENGINE ORDER CHECK: {check['engine']}")
            for point in check.get("points") or []:
                lines.append(f"      >>> POSITION IN ORDER: {point}")
            for num in check.get("numbers") or []:
                lines.append(f"      >>> NUMBER CHECK: {num}")
            if check.get("conflict"):
                lines.append(f"      !! {check['conflict']}")
    elif previous_orders and previous_orders[0]:
        prev, t = previous_orders
        lines.append(f"  No new orders for your ship this checkpoint. Last orders ({_age(t, now)}), "
                     "still your standing orders unless the directive changed:")
        for order in prev[-2:]:
            text = " ".join(str(order.order_text).split())
            lines.append(f"    [{order.priority}] {text[:200]}{'...' if len(text) > 200 else ''}")
    else:
        lines.append("  !!! NO ORDERS RECEIVED FOR YOUR SHIP: follow the fleet directive, or ask with "
                     "discuss_with_admiral (\"Admiral, I received no orders. What are my "
                     "instructions?\"); otherwise use your best judgment.")

    # The protocol (acting is the acknowledgment, when to report) is in the
    # cached doctrine; only what is flying now is said here.
    if applied:
        lines.append(f"  Your {'/'.join(dict.fromkeys(applied))} is already flying: no maneuver call "
                     "needed unless you deviate (calling one replaces it) - still set your target "
                     "and weapons/launches.")
    return "\n".join(lines)


def build_admiral_messages(**kwargs) -> List[Dict[str, str]]:
    """
    Build the admiral request as a cacheable system prompt plus a volatile user turn.

    system: battle-static doctrine composed for the fleets in this battle plus
    the per-class FORCES table - byte-identical across checkpoints, so the
    provider serves it from cache. user: the live turn state. (The old single
    system string put live state behind the cache breakpoint: battle A's
    admiral wrote 381k cache tokens and read none - audit ADM-11.)

    Accepts the same keyword arguments as build_admiral_prompt().
    """
    static, live = _admiral_parts(**kwargs)
    return [
        {"role": "system", "content": static.rstrip()},
        {"role": "user", "content": live.rstrip()},
    ]

__all__ = ['ADMIRAL_DOCTRINE', 'ADMIRAL_DOCTRINE_CORE', 'ADMIRAL_GUN_DOCTRINE', 'ADMIRAL_INTENT_ONLY_MISSION', 'ADMIRAL_PD_DOCTRINE', 'ADMIRAL_RESPONSE_PROMPT', 'ADMIRAL_SHIP_ORDER_DOCTRINE', 'ADMIRAL_STATE_MARKER', 'ADMIRAL_SYSTEM_PROMPT', 'ADMIRAL_TORPEDO_DOCTRINE', 'ADMIRAL_TURN_STATE', 'ADMIRAL_VISION_LEGEND', 'CROSSFIRE_EXAMPLE_ACCEL_G', 'CROSSFIRE_EXAMPLE_DEG', 'CROSSFIRE_EXAMPLE_RANGE_KM', 'CROSSFIRE_EXAMPLE_TURN_CLASSES', 'FACING_MEASURED', 'FACING_SPINAL_HITS_TO_KILL', 'MERGE_EXAMPLE_KM', 'MERGE_EXAMPLE_KPS', '_STATUS_ORDER', '_admiral_parts', '_age', '_battle_flags', '_blind_cone_text', '_class_line', '_classes_from_snapshot', '_clip', '_compliance_text', '_facing_text', '_format_captain_reports', '_format_engine', '_format_fleet', '_format_forces', '_format_geometry', '_format_headings', '_format_now', '_format_ordnance', '_format_since', '_format_threat_table', '_format_torpedo_economy', '_gun_band_legend', '_heat_compact', '_inbound_lines', '_inbound_rounds', '_is_clarification', '_lbl', '_magazine_line', '_num', '_own_ids', '_resources_line', '_ship_row', '_solution_text', '_sources', '_span_text', '_standing_plan_section', '_text_attr', '_torpedo_defence_lines', '_tv_turn_time_s', '_type_abbr', '_verdict_legend', 'build_admiral_messages', 'build_admiral_prompt', 'build_admiral_response_prompt', 'build_admiral_ship_order_messages', 'build_admiral_ship_order_prompt', 'build_admiral_situation_brief', 'build_admiral_static', 'class_blind_cones', 'crossfire_doctrine_numbers', 'format_admiral_orders_for_captain', 'format_admiral_turn_state', 'gun_doctrine_values', 'torpedo_launches_per_checkpoint']

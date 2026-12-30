# AI Commanders - Development Guide

## Project Overview
Terra Invicta-inspired space battle simulator where LLM captains and admirals
command fleets: real Newtonian physics and combat simulation, with tactical
decisions made by LLMs (via OpenRouter) or humans (via MCP) every 30s checkpoint.

## Setup

```bash
# Use uv for Python package management
uv sync --locked --all-extras   # --all-extras pulls in the mcp extra (mcp, aiohttp)

# LLM battles need an OpenRouter key (MCP-controlled fleets don't)
echo "OPENROUTER_API_KEY=sk-or-v1-your-key-here" > .env
# Bare Anthropic ids (claude-sonnet-5-5 ...) use the Anthropic API directly
echo "ANTHROPIC_API_KEY=sk-ant-your-key-here" >> .env
```

Provider is picked from the model id (`src/llm/providers.py` `create_llm_client`):
a bare Anthropic id (`claude-sonnet-5-6`, `claude-sonnet-5-5`, `claude-sonnet-5`, `claude-haiku-5-5`,
`claude-opus-5-6`, `claude-opus-5-5`, `claude-fable-5-2`) goes to the Anthropic Messages API through
the official SDK (`src/llm/anthropic_client.py`: adaptive thinking, explicit
`output_config.effort`, tool_choice auto, 1h cache breakpoint on the system prompt,
cost from the dated `ANTHROPIC_MODELS` price table, refusals recorded and never
re-asked, server-side fallbacks off); a `vendor/model` id goes to OpenRouter. Output room: every
request may write `DEFAULT_OUTPUT_TOKENS` (32,768, `src/llm/client.py`; thinking counts, at most what
the catalogue says the model writes), and every commander call whose answer is still cut off before its
orders is asked again with twice the room and one effort step less (`call_policy.reask_overrides`;
the draft keeps its effort). The Anthropic client streams above 16,000. Never lower it to save
money: at 8,192 one model lost two approach turns to its own thinking. Sides
may mix providers (`run_live_draft_battle.py --openrouter-limit`: a smaller cap for the
OpenRouter part inside `--spend-limit`). OpenRouter credit (`src/llm/openrouter_credit.py`,
`tests/test_openrouter_credit.py`): the live launcher compares the expected cost with the credit left
and refuses a battle it does not cover (`--ignore-credit`). HTTP 402 for calls in flight is waited out;
real lack of credit pauses the battle (`--credit-pause`, 60 min), then closes the budget, so no side
flies on without orders. `--flex` (half-price tier first, normal price last) is off by default and
has not been tried against the real service. Tests use `src/llm/mock_anthropic.py` (no network, no key).

## Running Tests

```bash
uv run pytest tests/ -v   # ~4000 tests, ~9 minutes in one process
```

CI (`.github/workflows/tests.yml`) runs the same suite on Python 3.10-3.12 with
`uv sync --locked --all-extras`.

## Running Battles

```bash
uv run python scripts/run_llm_battle.py --alpha-model claude-sonnet-5-5 --beta-model claude-sonnet-5 -v  # 1v1 duel (no default models)
uv run python scripts/run_llm_battle.py --fleet-config data/fleet_config_claude_vs_gemini.json -v
uv run python scripts/mcp_battle.py --config data/fleet_config_mcp_example.json  # human via MCP
uv run python scripts/run_draft_battle.py --auto-draft --no-admirals --trace --seed 3  # free battle
# Anthropic API, both sides drafted and flown by the model, $ cap (--mock-llm: offline)
uv run python scripts/run_live_draft_battle.py --alpha-model claude-sonnet-5-5 \
    --beta-model claude-sonnet-5 --points 150 --turns 20 --reasoning medium --spend-limit 30
```

Free battles fly `HeuristicCaptain` (`src/llm/heuristic_captain.py`). Its default
"tactical" doctrine picks one plan per fleet at its first checkpoint from the two
compositions (`heuristic_flank.choose_default_spec`, constants with their measurements in
`src/llm/heuristic_flank.py`): a gun fleet facing a torpedo fleet (>= half its hulls
torpedo-only) flies "classic" (close fast, kill the boats); against a dreadnought line (>= 30 % of the enemy's gun energy
on hulls <= 0.9 g) with 2+ fast hulls it flies the cut-corner pincer (fast hulls to 70 deg off
the enemy's facing at 150 km, heavies hold as a wall at 230 km, then all engage; called off for
close-and-pass, announced on the FLEET NET, if the fleets close at > 2 km/s before the flankers
are on station); against a
battleship line (>= 50 % on hulls <= 1.05 g) it flies "classic" (`heuristic_tactics.py`:
reach-aware focus fire, gun ships nose-first under a closure cap, coast through a controlled
pass, HOLD_RANGE once closure is gone); otherwise the nose-on wall (close at <= 0.8 km/s to
140 km, then PADLOCK the nearest armed enemy). In every plan torpedo boats hold a standoff
behind the gun line and fire every launchable round, ranked by target size/agility/PD
umbrella; evade overlay vs torpedoes; crippled or disarmed ships open range, dead drives
leave the formation, ships burn clear of dying hulks' blast radius; the plan, focus and
salvos are announced on the FLEET NET. `--doctrine classic` keeps the previous default,
`--doctrine legacy` (or `BattleConfig.heuristic_doctrine`) the pass-4 captain bit for bit;
fixed variants `wall`, `pincer45/70/90`, `pincer70c`, `envelop70`, `split` (two-axis torpedo
strike) and sweep names `pincer{deg}c{km}` stay selectable. `scripts/flank_experiment.py`
measures doctrine pairs on mirror or asymmetric rosters (hit facing, flanker costs, closest
approach); `scripts/tactics_eval.py` runs/analyses seeded grids (kills, closest approach,
rounds inside 150 km, hit rate).

## Project Structure

```
ai-commanders/
├── data/
│   ├── fleet_ships.json    # Ship specs, weapons, armor - source of truth for hulls
│   └── fleet_config_*.json # Fleet battle configurations
├── src/
│   ├── simulation.py       # Battle engine, threat-aware evasion (RUN/PRESENT)
│   ├── physics.py          # Newtonian mechanics, trajectories, rotation
│   ├── combat.py           # Weapons, armor, damage resolution
│   ├── torpedo.py          # APN guidance, No-Escape-Zone, terminal burn
│   ├── torpedo_body.py     # the round as an object: materials, heat, faults, free flight
│   ├── pointdefense.py     # Continuous-dwell PD lasers, per-turret capacitors
│   ├── projectile.py / firecontrol.py / targeting.py / maneuvers.py
│   ├── damage.py / modules.py / geometry.py / thermal.py / power.py
│   ├── shots_to_kill.py    # hits to kill per gun, hull and facing (docs/ships.md, prices)
│   ├── battle_damage.py    # damage consequences: surface fittings (mounts, PD,
│   │                       # tubes, drive), reactor blast, magazine cook-off
│   ├── drive_plume.py      # drive plume wash: heat/armour/fittings for ships in a
│   │                       # burning torch's exhaust cone (no RNG, one snapshot per tick)
│   ├── trajectory_prediction.py  # movement-only shadow sim -> per-frame sim_trace 'plan'
│   ├── weapon_arcs.py      # weapon arcs + turret traverse: masks from data/hull_mounts.json,
│   │                       # mount slew, roll-to-unmask (engine side: CombatSimulation._arcs_*)
│   └── llm/                # OpenRouter client, captain/admiral agents (+vision),
│                           # draft mode + heuristic captains, prompts, tools,
│                           # battle runner/recorder, MCP servers, commander
│                           # notebooks (notebook.py, cross-battle memory),
│                           # range_control.py (anti-merge headings/warnings),
│                           # maneuver_orders.py (standoff/HOLD_RANGE/toward_*),
│                           # communication.py + fleet_comms.py (fleet net,
│                           # captain reports, engine datalink), fleet_intel.py
│                           # (admiral turn state), fire_solutions.py (captain)
├── tests/                  # pytest suite; test_fixes_*.py pin past bug fixes
├── scripts/
│   ├── run_llm_battle.py   # CLI for AI vs AI battles (--fleet-config, --admiral-vision)
│   ├── run_draft_battle.py # draft mode: point-budget fleets + formations
│   ├── draft_tournament.py # seeded round robin of fleet archetypes at equal points (price balance)
│   ├── generate_test_battle.py  # scripted no-LLM recordings for the viewer
│   ├── publish_recording.py  # public copy of a paid recording: no prompts, billing or keys
│   ├── viewer_snapshot.py  # headless Playwright screenshots of the 3D viewer
│   ├── viewer_clip.py      # frame-stepped MP4/GIF clips (director or camera path, resumable)
│   ├── render_readme_media.py  # every README picture and clip (table of recording, time, camera)
│   ├── mcp_battle.py       # CLI for MCP-controlled battles
│   ├── refine_commander.py # Post-battle lesson distillation + rematch gating
│   ├── torpedo_laser_lab.py    # what N turrets do to one round, by range, speed and side
│   ├── torpedo_attack_run.py   # one torpedo cruiser against five dreadnoughts
│   ├── make_demo_recordings.py # regenerates the free demo recordings (never the paid ones)
│   ├── fire_control_calibration.py  # gun P(hit) vs engine outcomes (recordings + seeded harness)
│   ├── perf_check.py       # engine speed + bit-equality: seeded battles and a calibration
│   │                       # slice hashed against perf_check_golden.json, CPU time per case,
│   │                       # --profile CASE. An optimisation must leave every hash identical;
│   │                       # re-record (--record) only on a commit that changes behaviour, with
│   │                       # the Python minor version the golden is compared under (3.11 and
│   │                       # 3.12 give different low bits: use --golden PATH for another one)
│   ├── calibrate_ship_values.py    # every gun class against every other: the measured
│   │                       # correction of the draft prices (data/ship_value_calibration.json)
│   └── calculate_shots_to_kill.py  # Regenerates docs/ships.md combat tables
├── docs/ships.md           # Ship specs + simulated shots-to-kill tables
└── visualizer/             # Three.js 3D battle replay viewer; src/render/ holds
                            # the PBR hull kit (Hulls + HullLights/Markings/Rigs),
                            # Projectiles (in-flight weapons), DamageFX, Rcs,
                            # Tracks, Environment/SkyTextures, PostFX/Bloom/Quality,
                            # HullWear, TargetingLines, Torch (volumetric plumes),
                            # GunLooks, BlastShell, sunShadow, HullPlates (painted
                            # plating maps), HullDressing (pipes, hatches), Nozzle,
                            # FireVolume, DamageLook (shared heat/shard look),
                            # Craters + HullCells + CraterStamps (the wound skin: all
                            # hits of a ship merged into one eroded relief), ImpactPlume,
                            # WingDamage (torn, drained radiators), TornEnds (open
                            # decks of a broken hull), TornBells (hurt drive),
                            # Discharge (gun firing), LaunchFX, TorpedoModel,
                            # TorpedoBody (a damaged round as recorded: patches,
                            # attitude, breakup), TorpedoFaults (leaks, burn-through
                            # spray, explosion),
                            # WeaponShaders, RigidBatch, FrameGovernor; src/ holds the
                            # spectator HUD (HudIndex, Scoreboard, KillFeed,
                            # CommsFeed, TimelineMarkers, Registry, FittingsIndex
                            # + FittingsHud: per-ship fitting/crew state), the
                            # auto director (Director, DirectorCamera) and live mode
                            # (LiveSession, LiveCards, DraftSplash,
                            # OffscreenIndicators, ViewInsets)
```

## Key Constants

- Exhaust velocity: 10,256 km/s
- Main thrust: 58.56 MN (Protium Converter Torch x6; both dreadnoughts x7, 68.32 MN)
- Combat thrust vectoring: 1° deflection
- Target delta-v: 500 km/s (both dreadnoughts 300, given up for armour: nose 350 / sides 80 cm)
- Trident torpedo: 250 kg penetrator, 14 km/s delta-v, 12g; guidance holds a
  ~12 km/s closure floor and dumps remaining delta-v in the terminal burn (~22 GJ
  launched from rest, ~40 from 800+ km out while closing at 5 km/s)
- PD laser: 250 km envelope, continuous dwell, 5 MW beam; light per m2 falls with the spot
  (1.5 / 6.1 / 24.5 MW/m2 at 200 / 100 / 50 km). Turret order: live rounds that can still be
  stopped, then blinded rounds until their course misses every friendly hull
  (`PD_BALLISTIC_MISS_M`, `_round_eta_s`), then surplus beams on live rounds, then slugs. All
  beams of a tick are laid on first, then each lit round heats once (`_heat_torpedoes`)
- Torpedo body (`src/torpedo_body.py`, `tests/test_torpedo_body.py`,
  `tests/test_torpedo_collisions.py`, recorded per `docs/pass-5-recording-additions.md`
  "The torpedo as a body"): engine 0-2.2 m from the tail, two tanks to 6.25 m (white tile on
  Al-Li), mirrored titanium guidance bay to 9.1 m. Per-patch temperature and ablation; the
  side agrees on one patch per round and tick (`TorpedoBody.aims`). Guidance dies by
  burn-through or heat: motor and thrusters stay stuck or open at random and the round is a
  free rigid body (`fly`). Tanks leak (push, torque, falling feed pressure) or explode; over
  25 rad/s it breaks at the tank joint. 63 MJ/m2 from ahead or 28 from the side blinds it.
  Fault rolls use `_damage_rng`. Constants marked (balance) are tuned with
  `scripts/torpedo_laser_lab.py` (one round) and `scripts/torpedo_attack_run.py` (a cruiser
  against five dreadnoughts); after a change run both, `tests/test_doctrine_accuracy.py` and
  the tournament
- Rounds collide (`CombatSimulation._torpedo_collisions`): touching at >= 20 m/s wrecks both,
  slower is a bump, an exploding round throws fragments at its neighbours. Tubes of one ship
  fire, and its rounds light up, >= `TUBE_STAGGER_S` (1 s) apart
- Coilguns fire Terra Invicta salvos: batteries 5 shots 10 s apart then 20 s
  cooldown (5 per 60 s), spinals 5 per 72 s, siege coiler
  2 shots 30 s apart then 50 s (ours, not TI's: 7 km/s, 16.08 GJ, and a dart with a narrow
  crater, `crater_area_m2` 0.14 instead of the 0.30 m2 its mass gives; `Weapon.impact_area_m2`)
- Gun recoil (`impact_physics.gun_recoil`, `CombatSimulation._apply_recoil`,
  `tests/test_gun_recoil.py`, table in `docs/ships.md`): every slug pushes its ship at the mount's
  place in `data/hull_mounts.json` (siege coiler 45 cm/s a shot). Kicks of a tick are noted in
  `_pending_recoil` and applied once, after all fire is resolved. Fixed guns lie on the hull axis
  (kit `bowGun(z, muzzle, ...)`, pinned by `tests/hull_design.test.js`): keep them there, a keel mount
  pitches the ship with every shot. RCS works kicks off; what would take it more than
  `RECOIL_TRIM_RCS_S` (5 s) is stopped by a puff of the drive at token throttle, pitch / yaw and roll
  (`_recoil_trim`; shares its budget, obeys the drive interlock, not logged as `execution_state`).
  `AIC_GUN_RECOIL=0` / `sim.gun_recoil = False` for measurement only
- Heat (TI-derived): Mk3 guns 0.7 efficient (coil 0.31 / heavy 0.52 / spinal
  1.84 / siege 6.89 GJ per shot), PD 30 MW while dwelling; every hull has 60 t
  radiators (780 MW extended) + a 320 GJ sink (both dreadnoughts 70 t, 910 MW, 373 GJ),
  and full-throttle drive heat
  equals radiator rejection. Ladder: guns hold at 90%, radiators forced out at
  100%, reactor meltdown at `REACTOR_MELTDOWN_HEAT_FRACTION` (150%, src/thermal.py)
- Damage consequences (`src/battle_damage.py`, `tests/test_battle_damage.py`,
  recorded per `docs/pass-5-recording-additions.md`): any hull hit can strike an
  external fitting (15% nose / 25% flank or tail; gun mounts and torpedo tubes
  35% health per GJ, PD turrets 60%; a damaged mount cycles up to 2x slower, a
  wrecked tube loses its rounds; 30% of tail hits strike the drive, 15% thrust
  per GJ). Every death is a reactor blast (15 km for a cruiser, x sqrt(dry
  mass)): facing armour, heat pulse, extended radiators, fittings, dying hulks'
  fuses; torpedoes die inside 25% of the radius and go blind inside 60%. A
  destroyed magazine burns half the rounds and blows non-critical neighbours.
  These rolls use `CombatSimulation._damage_rng` (seed-derived), never the
  battle RNG that decides hits
- Drive plume wash (`src/drive_plume.py`, `tests/test_drive_plume.py`, recorded as
  `plume_wash` per `docs/pass-5-recording-additions.md`): a burning torch (300 TW
  jet, a dreadnought's seven engines 350) washes any ship within 7.5° of dead astern out to
  100 km - on axis at full burn 40 GJ/s at 5 km, 16 at 10 km, 4.7 at 20 km, 0.8
  at 50 km (Gaussian 3° core, scaled by the throttle actually produced); above
  4 GJ/s it also burns armour and fittings off the washed facing. Heat stops at
  149% (never a kill by itself). Above 0.78 GJ/s the wash also shreds EXTENDED
  radiator panels (`radiator_damaged`, cause `plume_wash`; retracted ones are
  safe) and the heat ladder does not force radiators out while the ship is in
  such a jet (`drive_plume.radiators_in_jet`, gate in
  `_update_radiator_automation`). A turning emitter sweeps its jet (axis sampled
  every 1.5° between ticks, so a sweep cannot tunnel past a ship). Crew
  radiation dose (`crew_dose_sv`, permanent): wash rate x 0.03 Sv/GJ x
  exp(-armour cm / 100) on the washed facing; 2 Sv = impaired (guns and tubes
  cycle x1.5), 8 Sv = incapacitated (`crew_incapacitated`: coasts, never fires,
  cannot deal damage for the victory rule); `crew_radiation` events. No RNG,
  order-independent, off in the torpedo forecast shadow
  (`sim.plume_wash_enabled`). Drive interlock (`interlock_caps` /
  `apply_interlock`, always on, also while evading; exemption constant
  `PLUME_INTERLOCK_EXEMPT_TORPEDO_EVASION` is off): every ship's throttle is
  capped each tick, from the start-of-tick snapshot, so its exhaust puts at
  most 0.5 GJ/s on a FRIENDLY ship; enemies never limit it; `drive_interlock`
  events, "DRIVE INTERLOCK: throttle held ..." status. An incapacitated crew is
  asked nothing by the runner (UNABLE report, compliance "not executable"),
  MCP commands to it are rejected; crew state and heavy wash go out on the
  FLEET NET datalink (`CREW_STATE`, `PLUME_WASH`). Torpedoes are affected only behind
  `PLUME_AFFECTS_TORPEDOES` (off). Tactical heuristic captains ease the drive
  for a friendly astern (`heuristic_tactics.plume_safe_throttle`); commanders
  see PLUME WASH / PLUME RISK status lines
- Weapon arcs (`src/weapon_arcs.py`, `tests/test_weapon_arcs.py`, recorded per
  `docs/pass-5-recording-additions.md` "Arcs lane"): every battery and PD turret
  fires only in directions its own hull leaves open (`data/hull_mounts.json`, a
  5 degree mask per mount, generated by `visualizer/scripts/export_hull_mounts.mjs`,
  keyed by hull class) and only after slewing onto them (PD 120 deg/s, battery 30,
  heavy 15; great circle, 1 s tick); spinals keep the analytic `pivot_range_deg`
  gimbal. Body frame x forward / y port / z dorsal. `kinematic_state.up` is the
  NAVIGATION up that evasion steers by - never write it; hull roll is a separate
  angle (`ship.arcs.roll`, RCS roll authority = 3.3x pitch RCS) that the rule-based
  layer drives to unmask (inbound torpedoes first, then gun energy; re-planned
  every 5 s) and that never changes motion. Flags `CombatSimulation.weapon_arcs` /
  `.roll_to_unmask` (default on; `AIC_WEAPON_ARCS=0` / `AIC_ROLL_TO_UNMASK=0` for
  measurement, `scripts/arcs_stats.py`); the fire-control calibration harness and
  the head-on PD scenario tests (`all_round_fire` fixture) run without arcs.
  Anything that counts weapons must count weapons that BEAR
  (`src/llm/arcs_status.py`, `fire_solutions.pd_cover(threat_from=...)`)
- Torpedo launch sequence (`src/torpedo_launch.py`, `tests/test_torpedo_launch_sequence.py`,
  recorded per `docs/pass-5-recording-additions.md`): a round ejects from its own rack round /
  VLS cell (`hull_mounts.json` `rounds`, picked target side first) at ship velocity + spin +
  10 m/s and drifts 1 s (eject), then separates on its RCS (~0.6 g, turning 30 deg/s onto its
  first guidance heading), and lights its torch (boost) once it is 50 m from its own and
  friendly hulls, its 15 deg exhaust cone misses its own hull and its nose is within 10 deg of
  the heading; 8 s timeout once clear, 15 s hard cap; the nose is turned up to 30 deg off the heading
  so the first second of burn removes the sideways separation drift (crab-angle light-off,
  thrust always along the nose). Typically 4-5 s, 7 s when the round must turn about. Separating rounds are nobody's
  threat; forecasts include the hold. `AIC_LAUNCH_SEQUENCE=0` / `CombatSimulation.launch_sequence`
  = instant ignition (measurement only)
- Two-stage kills: a non-reactor killing blow leaves an untargetable dying hulk
  (tumbling, torch sputtering) that detonates 0-30 s later; hits on the hulk
  shorten the fuse, a reactor hit detonates it at once (`test_dying_ships.py`)

## Control Architecture

Hierarchical control:
1. **Admiral LLM** (fleet battles): two-phase orders every checkpoint - fleet
   directive plus per-captain orders, including coordinated torpedo salvos.
   Keeps a private standing battle plan (set_battle_plan) echoed back each
   checkpoint - its only cross-checkpoint memory of its own intent
2. **Captain LLM**: tool calls every 30s decision cycle (maneuver, weapons order,
   torpedo launch, radiators, captain's-log notes via log_note, and comms:
   report_to_admiral - DEVIATE/UNABLE/request/contact, acting on orders is the
   ACK; respond_to_orders is its alias - fleet_signal to its own fleet's FLEET
   NET, send_message on the open channel the ENEMY reads, discuss_with_admiral).
   Tool surface is derived from the hull's actual armament - gun tools only on
   gun ships, torpedo tools only on torpedo ships

Fleet comms (src/llm/communication.py, fleet_comms.py): captain reports reach
the admiral at the next checkpoint (CAPTAIN REPORTS, with the engine's
ordered-vs-executed compliance); fleet_signal traffic, admiral notes and the
engine datalink (launches with target and ETA, kills, losses, PD losses) reach
captains as FLEET NET, enemy open-channel traffic as ENEMY TRANSMISSIONS.
Recorded as comms_message / comms_delivered / captain_report events. A failed
directive call leaves captains "(no new fleet directive this checkpoint)" and
is recorded as admiral_directive_failed.

Schedule: checkpoint 1 is at T+0 (orders before the clock starts), checkpoint k at
(k-1) x interval, and every checkpoint's orders fly a full interval - the last one too - so
20 checkpoints end at T+600 and no call is paid for orders that never fly
(`LLMBattleRunner.FIRST_CHECKPOINT_S` / `FLIES_LAST_ORDERS`, `fleet_intel.battle_clock`;
recordings carry `first_checkpoint_s: 0`, older ones lack it and decided first at T+30).
Default effort per Anthropic model: `BATTLE_DEFAULT_EFFORT` in `src/llm/anthropic_client.py`
(high Sonnet 5.6 / 5.5 / Opus 5.6 / 5.5 / Fable 5.2, medium Sonnet 5 / Haiku 5.5); admirals see the
score line by default (`AdmiralConfig.show_score`, `--show-score none` turns it off). The
admiral tactical plot (`--admiral-vision`, the one switch) is kept where used: a 90-call
replay (old plot / new plot / no plot) found no difference in orders.

Within a checkpoint, independent LLM calls (both admirals, per-ship orders, all
captains) run concurrently (BattleConfig.parallel_llm, on by default).
Cross-battle: scripts/refine_commander.py distills notebook lessons from
recordings, rematch-gates them, and battles opt in via use_notebooks/--notebooks.
3. **Rule-based layer**: executes between checkpoints - fire control modes,
   automatic point defense, threat-aware evasion (jink vs guns, RUN from guided
   torpedoes - only when the hull can turn away and back before impact, turn
   times flown from its current spin (`CombatSimulation._turn_time_to`) - PRESENT
   thickest armor when a hit is unavoidable; with no threat EVADE weaves around
   the ship's CURRENT course and never chases). Rotation carries its angular
   momentum: only the available authority changes a spin (a tick with no
   attitude command brakes it on RCS). PADLOCK and token-throttle HEADING turns
   hand over from thrust vectoring to RCS inside `ATTITUDE_TV_HANDOVER_DEG` at a
   rate RCS can stop (`tests/test_fixes_pass5_hunt.py` settle tests, every hull)

Range control (anti-merge): HEADING turns first, then burns (throttle 0 =
attitude only, RCS, velocity untouched). `src/llm/range_control.py` gives
captains, admirals and MCP clients, per enemy group, closing speed, closest
approach, stopping distance, a merge warning and ready-made world-frame headings
(cancel closure - "hold range" once the closure is gone / open range / re-engage
after a pass / pass wide / flank left|right / coast & shoot - "coast & launch" on
gunless torpedo hulls) whose stated effects are pinned by
`tests/test_range_control_and_evade.py`. An admiral
`issue_order(ship_name="all ships", heading, throttle)` is flown as a formation:
throttles matched to the slowest hull, burn start synced (MCP: ship_id "all").
A per-ship heading/maneuver REPLACES it for that ship (MAINTAIN/PADLOCK = engine
off; given with a heading - PADLOCK only at throttle > 0 - the ship flies that
HEADING instead); `evade` alone rides on it - or, with no fleet order, on the
ship's current maneuver (`src/llm/maneuver_orders.py`, `tests/test_order_semantics.py`).
The evade overlay on an order that burns (`_order_burn`: the order itself flies
>= `EVADE_BURN_MIN_THROTTLE` this tick) keeps the order's throttle and swings the
thrust axis round a cone of `EVADE_BURN_CONE_DEG` (20 deg) about the burn line -
continuously while rounds are inbound or an armed enemy is within
`EVADE_BURN_GUN_REACH_KM`, a fresh random cone point every half edge-to-edge swing
(`_evade_burn_swing`, `_swing_dodge_aim`), so fire along the line is dodged too;
armour picks only cone points; off the cone it turns toward it at full authority
and burns at the order's throttle through the whole turn (no idle; range-control
options, the captain's ENGINE ORDER CHECK and trajectory plans include that turn
impulse, `range_control.turn_burn_segments`; range keepers size the correction they
note by cos(angle off), `_turn_then_burn(evade=True)`);
RUN never below the order's throttle (rule in the `src/simulation.py` module
docstring, `tests/test_evade_burn.py`, `scripts/evade_burn_measure.py`). On a
throttle-0 / engine-off order (and the EVADE maneuver) it flies the drive as before:
full throttle, TANK half, BRACE off (`CombatSimulation._evasion_overlay`).
Plain INTERCEPT never brakes (it merges); the anti-merge forms
(`src/llm/maneuver_orders.py`; the same fields on captain set_maneuver /
set_heading, admiral issue_order and MCP set_maneuver): INTERCEPT with
standoff_km (+ arrival_closing_kps) closes, flips and holds that range;
HOLD_RANGE keeps range_km to a target; HEADING toward_point flies to a position
and stops there, toward_ship falls in alongside a ship; evade ('full'|'dodge')
overlays threat evasion on any other maneuver.

MCP mode replaces the admiral+captains of a fleet with any MCP client
(`src/llm/mcp_server.py`, one battle HTTP API on port 8765, `--faction alpha|beta`).
A `draft` block in the fleet config (or `--draft` on `scripts/mcp_battle.py`)
inserts a pre-battle draft phase: MCP clients buy fleets and place formations
via `get_draft_state`/`select_fleet`/`set_formation`/`ready`
(`src/llm/mcp_draft.py`), non-MCP sides draft via their admiral LLM or
auto-draft. The same HTTP server serves live spectator endpoints
(`GET /live/recording` incremental via `?since_t=`, `GET /live/predictions`
with per-ship constant-acceleration paths to the next checkpoint); the
visualizer's `?live=1` mode polls them through a Vite proxy, and
`scripts/fake_live_server.py` replays a saved recording through the same
endpoints for viewer development.

## Ship Classes

| Ship | Accel | 90° Turn (TV) | 90° Turn (RCS) |
|------|-------|---------------|----------------|
| Corvette | 3.0g | 12.1s | 54.2s |
| Frigate | 3.0g | 15.1s | 83.3s |
| Destroyer | 2.0g | 20.6s | 127.6s |
| Cruiser | 1.5g | 28.2s | 206.3s |
| Torpedo Cruiser | 1.5g | 28.2s | 206.3s |
| Battlecruiser | 1.5g | 28.2s | 206.3s |
| Battleship | 1.0g | 36.9s | 288.7s |
| Dreadnought | 0.75g | 49.9s | 495.3s |
| Siege Dreadnought | 0.69g | 52.2s | 517.7s |

The corvette (1 launcher) and torpedo cruiser (4 launchers, 12 rounds each) are the
torpedo-armed hulls; all others fight with coilguns.

## Recording Files

New recordings are gzip (`battle_*.json.gz`: compact JSON, deterministic bytes:
mtime 0, no file name); old plain `.json` recordings stay valid everywhere. All
Python reads/writes go through `src/recording_io.py` (`load_recording` sniffs the
gzip magic, `dump_recording` is atomic, `sidecar_path` gives `battle_x.draft.json`);
never `json.load(open(recording))`. The viewer decodes through
`visualizer/src/RecordingCodec.js` (magic-byte sniff + `DecompressionStream`).
`BattleConfig.compress_recording`; `--plain-json` on the battle
scripts, `run_draft_battle.py --no-recording`; `scripts/compress_recordings.py`
converts a folder (verify before delete). `BattleRecording.to_json` (plain text,
hashed by the perf harness) is unchanged.

## Viewer Rendering Notes

- All custom `ShaderMaterial`s must include `<common>` + the `logdepthbuf_*`
  chunks (the renderer uses a logarithmic depth buffer; without them the
  shader fails to compile or depth-tests wrongly).
- `IcosahedronGeometry(r, detail)` subdivides linearly (20*(d+1)^2 faces) -
  use detail 12-28 for smooth blast spheres, not 3-5.
- Hull scale (`render/Scale.js`, `tests/scale.test.js`; S key, `?scale=auto|true|cinematic`):
  1 scene unit = 1 km. Hulls are BUILT in kit units (`hullSize`: corvette 4, dreadnought
  20.8) and DRAWN by one uniform factor per ship, `userData.k` (scene km per kit unit), set
  every frame by `SceneManager.updateScale()`: `cinematic` k = 1 (the old ~60x
  exaggeration), `true` k = real length / kit length (~0.016), `auto` (default) = true x a
  magnification that is exactly 1 while the real hull covers at least 2 floors of the
  viewport height and eases (C1, monotonic) to a floor of 1.95% x sqrt(L / 65 m) at
  distance. Pure function of camera position/fov and ship position: no state, no viewport.
  `userData.size` stays the KIT size (hull-local code); `userData.drawn` is the size in km
  now. Rules: (1) anything in world space that belongs to a hull multiplies kit-unit
  sizes/offsets by that hull's k (`sm.kOf(id)`, `Projectiles.shipK`), free rounds and
  flares by `sm.kAt(point)`; (2) never bake a scaled value - re-read k every frame or
  re-bake when it changes (Blast `anchor`/`shipId`, `surfaceImpact`; spall and the smoke
  ring at `Scale.bakeScale(k)`, 2% steps);
  (3) real things stay real: positions, trajectories, the blast shell, the reactor blast
  (`Blast real`, sized by `reactorBlastScale` to 0.55 of the engine radius), the far drive
  jet (`render/DriveJet.js`, a 0.5 degree spear that stands for the engine's 3/7.5 degree
  wash, real modes only, `?jets=0` off); (4) camera framing uses
  `sm.framingLength(id)` (static per mode), never the drawn size; constants tuned on the
  kit-size hulls (shadow box floor, AO reach, close-up ramps, framing floors) are
  multiplied by `sm.scaleUnit()`; (5) a pool light on a hull scales reach by k and
  intensity by k^2 (three's 0.1-unit falloff clamp is lowered in SceneManager). main.js
  settles the camera (`scene.syncCamera()`) BEFORE the frame's effects are evaluated, so
  a hull and everything on it use one scale per frame, also on a director cut.
- Gun hits are not decided on the hull surface: the engine gates at 500 m and rolls, so
  recorded `impact_position`s lie a median ~50 m (up to ~1 km) from the hull axis and
  ~1 in 4 misses cross the hull (`tests/fixtures/scale_hits.json` summary). The DRAWN
  path eases onto the crater / clear of the hull over its last 3 s
  (`WeaponTimeline.sample`, `missClearance`); recorded positions are never changed.
- The hull kit (render/Hulls.js) builds parts from `chamferBoxGeometry` and
  `octSectionGeometry` (shouldered sections, wedge bows), all non-indexed and
  merged per material. Plated materials (`hull`, `trim`, `paint`, `dark`,
  `barrel`) use vertex colours and one hull-space UV lattice: geometry added
  outside `HullKit.add` needs a `color` attribute and UVs at `kit.texel` scale
  or it renders black. `mats.bellHeat` is a MeshLambertMaterial; drive only its
  `emissiveIntensity`.
- Effects animate on battle time (spawnTime vs currentTime) so timeline
  scrubbing is deterministic; wall-clock only drives texture turbulence.
- Verify visually with `uv run python scripts/viewer_snapshot.py` (see
  README); llvmpipe frames take >1 s, so the harness sets
  `visualizer.slowFrameOk` to bypass the stalled-tab update guard.
  `--gpu` renders on the real GPU (Xvfb + Mesa d3d12 on WSL2) instead of SwiftShader.
- Graphics quality (render/Quality.js; G key, `?gfx=low|medium|high|auto`): auto-picks low
  on phones and software GL, medium on integrated GPUs, high otherwise; pass `--gfx high`
  for beauty shots. The tier table is the only place that says what a tier pays for
  (`hullDetail`, `plumeDetail`, `fireSteps`, `fxScale`, `compactHdr`, ...); phones have their
  own (`MOBILE_PRESETS`). `FrameGovernor` moves the render scale with the measured frame
  rate; below the smallest scale an auto-picked tier goes without its extras (`leanPreset`: no MSAA,
  AO, sun rays; it may not change what a ship or an effect compiles, `tests/governor.test.js`) and
  gets them back later. Another tier means other shaders and a pause, so it waits for the next battle's
  loading screen (`_needed`), or for a picture under 15 fps. It never runs on software GL or
  in capture runs, so a captured frame stays a function of battle time.
- Draw calls are the phone budget. All moving parts of a hull that share a material are ONE
  draw (`render/RigidBatch.js`: one bone per part, poses in a small texture; the source
  meshes stay in the tree, hidden, for raycasts, breakup and ghosts); a rig that drives a
  material value per part uses its `rigValue` hook, never a material clone. All tracks are
  one draw (`RibbonBatch` in Tracks.js), all streaks and flashes two (`WeaponShaders`
  `RIBBON` / `FLASH` kinds: add a kind, not a mesh). HUD code writes the DOM through
  `hudDom.js` `setText` / `setStyle` / `setHidden`, which skip unchanged values.
- Module-level GPU resources (a cached texture, atlas, shared geometry) outlive the battle:
  three keeps a dispose listener on each that holds the whole renderer. Each such module
  exports a dispose function that `SceneManager.disposeResources()` calls; a texture reached
  only through `onBeforeCompile` uniforms is not found by `disposeTree`. The phone check
  (`scripts/check_mobile_viewer.py`, needs `npm run build:pages`) fails on a leaked battle.
- Chrome and Edge on Windows compile every shader with Direct3D, which copies out every function call
  and every loop over an array: the wound skin once took it 90 s with the page frozen, then failed,
  and nothing on Linux, macOS or a phone showed it. So: no arrays between or inside the stages (write
  a piece out per item, `eachWound` in Craters.js), a long function is called once per shader, and a
  bake that needs neighbours takes them from a texture in a second pass (`SLOPE` in CraterStamps.js).
  After touching a big shader run `scripts/check_windows_viewer.py` (from WSL or Windows, needs
  `npm run build:pages`). `SceneManager.compileShaders` waits for all programs without blocking
  ("Compiling shaders… 12 of 66" on the loading screen, also after a change of tier): a material a
  battle may need must be in the scene by then, and nobody may ask a program anything earlier
  (`tests/damage_look.test.js`).
- Look: ships are fusion torches in VACUUM: magnetic nozzles and one smooth, straight, very
  long lance that only fades behind the lip (`Torch.js` + `DriveJet.js`, drawn as far as the
  engine's wash burns, 100 km). Never shock diamonds, pressure rings, billowing or hanging
  trails: those need an atmosphere (`tests/torch.test.js` pins it for every engine).
  Torpedoes are NOT small torches: exotic chemical motors at 8 km/s exhaust, a wide free
  fan of glowing hydrogen round the bell (`MotorPlume.js`; `FAN_GLSL` is shared with the far
  strip). The fan is alive: gusts (`GUST`) slide outward along straight streamlines at one speed
  and the flame flickers (`burnRoughness`), both functions of battle time. The pattern fades out
  toward the axis, so it can never read as a ring or a shock cell, and it must not lean: one
  texture axis is the streamline, the other the flight (`tests/torch.test.js`). RCS are thin blue plasma jets, everything electric is drawn thin and bright
  instead of as big soft quads. Fire is one baked cloud (`FireVolume`: ray-marched ball on
  medium/high, flip-book cards of the same cloud on low). All hot or torn metal uses the
  heat ramp and shard texture of `DamageLook.js`, and soot/heat follow the drawn plates
  (`plateField`). Air is one ledger per hull section (`DamageTimeline.assignAirSupply` /
  `assignFireAir`): vents, flames (`breachBurn`), crater glow and embers all read what is left
  of it, so a later hole in the same section vents and burns less and nothing burns for ever;
  fuel leaks run on cold, a magazine brings its own oxidiser, smoke and sparks thin out after
  the last hit. A reactor's detonation flash is short but plain to see (peak white ~0.12 s,
  gone at 0.56 s) and follows the condition the main reactor was in (`reactorFlashPower`, from
  `BattleLoader.buildDeathInfo`): full when intact, 40 % when shot to pieces; cloud, wreck and
  the recorded blast radius do not change with it. The wear skin stays off plating with all of its armour: a dark patch where
  nothing hit reads as a false shadow (`tests/damage_look.test.js`). Lines at the pixel floor need a flat antialiased profile: a soft
  one beads along its run without MSAA.
  A point-defence beam has its real width (`render/PdBeam.js`, bound to the engine's beam
  constants by `tests/pd_beam.test.js`): from the 0.5 m mirror to the spot it covers at that
  range, dimmer the wider it gets, with a hairline core; never a solid bar.
  A gun's kick is not thruster work: `render/GunKick.js` (`tests/gun_kick.test.js`) marks shots in a
  WeakMap (the recording is never written to). A trim puff averages 1-4 % over its tick in the trace and
  is drawn as what it was, 5 % throttle for that part of the tick; RCS jets skip the change of spin a
  shot caused (more than the RCS can do, or undone in the next tick) and only answer it.
  Guns drive the slug with PLASMA (`GunLooks.js`, `Discharge.js`): light climbs the coils
  and fills the bore, then torn gas bursts free behind the slug and flies on at constant
  speed, white to blue to violet. Never hoops, lightning or star glints on a gun: they
  read as a spell (`tests/projectiles.test.js`).
- Hits on the plating are ONE skin per ship and one draw call (`render/Craters.js` `WoundSkin`,
  `render/HullCells.js`, `tests/damage_look.test.js`), never a decal per hit: the hull kit's own
  triangles are cut into small cells where something hit, every wound is a row in a small float
  texture, every cell names the 8 wounds that matter most to it, and the fragment shader adds them
  up to one depth. The shape of a crater is not worked out per pixel: `render/CraterStamps.js` bakes
  16 reliefs (`STAMP`: dents, shafts, breaches, exits, a gouge, a scorch) once per tier on the GPU,
  every wound picks one and turns, mirrors, scales and stretches it, every skin vertex carries its
  place in the tile of each of its wounds (`aHitA..D`), and the shader makes one lookup per wound.
  A crater's size follows the gun, hardly the hull (`calibre`). So craters run into each other and the plating is drawn once however often it
  was hit. `show(n)` is a pure function of the number of wounds (seek-safe, incremental). Depths
  are in armour thicknesses (`PLATING`, laminate of `PLIES`): only what the engine calls a
  penetration goes deeper than 1 and opens a view into the decks behind; the shape follows the gun
  (`woundLook`, from `shot_fired` `weapon_type`) and how worn the panel is (`armor_remaining_cm`
  against the first trace frame); recordings without these fields fall back to energy and a clean
  panel. Exit holes appear on the far side only for a round that went through (`goesThrough`).
  Tiers (`craterTier`): low has 3 march steps, 4 wounds a cell and 2 rooms; the shape is the same.
  Sections of a broken hull take their wounds along (`WoundSkin.section`, `DamageFX.sectionWounds`).
  Low tiers draw the wear overlay (a second full hull) for a failing reactor only (`HullWear.lite`):
  craters bring their own soot and bare metal.
  Every wound of a cell is written out in the shader by name, without arrays (Direct3D, below); a
  first look (`lookAt`) finds out whether there is anything, the long sum (`addWound`) is there once.
  Its work per frame (`ShipView.updateSkin`) must stay near zero when no new hit lands: hulls out of
  the picture or drawn as their merged stand-in wait, and wounds are cut ahead of their hit, one a
  frame (`DamageFX._prepare`). `plateDetail` / `craterTier` return one shared object per tier because
  the skin is started over when that object changes (a fresh one per call cost 150 ms a frame).
  The skin is lifted along the eye ray in the vertex shader, never by moving cells, so it has no
  gaps at hull edges. Ejecta and spall of a hit fly in straight lines at constant speed (`drag` 0),
  most of it as one thin funnel (`Particles.js` `aimFragment`). The first instant is
  `render/ImpactPlume.js` (one mesh, one draw, a function of its age; `tests/impact_plume.test.js`):
  a dome of vapour gone in a tenth of a second and a sheet of molten armour that tears into threads
  and cools, leaning the way the round went. Never a ring on the plating or a ball of fire for a
  stopped round. The shock shakes paint flakes off round the crater (`_allocSpall`).
- Broken parts follow the recording and are pure functions of battle time (`tests/torn_parts.test.js`;
  a seek away and back gives the same pixels). A part that is whole costs nothing: materials and
  geometry are swapped only on the ship that was hit, and every variant is in the shader warm-up
  (`DamageFX._addWarmObjects`).
  Radiators (`render/WingDamage.js`): the engine's four panels map onto the 2 or 4 drawn wings
  (`wingPatches`); each struck wing has one small texture (torn edge, dry coolant channels, soot), the
  share of dark channels is the recorded health lost, a destroyed panel breaks off and tumbles away.
  Broken hulls (`render/TornEnds.js`): `breakPlan` / `breakHull` cut the plating along one ragged
  `tearLine`, the same for both pieces; what was buried in a bigger part is dropped (`unbury`), and the
  opening is a shader that marches through rooms (`ROOMS` per tier) behind real torn decks and
  bulkheads. The cutting is done ahead of the detonation in small steps (`DamageFX._cutAhead`,
  `cutSteps`): never do it in one frame, a dreadnought took 100 ms.
  Drives (`render/TornBells.js`, `Torch.js`): `damagedNozzle` says which bells are dark or rough,
  `faultAngle` on which side, and metal and plume both read those two. The hull's bell metal and liner
  get a material variant that cuts, bends and heats the bells; only the torn rim glows, never the
  inside (that read as a flower). A hurt bell's beam leans and hunts (`beamLean`, a shear in the vertex
  shader), frays into strands with gaps, some of them dirty orange among the blue (a strand is dirty or
  it is not: half and half is pink), spills a tongue over its torn lip (`spill`, one more instance),
  and the far jet leans with it (`driveAim`). A sound drive is drawn exactly as before.
- `--trace` recordings carry optional per-ship frame fields: `acc`, `omega`,
  `alpha`, `turn` ("tv"|"rcs"), `evade`, `tgt`, and `plan` {t_cp, dt, path,
  sigma, fwd, mode, stale?} (predicted path to the next checkpoint; sigma is
  calibrated per evasion mode; checkpoint frames are re-predicted after the
  new orders apply, `stale` marks them until then); header `decision_interval_s`.
  Torpedo frames add thruster telemetry `thr`, `fwd` (engine burning) and
  `rcs` (lateral RCS thrust vector, rare: only small precision trims) -
  never read by guidance, but a round that is blinded keeps them as its stuck settings
  (`src/torpedo_body.py`). Torpedoes have no fins.
  Every consumer (TrajectoryPredictor, Rcs) must fall back gracefully on old
  recordings without them. Prediction must never draw from the battle RNG or
  change results - `tests/test_trajectory_prediction.py` pins seeded on/off
  equality.
- Render globals (lighting, shadows, IBL, post) live in render/Environment.js,
  render/PostFX.js, render/Bloom.js, render/sunShadow.js and render/Quality.js;
  effects and hull materials are tuned against them, so change them in one
  place and re-shoot the reference frames. Medium and high: sun shadow map
  (box fitted each frame to the hulls on screen, `chooseShadowFocus`; hull
  meshes are flagged cast/receive by material type in
  `SceneManager._flagShadowMeshes`, so any opaque MeshStandardMaterial hull
  part casts), screen-space AO (reads the LOGARITHMIC depth texture:
  w = exp2(d * log2(far + 1)) - 1; held off emitters by luminance), the
  anamorphic streak. All tiers: the print grade and exposure adaptation
  (metered from the coarsest bloom level, stateless so scrubbing stays
  deterministic). Shadow-side fill is image-based (PMREM: cool anti-sun lobe,
  planet bounce, floor - `ENV_FILL`/`ENV_BOUNCE`/`ENV_AMBIENT`), never drawn
  on the visible sky.
- Auto director: `src/Director.js` turns the recording into a shot list (pure,
  no THREE; `lookahead: false` in live mode is causal), `src/DirectorCamera.js`
  frames each shot type as a pure function of (shot, battle time, positions), and
  `CameraController` applies it plus blast shake (`Director.shakeAt`, battle time).
  Never add wall-clock easing to a director pose: `tests/director.test.js` pins
  seek-away-and-back equality. Shake is on the camera only for the draw (`main.js`
  wraps `scene.render()` in `applyShake` / `removeShake`). Kill shots and shake are
  keyed on `DamageTimeline.shipDetonationTime` (the frame the viewer blows the ship
  up), the pull-back distance on `Explosion.blastExtent` - change a blast's curves
  in `Blast.update` and that function together.
- Weapon arcs: `data/hull_mounts.json` (per hull class, every mount's pivot, axis
  and blocked-direction mask in the body frame: x forward, y port, z dorsal =
  hull-kit Z, X, Y) is GENERATED from the hull kit by
  `node visualizer/scripts/export_hull_mounts.mjs` (`--report` prints PD/gun
  coverage per hull), together with the viewer's copy
  `visualizer/src/render/hullMountsData.js`. Regenerate both after moving a
  turret, PD mount or superstructure block, or changing a hull's weapons;
  `visualizer/tests/hull_mounts.test.js` fails until you do. Seed-/faction-
  dependent decoration (greebles, livery) is tagged `seeded` and is not an
  occluder, so the file is keyed by class only.
- Hull attitude: trace frames with `up` orient the hull by `fwd` + `up`
  (`src/HullFrame.js`, slerped as a rotation); without it the old lookAt roll
  (world-up +Y). Every consumer that rebuilds the hull frame from a trace sample
  must go through `hullBasis` / `hullQuat`. Mounts are posed from the trace's
  `tur` ([az, el, state] per mount, hull_mounts order) when present; otherwise
  `render/HullRigs.js` aims from the event log, clamped to the masks and slewed
  at the engine's class rates (`MountLimits.TRAVERSE_DEG_S` mirrors
  `src/weapon_arcs.py`), as pure functions of battle time. The fixed gun swings too
  (`pivot_range_deg`: 30 deg, siege 20): `spinalAim` / `poseSpinal` turn its barrel about the ball in
  the bow port, reading `tur` one frame ahead (a shot is stamped with the start of its tick, the aim
  with the end), and `Projectiles.localMuzzle` fires from that tip (`tests/spinal_gimbal.test.js`).
  `HullKit.bowGun` builds the armoured housing, the socket and at least 5.5 muzzle radii of barrel;
  the drawn length is free: the engine's recoil lever is `SPINAL_PUSH` in `export_hull_mounts.mjs`, and
  a swinging barrel masks no other mount (the siege gun's does). Portraits: `assets/ships.webp`.
  Wounds never lie on the barrel, it moves.
- Gun barrels are round at any size (`render/Coilgun.js`, `tests/hull_design.test.js`): one ring of
  vertices, three levels of sides in one index, `barrelDetail` draws the coarsest whose flats cut
  less than half a pixel, by the distance to the gun itself (`FleetHull.gunDistance`), not to its
  ship. A step smaller than a shadow texel on a barrel throws a ragged shadow: keep rims flush.
- Tactical layer (fleet range): `src/TacticalLayout.js` is the pure layout (no DOM/THREE):
  label density (`auto|minimal|full`, L key, `?labels=`, localStorage `aic.viewer.labels`),
  single-linkage same-side clustering in screen px (`CLUSTER_PX`, group chips), chip placement
  off every hull box, chip and HUD panel, torpedo waves grouped by target + launch burst
  (`groupWaves`). `ContactOverlay` projects ships and torpedo heads and applies it; hover
  (CSS / `setHover` from registry rows) expands a chip on top and never feeds the layout.
  `render/TargetingLines.js` draws one weighted line per (side, target, on-screen shooter
  cluster), faint unless focused or firing; below `full`, unfocused ships' tracks keep only
  their path (`Tracks.othersPathOnly`). `tests/tactical_layout.test.js` pins no-overlap,
  clustering stability and scrub determinism.
- Ownership: in-flight weapons live in render/Projectiles.js (WeaponTimeline
  decides what exists at time t); persistent hit aftermath and deaths in
  DamageTimeline.js + render/DamageFX.js (which hands the wounds to render/Craters.js); hulls expose `userData.rcsMounts` /
  `pdMounts` for Rcs.js and the PD beams.

## Doc/Prompt Invariants

- Orbital approach (`src/llm/orbital_approach.py`): turns of 300 s until the fleets are in contact,
  at most six; the battle then lasts `tactical_window_s` (600 s) from its opening, whenever that is
  (`ApproachResult.mission_deadline_s`). The relay scores in the last 360 s, and only for ships that
  hold it: inside 250 km and slower than `hold_speed_kps` (1 km/s) relative to it (absent in older
  recordings = no limit). Every rule text is built from the config (`opening_rules`, `relay_rules`,
  `approach_rules`, `approach_draft_facts`); the brief carries what follows for this fleet
  (`directions`, `battle_opens` from `forecast_opening`, `coast_relay_pass`, `stop`). In the battle the
  directive lists the admiral's own ships against the relay (`ObjectiveTracker.format_fleet_outlook`:
  scoring or why not, when coasting leaves the zone, where a turn and full brake stops); a ship's own
  line gives its world position, never the offset to the relay (once read as the position: 14 of 35
  waypoints mirrored through it). The threat table gives the fleet's own P(hit) on each enemy, how many
  guns bear and whether he dodges (`fleet_intel.gun_outlook`, the captains' gate): without it one admiral
  kept its fleet on the ship that dodged, 138 rounds from beyond 300 km and no hit. Facts only. Port is +y
  for alpha and -y for beta, as in the body frame; approaches recorded before 2026-12-24 flew it the
  other way round (`scripts/replay_relay_movement.py` `as_flown`). An LLM admiral names its second
  group in turn 1 (`flank_ships`); a pair 75 s from a pass opens the battle for every ship
  (`pair_makes_contact`; with 150 s one fast torpedo cruiser killed five unescorted
  dreadnoughts of 24 December, with 75 s about two: `docs/torpedo-balance.md`); its approach notes become its first standing battle plan
  (`ApproachResult.plan_notes`). An approach turn without orders is asked again once; then the
  autopilot flies it (`HeuristicApproachAdmiral`, `relay_burn`: to a stop at the relay before the scoring
  window; a wing with torpedoes runs in on the last turn) and the turn log says why
  (`alpha_autopilot` / `beta_autopilot`). Approach calls are recorded as `model_call` with
  `phase: "approach"` and `approach_time_s`, role `approach`. Fleet buyers are told of the approach
  and the relay (`approach_draft_facts`). The prompts state rules and one measured warning against
  lobbing torpedoes while drifting (`attack_run_fact`), never a recipe: the owner wants the
  models to work strikes out themselves.
- Long turns (`BattleConfig.long_turns`, on in `run_live_draft_battle.py`, off elsewhere): when no
  weapon can reach anybody before the decision after next, whatever either side does
  (`call_policy.out_of_reach_for`: both sides at full burn toward each other, guns, tubes, rounds
  in flight, dying hulks), the orders fly up to `LONG_TURN_INTERVALS` (3) intervals. The runner sets
  `simulation.decision_interval` for that turn, which every text and forecast reads; checkpoint
  numbers count intervals and jump; `long_turn` event.
- Numbers quoted in captain/admiral doctrine (`src/llm/prompts.py`) are bound to
  engine constants or seeded runs by `tests/test_doctrine_accuracy.py` - change the
  engine and the tests will tell you which prompt claims drifted.
- Gun P(hit) (`firecontrol.calculate_hit_probability` = conversion x track, via
  `CombatSimulation.gun_firing_solution` for the FIRE_WHEN_OPTIMAL gate, captain/MCP
  forecasts and shot_fired) is pinned against what the engine delivers by
  `tests/test_fire_control_calibration.py`, per target maneuver class (EVASIVE, evade
  overlay, HEADING turning / burning, INTERCEPT, PADLOCK) x 100 km so errors cannot
  cancel. The dispersion roll consumes only the conversion part; shot_fired records the
  forecast's inputs (`fc`: dodge, missed jink burn, pending HEADING burn, the stale
  burn of an order applied that tick, the swing of a burn). If the gate, the roll, evasion/dodging or the lead
  changes, re-run `scripts/fire_control_calibration.py` (harness + table) and regenerate
  the fixture: 32 `--doctrine legacy` + 32 `--doctrine tactical` heuristic battles and
  every harness round (`fixture ... --harness-keep 1`) into
  `tests/fixtures/fire_control_shots.json`; battles recorded on older engines go to the
  separate historical file (`--label HISTORICAL ...`), which only the flash-mirror
  residual pin reads. Dodgers are bucketed by base maneuver (dodge:PADLOCK,
  dodge:HOLD_RANGE, dodge:HEADING) and modelled by their state at the shot (calm vs
  reacting, `firecontrol.DODGE_CALM_ACCEL_FRACTION`); one swinging a burn (the overlay
  on a burning order, fc `swing`) by `firecontrol.SWING_ACCEL_FRACTION`; a range keeper
  turning under the overlay at its feed-forward share (`simulation.KEEPER_TURN_DODGE_SHARE`).
  Buckets still
  outside 1.5x are named in the test's `RESIDUALS`.
  The doctrine P(hit) table is bound by `tests/test_prompt_structure.py`. Known residual:
  LLM fleets dodging a whole fleet's fire were hit even less than forecast
  (firecontrol.JINK_ACCEL_FRACTION).
- Side symmetry: the engine must not care which fleet is alpha or was added
  first. `CombatSimulation.step()` resolves weapons fire, point defence and
  the ship updates (`_update_ships`: every ship steers on the start-of-step
  state of the others, new states are staged and installed together) each from
  one snapshot. `tests/test_side_symmetry.py` pins it exactly: mirrored
  RNG-free (or flat-RNG) engagements stay mirror images and do not depend on
  insertion order. Per-tick logic that reads another ship must never see a
  ship already updated this tick (a mirrored HOLD_RANGE pair used to split
  into CLOSE and HOLD that way, and mirror battles went to one side by roster).
- After any armor or damage-model change, regenerate the combat tables in
  `docs/ships.md` with `uv run python scripts/calculate_shots_to_kill.py`.
- Draft point costs are DERIVED from `data/fleet_ships.json`, not hand-typed
  (`ship_point_cost` in `src/llm/fleet_draft.py`). A gun hull pays for what it is worth in
  a fight, sqrt(how hard it hits x how long it lives) relative to a battleship
  (`src/llm/ship_value.py`, `fight_value`: P(hit) x shots per minute / hits to kill, over
  facings and ranges, `src/shots_to_kill.py`), times one measured correction per class
  (`data/ship_value_calibration.json`, written by `scripts/calibrate_ship_values.py`: every
  gun class against every other), plus a point per PD turret. A torpedo hull pays for
  armour tonnage, PD and magazine depth x per-round yield. Change a hull or a gun and
  prices move on their own; the cost tables in `docs/draft_mode.md` and `README.md` then
  need the new numbers, and `tests/test_ship_value.py` says when the battles must be fought
  again (a fight value > 15 % away from the measured ship). New prices also mean new
  auto-drafted fleets: re-run `scripts/admiral_doctrine_facts.py guns` (admiral doctrine
  tables) and re-record the perf golden. Never re-add a hard-coded
  `SHIP_POINT_COSTS` literal - torpedo armament was nearly free that way.
  After a change to torpedo guidance, point defence, the heuristic captains or
  the time-limit scoring, re-run `scripts/draft_tournament.py` (cached by
  engine source + rosters + hull prices + seed) before touching
  `TORPEDO_POINTS_PER_GJ`. Every hull must stay draftable at the default
  100-point budget (pinned), and the time-limit verdict values a hull at its
  draft price (`ship_class_value`; `SHIP_CLASS_VALUES` is only the fallback).

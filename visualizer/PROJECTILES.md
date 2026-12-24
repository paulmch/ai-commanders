# Projectile rendering handoff

`render/Projectiles.js` owns in-flight weapons and short-lived effects.
These include coilgun slugs (velocity-aligned tracer, 1 s cooling
wake, 6 s fading coast for misses), torpedoes (instanced finless body with a
gimbaled bell, throttle/phase-sized motor plume, plasma RCS jets, a faction
arrowhead at fleet range pointing along its travel), continuous PD
beams (burn spot on the facing surface of the round, ablation sparks), coil
muzzle discharge, torpedo ignition/burn-out/seeker-kill/intercept flashes and
the instant hull-impact flash + spark burst (on the DamageFX crater of the
round: pierce = spall jet, graze = fan along the plating; duds skip off the
hull), and the fleet-range engagement lines (`TargetingLines.js`, ribbon kind
8). `WeaponTimeline.js` indexes the recording (plus `threatsAt` for inbound
torpedoes and the per-ship fire index); `WeaponBatches.js` holds the shared
draws (ribbons, flashes, fleet-range markers, torpedo bodies + bells) and
`WeaponShaders.js` their GLSL with the list of kinds (`RIBBON`, `FLASH`);
`Discharge.js` draws a gun from charge to cooling barrel (looks per class in
`GunLooks.js`), `LaunchFX.js` the launch sequence, `TorpedoModel.js` is the
round's geometry and metal, `TorpedoRcs.js` the torpedo thruster math. Slug and torpedo wakes carry the
firing side in their seed (`factionSeed`). Sampling battle time keeps effects
consistent across pauses and seeks. The strongest nearby discharges can
borrow up to two lights from the scene's existing pool.

## Merge hooks

- `SceneManager.init`: `this.weapons = new Projectiles(this)` before warmUp.
- `SceneManager.getEntityPosition`: consults `this.weapons.position()` first.
- `main.js` animation: `scene.weapons.update(loader, t)` replaces the old
  per-entity projectile/torpedo/PD-beam loops and the shot muzzle-flare loop.
  The torpedo-moment loop and the visual-impact loop are KEPT, but with a
  recording loaded `spawnTorpedoDetonation` / `spawnHitEffect` return at once
  (`damageFX.ownsImpacts()`): DamageFX spawns every persistent hit blast from
  the damage timeline (kineticStrike / breach / warhead for torpedoes by
  recorded yield and breach, impact / pierce / graze for slugs) at the mark's
  crater, carried with the struck ship. Torpedo misses still spawn their flare;
  moments in `OWNED_MOMENTS` (seeker kill, intercept, burnout) are skipped via
  `scene.weapons.ownsMoment(kind)` because this module draws them.
- `main.js` reset: `scene.weapons.clear()`.

The legacy `SceneManager.updateProjectile/updateTorpedo/updateContinuousBeams`
paths were removed in the polish pass; `getEntityPosition` answers rounds from
this module only.

## Rendering notes

- Ribbons keep their bright core >= ~1.5 px wide (`vPx` in the shader), so
  thin tracers and PD beams no longer bead at range.
- Draw scale (`render/Scale.js`): hulls are drawn at `userData.k` scene km per
  kit unit - real size up close in the default `auto` mode, ~60x oversize in
  `cinematic`. Every size in this module is authored in kit units and
  multiplied by the scale of what it belongs to: `shipK(ship)` for anything on
  a hull (muzzles, PD lenses, flashes, impact sparks), `freeK(point)` for a
  round in flight (torpedo body, plume, RCS, tracer glow). Never bake a
  scaled value: in `auto` the scale follows the camera.
- A recorded launch sequence begins on its drawn rail or cell. At true scale
  the round follows its recorded position. A magnified hull stretches the
  separation near the rack and the extra offset fades with distance, so the
  round keeps pulling away as the camera watches from fleet range. Older
  recordings use `Projectiles.lift()` to bring a fresh round clear of the mesh.
- Muzzles: a hull kit may expose `ship.userData.weaponMounts[weapon_slot]`
  (Object3D); otherwise the turret rig in `userData.gunTurrets` whose `slot`
  matches the shot's `weapon_slot` (barrel tip computed from the rig's fixed
  mount and the round's launch bearing, never the animated rig state), else
  the spinal mount: the kit's `userData.spinalMuzzle`, else the per-class
  `SPINAL_MUZZLE` table in `WeaponTimeline.js` (`spinalMuzzleInto`; DamageFX
  puts a wrecked spinal's scorch on the same point). `muzzleLift()` offsets a
  fresh slug from ship centre to that muzzle and blends the offset out over
  ~2 hull lengths of flight.
- `Coilgun.js` builds the open bore and three sleeves in one mesh. Each
  barrel has its own `coils.drive` (three bands and the bore, from
  `GunLooks.coilCharge`) and `coils.after` (heat left by the last shot,
  recoil stroke of a spinal gun). The glow follows the turning barrel. Only
  the final glint and flash lock the turret to the launch bearing. Flash
  kind 4 adds soft blue light even on phones with bloom off. Seeking clears
  the previously lit barrels.
- All turret barrels of a ship share one material, so `RigidBatch` draws them
  in one call. `packCharge` squeezes a barrel's state into the one number the
  batch hands each part (`userData.rigValue`), exact in a float; the shader
  unpacks it. `gatherBarrels` sorts the merged index so `barrelDetail` still
  switches all of them to half the sides. A spinal barrel is a single draw
  anyway and keeps plain uniforms.
- The guns drive the slug with plasma. It is lit at the breech, the coils push
  it up the barrel until the bore is full of light, and when the slug is out it
  bursts free behind it: a jet down the firing axis and out of the muzzle brake
  (kind 9) and a cloud of torn gas (flash 8). `GunLooks.plasmaPuff` flies the
  cloud as free gas in vacuum: distance and width grow in proportion to time,
  it dims and cools from white through blue to violet as it opens up, and the
  fast part is gone first. The cloud coasts on with the ship's velocity at the
  shot (`coastOffset`). No hoops, lightning or star glints: they read as a
  spell, not as a gun (`tests/projectiles.test.js` pins it).
- Shader noise must hash whole numbers. A seed arrives as a varying and is
  rounded differently from pixel to pixel; hashed raw it turns a filament into
  dots. Use `floor(seed * N)`.
- Quality tiers: `applyTier` reads `fxScale` (always the first n of the same
  seeded list, so a low tier draws a subset of the same shot), `plumeDetail`
  (samples per ray, a uniform) and `hullDetail` (from which size the full
  torpedo model is drawn). No tier compiles its own shaders.
- A PD beam is as wide as the engine's (`PdBeam.js`, bound to
  `src/pointdefense.py` by `tests/pd_beam.test.js`): 0.5 m at the turret's
  mirror, 0.5 / 1 / 2 m on a round 50 / 100 / 200 km out, focused to less
  closer by. Both ends are drawn on the scale of the round (KIT_M), so the
  spot covers as much of the model as of the real body. The same power on more
  width is dimmer, and the burn spot, its plume and its sparks weaken with
  range (`biteGain`). Light that misses the round runs on `BEAM_PAST` spot
  radii. Finer than a pixel the beam is a thread that opens slightly.
- The two ends of a beam can differ a hundredfold in width on screen: offset,
  width and pixel size are divided per fragment (`vBeam`), and the strip is cut
  a little outside the picture (`sideClip`). Without that a beam vanished when
  its target was behind the camera.
- PD beams start at the lens of the firing ball (`userData.pdMounts` by
  turret name, else by index; seeded hull point on hulls without mounts).
- Gun rounds and torpedoes share the sub-tick contact in
  `impact_time_s` when available. Legacy gun hits use a travel estimate.
  The simulator tests a moving cylinder. The viewer casts the incoming
  ray against the hull kit, using velocity relative to the target and
  correcting older navigation-frame hits for the ship's recorded roll.
  Hits on a masked fitting leave the wreck there and stop on the first
  intervening plate. A torpedo can lead with its seeker, casing, thruster
  or engine bell. Its centre stays outside at contact.
- `damageFX.surfaceFor(roundId)` supplies the point shared by the impact
  flash, blast, spall and scar. `surfaceImpact` adjusts the drawn path as
  the camera scale changes. Alignment starts at least `TERMINAL_BEND_S`
  before impact if flight time permits. The last stretch follows the
  approach in the rotating target's frame. A flash keeps a roughly
  four-pixel minimum size at fleet range.
- `missClearance` checks the entire pass against the drawn length and beam
  at the current magnification. A miss eases sideways before reaching the
  hull, then flies on parallel to its recorded path. A close failed
  torpedo roll within `DUD_REACH_KM` can still show a harmless spark skid
  on the plating (`dudSkims`, `damageFX.hullSurface`).
  The loader's torpedo `miss` flare (main.js) still pops at the round's last
  sample as well.
- `positionAt(type, id, t)` gives a round's displayed position straight from
  the recording (HullRigs aims PD balls with it).
- Old recordings lack terminal-burn flags; the plume phase is inferred from
  fuel use, range and closure (explicit phase fields win when present).

## Torpedo thrusters

No fins: a space torpedo steers with its engine and its RCS. The sim
(`src/torpedo.py`) gimbals the main engine to thrust in any direction
(cruise closure burns, APN corrections up to 90 deg off the flight path, the
terminal NEZ burn) and routes only small precision trims through lateral RCS
at 5% of main thrust with the engine cold (`GuidanceCommand.use_rcs`, the APN
"correction" branch: above the 12 km/s closure floor, outside the terminal
burn, predicted miss > 50 m and a command inside RCS authority). That is
~0.6% of guided ticks in the auto-draft fleet showcase and ~11% of torpedo
frames against a jinking corvette (`generate_test_battle torpedo_strike`),
5-20 s before impact. The combined main+RCS command is never issued.

Recordings carry per torpedo per frame, for the tick that ENDED at that
frame: `thr` (main throttle 0..1), `fwd` (thrust = nose axis, unit, only
while the engine burns) and `rcs` (lateral RCS thrust, unit direction x
throttle, only while it fires). `TorpedoRcs.js` turns that into:

- Attitude: the nose is on each tick's thrust axis by the time that burn
  starts; with the engine cold the seeker holds the target (nose down the
  line of sight, which also makes the sim's LOS-perpendicular trims purely
  lateral), or the last attitude once the seeker is dead, the tanks are dry
  or the target is gone. Slews follow a trapezoidal rate profile: a spin-up
  couple, coast, a brake couple (`slewProfile`, `pulsesAt`). Engine lit,
  the gimbal takes the torque (the bell deflects up to 6 deg and the plume
  follows it) and only slews > 4 deg add RCS jets; engine cold, the quads
  do it all.
- Quads: two rings of four radial nozzles (`RCS_LAYOUT`). `jetLevels` fires
  the quads facing away from a translation thrust on both rings (pure force)
  and opposite sides fore/aft for a couple (pure torque). Trims are pulse-
  width modulated at the recorded throttle (0.2 s period).
- Rendering: a firing quad is a small plasma thruster like the ships' own
  (`Rcs.js`): a hard glint in the nozzle and a blue-violet lance (kind 7) that
  snaps out in 35 ms and lets go of the nozzle in 130 ms when the valve shuts.
  A long burn is a train of such shots (`PULSE.shot`). Nothing drifts away.
  A turn during a side burn can ask for opposite nozzles of one ring at once;
  `netJets` keeps the weaker side shut. Sized to the hardware and faded out
  between ~16 and ~5 px of body length, so fleet range shows only the
  faction diamond.
- Plume: on/off from `thr` (an RCS trim burns fuel but no longer lights the
  main plume), length and width scale with throttle. A small fusion torch:
  blue-white core with standing shocks, violet sheath, no orange. At light-off
  it snaps out past its length and settles within 0.3 s, at a constant opening
  angle from the bell.
- Model: ~5300 triangles with the bell, or one ~160-triangle far mesh below
  `MODEL_PX` of body length (no contact marks, no gimbal). Seams, hazard
  stripes and soot are drawn in the shader and fade before they alias.
- `TorpedoContact.js` tests mesh points, so it also samples along long edges:
  a tank wall is a single quad and a strut would pass between its corners.
- Old recordings (no `thr`): the body follows velocity as before and a
  trim is inferred only where the velocity turned while the main engine was
  cold (fuel use < 0.03 km/s per s): finite-differenced acceleration minus
  its along-axis part, above 0.5 m/s^2 of rounding noise (`legacyTrim`). On
  the showcase this finds all 11 recorded trims with the right direction,
  plus five 5-7%-throttle lateral main burns.

## A torpedo as a body: heat, leaks, breakup

Recordings with `nose`/`up`/`hot`/`spin`/`p` on torpedo frames
(`docs/pass-5-recording-additions.md`, "The torpedo as a body") get `tr.body`
(`TorpedoBody.js`, pure). Older ones have `tr.body === null` and keep the contact
marks of the beams, the arc ring at a seeker kill and the seeded tumble.

- Skin: guidance bay a panelled mirror (its sun glint is capped so it neither
  flickers nor blooms), tanks white tile, engine bay bare titanium. `hot`
  patches go to four instance attributes (`MARKS`); the shader puts each on its
  section and side, lets it glow by its temperature (`kelvinHeat`: nothing below
  800 K), strips it (state 1) and opens it (state 2, the inside is worked out per
  pixel). A nose burnt open from ahead is folded in by the vertex shader. The
  engine stops cooling a patch it has burnt through: `rimKelvin` does it here.
- Attitude: a blind round turns with its recorded `spin` from frame to frame and
  meets every recorded attitude exactly (`blindKeys`, `blindAttitude`).
- Motor and thrusters: `thr` and the drawn nose; the stuck thrusters are fixed to
  the body, so their recorded world-frame mean is turned back into it. With the
  tank pressure `p` both weaken, cough and go out at 0.15 (`sputter`).
- Leak: the motor's gas fan in cold colours (`plumes.add` with a gain below 0) out
  of the recorded hole, as strong as `p`. No trail.
- Tank explosion, collision, a neighbour's fragments: `drawBurst`, sized by the
  cube root of `fuel_kg`, over in about a second. The event is stamped at the start
  of its second; the round first flies on to the recorded `position`.
- Breakup: `piece` in the body's vertex shader draws one half of the same mesh, so
  the two halves are two instances. The front half follows the track and turns
  about its own centre of mass; the rear leaves the other way for 4 s. The moment
  within the second comes from how fast the round was spinning up.

## Launch sequence

`LaunchFX.js` draws three beats over what the recording says the round does.
The cell lamps come on 2.1 s before the push (`CELL_LEAD_S`; `HullRigs` cracks
the hatch at 2.5 s), then cold gas and frost: the one soft moment, on purpose.
The round drifts and turns on its plasma jets, its running lights blinking one
beat after its neighbour's (`tr.salvoIndex`), the sun glinting along the flank
where the mirror angle comes round. The bell crackles for 0.45 s, then a star,
two rings and the plume, and for 16 s a thin trail that hangs in the frame of
the ship it left. Old recordings without `launch.state` get none of this.

## Verification

`cd visualizer && npm test`, `npm run build`. Before/after screenshots live in
`/home/plmch/aic-wt/_shots/projectiles/` (`before_*` = untouched viewer,
`a4_*`/`final_*` = this module; side-by-sides in `cmp/`). Torpedo thruster
close-ups: `/home/plmch/aic-wt/_shots/torp-rcs/` (`before_*` / `after_*`,
iterations in `iter/`), from `showcase_torpedo_fleet.json.gz`.

# AI Commanders

**Give two AI admirals a fleet budget. Let them pick their ships, make a plan, and live with the consequences.**

AI Commanders is a Terra Invicta-inspired space combat simulator where language models command ships through tactical tools. Admirals coordinate fleets, captains handle their own ships, and a Python simulation resolves the maneuvers, coilgun fire, torpedo salvos, heat, armor damage, and eventual wreckage.

Watch the battle in a 3D live viewer, then rewind it to follow an order from the commander's intent to the impact it caused. The commanders can also negotiate, argue with their admiral, keep notes, and talk far too much trash for people surrounded by vacuum.

![A dreadnought under full thrust, six blue-white engine plumes trailing and point-defense beams reaching toward incoming torpedoes, a ringed gas giant behind it](docs/images/readme/hero.png)

*A dreadnought burns at full thrust while its point-defense lasers pick off an inbound salvo. Every image on this page is an unretouched capture from the replay viewer.*

[Watch a replay](#watch-a-replay) · [Pre-battle orbital approach](#pre-battle-orbital-approach) · [Run a live battle](#run-a-live-battle) · [Recorded battles](#recorded-battles) · [How it works](#how-it-works) · [Development](#development)

## What you can do

- **Let the models build their own fleets.** Give both admirals a point budget and ship limit. Each independently chooses a composition and places its starting formation in 3D.
- **Stage the orbital intercept before first contact.** Enable `--approach` for a 3-turn reactive pre-battle orbital approach from 6,850 km around an Orbital Relay Objective—splitting Main and Fast Flank groups, reading enemy torch plumes, managing heat with 30-second physical radiator staging (`extended` / `partial` / `retracted`), and handing ships into 3D combat at their exact closing speed and thermal state.
- **Watch different command styles collide.** Use one model throughout a fleet, separate admiral and captain models, free heuristic captains, or an MCP client controlling a side directly.
- **Follow intent into consequences.** Inspect model inputs, public responses, tool calls, accepted and rejected commands, queued launches, actual execution, and linked impacts.
- **Listen to the chain of command.** Captains report back to their admiral (acknowledge, deviate with a reason, ask for support), coordinate with each other over a fleet net, and receive an automatic datalink of launches, kills and point-defense losses.
- **Watch live or explore a recording.** An automatic camera director, a pre-battle Tactical Orbital Approach View (`O`), a 3D Orbital Relay capture zone, a volumetric 3D ship cutaway with breach spalling, a scoreboard and kill feed, the command net, ship cameras, tactical contacts, predicted paths, a combat log, and a timeline with salvo and kill markers share the same viewer.
- **Fight with finite resources.** Acceleration, turning, propellant, magazines, capacitor charge, heat, radiator travel time, and sectioned 3D armor facings all affect the outcome.
- **Run without paid models.** Browse the included recordings or generate direct or `--approach` battles with deterministic heuristic commanders.

## Watch a replay

**[Open the replay viewer](https://paulmch.github.io/ai-commanders/)** and choose a battle in the archive or use **Open file** for a recording on your phone or computer. The viewer reads local files in your browser. No installation or API key is needed. WebGL 2 is recommended. On compatible WebGL 1 devices the viewer uses a smaller sky texture and skips lighting effects the GPU cannot render.

- **[Opus vs. Sol · 300 points](https://paulmch.github.io/ai-commanders/?demo=opus-sol&sequence=1)** — compare the fleets picked by Claude Opus 5.5 and GPT-6.2 Sol, then select **Watch approach**. All three approach turns play at 30× before the 14 ships enter the 15-minute battle for Orbital Relay Alpha-7. You can also [jump straight to the battle](https://paulmch.github.io/ai-commanders/?demo=opus-sol).
- **[Sonnet vs. Qwen · 300 points](https://paulmch.github.io/ai-commanders/?demo=sonnet-qwen&sequence=1)** — watch Claude Sonnet 5.5 and Qwen4 Max draft 13 ships between them and approach the same relay, or [start at first contact](https://paulmch.github.io/ai-commanders/?demo=sonnet-qwen).
- [100-point mixed fleet battle](https://paulmch.github.io/ai-commanders/?demo=fleet) — follow a battleship, a destroyer, frigates, and corvettes through armor breaches, magazine cook-offs, and reactor blasts.
- [Torpedo strike](https://paulmch.github.io/ai-commanders/?demo=strike) — watch the launch sequence in a duel.
- [Coilgun duel](https://paulmch.github.io/ai-commanders/?demo=duel) — follow the exchange of fire between two ships.

<details>
<summary>Run the viewer locally with Node.js and npm</summary>

```bash
git clone https://github.com/paulmch/ai-commanders.git
cd ai-commanders/visualizer
npm ci
npm run dev
```

Open `http://localhost:5173/`. The seven bundled demos work directly from the checkout. The local viewer also accepts a recording URL. Live battles need the [local battle server](#run-a-live-battle).

</details>

![The replay HUD during Claude Sonnet 5's torpedo swarm: the scoreboard, a kill toast for OCS Falchion-1, torpedoes streaming at DeepSeek's battle line, and the command net with the salvo orders](docs/images/readme/fleet-battle.png)

*Claude Sonnet 5's eight-corvette torpedo swarm lands its first kill on DeepSeek V4.1 Flash's battle line, while the command net shows the synchronized salvo orders behind it.*

[Watch ignition and the terminal burn in five seconds](docs/images/readme/torpedo-burn.mp4) or [open the terminal-burn demo in the viewer](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal). The replay opens paused just after T+57s. Choose ¼× speed, then press **Space**. Use **H** for a clean shot.

[![A terminal burn with a white-hot nozzle and a translucent blue and amber vacuum plume](docs/images/readme/terminal-burn.png)](docs/images/readme/torpedo-burn.mp4)

The first torpedo ignites at T+3s. The same round starts spending its terminal reserve at T+57s and hits at T+73s. The exhaust fans out continuously from the gimballed bell through course changes. In close-up the camera softens the background stars. Zoom out to bring them back into focus. New traces carry the main throttle and a terminal flag for each powered tick. Older recordings show **EST. TERMINAL** when the viewer infers that phase from the flight. A round can be coasting, disabled, or out of fuel at impact.

[Inspect the heated metal at T+57.28s](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=body&hud=0). Add `&burnFrame=body` to an ignition or terminal link to frame the torpedo from bell to nose. The bell reddens during a burn and cools between pulses. At the nose, the laser heats a small patch of metal that fades after contact ends. These colours illustrate recorded activity and do not represent measured temperatures.

[Look down the plume](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=rear&hud=0) or [inspect an RCS port](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=rcs&hud=0). Drag across the rear view to see the exhaust turn end-on. The viewer samples the gas along each line of sight in close-ups and uses a cheaper marker at fleet range. The RCS view centres on the rim of a recessed port on the aft ring. Both views leave orbit and zoom enabled.

**Recording files.** Battles are saved as gzip-compressed JSON (`battle_*.json.gz`, typically 15-37x smaller than plain indented `.json`), and the sample recordings in `data/recordings/` are stored that way too; pass `--plain-json` to the battle scripts for the old format, and `scripts/run_draft_battle.py --no-recording` for outcome-only sweeps. The viewer (URL, file selector, saved live replay) and every script read both formats, so for local development `.json.gz` files can be copied into `visualizer/public/recordings/` and opened as `?recording=/recordings/<name>.json.gz`. `uv run python scripts/compress_recordings.py <dir> --dry-run` shows what gzipping an existing folder would save; without `--dry-run` it writes verified `.json.gz` copies (`--delete-originals` removes each original once its copy loads back identical).

### Viewer controls

**On a phone**, tap a ship, its label, or a row in **Ships** to track it. A group label opens the roster with those ships highlighted. Drag to orbit and pinch to zoom. The camera follows the ship through turns, timeline jumps and destruction. The strip below the scene shows hull integrity, incoming rounds, hits and reactor warnings.

<p align="center">
  <img src="docs/images/readme/phone-tracking.png" width="30%" alt="OCS Sovereign venting gas with six seconds left on its reactor countdown">
  <img src="docs/images/readme/phone-detonation.png" width="30%" alt="The camera pulls back to frame the blast and the Replay control appears">
  <img src="docs/images/readme/phone-inspector.png" width="30%" alt="A breach in the forward hull with five lost compartments and two damaged">
</p>

[Watch the eight-second tracking clip](docs/images/readme/phone-tracking.mp4) or [follow OCS Sovereign in the replay](https://paulmch.github.io/ai-commanders/?demo=fleet&ship=beta_1&t=165.75&director=0).

- Tap **Details** for telemetry and camera modes. **Hull** pauses the replay so you can tap a compartment or armor panel and step through recorded hits.
- The crosshair recenters the ship. After detonation it becomes a replay button that jumps back five seconds. **×** returns to the fleet.
- Scrub the timeline or use the ten-second skip buttons. Ticks mark salvos and diamonds mark ship losses. Tap an open tab or the scene to close its drawer.
- **View** holds graphics settings, the automatic director and live broadcast controls. **Hide HUD** clears the display. Tap **HUD** to restore it.

**Graphics quality** starts at **Low** on touch devices and software renderers, **Medium** on integrated desktop graphics and **High** on everything else. Medium adds shadows, volumetric fire and finer hull detail; High adds full antialiasing, sun rays and the close-up finish. At every setting the viewer watches the frame rate and lowers the render resolution before it drops frames, while text and controls stay sharp. Switch with **View → GFX** or **G**. The browser remembers the choice. Add `&gfx=auto` to a replay link to reset it.

To check performance on your device, [open the coilgun duel with the frame meter](https://paulmch.github.io/ai-commanders/?demo=duel&ship=alpha&t=36&director=0&perf=1) or add `&perf=1` to a replay link. Every two seconds it shows average FPS and the 95th percentile of the time between frames. A spike in P95 can reveal a hitch even when average FPS looks good.

| Control | Action |
| --- | --- |
| **Space** | Play or pause |
| **← / →** | Seek backward or forward five seconds |
| **F** | Frame the active fleets and leave a burn or relay close-up |
| **B** / **Shift+B** | Follow the next terminal burn / first ignition of a round. **B** falls back to ignition if the recording has no terminal burns. The URL options `&burn=terminal` and `&burn=ignition` open paused. |
| **M** | Inspect the selected hull. Use **← / →** to step between hits, or select a compartment to highlight it. |
| **H** | Toggle a clean frame with the HUD and tactical overlays hidden. Use `&hud=0` to start that way. |
| Relay badge | Alternate between the moving capture zone and a station close-up |
| **O** | Open or close the pre-battle Tactical Orbital Approach View (shown on `--approach` recordings; `?approach=1` opens it directly on load) |
| **D** | Open or close intent and consequence |
| **Esc** | Close the hull inspector, approach view, or decisions panel, or leave clean view |
| **L** | Cycle label density: auto (a short-name chip per ship, crowded ships of one side share a group chip, full cards only for the selected or dying ship; hover a chip or a registry row for the details), minimal (brackets only), full (every ship's card, every engagement line and track marker). `?labels=auto\|minimal\|full` sets it for one page load; the choice is remembered |
| **C** | Hide or show all contact labels, torpedo-wave chips and engagement lines |
| **N** | Open or close the command net (directives, orders, captain reports, fleet signals; closed by default in a replay, open in a live battle; the choice is remembered) |
| **A** | Toggle the automatic camera director. It frames the launch cells at release, widens at ignition, and follows torpedo run-ins, dying ships and reactor blasts. Drag to pause it. |
| **[ / ]** | Jump to the previous / next highlight (kills, strikes, salvos, the first gun exchange) |
| **T** | Cycle trajectory tracks: off, predicted, predicted + actual (replay) |
| **Shift+T** | Draw tracks for every ship or only the selected ship (also the ALL/SEL button in the track HUD) |
| **G** | Cycle graphics quality: low, medium, high (`?gfx=low\|medium\|high\|auto` in the URL) |
| **S** | Cycle the hull scale: auto, true, cinematic (`?scale=auto\|true\|cinematic` in the URL; see below) |
| Click a ship or its registry entry | Track it in orbit. Choose **Follow** for a chase camera or **Free** to move independently. |
| Drag / scroll | Orbit / zoom |
| Timeline or time input | Seek to an exact moment |
| **FOLLOW** button | Return to following the live battle |
| **REALTIME** / **FLEETS** buttons | Live pacing behind the newest frame, and reopening the draft splash |

**Ships are their real size.** Hulls are 65 to 275 m long and fight at tens to hundreds of kilometres. In the default **auto** scale a ship near the camera is drawn at exactly its real size, and everything that touches it is at real scale and in the right place: coilgun slugs and torpedoes arrive at the hull and stop there, a miss passes beside it, point-defense beams leave the turret that fired, a reactor blast is the engine's 10 to 20 km against a 100 m hull, and a torch's exhaust is one straight lance from the bells: a blinding flame a few hull lengths long that continues as a spear fading over tens of kilometres astern, the 3 degree cone the engine's plume wash uses (`?jets=0` hides the spear). A hull too far away to see is enlarged only as far as needed to stay a small readable silhouette (about 2 to 4% of the view height, growing smoothly from real size with no jump), with the contact brackets and labels on top. **S** cycles to **true** (always real size; at distance only the markers remain) and **cinematic** (every hull about 60 times oversize at every range, the look of earlier versions). Screenshots on this page captioned *cinematic scale* were captured in that mode; the others use the default.

Each of the nine hull classes has its own design, drawn to scale in faction livery with its real armament: spinal coilers, battery turrets and point-defense mounts at one physical size on every hull, torpedo banks whose rails and cells empty round by round as the engine launches them, radiators that telescope out and glow with the heat they reject, and RCS thrusters that fire as a ship turns or jinks. Kinetic torpedo strikes flash and throw spall instead of exploding like warheads. Hits leave cooling craters, scorched plating and venting breaches, and killed ships become burning hulks before their reactors go. Everything, including destruction, reconstructs correctly when you scrub backward.

[Watch all four coilgun classes fire up close](docs/images/readme/coilgun-charge.mp4). A blue pulse travels down the barrel and lights the inside of the bore just before the slug leaves. On twin turrets you can tell which barrel will recoil. To see the sequence in the viewer, follow TIS Broadside in **Coilgun duel** and slow playback as you approach T+41 s.

[Compare the engine bells and two impacts in Opus vs. Sol](docs/images/readme/first-contact.mp4). The exhaust starts at each open rim. Watch which side of the rolling ship lights up as the torpedoes arrive from above. In a [slow-motion bow strike](docs/images/readme/torpedo-strike.mp4), a torpedo hits at 14.98 km/s and two magazines ignite a quarter of a second later.

[Watch the RCS jets switch and the bow vent twice](docs/images/readme/rcs-and-breaches.mp4). A pod can fire up to three of its five nozzles together. Side jets handle roll and share turns with the outward jets. Fore and aft jets pulse during hard turns and when the main drive starts or stops. Nozzles facing an obstruction stay dark.

Follow OCS Falchion in **Mixed fleet battle**. The [first bow hit at T+88 s](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=beta_2&t=86) sends a fan of cold vapor and ice ahead of the ship. The vapor fades as it spreads, and less air escapes as the bulkheads close. The [next hit at T+155 s](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=beta_2&t=153) opens the same damaged section and releases very little air. The viewer estimates the remaining air separately for the bow, middle and stern. The recorded motion and battle outcome stay unchanged.

![Nine hull classes in two facing columns, blue-grey alpha ships on the left and rust-orange beta ships on the right, from siege dreadnought down to corvette](docs/images/readme/hull-lineup.png)

*Every hull class to scale in both liveries: siege dreadnought, dreadnought, battleship, battlecruiser, torpedo cruiser, cruiser, destroyer, frigate and corvette.*

### Inspect a hit

[Open TIS Harpoon at T+148.35s](https://paulmch.github.io/ai-commanders/?demo=burn&ship=alpha&t=148.35&inspect=1). In any replay, select a ship and press **M** or click **HULL**. The inspector pauses the battle. Click a compartment to see it through the outer decks, drag to orbit, or switch between armor, X-ray, and internals. Each step lands on an impact time. The footer shows the most recent strike and, when recorded, the changes in velocity and angular velocity from that strike. The compartment list uses recorded health. The flash and debris paths illustrate the impact.

![TIS Harpoon after a bow breach with the command bridge selected in the 3D compartment view](docs/images/readme/hull-inspection.png)

**Trajectory tracks** (**T**) show where each ship will be at the next checkpoint. Recordings made with `--trace` store a prediction for every frame: a movement-only shadow of the simulation flies each ship's own guidance forward to the checkpoint without touching the battle's dice. Evasion keeps nudging the ship, so the prediction is recomputed every second and the checkpoint marker wanders. The focused ship shows this directly: a dotted trail of where earlier frames predicted the checkpoint, rings for the 1σ/2σ spread, and a label such as "T+8s ±35 m". The trail and rings are drawn at the same scale as the hull they belong to (real size up close, enlarged with it at distance), so metre-scale jinks stay in proportion. The spread is calibrated per evasion mode, and reactive modes (run, present, brace) get a low-confidence style. In replays, "predicted + actual" also draws the path the ship really flew; a live checkpoint still waiting for orders shows a provisional marker. Older recordings fall back to a constant-acceleration projection.

![Two battleships under thrust with fans of point-defense laser beams converging on an incoming torpedo's burn trail, while a penetrator strikes one hull](docs/images/readme/torpedo-salvo.png)

*Point-defense lasers dwell on an inbound torpedo while another round strikes the hull (cinematic scale: the two battleships are about 20 km apart).*

![A torpedo cruiser one second into a four-cell salvo: four units drifting off their open launch cells](docs/images/readme/launch-cells.png)

*A torpedo is ejected from its own launch cell and drifts clear of the hull.*

![The four units tens of metres out, white puffs from their manoeuvring thrusters as they push clear and turn](docs/images/readme/launch-separation.png)

*It clears the hull on its own thrusters and turns onto its target.*

![Two units lighting their torches with a hard white flash beside the cruiser, a third already streaking away, a fourth still turning](docs/images/readme/launch-ignition.png)

*It lights its engine only once it is clear, typically 4 to 5 s after launch; the round from the cell facing away from the target turns about first and lights later.*

![A torpedo cruiser under thrust, three torpedoes pulling away from it on parallel engine trails and a fourth just lighting its engine off the stern](docs/images/readme/launch-tracks.png)

*Four tracks out of one ship: three rounds of a four-cell launch pull away on their engines, while the fourth, from the cell facing away from the target, lights two seconds later.*

![A corvette with a torpedo drifting off its port rail, the rack one round short](docs/images/readme/launch-rail.png)

*A corvette's rail round leaves the same way: off the rail, clear on its thrusters, then the torch.*

![OCS Sovereign venting above and below the hot plating just forward of the engines](docs/images/readme/damage-hulk.png)

*[Watch OCS Sovereign’s reactor fail up close](docs/images/readme/reactor-failure.mp4). The plates over the reactor turn dull red first. As the heat spreads to neighboring panels, new jets of vapor break through.*

![Blue wisps racing ahead of white-hot metal and orange debris as the reactor bursts](docs/images/readme/reactor-breach.jpg)

*The close view goes white for a moment at T+171 s. As the glare fades, you can follow the debris back to the drifting wreck. [Jump to the last five seconds of the countdown](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=beta_1&t=166).*

**Damage is specific.** A hit can knock out an individual gun mount, torpedo tube, point-defense turret or the drive, and the ship registry shows one pip per fitting so you can see a battleship that still has most of its hull but none of its guns. Every death is a reactor blast with a shell drawn out to its real radius; ships inside it lose armour and fittings, torpedoes inside it die or go blind, and a destroyed magazine cooks off.

![The bow of a blue-grey battlecruiser seen from ahead: dark slug holes punched through the nose plating, red-rimmed glowing craters, a white-hot fresh impact throwing sparks, and cones of gas venting from two breaches](docs/images/readme/damage-bow.png)

*Claude Sonnet 5's battlecruiser after more than thirty coilgun hits on the bow, moments before its magazine goes: slug holes, craters still glowing, a fresh impact, and atmosphere venting from the breaches. Its spinal gun, both batteries and both point-defense turrets are already wrecked.*

![A battleship from above the bow: scorched deck plating, a smoking heavy battery turret, an electrical arc and two gas jets from glowing breaches in the nose](docs/images/readme/damage-mounts.jpg)

*A battleship 27 seconds after its forward magazine burned: scorched deck, one heavy battery wrecked and smoking, the bow venting.*

![A fireball swallowing the bow of a battleship, with a cone of burning debris thrown ahead of it](docs/images/readme/damage-cookoff.png)

*That forward magazine cooking off.*

![The replay HUD with fitting pips in the ship registry, a kill toast naming the blast radius and the ship it caught, and a DISARMED notice](docs/images/readme/fittings-hud.png)

*One pip per gun, tube and point-defense turret; the kill toast says what the reactor blast caught (cinematic scale).*

![A destroyer breaking apart between two escorts, with point-defense beams crossing the expanding blast](docs/images/readme/blast-shell.jpg)

*The faint arcs around the destroyer expand to the blast radius in the recording. This view uses cinematic scale, which enlarges ships about 60 times while keeping the blast at its recorded size.*

**The drive is a hazard.** A torch carries about 300 TW of jet power. A ship in another ship's exhaust takes heat, then armour and fitting damage, and its crew accumulates a radiation dose; the washed plating glows. An interlock throttles a drive that would wash an allied ship, and commanders see plume and crew warnings in their status.

![The stern of a battleship at lower left with its torch lit; a straight beam of exhaust runs from its bells, fading with distance, to a small glowing destroyer in the distance](docs/images/readme/plume-wash.png)

*A destroyer six kilometres astern of a battleship, inside its exhaust jet: at real size the torch's flame is under a kilometre long and continues as the spear that does the damage, one beam fading from the bells to the destroyer. The washed destroyer glows.*

![A dreadnought in three-quarter view with slab armour plating, wedge bow and parallel drive jets, point-defense lasers firing](docs/images/readme/dreadnought.png)

*The dreadnought: slab armour on a cruciform core, lathed engine bells, every jet along the thrust axis.*

![A torpedo salvo striking a battleship, with point-defense lasers and impact fountains](docs/images/readme/torpedo-strike.png)

*A synchronised torpedo salvo lands on a battleship (cinematic scale).*

**3D ship internals, breach spalling, sectioned armor & physical impact momentum.** Every hull class is packed with **100% space-filling volumetric 3D compartments**: the **Command Bridge** sits at geometric center and the **Main Reactor** sits immediately forward of the drive assembly, each enclosed by **6-sided armored citadel bulkheads** (`Port`, `Starboard`, `Dorsal`, `Ventral`, `Forward`, `Aft`), surrounded by batteries, spinal mounts, point-defense turrets, torpedo magazines, propellant tanks, capacitors, heat sinks, sensors, and crew spaces. Side armor is subdivided into independent radial faces (`port`, `starboard`, `dorsal`, `ventral`) × 2 axial bands (`fwd`, `aft` = 8 side panels) on small hulls and × 3 axial bands (`fwd`, `mid`, `aft` = 12 side panels) on capital hulls, conserving total armor mass while rewarding flank management and roll. Kinetic slugs and torpedoes intersect the true 3D hull cylinder, impart real linear Δv and 3D angular stagger damped by RCS, clip conformal craters flush onto tapered bows, project **45° breach spalling cones** (secondary shrapnel plus back-face shock spalling, with `0.85×` open-breach coupling), and open escaping-gas breach vents (`atmosphere`, `coolant`, `propellant`, `fire`) that apply decaying rocket reaction thrust and torque.

Select any ship in the viewer to inspect its live **interactive 3D Armor & Internals Cutaway** (`X-RAY`, `ARMOR`, and `INT` modes, click-drag 360° orbit, hover readouts for every armor plate and volumetric compartment box, scrub-exact 3D penetration & spall fragment showers, thermal compartment hit flashes, and a frame-synced reactor detonation shockwave):

![The ship telemetry HUD showing a dying battleship beside its interactive 3D X-RAY cutaway: breached bow and ventral-mid armor plates, centered Command Bridge and aft Main Reactor citadels with 6-side bulkheads, and 3D penetration rays](docs/images/readme/cutaway-3d-armor.png)

*Interactive 3D `X-RAY` cutaway on the battleship `OCS Sovereign`: breached nose and `ventral_mid` armor plates show in red dashed outlines while the centered Command Bridge citadel, aft Main Reactor citadel, 6-side bulkheads, and incoming 3D penetration rays update live with playback.*

![The ship telemetry HUD showing a corvette in 3D ARMOR mode with breached starboard-forward and dorsal-aft lateral panels and real escaping-gas breach vents on the hull](docs/images/readme/cutaway-3d-internals.png)

*3D `ARMOR` view on the corvette `OCS Dart`: independent `starboard_fwd` and `dorsal_aft` belt panels are breached while the other six side panels remain intact, matching the twin escaping-gas vents on the hull.*

![Two dark craters on the sloped bow of OCS Sovereign, above the open bore of its spinal gun](docs/images/readme/impact-physics-hull.png)

*Each crater follows the angle of the plate it hit. Two streams of gas escape from breaches farther aft.*

**Short battle clips.** The automatic director (**A**) films a replay from a shot list built out of the recording, and `scripts/viewer_clip.py` renders any time range to MP4 or GIF:

![Three-second slow-motion clip of a battlecruiser firing its spinal coilgun: pre-fire electric cyan coil charge, quad lateral magnetic-vent blowback, a hypervelocity slug streaking away, and a billowing blue-violet plasma exhaust cloud dissipating in vacuum](docs/images/readme/clip-coilgun-plasma.gif)

*Spinal coilgun discharge (0.48× slow-motion): pre-fire magnetic coil charge, quad lateral muzzle-brake vent plumes, hypervelocity slug launch, and billowing blue-violet ionized plasma exhaust ([MP4](docs/images/readme/clip-coilgun-plasma.mp4)).*

![Four-second slow-motion clip of hypervelocity magnetic coilgun rounds streaking past a battleship under full fusion thrust before a 4.3 GJ spinal slug strikes the sunlit hull](docs/images/readme/clip-coilgun-barrage.gif)

*Tactical slow-motion (0.40×): three hypervelocity magnetic slugs streak past `OCS Bastion` under active burn before a heavy battery hit and a 4.3 GJ spinal round slam into its sunlit `port_aft` flank ([MP4](docs/images/readme/clip-coilgun-barrage.mp4)).*

![A pale fan of vapor disperses beneath a battleship while a narrow blue jet continues to stream from the hull](docs/images/readme/clip-impact-breach.gif)

*Air and fuel escape through two breaches under OCS Sovereign. The air disperses first. The blue fuel spray continues as the stern begins to heat up ([MP4](docs/images/readme/clip-impact-breach.mp4)).*

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/reactor-breach.jpg">
  <img src="docs/images/readme/clip-director-kill.gif" alt="The automatic camera follows a destroyer as its reactor explodes, then a battleship detonates alongside it">
</picture>

*Automatic camera director tracking a fleet engagement through consecutive reactor detonations ([MP4](docs/images/readme/clip-director-kill.mp4)).*

## Pre-battle orbital approach

By default, battles spawn directly at `500 km` tactical range. Passing **`--approach`** adds a **3-turn reactive orbital intercept** (`3 × 300 s`, starting `6,850 km` apart at `7.0 km/s` nominal closure) centered on a `250 km` **Orbital Relay Objective** (`Orbital Relay Alpha-7`):

- **Task groups & reactive turns.** Before `T+0`, each admiral splits their fleet into up to two task groups (`main` line + optional fast `flank` wing) and issues per-turn burn vectors (`accel_g`, fixed-frame direction, `burn_s`) and radiator schedules (including an optional mid-turn `switch_at_s`).
- **Real orbital intel without cheating.** Between turns, admirals see enemy tracks plus **turn-integrated torch plume histories** (so you cannot burn for 299 s and coast for 1 s to spoof a cold approach) and visible **IR radiator posture**, while exact enemy internal heat remains hidden.
- **30-second physical radiator staging & `partial` mode.** Radiators telescope linearly over **30 seconds** in both the approach phase and 3D combat, and support **`extended` (100%)**, **`partial` (50% area, 50% hit cross-section, 50% cooling)**, **`retracted` (0%)**, and **`auto`**. Pushing heat past 90% holds gun fire; hitting 100% forces an emergency auto-extend.
- **Unified tactical handoff & Orbital Relay scoring.** Swept inter-tick contact detection hands all ships into one 3D tactical battle at their exact positions, velocities, delta-v spent, heat levels, and radiator states once either ≥50% of both fleets' draft points enter the speed-scaled handoff radius (`550–950 km`), any opposing pair closes inside `350 km` hard contact, or Turn 3 ends. A fixed absolute mission clock gives the final `180 s` as a live **Orbital Relay capture window** (operational draft-point-seconds inside the `250 km` zone), rewarding timing and speed control—and preventing infinite kiting or overshooting at 14 km/s.

![The pre-battle Tactical Orbital Approach View at T+0 handoff: Alpha and Beta main and flank trajectories from 6,850 km with glowing torch-burn segments, dashed coast arcs, Orbital Relay Alpha-7 (250 km) capture ring, timeline scrubber, and turn-by-turn admiral orders and rationales](docs/images/readme/orbital-approach-view.png)

*Tactical Orbital Approach View (**`O`** or **`APPROACH O`**, also `?approach=1`): scrub or animate the 3-turn orbital intercept from 6,850 km to T+0 handoff, inspect torch-burn vs coast arcs, radiator transitions (`RAD EXT → HALF → RET`), and each admiral's turn-by-turn reasoning before jumping straight into the 3D battle.*

![Orbital Relay Alpha-7 with its illuminated rotating ring and solar arrays](docs/images/readme/relay-station.png)

Click the live relay badge once to frame the moving capture zone and again to inspect the station. The clock counts down to the scoring window. The score uses only the portion of each completed tick within that window. The defender retains the relay on a tie. Admirals and captains see the same mission clock and rule, plus a ship-specific estimate of closest approach during scoring if that ship coasts from now.

### Launching an orbital approach battle

**Live LLM battle with `--approach`** (supports mixing Anthropic API models like `claude-sonnet-5-5` with OpenRouter models like `qwen/qwen4-max`):

```bash
uv run python scripts/run_live_draft_battle.py \
  --alpha-model claude-sonnet-5-5 \
  --beta-model qwen/qwen4-max \
  --points 300 --max-ships 8 --turns 30 \
  --approach --spend-limit 20
```

**Free offline orbital approach battle** (automatic drafts + heuristic approach admirals and captains, no API key needed):

```bash
uv run python scripts/run_live_draft_battle.py \
  --offline --points 200 --max-ships 8 --turns 20 --approach
```

**Headless / scripted draft battle** with custom starting distance or closing speed:

```bash
uv run python scripts/run_draft_battle.py \
  --auto-draft --no-admirals --budget 200 --max-ships 8 \
  --approach --approach-distance 6850 --approach-closing 7.0 --trace
```

Once loaded in the viewer, press **`O`** (or click **`APPROACH O`** in the top-right bar) to open the Tactical Orbital Approach View, or append `&approach=1` to the replay URL to open straight into the approach plot.

## Run a live battle

For simulation and model calls, install **Python 3.10+** and **uv**. From the repository root:

```bash
uv sync --locked --all-extras
```

Add your key to a local `.env` file, which is ignored by Git:

```dotenv
OPENROUTER_API_KEY=your-key-here
```

Start the local viewer in one terminal with `cd visualizer && npm ci && npm run dev`. In another terminal, from the repository root:

```bash
uv run python scripts/run_live_draft_battle.py \
  --alpha-model z-ai/glm-5.3-flash \
  --beta-model openai/gpt-5.6-luna \
  --points 200 \
  --max-ships 8 \
  --turns 40 \
  --spend-limit 8
```

For Claude models on the Anthropic API directly, add `ANTHROPIC_API_KEY=...` to `.env` and use bare Anthropic ids; `vendor/model` ids (including `anthropic/claude-sonnet-5`) keep going through OpenRouter, and the two sides may mix providers:

```bash
uv run python scripts/run_live_draft_battle.py \
  --alpha-model claude-sonnet-5-5 \
  --beta-model claude-sonnet-5 \
  --points 150 --turns 20 --reasoning medium --spend-limit 30
```

Without `--reasoning` each Anthropic model runs at its battle default from `BATTLE_DEFAULT_EFFORT` in `src/llm/anthropic_client.py` (high for Sonnet 5.5, Opus 5.5 and Fable 5.2; medium for Sonnet 5 and Haiku 5.5): replaying 20 recorded turns, Sonnet 5.5 at medium thought on 9 of 60 calls and drafted an invalid fleet in 8 of 9 tries, at high on 60 of 60 and 0 of 9, at the same cost. `--reasoning` (or `--effort ROLE=LEVEL` per role and side) overrides it; the effort actually sent is recorded on every `model_call` (adaptive thinking, no sampling parameters). There is no default model: name both sides (`--require-provider anthropic` refuses any OpenRouter id). Spend is computed from token usage with the dated price table in `src/llm/anthropic_client.py`; the system prompt is cached with a 1-hour breakpoint. A refused turn issues no orders, is recorded as a `model_refusal` event, and is never re-run on another model. The recording's `provenance.llm` names the provider, exact model id, effort and SDK/API version of each side. `--mock-llm` runs the same path offline. Each request first reserves an upper bound on its cost (every prompt byte at the 1-hour cache-write rate plus the full output limit, about $0.35 for a Sonnet captain call), so set `--spend-limit` to the expected spend plus the reservations of one checkpoint's parallel calls (about $6 for 16 Sonnet captains).

Open `http://localhost:5173/?live=1&decisions=1` before the draft finishes. The live viewer connects to your local battle server. It shows each sealed draft as it commits, with the admiral's reasoning and formation, then switches to the battle automatically.

![The live draft splash: both fleets committed, Claude Sonnet 5's eight corvettes beside DeepSeek's battleship line, with formation plots and each admiral's reasoning](docs/images/readme/draft-splash.png)

The battle plays at your chosen speed a few seconds behind the newest frame. At each checkpoint a deliberation card shows which admiral and captain calls are still pending, how long they have taken, and the spend so far. If the server stops mid-battle, the viewer offers the saved replay instead of waiting forever, and a new battle on the same port resets the view.

![Live mode during a checkpoint: the COMMAND DELIBERATION card with both sides' progress and spend, torpedoes in flight, and the decision panel showing the admiral's directive and plan](docs/images/readme/live-deliberation.png)

| Setting | Behavior |
| --- | --- |
| Fleet selection | Both admirals independently buy ships and place formations |
| Commanders | Each captain uses its faction's model; the admiral issues fleet and individual orders |
| Model settings | Per-model default effort (high for Sonnet 5.5 / Opus 5.5 / Fable 5.2, medium for Sonnet 5 / Haiku 5.5, high for OpenRouter ids), up to 8,192 output tokens per request, text observations |
| Decision timing | 30 simulated seconds per turn; the final turn gets its execution window too |
| Starting range | Fleet anchors begin 500 km apart (or 6,850 km with `--approach` for the 3-turn reactive orbital intercept) |
| End conditions | Up to 40 turns; elimination, surrender, or an agreed draw can end it earlier; with `--approach`, the final 180 s scores operational draft-point-seconds inside the 250 km Orbital Relay zone |
| Spending | One $8 ceiling shared by drafting, battle calls, and retries |
| Recording | Progress saved after each turn; full simulation frames and decision evidence |

Checkpoint 1 is at T+0 (the commanders give their first orders before the clock starts) and every turn's orders fly their full 30 seconds, the last one included, so this setup allows up to **1,200 simulated seconds** (20 turns: T+0 to T+570, ending at T+600). Recordings from before this change decide first at T+30 and still replay. Model calls take wall-clock time: **“Commanders deciding” is a decision phase**, while the spectator server stays responsive.

The launcher checks OpenRouter's model catalog, reserves costs before requests, and applies provider price ceilings. The dollar limit is a ceiling, not a price estimate. If it is reached, the runner stops and preserves the partial replay. Model availability, supported reasoning settings, and rates depend on the provider.

Completed replays are staged under `visualizer/public/recordings/`. Drafts, configuration, the battle archive, and a continuously updated spending report live under `data/recordings/<run name>/`. The server stays available after the battle, and the same live link becomes a replay, so **the process keeps running after the battle ends** (it says so on its last lines) until you stop it. Use `--no-linger` to close it on completion, e.g. for background or scripted runs.

The admirals' tactical plot (`--admiral-vision`, the only switch; off unless asked for) is still sent where it is used, by the owner's decision. Know what it does: replaying 90 recorded admiral calls with the old plot, the new plot and no plot, the orders did not differ. Do not remove it on that evidence, and do not credit it with a decision either.

[Full live and replay guide →](docs/intent-replays.md)

### Try a free live battle

This uses automatic fleet selection and heuristic captains, with no model calls. The free
captains plan per fleet: against a fleet whose gun power sits on dreadnoughts they fly a
cut-corner pincer (fast hulls wide to 70 degrees off its facing at 150 km while the heavies
hold; if the fleets close fast before the flankers are in place they close and pass instead),
against a battleship line or a torpedo fleet they close nose-first and pass through it, and
otherwise they hold a nose-on wall. On held-out seeds this default beat the plain wall
147-53 (40 draws), the previous default ("classic") 122-69 and the pass-4 captains 170-53. `--doctrine classic` and `--doctrine legacy` keep the earlier captains.

```bash
uv run python scripts/run_live_draft_battle.py \
  --offline --points 200 --max-ships 8 --turns 10
```

Add `--approach` to include the 3-turn pre-battle orbital intercept and Orbital Relay Objective. Use the same live viewer link. Run one battle server at a time on the default port, 8765.

## From intent to consequence

An order is only the beginning. A captain can ask for a salvo while launchers are reloading, turn away from a target while its guns wait for an angle, or launch a torpedo that hits several decisions later.

The **Decisions** panel connects those steps:

1. **Intent:** the admiral's directive and orders, the captain's public response and tool calls, and the exact recorded model inputs.
2. **Execution:** what the engine accepted, queued, rejected, or actually executed, with feedback on helm and weapon behavior.
3. **Consequence:** launches, misses, interceptions, impacts, module losses, and unresolved ordnance linked back to their originating decisions.

![The Intent to Consequence panel next to a crippled destroyer trailing fire, linking a corvette's orders to its torpedo launches and impacts](docs/images/readme/intent-consequence.png)

*In the Qwen–GPT-OSS replay, a corvette's orders at 02:00 lead to impacts at 02:55 and 03:04. Click the evidence to follow the chain.*

Summaries use recorded events and only reveal evidence available at the current playhead. Optional model commentary is labeled **Model interpretation**; cited event IDs are validated. Legacy recordings still show the orders and context they contain. Captains and admirals receive execution feedback in their next prompts, so the same evidence also helps them adjust during a battle.

[Open the fleet showcase with Decisions enabled](https://paulmch.github.io/ai-commanders/?demo=fleet&decisions=1).

## Command and communication

Each commander gets a compact, checked picture of the battle every checkpoint, built from the simulation rather than from prose.

- **Admirals** open with alerts (a merge coming, torpedoes really inbound, a ship near meltdown, a failed directive), then their captains' reports, what changed since the last checkpoint, the geometry of each enemy group (closing speed, closest approach, stopping distance), a threat table, and a torpedo economy that sizes salvos against point-defense cover.
- **Captains** see their own ship, the threats on a collision course, a fire solution for every enemy (torpedo reachability and impact energy, or calibrated gun hit chances), the point-defense umbrella their friends provide, and their orders with engine checks such as "this heading merges at 19 km".
- **Reports and signals.** `report_to_admiral` acknowledges, deviates with a reason, or reports a contact and asks for support; the admiral reads it at the next checkpoint along with what each ship actually flew. `fleet_signal` claims targets, requests point-defense cover and syncs torpedo time-on-target between captains. `discuss_with_admiral` asks a question before acting, and `send_message` is the open channel the enemy can read.
- **Maneuvers that mean what they say.** Plain INTERCEPT never brakes, so captains and admirals can give it a stand-off range, hold a range to a target, fly to a point or alongside a ship, and add evasion on top of any maneuver.
- **Honest odds.** Gun hit chances are calibrated against thousands of recorded rounds, so the fire-control gate and the numbers commanders read match what the engine delivers.

![The command net next to a DeepSeek battlecruiser: both admirals' directives, then the captain's DEVIATE report explaining that the ordered burn would merge below the 40 km floor and what it is doing instead](docs/images/readme/command-net.png)

*Captains push back with numbers. DeepSeek's Lancer-2 captain reports that the ordered 40% burn would merge below the fleet's 40 km floor, and says what it is flying instead.*

[What changed in pass 4, with before/after battle measurements →](docs/pass-4-findings.md)

### Turning under thrust

Captains, admirals and MCP clients can set `burn_mode` on a fixed heading or a standalone EVADE order. Throttle is a fraction from 0 to 1.

| Order | `auto` | `continuous` |
|---|---|---|
| Fixed HEADING | **Default.** Turn first, then apply the ordered throttle within 10° of the heading. | Emergency turn. Apply the requested throttle immediately while the nose swings. |
| EVADE (EVASIVE in MCP) | The original autopilot varies throttle and attitude. | **Default for new orders.** Hold throttle and weave around the nose direction at the start of the order. Renewals keep that axis. |

For example, `set_heading(direction={x: 0, y: 1, z: 0}, throttle=1, burn_mode="continuous")` burns through the turn. Thrust follows the actual nose, so the turn adds drift and spends propellant. A fleet emergency turn starts each hull independently, without a synchronized start or throttle matching. Point and ship destinations retain automatic arrival control.

The separate `evade` field adds steering to an existing order. The ship's physical limits still apply. Older recorded engine commands without a burn mode retain the original autopilot.

The [torpedo balance review](docs/torpedo-balance.md) compares these modes across 264 offline relay trials and explains how to replay them.

## Recorded battles

These compressed examples exercise different generations of the replay format. The two 300-point matches include the draft, all three approach turns, orders, and crew messages. Raw model requests, responses, and billing data were removed.

| Showcase | What happens | Recording |
| --- | --- | --- |
| **Opus vs. Sol** | Eight ships face six in a 15-minute battle for Orbital Relay Alpha-7. | [Watch](https://paulmch.github.io/ai-commanders/?demo=opus-sol&sequence=1) · [File](data/recordings/opus_vs_sol_relay.json.gz) |
| **Sonnet vs. Qwen** | Seven ships face six at Alpha-7. Explore 385 captain decisions. | [Watch](https://paulmch.github.io/ai-commanders/?demo=sonnet-qwen&sequence=1) · [File](data/recordings/sonnet_vs_qwen_relay.json.gz) |
| **Burn and hull inspection** | Scripted duel with recorded terminal thrust, impact momentum and compartment damage | [Watch](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal) · [File](data/recordings/terminal_burn_demo.json.gz) |
| **100-Point Fleet Showcase** | Mixed-fleet tactical engagement (battleship, destroyer, frigates, corvettes): sectioned 8- and 12-panel lateral armor breaches, magazine cook-offs, gas vents, command net, and consecutive reactor blasts | [Watch](https://paulmch.github.io/ai-commanders/?demo=fleet) · [File](data/recordings/showcase_fleet_battle.json.gz) |
| **Torpedo Strike Duel** | Torpedo cruiser vs corvette at 500 km ending in mutual destruction: 4-cell torpedo launches, aft torpedo magazine cook-off, bridge citadel breach, and stern reactor kill | [Watch](https://paulmch.github.io/ai-commanders/?demo=strike) · [File](data/recordings/p5_launch_sequence_demo.json.gz) |
| **Destroyer Gun Duel** | Close-range coilgun exchange showing ballistic lead, conformal hull craters, impact momentum, and flank ablation | [Watch](https://paulmch.github.io/ai-commanders/?demo=duel) · [File](data/recordings/showcase_gun_duel.json.gz) |
| **Torpedo Launch Showcase** | Four-cell torpedo cruiser salvo: cold ejection, thruster separation, orientation swing, and staggered torch ignition | [Watch](https://paulmch.github.io/ai-commanders/?demo=launch) · [File](data/recordings/p5_plume2_launch_showcase.json.gz) |

For historical model trials and commander dialogue from earlier passes, see [battle stories](docs/battle-stories.md) and [pass-4 findings](docs/pass-4-findings.md).

## How it works

```mermaid
flowchart LR
    P["Optional: Orbital Approach (--approach, 3 x 300s)"] -.-> A
    A[Admiral: fleet plan and orders] --> C[Captains: tactical tool calls]
    C --> S[Simulation: motion, weapons, damage]
    S --> F[Execution feedback]
    F --> A
    F --> C
    P -.-> R
    A --> R[Recording with linked event IDs]
    C --> R
    S --> R
    R --> V[Live viewer, 3D scene & approach view]
```

**Admirals** see fleet state, engagement geometry, active Orbital Relay status (when `--approach` is enabled), and their captains' reports, maintain a standing battle plan, issue a fleet directive and orders to individual ships, and can communicate with the opposing admiral. Optional tactical images are available in fleet modes that enable admiral vision.

**Captains** receive their own state, threats, fire solutions, admiral orders with engine checks, fleet traffic, and execution feedback. Their tools match their hull's equipment. They choose targets, maneuvers, firing policies, torpedo launches, radiator posture (`extended`, `partial`, `retracted`, `auto` with 30-second physical travel), and communications. They report to their admiral, signal each other, and keep a private log for later turns.

**The simulation** advances between decisions. Coasting preserves momentum; turning and acceleration take time. Ballistic rounds inherit their launcher's velocity. Guided torpedoes have finite fuel, can lose their seekers to point defense, and can retarget reachable enemies when their original target dies. Armor is divided into nose and tail caps plus an independent multi-sided lateral belt (`port`, `starboard`, `dorsal`, `ventral` × 2 axial bands on small hulls, × 3 bands on capital hulls). Penetrating hits project 45° breach spalling cones (with secondary shrapnel and back-face shock spalling) into 100% space-filling volumetric 3D internal compartments (including centered Command Bridge and aft Main Reactor citadels, each enclosed by 6-side armored bulkheads). Every impact transfers linear and angular momentum, and penetrating breaches open escaping-gas vents that exert real reaction thrust and torque. Hits can also wreck external fittings one at a time, a ship's death is a reactor blast that reaches its neighbours, and a ship flying through another's drive exhaust takes heat, damage and crew radiation. Radiators deploy and retract linearly over 30 seconds, including a 50% `partial` combat setting. Both fleets are advanced from the same start-of-tick snapshot, so neither side gains from being processed first; mirror-symmetry tests guard it. Every battery and point-defense turret has a firing arc computed from the ship's own geometry and a traverse rate: a weapon fires only when its line is clear of the hull and the turret has swung onto the target, and ships roll about their thrust axis to unmask weapons.

It is a tactical game simulation: ordinary steps are one second, and gun hit resolution includes a probabilistic dispersion model. A fixed seed reproduces combat randomness for identical commands; it does not make live model responses deterministic. [Physics and targeting audit](docs/project-audit-2026-09-06.md)

### Nine ship classes

| Class | Draft points | Role |
| --- | ---: | --- |
| Frigate | 7 | Fast, lightly armored gunboat |
| Destroyer | 18 | General-purpose gun platform |
| Battlecruiser | 25 | Fast capital gunship |
| Corvette | 27 | Fast torpedo boat |
| Cruiser | 29 | Heavier armored gunship |
| Battleship | 43 | Line-of-battle capital |
| Dreadnought | 55 | Heavy fleet anchor |
| Siege dreadnought | 56 | Dreadnought with a siege spinal weapon |
| Torpedo cruiser | 121 | Four launchers, deep magazines, and escort point defense |

Costs are derived from the current ship data and scoring formula. [Ship reference](docs/ships.md) · [Draft rules and cost model](docs/draft_mode.md)

## Other ways to play

### Duels and configured fleets

Generate an offline duel:

```bash
uv run python scripts/run_llm_battle.py \
  --alpha-model heuristic --beta-model heuristic \
  --alpha-ship-type destroyer --beta-ship-type corvette \
  --seed 42 --max-checkpoints 10 --trace --no-personality-selection
```

For a configured model fleet battle, edit an [example fleet configuration](data/fleet_config_example.json), including its model IDs, then run:

```bash
uv run python scripts/run_llm_battle.py \
  --fleet-config data/fleet_config_example.json --trace
```

Fleet JSON supports per-ship models, optional admirals, positions and velocities, a decision interval of 20–60 seconds, a time limit, checkpoint limit, seed, and recording options. Explicit CLI settings override the corresponding JSON settings. `run_llm_battle.py` takes the same dollar ceiling (`--spend-limit`), ledger and `--require-provider` guard as the live draft runner, and has no default models: a duel names both, a fleet battle takes them from its configuration.

The [standard draft launcher](scripts/run_draft_battle.py) also supports separate admiral and captain models, heuristic crews, optional vision, and automatic drafts. Check each command's `--help` for its options.

### Control a fleet through MCP

An MCP client can command one or both sides, including fleet selection and formation placement. MCP-controlled sides make no OpenRouter calls through this project; any model usage in the external client is separate.

```bash
uv run python scripts/mcp_battle.py \
  --config data/fleet_config_mcp_draft.json \
  --draft-budget 200 --draft-max-ships 8
```

This example gives the MCP-controlled Alpha side an automatic, heuristic opponent. Connect the client, draft a fleet, and signal `ready()` to advance. The same live viewer can spectate.

Configure the client's MCP server command as:

```bash
uv run python -m src.llm.mcp_server --faction alpha --http http://localhost:8765
```

For a second MCP-controlled side, use `--faction beta` with the same battle endpoint.

[Client configuration, tools, and battle flow →](docs/mcp-battles.md)

### Commander memory and learning

Admirals maintain a standing plan and captains keep log notes within a battle. Cross-battle learning is opt-in: `scripts/refine_commander.py` distills proposed notebook lessons from recordings, then tests them in rematches with and without the lesson. Accepted entries can be injected with `--notebooks` in the general battle launchers.

Notebook injection is off by default, including in the budgeted live draft runner. [The Notebook Wars](docs/battle-stories.md#battle-results-the-notebook-wars---sonnet-5-vs-deepseek-v4-flash-2026-08-11) show why a lesson that sounds sensible still needs to survive another battle.

## Development

```bash
uv sync --locked --all-extras
uv run pytest tests/ -q

cd visualizer
npm ci
npm test
npm run build
```

The Python suite checks damage, collision geometry, scoring, and commander messages. The viewer tests cover playback, rendering math, and the decision ledger. See [fleet and weapon ideas](docs/ship-and-weapon-ideas.md) for design proposals that have no effect on existing battles.

To preview the GitHub Pages site, run `npm run build:pages` and then `npm run preview -- --outDir dist-pages` from `visualizer/`. The [Pages workflow](.github/workflows/pages.yml) publishes the viewer on changes to `main` that affect the site. It bundles only the recordings listed in [ReplayGallery.js](visualizer/src/ReplayGallery.js) and excludes `visualizer/public/`.

For an offline copy, run `npm run build:offline` from `visualizer/`. Transfer `build/ai-commanders.html` from the repository root to the device and open it in a browser that runs JavaScript from local files. It contains the same public replays, ship portraits and fonts as the site. You can also use **Open file** for your own recordings. If a phone only shows a document preview, use the hosted viewer.

To check the mobile viewer after a Pages build, run these commands from the repository root. The test serves the build on loopback, emulates a high-density touch screen and checks playback, gestures, rotation, camera framing, graphics recovery, destruction and the hull inspector.

```bash
uv run playwright install chromium
uv run python scripts/check_mobile_viewer.py --out /tmp/phone
```

Add `--offline` to check the single file with network requests blocked, or `--webgl1` to test without WebGL 2, HDR or depth textures. For a second rendering engine, install Playwright's WebKit and add `--browser webkit`. Chromium also checks two-finger gestures, graphics recovery and whether the browser can release a battle after closing it.

To regenerate the archive stills and the ship portrait atlas from the viewer itself, run `uv run python scripts/render_viewer_assets.py`.

For a custom screenshot, the capture script accepts a recording URL or a file name under `visualizer/public/recordings/`.

```bash
mkdir -p visualizer/public/recordings
cp -n data/recordings/showcase_fleet_battle.json.gz visualizer/public/recordings/
uv run python scripts/viewer_snapshot.py \
  --recording showcase_fleet_battle.json.gz \
  --time 155.5 --focus beta_1 --dist 2.2 --gfx high --out /tmp/battleship.png
```

To render a clip (MP4, optionally a GIF) with the automatic director or an explicit camera path, frame by frame on battle time and resumable:

```bash
uv run python scripts/viewer_clip.py --recording showcase_fleet_battle.json.gz \
  --start 166.5 --duration 5.5 --fps 8 --width 800 --height 450 --director --gif --out /tmp/kill.mp4
```

The screenshot helper starts a local viewer if needed, or reuses the running one. Software renderers default to low graphics quality; pass `--gfx high` for full effects. `--gpu` renders on the real graphics card through a hidden display (Linux and WSL2, needs `xvfb`), which is many times faster. It also supports explicit camera placement, hidden UI, and destruction sequences. [README screenshot sources](docs/images/readme/README.md)

| Location | Contents |
| --- | --- |
| `src/simulation.py`, `src/physics.py`, `src/thermal.py` | Combat loop, ship motion, and 30 s radiator / heat physics |
| `src/trajectory_prediction.py` | Movement-only shadow sim behind the recorded trajectory predictions |
| `src/llm/` | Captains, admirals, pre-battle `orbital_approach.py` & relay objective, tools, drafts, recording, budgets, MCP |
| `src/replay_evidence.py` | Command and ordnance execution provenance |
| `visualizer/src/` | Three.js 3D scene & Orbital Relay zone, `ApproachView.js`, `ShipCutaway3D.js`, replay loader, decision & contact panels |
| `scripts/` | Battle launchers, analysis tools, screenshot capture |
| `data/fleet_ships.json` | Ship and equipment specifications |
| `data/recordings/` | Archived battles and draft evidence |
| `tests/`, `visualizer/tests/` | Simulation and viewer regressions |

Useful reading: [how the project was built with AI coding agents](docs/how-it-was-built.md), [pass-4 findings](docs/pass-4-findings.md), [intent replays](docs/intent-replays.md), [draft mode](docs/draft_mode.md), [admiral vision](docs/admiral_vision.md), and the [project audit](docs/project-audit-2026-09-06.md). The [original architecture notes](docs/architecture/) are historical design documents; the implementation has since evolved.

Contributions are welcome. Include a reproducible scenario for simulation changes, and before/after screenshots for visual changes.

## Attribution and license

Inspired by **Terra Invicta**, developed by Pavonis Interactive and published by Hooded Horse. Ship data and combat parameters were translated from the game's data; this project implements its own simulation, model integration, and viewer.

Project code is licensed under the [MIT License](LICENSE).

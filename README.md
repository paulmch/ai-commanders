# AI Commanders

**Give two AI admirals a fleet budget. Let them pick their ships, make a plan, and live with the consequences.**

AI Commanders is a Terra Invicta-inspired space combat simulator where language models command ships through tactical tools. Admirals coordinate fleets, captains handle their own ships, and a Python simulation resolves the maneuvers, coilgun fire, torpedo salvos, heat, armor damage, and eventual wreckage.

Watch the battle in a 3D live viewer, then rewind it to follow an order from the commander's intent to the impact it caused. The commanders can also negotiate, argue with their admiral, keep notes, and talk far too much trash for people surrounded by vacuum.

![A blue-grey dreadnought under full thrust in front of a ringed gas giant, point-defense beams reaching toward incoming torpedoes](docs/images/readme/hero.webp)

*A dreadnought burns at full thrust while its point-defense lasers pick off an inbound salvo. Every picture on this page is an unretouched capture from the replay viewer.*

[Watch a replay](#watch-a-replay) · [What a battle looks like](#what-a-battle-looks-like) · [Pre-battle orbital approach](#pre-battle-orbital-approach) · [Run a live battle](#run-a-live-battle) · [Recorded battles](#recorded-battles) · [How it works](#how-it-works) · [Development](#development)

## What you can do

- **Let the models build their own fleets.** Give both admirals a point budget and ship limit. Each independently chooses a composition and places its starting formation in 3D.
- **Stage the orbital intercept before first contact.** Enable `--approach` for a reactive pre-battle orbital approach of up to six turns from 6,850 km around an Orbital Relay Objective—splitting Main and Fast Flank groups, reading enemy torch plumes, managing heat with 30-second physical radiator staging (`extended` / `partial` / `retracted`), and handing ships into 3D combat at their exact closing speed and thermal state.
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
- [Mixed fleet battle](https://paulmch.github.io/ai-commanders/?demo=fleet) — a siege dreadnought and its escorts trade fire with a battleship and two battlecruisers until reactors go on both sides.
- [Torpedo strike](https://paulmch.github.io/ai-commanders/?demo=strike) — watch the launch sequence in a duel.
- [Torpedo attack run](https://paulmch.github.io/ai-commanders/?demo=attack) — ride along as one torpedo cruiser charges three dreadnoughts and sends wave after wave through their lasers.
- [Torpedoes vs. lasers](https://paulmch.github.io/ai-commanders/?demo=lasers) — watch point defense burn through twelve torpedoes: some leak, some tumble, some snap in two, some explode.
- [Coilgun duel](https://paulmch.github.io/ai-commanders/?demo=duel) — follow the exchange of fire between two ships.

<details>
<summary>Run the viewer locally with Node.js and npm</summary>

```bash
git clone https://github.com/paulmch/ai-commanders.git
cd ai-commanders/visualizer
npm ci
npm run dev
```

Open `http://localhost:5173/`. The eight bundled demos work directly from the checkout. The local viewer also accepts a recording URL. Live battles need the [local battle server](#run-a-live-battle).

</details>

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/reactor-breach.webp">
  <img src="docs/images/readme/clip-director.webp" width="100%" alt="The automatic camera follows a destroyer as its reactor explodes in front of a ringed planet, then a battleship detonates beside it">
</picture>

*The automatic director (**A**) films the end of an earlier fleet battle: a destroyer's reactor goes, then the battleship behind it ([MP4](docs/images/readme/clip-director.mp4)).*

![The replay HUD during Claude Sonnet 5's torpedo swarm: scoreboard, ship registry, a kill notice for OCS Falchion-1, torpedo waves with their arrival times, and the command net with the salvo orders](docs/images/readme/fleet-battle.webp)

*Claude Sonnet 5's eight-corvette torpedo swarm lands its first kill on DeepSeek V4.1 Flash's battle line. The command net on the right shows the synchronized salvo order behind it.*

<details>
<summary>Recording files: format, conversion, opening your own</summary>

Battles are saved as gzip-compressed JSON (`battle_*.json.gz`, typically 15-37x smaller than plain indented `.json`), and the sample recordings in `data/recordings/` are stored that way too; pass `--plain-json` to the battle scripts for the old format, and `scripts/run_draft_battle.py --no-recording` for outcome-only sweeps. The viewer (URL, file selector, saved live replay) and every script read both formats, so for local development `.json.gz` files can be copied into `visualizer/public/recordings/` and opened as `?recording=/recordings/<name>.json.gz`. `uv run python scripts/compress_recordings.py <dir> --dry-run` shows what gzipping an existing folder would save; without `--dry-run` it writes verified `.json.gz` copies (`--delete-originals` removes each original once its copy loads back identical).

</details>

### Viewer controls

**On a phone**, tap a ship, its label, or a row in **Ships** to track it. A group label opens the roster with those ships highlighted. Drag to orbit and pinch to zoom. The camera follows the ship through turns, timeline jumps and destruction. The strip below the scene shows hull integrity, incoming rounds, hits and reactor warnings.

<p align="center">
  <img src="docs/images/readme/phone-tracking.webp" width="30%" alt="TIS Vanguard with a glowing stern and seven seconds left on its reactor countdown">
  <img src="docs/images/readme/phone-detonation.webp" width="30%" alt="The camera pulls back to frame the blast and the Replay control appears">
  <img src="docs/images/readme/phone-inspector.webp" width="30%" alt="A breach in the forward hull with thirteen lost compartments and four damaged">
</p>

[Watch the eight-second tracking clip](docs/images/readme/clip-phone.mp4) or [follow TIS Vanguard in the replay](https://paulmch.github.io/ai-commanders/?demo=fleet&ship=alpha_3&t=241&director=0).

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

**Ships are their real size.** Hulls are 65 to 275 m long and fight at tens to hundreds of kilometres. In the default **auto** scale a ship near the camera is drawn at exactly its real size, and so is everything that touches it: rounds arrive at the hull and stop there, a miss passes beside it, and a reactor blast is the engine's 10 to 20 km against a 100 m hull. A hull too far away to see is enlarged only as far as needed to stay a small readable silhouette. **S** cycles to **true** (always real size) and **cinematic** (every hull about 60 times oversize). Pictures captioned *cinematic scale* use that last mode.

**Trajectory tracks** (**T**) show where each ship will be at the next checkpoint. Recordings made with `--trace` store a prediction for every frame: a movement-only shadow of the simulation flies each ship's own guidance forward to the checkpoint without touching the battle's dice. Evasion keeps nudging the ship, so the prediction is recomputed every second and the checkpoint marker wanders. The focused ship shows this directly: a dotted trail of where earlier frames predicted the checkpoint, rings for the 1σ/2σ spread, and a label such as "T+8s ±35 m". The trail and rings are drawn at the same scale as the hull they belong to (real size up close, enlarged with it at distance), so metre-scale jinks stay in proportion. The spread is calibrated per evasion mode, and reactive modes (run, present, brace) get a low-confidence style. In replays, "predicted + actual" also draws the path the ship really flew; a live checkpoint still waiting for orders shows a provisional marker. Older recordings fall back to a constant-acceleration projection.

## What a battle looks like

Everything on screen is reconstructed from the recording, destruction included, so you can scrub backward through any of it.

### Ships and drives

![Nine hull classes in two facing columns, blue-grey alpha ships on the left and rust-orange beta ships on the right, from siege dreadnought down to corvette](docs/images/readme/hull-lineup.webp)

*Every hull class to scale in both liveries: siege dreadnought, dreadnought, battleship, battlecruiser, torpedo cruiser, cruiser, destroyer, frigate and corvette.*

Each class has its own design with its real armament. Gun turrets and point-defense mounts have one physical size on every hull, torpedo cells empty round by round, and radiators telescope out and glow with the heat they reject.

![The stern of a dreadnought at full thrust: magnetic nozzles, white-hot beams that merge into one smooth blue lance, and the ringed planet behind](docs/images/readme/drives.webp)

*Fusion torches at full burn. The exhaust leaves the magnetic nozzles at 10,256 km/s, about 3% of the speed of light, and nothing in vacuum slows or squeezes it. It flies on as a straight lance that is still dangerous 100 km astern. Only a [damaged drive](#damage) burns unclean.*

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/rcs-jets.webp">
  <img src="docs/images/readme/clip-rcs.webp" width="100%" alt="A corvette swings its nose toward the camera on thin blue plasma jets while its point-defense laser tracks a target">
</picture>

*A corvette turns on its thrusters. Each pod fires only the nozzles the maneuver needs: side jets roll the ship, outward jets swing it, and nozzles facing an obstruction stay dark ([MP4](docs/images/readme/clip-rcs.mp4)).*

**The drive is a hazard.** A torch carries about 300 TW of jet power. A ship in another ship's exhaust takes heat, then armour and fitting damage, and its crew accumulates a radiation dose. An interlock throttles a drive that would wash an allied ship, and commanders see plume and crew warnings in their status.

![The stern of a battleship at lower left with its torch lit; one straight blue beam runs from its bells to a small destroyer in the distance](docs/images/readme/plume-wash.webp)

*A destroyer six kilometres astern of a battleship, inside its exhaust jet.*

### Plasma-driven guns

![A siege dreadnought fires its bow gun: a white-hot burst of plasma opens in front of the muzzle, the coils of the barrel glow orange and the slug is already a blue streak ahead of it](docs/images/readme/siege-coiler.webp)

*A siege coiler has just fired through the bow of its dreadnought. The coils push a pulse of plasma from breech to muzzle, and the plasma throws the slug. When the round is out, the gas bursts free behind it and thins out in the vacuum while the barrel is still glowing. The same in slow motion with three different guns: [MP4](docs/images/readme/clip-guns.mp4), [WebP](docs/images/readme/clip-guns.webp).*

Every shot also pushes the ship that fires it. The siege coiler slows its dreadnought by 45 cm/s a round, and a turret off to the side turns and rolls the hull. The fixed guns therefore sit on the ship's centre line, in an armoured housing that grows out of the bow. A ball joint lets them swing up to 30° (the siege coiler 20°), so the barrel points where the shot goes. The thrusters, with a short puff of the main drive when they are too weak, hold the ship steady ([numbers](docs/ships.md#recoil)).

**How hard is that?** The standard spinal gun throws an 88 kg slug, the weight of a grown adult, at 9.9 km/s. Each shot carries 4.3 GJ, about as much as a tonne of TNT. In a barrel of about 25 m, like the cruiser's, that takes 5 milliseconds at about 200,000 g. If the plasma pushes on a face half a metre wide (our assumption, the simulation only knows weight and speed), the coils need about 47 tesla, some 15 times the field of a hospital MRI scanner.

To see it in the viewer, follow TIS Broadside in the [coilgun duel](https://paulmch.github.io/ai-commanders/?demo=duel&ship=alpha&t=39&director=0) and slow playback as you approach T+41 s. The puff of the drive shows on TIS Valiant in the [mixed fleet battle](https://paulmch.github.io/ai-commanders/?demo=fleet&ship=alpha_2&t=100&director=0): its bow gun fires at T+102 s, the engines flash for less than half a second and the thrusters settle the rest.

### Torpedoes

| Ejection | Separation | Ignition |
| --- | --- | --- |
| ![A hatch stands open on a torpedo cruiser's flank as cold gas pushes the torpedo out](docs/images/readme/launch-cells.webp) | ![A torpedo in free flight, turning on eight thin blue plasma jets](docs/images/readme/launch-separation.webp) | ![The torpedo's motor lights with a white star and its exhaust opens into a wide rose-colored fan](docs/images/readme/launch-ignition.webp) |
| Cold gas pushes the round out of its own cell. | It clears the hull on its thrusters and turns onto its target. | It lights its motor once it is clear, typically 4 to 5 s after launch. |

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/launch-ignition.webp">
  <img src="docs/images/readme/clip-launch.webp" width="100%" alt="A torpedo is pushed out of its cell in a puff of cold gas, turns on blue plasma jets and lights its motor">
</picture>

*The whole launch in one shot ([MP4](docs/images/readme/clip-launch.mp4)).*

[Open the launch in the viewer](https://paulmch.github.io/ai-commanders/?demo=launch&ship=alpha&t=28&director=0). The round from a cell facing away from the target turns about first and lights later.

[![A torpedo in its terminal burn: a white-hot nozzle and a wide rose-colored fan of gas thinning into space](docs/images/readme/terminal-burn.webp)](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal)

*[The terminal burn](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal): a round spends its last propellant on the way in. Its engine is chemical, if an exotic one: glowing gas at 8 km/s that spreads wide the moment it leaves the bell, because nothing outside holds it together. The replay opens paused just after T+20 s. Choose ¼× speed, press **Space**, and use **H** for a clean shot.*

The bell reddens during a burn and cools between pulses, and a point-defense laser heats a small patch on the nose. Look at [the heated metal](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=body&hud=0), [down the plume](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=rear&hud=0) or [at a thruster port](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal&burnFrame=rcs&hud=0). These colours illustrate recorded activity and do not represent measured temperatures. Recordings without throttle data show **EST. TERMINAL** when the viewer infers the burn from the flight.

![Two battleships with long bow guns, one with the glow of a shot still at its muzzle, their point-defense lasers meeting on two torpedoes that burn toward them above a ringed planet](docs/images/readme/torpedo-salvo.webp)

*The point-defense lasers of two battleships meet on the same inbound torpedoes (cinematic scale: the ships are about 26 km apart).*

### Damage

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/damage-cookoff.webp">
  <img src="docs/images/readme/clip-strike.webp" width="100%" alt="Slow motion: two torpedoes strike a battleship's bow, sparks and white gas burst out, then the magazine behind the plate burns in a rolling fireball">
</picture>

*Two torpedoes hit OCS Sovereign at T+87 s and the magazine behind the plate burns ([MP4](docs/images/readme/clip-strike.mp4)). The pictures of OCS Sovereign in this section come from an earlier fleet battle, fought before the hulls and guns were rebalanced.*

**Damage is specific.** A hit can knock out one gun mount, torpedo tube or point-defense turret, or the drive. The ship registry shows one pip per fitting, so you can spot a battleship that still has most of its hull but none of its guns.

| | |
| --- | --- |
| ![The bow of OCS Sovereign: the upper deck torn open with cables standing out of the hole, the face around the main gun chewed up, and a fire on the deck behind the turret](docs/images/readme/impact-physics-hull.webp) | ![The bow of a tan siege dreadnought, its plating chewed up by craters that run into each other](docs/images/readme/damage-bow.webp) |
| *OCS Sovereign at T+154 s: the deck is torn open, the bow is chewed up around the main gun and a fire burns behind the turret.* | *One of Gemini Neon's siege dreadnoughts after 229 hits. Only 14 of them went through the armor.* |
| ![Two holes in the upper deck of the same dreadnought, with torn plates and cables and glowing compartments behind them](docs/images/readme/damage-breach.webp) | ![A fireball swallowing the bow of a battleship in front of a ringed planet](docs/images/readme/damage-cookoff.webp) |
| *The upper deck of the same ship. Behind the torn plates you look into its compartments.* | *A battleship's forward magazine cooking off.* |

**Armor wears away where it is hit.** The plating is a laminate that breaks off ply by ply, so a crater has stepped walls and torn edges, and hits on the same spot dig into each other until the whole face is eroded. A battery slug leaves a broad, shallow bowl, a spinal round digs a pit, and the siege coiler's dart drills a narrow shaft with a wide spalled rim. Only a real penetration opens the hull: you look past bent plates and torn cables into the decks behind, still glowing from the hit. A round that goes clean through leaves a second, wider hole on the far side, burst outward.

**Radiators and drives break piece by piece.** A hit on an extended radiator tears a hole, bends the panel and drains the coolant channels it cut. Drained channels go dark, and the dark share is the cooling the panel has lost in the recording. A destroyed panel breaks off and tumbles away. A hit on the drive tears its bells open one after another. Dead bells stay dark. The hurt ones run unclean: the beam leans and wanders, frays into strands with dirty orange among the blue, and spills out over the torn lip.

![The stern of the battleship OCS Monarch-4: three of its six engine bells are torn open and dark, the other three burn with frayed blue and orange beams](docs/images/readme/damage-drive.webp)

*OCS Monarch-4 at T+405 s in a battle between Claude Sonnet 5.5 and Claude Haiku 5.5. Its drive is down to 35%: three bells are dead and the other three burn unclean.*

| | |
| --- | --- |
| ![A destroyer's radiator with two large holes: one with glowing edges, one in the middle of a dark, drained part of the panel](docs/images/readme/damage-radiator.webp) | ![The torn end of a broken siege dreadnought: rows of decks and rooms inside a glowing armor edge, with debris drifting around it](docs/images/readme/damage-decks.webp) |
| *A destroyer's radiator after three hits in the gun duel. The dark part has lost its coolant. [See it in the viewer](https://paulmch.github.io/ai-commanders/?demo=duel&director=0&ship=beta&t=164).* | *The siege dreadnought from the pictures above, 13 seconds after its reactor went. The hull has broken, and you look into its decks.* |

Breaches vent until the section behind them is empty. Follow OCS Ward-2 in the mixed fleet battle: the [bow hit at T+189 s](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=beta_5&t=187) sends out a fan of vapor and ice. After more hits on the same section, the [breach at T+199 s](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=beta_5&t=197) releases almost nothing. Fires live on the same air: they flare up, starve within seconds, and barely catch in a section that is already empty. A fuel leak then runs on cold, and only a burning magazine brings its own oxidizer. The viewer estimates the remaining air. The recorded motion and outcome stay unchanged.

<picture>
  <source media="(prefers-reduced-motion: reduce)" srcset="docs/images/readme/damage-hulk.webp">
  <img src="docs/images/readme/clip-reactor.webp" width="100%" alt="The plates over a battleship's reactor glow from red to white while gas jets break through, then the reactor explodes in a flash, a shock wave and a rolling fireball">
</picture>

*OCS Sovereign's last seconds. The casing over the reactor heats plate by plate, gas breaks through the seams, and the reactor goes at T+171 s ([MP4](docs/images/readme/clip-reactor.mp4)). [Watch a countdown run out in the viewer](https://paulmch.github.io/ai-commanders/?demo=fleet&director=0&ship=alpha_3&t=241).*

**Every death is a reactor blast**, with a shell drawn out to its real radius. Ships inside it lose armour and fittings, torpedoes inside it die or go blind, and a destroyed magazine cooks off. The hull itself breaks along ragged lines. The pieces drift apart with their decks, bulkheads and rooms open to space, and the torn armor glows until it cools.

![A destroyer exploding between two escorts: a fireball inside a faint blue shell, with point-defense beams crossing the frame](docs/images/readme/blast-shell.webp)

*The blue shell around the destroyer expands to the blast radius in the recording (cinematic scale).*

![The replay HUD with fitting pips in the ship registry, a notice that OCS Falchion-1 was caught in the blast, and its telemetry card with guns, point defense and drive](docs/images/readme/fittings-hud.webp)

*One pip per gun, tube and point-defense turret. The notices at the top say what the reactor blast caught (cinematic scale).*

### Inspect a hit

[Open TIS Harpoon at T+148.35s](https://paulmch.github.io/ai-commanders/?demo=burn&ship=alpha&t=148.35&inspect=1). In any replay, select a ship and press **M** or click **HULL**. The inspector pauses the battle. Click a compartment to see it through the outer decks, drag to orbit, or switch between X-ray, armor and internals. Each step lands on an impact time. The footer shows the most recent strike and, when recorded, the changes in velocity and angular velocity from that strike.

![The hull inspector on TIS Harpoon after two hits on the bow: a 3D X-ray with penetration paths in the bow, the command bridge selected, and a list of lost and damaged compartments](docs/images/readme/hull-inspection.webp)

*TIS Harpoon after two torpedo hits on the bow. Thirteen compartments are lost and four are damaged. The bridge still works, just.*

<details>
<summary>How the hull model works: compartments, armor panels, spalling, momentum</summary>

- **Compartments fill the whole hull.** The command bridge sits at the centre and the main reactor just forward of the drive, each inside its own six-sided armored box. Around them are batteries, mounts, magazines, propellant tanks, capacitors, heat sinks, sensors and crew spaces.
- **Side armor is split into panels.** There are four faces (`port`, `starboard`, `dorsal`, `ventral`) with two bands each on small hulls (8 panels) and three on capital hulls (12 panels). Total armor mass stays the same, so rolling a fresh face toward the enemy pays off.
- **A penetration throws a 45° cone of fragments** into the compartments behind it. Where the armor is already gone, about 85% of a round's energy goes straight inside.
- **Every hit moves the ship.** Slugs and torpedoes change its velocity and spin, which the thrusters then have to cancel. Breaches vent `atmosphere`, `coolant`, `propellant` or `fire`, and the escaping gas pushes back.

The same cutaway sits in the telemetry card of the selected ship, with `X-RAY`, `ARMOR` and `INT` modes.

</details>

## Pre-battle orbital approach

By default, battles spawn directly at `500 km` tactical range. Passing **`--approach`** adds a **reactive orbital intercept** (turns of `300 s`, at most six, starting `6,850 km` apart at `7.0 km/s` nominal closure) centered on a `250 km` **Orbital Relay Objective** (`Orbital Relay Alpha-7`):

- **Task groups & reactive turns.** Before `T+0`, each admiral splits their fleet into up to two task groups (`main` line + optional second `flank` group, whose ships an LLM admiral picks in turn 1) and issues per-turn burn vectors (`accel_g`, fixed-frame direction, `burn_s`) and radiator schedules (including an optional mid-turn `switch_at_s`). An LLM admiral whose answer holds no orders is asked once more; only then does the built-in autopilot, which steers for a stop at the relay, fly that turn, and the approach view marks it.
- **Real orbital intel without cheating.** Between turns, admirals see enemy tracks plus **turn-integrated torch plume histories** (so you cannot burn for 299 s and coast for 1 s to spoof a cold approach) and visible **IR radiator posture**, while exact enemy internal heat remains hidden.
- **30-second physical radiator staging & `partial` mode.** Radiators telescope linearly over **30 seconds** in both the approach phase and 3D combat, and support **`extended` (100%)**, **`partial` (50% area, 50% hit cross-section, 50% cooling)**, **`retracted` (0%)**, and **`auto`**. Pushing heat past 90% holds gun fire; hitting 100% forces an emergency auto-extend.
- **Unified tactical handoff & Orbital Relay scoring.** Swept inter-tick contact detection hands all ships into one 3D tactical battle at their exact positions, velocities, delta-v spent, heat levels, and radiator states once either ≥50% of both fleets' draft points enter the speed-scaled handoff radius (`550–950 km`), any opposing pair closes inside `350 km` hard contact or comes within `75 s` of passing each other, or the sixth turn ends. A group sent ahead at speed therefore opens the battle for everyone, with time to fire. The battle lasts the same `600 s` whenever it opens (`--turns 20`). In its final `360 s` the **Orbital Relay** scores: every operational ship within `250 km` and slower than `1 km/s` relative to the relay earns its draft points each second. A fly-by scores nothing.
- **No paid turns while nothing can happen.** The approach goes on until the fleets are close, instead of handing them over thousands of kilometres apart. When no weapon can reach anybody before the decision after next, whatever either side does, the orders fly up to three intervals (90 s) and the commanders are told so (`--no-long-turns` switches this off). The approach brief tells each admiral when the battle opens on the present courses, where their groups are then, and what stopping at the relay takes.

![The pre-battle orbital approach at handoff: the main and flank tracks of both fleets on either side of the relay's capture ring, with each admiral's orders and reasoning beside the plot](docs/images/readme/orbital-approach-view.webp)

*Tactical Orbital Approach View (**`O`** or **`APPROACH O`**, also `?approach=1`): scrub or animate the orbital intercept from 6,850 km to T+0 handoff, inspect torch-burn vs coast arcs, radiator transitions (`RAD EXT → HALF → RET`), and each admiral's turn-by-turn reasoning before jumping straight into the 3D battle.*

![Orbital Relay Alpha-7 with its rotating ring and solar arrays in front of a ringed planet](docs/images/readme/relay-station.webp)

Click the live relay badge once to frame the moving capture zone and again to inspect the station. The clock counts down to the scoring window. Ships that fly through too fast are not counted. The score uses only the portion of each completed tick within that window. The defender retains the relay on a tie. Admirals and captains see the same mission clock and rule, plus a ship-specific estimate: closest approach during scoring if that ship coasts from now, its speed relative to the relay, and where a full brake would end. Recordings made before 24 December 2026 used three turns, the final 180 s and no speed limit, and still replay by those rules.

### Launching an orbital approach battle

**Live LLM battle with `--approach`** (supports mixing Anthropic API models like `claude-sonnet-5-5` with OpenRouter models like `qwen/qwen4-max`):

```bash
uv run python scripts/run_live_draft_battle.py \
  --alpha-model claude-sonnet-5-5 \
  --beta-model qwen/qwen4-max \
  --points 300 --max-ships 8 --turns 20 \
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

Without `--reasoning` each Anthropic model runs at its battle default from `BATTLE_DEFAULT_EFFORT` in `src/llm/anthropic_client.py` (high for Sonnet 5.6, Sonnet 5.5, Opus 5.6, Opus 5.5 and Fable 5.2; medium for Sonnet 5 and Haiku 5.5): replaying 20 recorded turns, Sonnet 5.5 at medium thought on 9 of 60 calls and drafted an invalid fleet in 8 of 9 tries, at high on 60 of 60 and 0 of 9, at the same cost. `--reasoning` (or `--effort ROLE=LEVEL` per role and side) overrides it; the effort actually sent is recorded on every `model_call` (adaptive thinking, no sampling parameters). There is no default model: name both sides (`--require-provider anthropic` refuses any OpenRouter id). Spend is computed from token usage with the dated price table in `src/llm/anthropic_client.py`; the system prompt is cached with a 1-hour breakpoint. A refused turn issues no orders, is recorded as a `model_refusal` event, and is never re-run on another model. The recording's `provenance.llm` names the provider, exact model id, effort and SDK/API version of each side. `--mock-llm` runs the same path offline. Each request first reserves an upper bound on its cost (every prompt byte at the 1-hour cache-write rate plus the full output limit, about $0.35 for a Sonnet captain call), so set `--spend-limit` to the expected spend plus the reservations of one checkpoint's parallel calls (about $6 for 16 Sonnet captains).

Open `http://localhost:5173/?live=1&decisions=1` before the draft finishes. The live viewer connects to your local battle server. It shows each sealed draft as it commits, with the admiral's reasoning and formation, then switches to the battle automatically.

![The live draft splash: both fleets committed, Claude Sonnet 5's eight corvettes beside DeepSeek's battleship line, with their formations in 3D](docs/images/readme/draft-splash.webp)

The battle plays at your chosen speed a few seconds behind the newest frame. At each checkpoint a deliberation card shows which admiral and captain calls are still pending, how long they have taken, and the spend so far. If the server stops mid-battle, the viewer offers the saved replay instead of waiting forever, and a new battle on the same port resets the view.

![Live mode during a checkpoint: the COMMAND DELIBERATION card with both sides' progress and spend, torpedoes in flight, and the decision panel showing the admiral's directive and plan](docs/images/readme/live-deliberation.webp)

| Setting | Behavior |
| --- | --- |
| Fleet selection | Both admirals independently buy ships and place formations |
| Commanders | Each captain uses its faction's model; the admiral issues fleet and individual orders |
| Model settings | Per-model default effort (high for Sonnet 5.6 / 5.5 / Opus 5.6 / 5.5 / Fable 5.2, medium for Sonnet 5 / Haiku 5.5, high for OpenRouter ids), up to 32,768 output tokens per request, thinking included (an answer cut off there is asked for again with twice the room), text observations |
| Decision timing | 30 simulated seconds per turn; up to 90 while no weapon can reach anybody; the final turn gets its execution window too |
| Starting range | Fleet anchors begin 500 km apart (or 6,850 km with `--approach` for the reactive orbital intercept) |
| End conditions | Up to 40 turns (20 with `--approach`); elimination, surrender, or an agreed draw can end it earlier; with `--approach`, ships that hold the relay (inside 250 km, slower than 1 km/s) score draft-point-seconds in the final 360 s |
| Spending | One $8 ceiling shared by drafting, battle calls, and retries; `--openrouter-limit` caps the OpenRouter part of a mixed battle separately. Before the first paid call the launcher compares the expected OpenRouter cost with the credit left and refuses a battle the credit does not cover (`--ignore-credit` starts it anyway). If the credit runs out in flight, the battle pauses for a top-up (`--credit-pause`, 60 minutes), then stops with its replay saved |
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
otherwise they hold a nose-on wall. On held-out seeds (November 2026, with the ships of that time) this default beat the plain wall
147-53 (40 draws), the previous default ("classic") 122-69 and the pass-4 captains 170-53. `--doctrine classic` and `--doctrine legacy` keep the earlier captains.

```bash
uv run python scripts/run_live_draft_battle.py \
  --offline --points 200 --max-ships 8 --turns 10
```

Add `--approach` to include the pre-battle orbital intercept and Orbital Relay Objective. Use the same live viewer link. Run one battle server at a time on the default port, 8765.

## From intent to consequence

An order is only the beginning. A captain can ask for a salvo while launchers are reloading, turn away from a target while its guns wait for an angle, or launch a torpedo that hits several decisions later.

The **Decisions** panel connects those steps:

1. **Intent:** the admiral's directive and orders, the captain's public response and tool calls, and the exact recorded model inputs.
2. **Execution:** what the engine accepted, queued, rejected, or actually executed, with feedback on helm and weapon behavior.
3. **Consequence:** launches, misses, interceptions, impacts, module losses, and unresolved ordnance linked back to their originating decisions.

![The Intent to Consequence panel next to a crippled destroyer trailing fire, linking a corvette's orders to its torpedo launches and impacts](docs/images/readme/intent-consequence.webp)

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

![The command net next to a DeepSeek battlecruiser: both admirals' directives, then the captain's DEVIATE report explaining that the ordered burn would merge below the 40 km floor and what it is doing instead](docs/images/readme/command-net.webp)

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

These compressed examples exercise different generations of the replay format. The four 300-point matches include the draft, every approach turn, orders, and crew messages. Raw model requests, responses, and billing data were removed.

| Showcase | What happens | Recording |
| --- | --- | --- |
| **Opus vs. Sol** | Eight ships face six in a 15-minute battle for Orbital Relay Alpha-7. | [Watch](https://paulmch.github.io/ai-commanders/?demo=opus-sol&sequence=1) · [File](data/recordings/opus_vs_sol_relay.json.gz) |
| **Opus vs. Gemini Neon** | Both fleets brake and hold the relay zone. Five battleships and three cruisers wear down four siege dreadnoughts at point-blank range. Stopped at 480 of 600 seconds, without a winner. | [Watch](https://paulmch.github.io/ai-commanders/?demo=opus-neon&sequence=1) · [File](data/recordings/opus_vs_neon_relay.json.gz) |
| **Sonnet vs. Qwen** | Seven ships face six at Alpha-7. Explore 385 captain decisions. | [Watch](https://paulmch.github.io/ai-commanders/?demo=sonnet-qwen&sequence=1) · [File](data/recordings/sonnet_vs_qwen_relay.json.gz) |
| **Sonnet vs. Gemini** | Eight gun ships meet four siege dreadnoughts head-on inside the relay zone while four destroyers are still on their way back. | [Watch](https://paulmch.github.io/ai-commanders/?demo=sonnet-gemini&sequence=1) · [File](data/recordings/christmas_rematch_sonnet_vs_helium.json.gz) |
| **Burn and hull inspection** | Scripted torpedo duel with recorded terminal thrust, impact momentum and compartment damage. Both ships are hit hard and one survives | [Watch](https://paulmch.github.io/ai-commanders/?demo=burn&burn=terminal) · [File](data/recordings/terminal_burn_demo.json.gz) |
| **Fleet Showcase** | Five ships a side at about 160 points: a siege dreadnought, two cruisers and two frigates against a battleship, two battlecruisers, a destroyer and a corvette. 305 hits in eight minutes, armor worn down panel by panel, a magazine cook-off, command net, and four reactor blasts | [Watch](https://paulmch.github.io/ai-commanders/?demo=fleet) · [File](data/recordings/showcase_fleet_battle.json.gz) |
| **Torpedo Strike Duel** | Torpedo cruiser vs corvette at 500 km: lasers blind most rounds, leaking and tumbling wrecks fly on, and four hits set off the corvette's magazine and its reactor | [Watch](https://paulmch.github.io/ai-commanders/?demo=strike) · [File](data/recordings/p5_launch_sequence_demo.json.gz) |
| **Torpedo Attack Run** | One torpedo cruiser burns in at 6.5 km/s against three dreadnoughts and an escort frigate: 14 laser turrets blind 25 of 39 rounds, 20 hit at up to 21 km/s, and the reactors blow up one after another. The best of 16 tries: in nine the cruiser killed nobody | [Watch](https://paulmch.github.io/ai-commanders/?demo=attack) · [File](data/recordings/torpedo_attack_run_demo.json.gz) |
| **Torpedoes vs. Lasers** | A torpedo cruiser fires twelve rounds at a battleship whose escort burns into their sides: mirrored noses melt through, tanks leak or explode, motors stick, and spinning rounds snap in two | [Watch](https://paulmch.github.io/ai-commanders/?demo=lasers) · [File](data/recordings/torpedo_lasers_demo.json.gz) |
| **Destroyer Gun Duel** | Close-range coilgun exchange showing ballistic lead, conformal hull craters, impact momentum, and flank ablation | [Watch](https://paulmch.github.io/ai-commanders/?demo=duel) · [File](data/recordings/showcase_gun_duel.json.gz) |
| **Torpedo Launch Showcase** | Four-cell torpedo cruiser salvo: cold ejection, thruster separation, orientation swing, and staggered motor ignition | [Watch](https://paulmch.github.io/ai-commanders/?demo=launch) · [File](data/recordings/p5_plume2_launch_showcase.json.gz) |

For historical model trials and commander dialogue from earlier passes, see [battle stories](docs/battle-stories.md) and [pass-4 findings](docs/pass-4-findings.md).

## How it works

```mermaid
flowchart LR
    P["Optional: Orbital Approach (--approach, up to 6 x 300s)"] -.-> A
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
| Frigate | 13 | Fast, lightly armored gunboat |
| Corvette | 20 | Fast torpedo boat |
| Destroyer | 31 | General-purpose gun platform |
| Battlecruiser | 35 | Fast capital gunship |
| Cruiser | 41 | Heavier armored gunship |
| Battleship | 43 | Line-of-battle capital |
| Dreadnought | 52 | Heavy fleet anchor |
| Siege dreadnought | 53 | Dreadnought with a siege spinal weapon |
| Torpedo cruiser | 78 | Four launchers, deep magazines, and escort point defense |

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
python scripts/check_windows_viewer.py       # opens in Chrome on Windows (Direct3D) without hanging; from WSL too
```

Add `--offline` to check the single file with network requests blocked, or `--webgl1` to test without WebGL 2, HDR or depth textures. For a second rendering engine, install Playwright's WebKit and add `--browser webkit`. Chromium also checks two-finger gestures, graphics recovery and whether the browser can release a battle after closing it.

To regenerate the archive stills and the ship portrait atlas from the viewer itself, run `uv run python scripts/render_viewer_assets.py`. `uv run python scripts/render_readme_media.py --out docs/images/readme` re-shoots every picture and clip on this page.

For a custom screenshot, the capture script accepts a recording URL or a file name under `visualizer/public/recordings/`.

```bash
mkdir -p visualizer/public/recordings
cp -n data/recordings/showcase_fleet_battle.json.gz visualizer/public/recordings/
uv run python scripts/viewer_snapshot.py \
  --recording showcase_fleet_battle.json.gz \
  --time 330 --focus alpha_1 --dist 2.2 --gfx high --out /tmp/battleship.png
```

To render a clip (MP4, optionally a GIF) with the automatic director or an explicit camera path, frame by frame on battle time and resumable:

```bash
uv run python scripts/viewer_clip.py --recording showcase_fleet_battle.json.gz \
  --start 243 --duration 5.5 --fps 8 --width 800 --height 450 --director --gif --out /tmp/kill.mp4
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

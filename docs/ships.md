# Ship Specifications & Combat Analysis

This document details all ship classes in AI Commanders, including their module layouts, armor configurations, and combat survivability tables.

## Table of Contents

1. [Ship Overview](#ship-overview)
2. [Weapon Systems](#weapon-systems)
3. [Armor System](#armor-system)
4. [Ship Details](#ship-details)
   - [Corvette](#corvette)
   - [Frigate](#frigate)
   - [Destroyer](#destroyer)
   - [Cruiser](#cruiser)
   - [Torpedo Cruiser](#torpedo-cruiser)
   - [Battlecruiser](#battlecruiser)
   - [Battleship](#battleship)
   - [Dreadnought](#dreadnought)
   - [Siege Dreadnought](#siege-dreadnought)
5. [Combat Tables](#combat-tables)
   - [Shots to First Penetration](#shots-to-first-penetration)
   - [Shots to Destruction](#shots-to-destruction)

---

## Ship Overview

| Ship Class | Mass (tons) | Length (m) | Accel (g) | Crew | Hardpoints | Role |
|------------|-------------|------------|-----------|------|------------|------|
| Corvette | 400 | 65 | 3.0 | 8 | 2 | Torpedo Boat |
| Frigate | 600 | 100 | 3.0 | 20 | 3 | Escort |
| Destroyer | 825 | 125 | 2.0 | 40 | 4 | Main Combat |
| Cruiser | 1,000 | 175 | 1.5 | 60 | 5 | Heavy Combatant |
| Torpedo Cruiser | 1,000 | 175 | 1.5 | 60 | 5 | Saturation Salvos |
| Battlecruiser | 1,200 | 175 | 1.5 | 70 | 5 | Fast Capital |
| Battleship | 1,600 | 200 | 1.0 | 80 | 8 | Line of Battle |
| Dreadnought | 2,400 | 275 | 0.75 | 120 | 11 | Mobile Fortress |
| Siege Dreadnought | 2,400 | 275 | 0.686 | 120 | 11 | Siege Variant |

### Rotation Times (90°)

| Ship Class | Thrust Vectoring | RCS Only |
|------------|-----------------|----------|
| Corvette | 12.1s | 54.2s |
| Frigate | 15.1s | 83.3s |
| Destroyer | 20.6s | 127.6s |
| Cruiser | 28.2s | 206.3s |
| Battlecruiser | 28.2s | 206.3s |
| Battleship | 36.9s | 288.7s |
| Dreadnought | 49.9s | 495.3s |
| Siege Dreadnought | 52.2s | 517.7s |

---

## Weapon Systems

All ships use Adamantane armor. Weapons deal damage through kinetic energy ablation.

### Coilgun Weapons

| Weapon | Mass (kg) | Velocity (km/s) | Energy (GJ) | Flat Chip | Range (km) | Salvo / cooldown |
|--------|-----------|-----------------|-------------|-----------|------------|----------|
| Spinal Coiler Mk3 | 88 | 9.9 | 4.29 | 0.35 | 900 | 5 shots, 12s apart; then 24s (72s cycle) |
| Heavy Siege Coiler Mk3 | 656 | 7.0 | 16.08 | 0.25 | 900 | 2 shots, 30s apart; then 50s (80s cycle) |
| Heavy Coilgun Battery Mk3 | 50 | 7.0 | 1.22 | 0.35 | 600 | 5 shots, 10s apart; then 20s (60s cycle) |
| Coilgun Battery Mk3 | 40 | 6.0 | 0.72 | 0.35 | 500 | 5 shots, 10s apart; then 20s (60s cycle) |
| Light Coilgun Battery Mk3 | 10 | 5.0 | 0.125 | 0.35 | 400 | 5 shots, 10s apart; then 20s (60s cycle) |

Each shot launches one slug and spends one round and one capacitor charge.
Fire control checks the probability gate and arc for every shot. A blocked salvo
keeps its next shot until firing is possible, then continues at the normal spacing;
it never accumulates a burst of overdue shots. Timing, damage, velocity and mass match the
TI Mk3 templates, except for the siege coiler, which is ours: TI's fires the same slug at
4.7 km/s (7.25 GJ, 3 shots a minute). Ours is slower to load and hotter (6.9 GJ of waste
heat a shot), and its long dart digs a narrow crater (0.14 m² instead of the 0.30 m² its
mass would give), so one hit takes three to four times the armor of a spinal slug.

#### Recoil

Every slug pushes the ship that fires it with the momentum it takes along, at the place
where the gun stands on the hull (`data/hull_mounts.json`). The push slows the ship a
little; off the centre of mass it also turns or rolls it.

| Gun on hull | Push per shot | Turn: fired straight ahead | Turn: fired across the bow |
|-------------|---------------|----------------------------|----------------------------|
| Siege coiler, siege dreadnought | 45 cm/s | none | 0.30°/s (at its 20° limit) |
| Spinal coiler, dreadnought | 9 cm/s | none | 0.07°/s (at its 30° limit) |
| Spinal coiler, battleship | 15 cm/s | none | 0.12°/s |
| Spinal coiler, battlecruiser / cruiser | 22 cm/s | none | 0.25 / 0.23°/s |
| Spinal coiler, destroyer | 29 cm/s | none | 0.43°/s |
| Heavy battery, dreadnought | 4 cm/s | 0.01-0.02°/s | up to 0.03°/s, and 0.2°/s of roll |
| Coilgun battery, frigate | 12 cm/s | 0.09°/s | 0.28°/s, and 1.1°/s of roll |

The fixed guns lie on the hull's axis, so a shot straight ahead goes through the centre of
mass. The thrusters work small kicks off by themselves. What would keep them busy for more
than 5 s is stopped by the main drive: a puff of at most 5 % throttle, one or two seconds
long, with the engine bells swung against the turn (against each other to stop a roll). A
coasting ship that fires everything it has stays within 1.5° of its heading; its drive
flickers while it does.

### Torpedoes

| Weapon | Penetrator Mass (kg) | Delta-V (km/s) | Accel (g) | Magazine |
|--------|---------------------|----------------|-----------|----------|
| Trident Torpedo | 250 | 14.0 | 12.0 | 8 (12 per launcher on the torpedo cruiser) |

Torpedo guidance (augmented proportional navigation) holds closure at a floor of
~12 km/s and spends what is left of its delta-v on the way in; the launcher's own
closing speed adds to it (measured, at a 2 g hull, 400 km launch unless noted):

| Launched | Arrives at | Kinetic energy |
|----------|-----------:|---------------:|
| from rest | ~13.3 km/s | ~22 GJ |
| closing at 5 km/s | ~13.5 km/s | ~23 GJ |
| closing at 5 km/s, from 800-1600 km | ~18 km/s | ~40 GJ |
| closing at 12 km/s | ~15.7 km/s | ~31 GJ |
| head-on at 26 km/s | ~27 km/s | ~93 GJ |

The round is a physical object (`src/torpedo_body.py`), 9.1 m long and 1.2 m across:

| Part | Metres from the tail | Skin |
|------|---------------------:|------|
| Engine bay | 0 - 2.2 | 2 mm bare titanium |
| Two fuel tanks, 2,950 kg of metallic-hydrogen slush | 2.2 - 6.25 | 1.5 mm white ceramic tile on a 3 mm aluminium-lithium wall |
| Guidance, with the 250 kg tungsten rod on the axis | 6.25 - 9.1 | silver mirror on 1 mm titanium, pointed |

Point defence heats the spot it is aimed at. The mirror throws back 88% of the light
until it blisters off, then the metal melts and is blown away:

- **Nose burnt through, or the bay too hot:** the round is blind. Motor and thrusters
  stay as they were, or are opened by the dying electronics, and it tumbles off course.
- **Tank wall soft or open:** it bursts, or leaks. A leak pushes and turns the round, and
  motor and thrusters fade with the pressure until they stop. A beam that keeps shining
  into a hole, also through the wrecked nose, sets the fuel off.
- **Engine bay burnt through:** the motor is dead.
- **Spinning faster than 4 turns a second:** it breaks at the joint between the tanks, and
  the front half with the rod flies on.

It takes 63 MJ per m2 of beam from ahead to blind a round and 28 from the side, so an
escort beside its course is worth more than the ship it is flying at. Range at which a round
coming straight in goes blind (`scripts/torpedo_laser_lab.py`):

| Closing speed | 1 turret | 2 turrets | 4 turrets | 8 turrets |
|---------------|---------:|----------:|----------:|----------:|
| 8 km/s | 44 km | 68 km | 84 km | 92 km |
| 12 km/s | 28 km | 52 km | 76 km | 88 km |
| 17 km/s | 15 km | 49 km | 66 km | 83 km |
| 26 km/s | hits | 22 km | 48 km | 74 km |

Turrets that no live round needs stay on a blind one until its course misses every
friendly ship. Rounds are solid to each other: two that touch at more than 20 m/s wreck
each other, and one that explodes showers its neighbours with fragments. A ship therefore
fires its tubes, and its rounds light their motors, at least 1 s apart, which keeps a salvo
about 10 km apart in flight.

---

## Armor System

All ships use **Adamantane** armor with the following properties:

| Property | Value |
|----------|-------|
| Density | 1,800 kg/m³ |
| Baryonic Half-Value | 115.8 cm |
| Chip Resistance | 75% |
| Kinetics Resistance | 50% |
| Heat of Vaporization | 59.534 MJ/kg |

### Armor Distribution

Ships allocate armor mass as:
- **Nose**: 50% of armor mass, 15% of surface area (heaviest protection)
- **Lateral**: 40% of armor mass, 70% of surface area (thinnest protection)
- **Tail**: 10% of armor mass, 15% of surface area

### Damage Calculation

Ablation per hit is calculated as:
1. Kinetic damage = 50% of kinetic energy
2. Effective damage = kinetic damage × (1 - kinetics_resist) = 25% of KE
3. Depth = effective damage / (density × crater area × heat of vaporization). The crater
   of a gun round grows with the slug's mass, 0.1 m² + 0.1 m² per 100 kg up to 0.3 m²,
   unless the gun's data names it (`crater_area_m2`: the siege coiler's dart, 0.14 m²)
4. Plus a little that depends on the armor left, not on the energy (flat chipping)

**Head-on ablation per hit against 350 cm of Adamantane:**

| Weapon | Kinetic Energy | Crater | Ablation |
|--------|---------------|--------|----------|
| Spinal Coiler Mk3 | 4.29 GJ | 0.19 m² | 8.4 cm |
| Heavy Siege Coiler Mk3 | 16.08 GJ | 0.14 m² | 29.0 cm |
| Heavy Coilgun Battery Mk3 | 1.22 GJ | 0.15 m² | 5.0 cm |
| Coilgun Battery Mk3 | 0.72 GJ | 0.14 m² | 4.3 cm |
| Light Coilgun Battery Mk3 | 0.125 GJ | 0.11 m² | 3.3 cm |

Torpedoes are not in this table: the engine gives their kinetic
penetrator a focused 0.1 m² impact area and different chipping behavior, so use the
simulated shots-to-kill tables below instead.

---

## Ship Details

### Corvette

**Specifications:**
- Hull Mass: 400 tons | Total Wet Mass: 1,990 tons
- Length: 65m | Crew: 8
- Combat Acceleration: 3.0g
- Structural Integrity: 8

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 212.0 cm | 73.6% | 81 m² |
| Lateral | 36.4 cm | 19.4% | 378 m² |
| Tail | 42.3 cm | 22.0% | 81 m² |

**Weapons:**
- 1× Torpedo Launcher (8 rounds)
- 1× PD Laser Turret

**Module Layout (6 layers, nose to tail):**

```
Layer 0 (Nose): Primary Sensor Array
Layer 1: Forward Hull Section
Layer 2: Command Bridge [CRITICAL], Crew Quarters
Layer 3: Main Reactor [CRITICAL]
Layer 4: Aft Hull Section
Layer 5 (Tail): Main Engine Assembly, Fuel Tank
```

---

### Frigate

**Specifications:**
- Hull Mass: 600 tons | Total Wet Mass: 1,990 tons
- Length: 100m | Crew: 20
- Combat Acceleration: 3.0g
- Structural Integrity: 12

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 71.3 cm | 39.8% | 106 m² |
| Lateral | 12.3 cm | 8.6% | 496 m² |
| Tail | 14.2 cm | 9.8% | 106 m² |

**Weapons:**
- 1× Coilgun Battery Mk3
- 2× PD Laser Turrets

**Module Layout (7 layers, nose to tail):**

```
Layer 0 (Nose): Primary Sensor Array
Layer 1: Forward Hull Section
Layer 2: Command Bridge [CRITICAL], Crew Quarters
Layer 3: Central Hull Section
Layer 4: Main Reactor [CRITICAL], Coilgun Battery
Layer 5: Aft Hull Section, Fuel Tank
Layer 6 (Tail): Main Engine Assembly
```

---

### Destroyer

**Specifications:**
- Hull Mass: 825 tons | Total Wet Mass: 2,985 tons
- Length: 125m | Crew: 40
- Combat Acceleration: 2.0g
- Structural Integrity: 18

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 151.2 cm | 58.3% | 132 m² |
| Lateral | 26.0 cm | 15.8% | 614 m² |
| Tail | 30.3 cm | 17.8% | 132 m² |

**Weapons:**
- 1× Spinal Coiler Mk3 (450 rounds)
- 1× Coilgun Battery Mk3 (1,800 rounds)
- 2× PD Laser Turrets

**Module Layout (8 layers, nose to tail):**

```
Layer 0 (Nose): Spinal Coiler Mount
Layer 1: Forward Hull Section, Main Magazine, Dorsal Turret Mount
Layer 2: Command Bridge [CRITICAL], Primary Sensor Array, Targeting Computer,
         Bridge Armored Bulkheads (Port/Starboard)
Layer 3: Central Hull Section, Crew Quarters
Layer 4: Main Reactor [CRITICAL], Reactor Armored Bulkheads (Port/Starboard)
Layer 5: Aft Hull Section, Secondary Reactor
Layer 6: Main Fuel Tank, Reserve Fuel Tank, PD Lasers (Dorsal/Ventral)
Layer 7 (Tail): Main Engine Assembly
```

---

### Cruiser

**Specifications:**
- Hull Mass: 1,000 tons | Total Wet Mass: 3,980 tons
- Length: 175m | Crew: 60
- Combat Acceleration: 1.5g
- Structural Integrity: 20

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 240.7 cm | 80.1% | 150 m² |
| Lateral | 41.3 cm | 23.4% | 698 m² |
| Tail | 48.2 cm | 26.4% | 150 m² |

**Weapons:**
- 1× Spinal Coiler Mk3 (450 rounds)
- 2× Coilgun Battery Mk3 (1,800 rounds each)
- 2× PD Laser Turrets

**Module Layout (10 layers, nose to tail):**

```
Layer 0 (Nose): Spinal Coiler Mount
Layer 1: Forward Hull Section
Layer 2: Main Magazine
Layer 3: Command Bridge [CRITICAL], Primary Sensor Array, Targeting Sensors,
         Bridge Armored Bulkheads (Port/Starboard)
Layer 4: Central Hull Section
Layer 5: Main Reactor [CRITICAL], Reactor Armored Bulkheads (Port/Starboard)
Layer 6: Aft Hull Section
Layer 7: Coilgun Battery A, Coilgun Battery B, Cargo Bay
Layer 8: Crew Quarters, Main Fuel Tank
Layer 9 (Tail): Main Engine Assembly
```

---

### Torpedo Cruiser

**Specifications:**
- Hull Mass: 1,000 tons | Total Wet Mass: 3,980 tons
- Length: 175m | Crew: 60
- Combat Acceleration: 1.5g
- Structural Integrity: 20

Same hull and drive as the Cruiser, but it carries no guns at all: the gun batteries
and part of their ammunition were traded for 4 torpedo launchers and extra armor mass
(1,467 vs 1,296 tons). It closes under its nose armor and delivers saturation salvos -
4 launchers with 12 rounds each fire 12 torpedoes per 30s decision cycle. On an attack
run (launched 1200 km out, closing at 5 km/s) five rounds kill a lone dreadnought;
launched from rest at 450 km it takes nine, and a few escorts stop most of those
(`src/llm/torpedo_facts.json`, "sizing").
This assumes loaded, ready tubes at the start: launches occur at 0, 12 and 24 seconds.

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 240.7 cm | 80.1% | 150 m² |
| Lateral | 41.3 cm | 23.4% | 698 m² |
| Tail | 48.2 cm | 26.4% | 150 m² |

**Weapons:**
- 4× Torpedo Launchers (12 rounds each, 48 total)
- 4× PD Laser Turrets

The armor profile matches the Cruiser, so the Cruiser rows in the combat tables below
apply to it as well.

---

### Battlecruiser

**Specifications:**
- Hull Mass: 1,200 tons | Total Wet Mass: 3,980 tons
- Length: 175m | Crew: 70
- Combat Acceleration: 1.5g
- Structural Integrity: 24

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 176.9 cm | 65.9% | 169 m² |
| Lateral | 30.3 cm | 17.8% | 789 m² |
| Tail | 35.4 cm | 20.1% | 169 m² |

**Weapons:**
- 1× Spinal Coiler Mk3 (450 rounds)
- 2× Coilgun Battery Mk3 (1,800 rounds each)
- 2× PD Laser Turrets

**Module Layout:** Same as Cruiser (10 layers)

---

### Battleship

**Specifications:**
- Hull Mass: 1,600 tons | Total Wet Mass: 5,969 tons
- Length: 200m | Crew: 80
- Combat Acceleration: 1.0g
- Structural Integrity: 40

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 262.1 cm | 84.3% | 205 m² |
| Lateral | 45.0 cm | 25.1% | 957 m² |
| Tail | 52.5 cm | 28.4% | 205 m² |

**Weapons:**
- 1× Spinal Coiler Mk3 (450 rounds)
- 3× Heavy Coilgun Battery Mk3 (1,800 rounds each)
- 1× Coilgun Battery Mk3 (1,800 rounds)
- 3× PD Laser Turrets

The raised dorsal turret fires over the forward turret. The two ventral batteries
sit on opposite sides of the keel beam, so all four batteries and the spinal
coiler can fire straight ahead.

**Module Layout (11 layers, nose to tail):**

```
Layer 0 (Nose): Spinal Coiler Mount
Layer 1: Forward Hull Section
Layer 2: Forward Magazine, Heavy Coilgun Battery A, Heavy Coilgun Battery B
Layer 3: Command Bridge [CRITICAL], Long Range Sensor Array, Fire Control Radar,
         Bridge Armored Bulkheads (Port/Starboard)
Layer 4: Central Hull Section
Layer 5: Main Fusion Reactor [CRITICAL], Reactor Armored Bulkheads (Port/Starboard)
Layer 6: Aft Hull Section
Layer 7: Heavy Coilgun Battery C, Point Defense Array, Main Magazine
Layer 8: Crew Quarters
Layer 9: Main Fuel Tank, Reserve Fuel Tank
Layer 10 (Tail): Main Engine Assembly
```

---

### Dreadnought

**Specifications:**
- Hull Mass: 2,400 tons | Total Wet Mass: 9,292 tons
- Length: 275m | Crew: 120
- Combat Acceleration: 0.75g, from seven engines (68.32 MN; every other hull has six, 58.56 MN)
- Delta-v: 300 km/s (every other hull 500), given up for armor
- Heat sink 373 GJ, radiators 910 MW (every other hull 320 GJ, 780 MW)
- Structural Integrity: 48

**Armor Sections:**

| Section | Thickness | Protection | Area |
|---------|-----------|------------|------|
| Nose | 350.0 cm | 87.7% | 269 m² |
| Lateral | 80.0 cm | 38.1% | 1,256 m² |
| Tail | 50.1 cm | 27.3% | 269 m² |

**Weapons:**
- 1× Spinal Coiler Mk3 (450 rounds)
- 5× Heavy Coilgun Battery Mk3 (1,800 rounds each)
- 1× Coilgun Battery Mk3 (1,800 rounds)
- 4× PD Laser Turrets

**Module Layout (12 layers, nose to tail):**

```
Layer 0 (Nose): Spinal Coiler Mount
Layer 1: Forward Hull Section
Layer 2: Magazine Forward, Heavy Coilgun Battery A, Heavy Coilgun Battery B
Layer 3: Command Bridge [CRITICAL], Long Range Sensor Array, Fire Control Radar,
         Combat Information Center, Bridge Armored Bulkheads (Port/Starboard)
Layer 4: Central Hull Section
Layer 5: Main Fusion Reactor [CRITICAL], Secondary Reactor,
         Reactor Armored Bulkheads (Port/Starboard)
Layer 6: Aft Hull Section
Layer 7: Main Magazine, Missile Magazine, Main Cargo Bay
Layer 8: Crew Quarters A, Crew Quarters B
Layer 9: Heavy Coilgun Battery C, Heavy Coilgun Battery D, Point Defense Array
Layer 10: Main Fuel Tank, Reserve Fuel Tanks (A/B)
Layer 11 (Tail): Main Engine Assembly, Maneuvering Thrusters
```

---

### Siege Dreadnought

The `dreadnought_siege` variant uses the Dreadnought's 275m hull, armor profile, seven
engines, crew of 120 and 12-layer internal layout. It replaces the spinal coiler with a
Heavy Siege Coiler Mk3 (16.08 GJ, 7.0 km/s, 1.5 shots per minute). Its total wet mass is
10,152 tons and combat acceleration is 0.686g. The remaining gun batteries and
four PD turrets match the Dreadnought; its defensive combat-table rows apply here too.

---

## Combat Tables

### Shots to Kill (Simulated)

Number of hits required to destroy each ship class, starting from full armor.
These game benchmarks repeat the same hit on one facing at fixed energy.
The full battle simulation also varies the impact geometry and the compartments
affected. Regenerate the tables with `uv run python scripts/calculate_shots_to_kill.py`.

Ships are destroyed when:
1. Main Reactor is destroyed (critical), OR
2. Command Bridge is destroyed (critical), OR
3. Hull integrity falls below 25%

#### vs Corvette (Armor: 212/36/42 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 38 | 11 | 10 |
| Heavy Siege Coiler Mk3 | 9 | 3 | 3 |
| Heavy Coilgun Battery Mk3 | 90 | 32 | 28 |
| Coilgun Battery Mk3 | 128 | 51 | 43 |
| Light Coilgun Battery Mk3 | 358 | 230 | 169 |
| Torpedo @ 9.0 km/s | 11 | 4 | 3 |
| Torpedo @ 14.0 km/s | 5 | 2 | 1 |
| Torpedo @ 26.0 km/s | 2 | 1 | 1 |

#### vs Frigate (Armor: 71/12/14 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 18 | 10 | 5 |
| Heavy Siege Coiler Mk3 | 4 | 3 | 2 |
| Heavy Coilgun Battery Mk3 | 49 | 31 | 15 |
| Coilgun Battery Mk3 | 76 | 51 | 24 |
| Light Coilgun Battery Mk3 | 297 | 273 | 113 |
| Torpedo @ 9.0 km/s | 5 | 4 | 2 |
| Torpedo @ 14.0 km/s | 3 | 2 | 1 |
| Torpedo @ 26.0 km/s | 1 | 1 | 1 |

#### vs Destroyer (Armor: 151/26/30 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 32 | 10 | 8 |
| Heavy Siege Coiler Mk3 | 8 | 3 | 3 |
| Heavy Coilgun Battery Mk3 | 81 | 32 | 23 |
| Coilgun Battery Mk3 | 120 | 51 | 36 |
| Light Coilgun Battery Mk3 | 402 | 251 | 151 |
| Torpedo @ 9.0 km/s | 9 | 4 | 3 |
| Torpedo @ 14.0 km/s | 4 | 2 | 1 |
| Torpedo @ 26.0 km/s | 1 | 1 | 1 |

#### vs Cruiser (Armor: 241/41/48 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 44 | 15 | 11 |
| Heavy Siege Coiler Mk3 | 11 | 4 | 3 |
| Heavy Coilgun Battery Mk3 | 106 | 45 | 31 |
| Coilgun Battery Mk3 | 151 | 72 | 48 |
| Light Coilgun Battery Mk3 | 451 | 337 | 184 |
| Torpedo @ 9.0 km/s | 13 | 5 | 4 |
| Torpedo @ 14.0 km/s | 6 | 2 | 2 |
| Torpedo @ 26.0 km/s | 2 | 1 | 1 |

#### vs Torpedo Cruiser (Armor: 241/41/48 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 45 | 16 | 11 |
| Heavy Siege Coiler Mk3 | 11 | 4 | 3 |
| Heavy Coilgun Battery Mk3 | 110 | 47 | 31 |
| Coilgun Battery Mk3 | 157 | 75 | 48 |
| Light Coilgun Battery Mk3 | 488 | 355 | 184 |
| Torpedo @ 9.0 km/s | 13 | 5 | 4 |
| Torpedo @ 14.0 km/s | 6 | 2 | 2 |
| Torpedo @ 26.0 km/s | 2 | 1 | 1 |

#### vs Battlecruiser (Armor: 177/30/35 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 36 | 13 | 9 |
| Heavy Siege Coiler Mk3 | 9 | 4 | 3 |
| Heavy Coilgun Battery Mk3 | 89 | 40 | 26 |
| Coilgun Battery Mk3 | 130 | 65 | 40 |
| Light Coilgun Battery Mk3 | 420 | 318 | 164 |
| Torpedo @ 9.0 km/s | 10 | 5 | 3 |
| Torpedo @ 14.0 km/s | 5 | 2 | 1 |
| Torpedo @ 26.0 km/s | 1 | 1 | 1 |

#### vs Battleship (Armor: 262/45/52 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 49 | 18 | 12 |
| Heavy Siege Coiler Mk3 | 12 | 4 | 3 |
| Heavy Coilgun Battery Mk3 | 118 | 53 | 33 |
| Coilgun Battery Mk3 | 168 | 85 | 51 |
| Light Coilgun Battery Mk3 | >500 | 404 | 192 |
| Torpedo @ 9.0 km/s | 14 | 6 | 4 |
| Torpedo @ 14.0 km/s | 6 | 3 | 2 |
| Torpedo @ 26.0 km/s | 2 | 1 | 1 |

#### vs Dreadnought (Armor: 350/80/50 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 60 | 23 | 13 |
| Heavy Siege Coiler Mk3 | 15 | 5 | 3 |
| Heavy Coilgun Battery Mk3 | 139 | 65 | 34 |
| Coilgun Battery Mk3 | 194 | 102 | 53 |
| Light Coilgun Battery Mk3 | >500 | 430 | 210 |
| Torpedo @ 9.0 km/s | 18 | 7 | 4 |
| Torpedo @ 14.0 km/s | 8 | 3 | 2 |
| Torpedo @ 26.0 km/s | 3 | 1 | 1 |

#### vs Siege Dreadnought (Armor: 350/80/50 cm)

| Weapon | Nose | Lateral | Tail |
|--------|------|---------|------|
| Spinal Coiler Mk3 | 60 | 23 | 13 |
| Heavy Siege Coiler Mk3 | 15 | 5 | 3 |
| Heavy Coilgun Battery Mk3 | 139 | 65 | 34 |
| Coilgun Battery Mk3 | 194 | 102 | 53 |
| Light Coilgun Battery Mk3 | >500 | 430 | 210 |
| Torpedo @ 9.0 km/s | 18 | 7 | 4 |
| Torpedo @ 14.0 km/s | 8 | 3 | 2 |
| Torpedo @ 26.0 km/s | 3 | 1 | 1 |

### Summary: Shots to Kill by Ship Class

Using Spinal Coiler Mk3 (4.29 GJ per shot):

| Ship | Armor (N/L/T cm) | Nose | Lateral | Tail |
|------|-----------------|------|---------|------|
| Corvette | 212/36/42 | 38 | 11 | 10 |
| Frigate | 71/12/14 | 18 | 10 | 5 |
| Destroyer | 151/26/30 | 32 | 10 | 8 |
| Cruiser | 241/41/48 | 44 | 15 | 11 |
| Torpedo Cruiser | 241/41/48 | 45 | 16 | 11 |
| Battlecruiser | 177/30/35 | 36 | 13 | 9 |
| Battleship | 262/45/52 | 49 | 18 | 12 |
| Dreadnought | 350/80/50 | 60 | 23 | 13 |
| Siege Dreadnought | 350/80/50 | 60 | 23 | 13 |

**Torpedoes vs guns:** impact energy scales with the SQUARE of impact speed. Trident
guidance holds closure at a floor of ~12 km/s, so a round launched from rest lands
~22 GJ (about five spinal rounds), one launched 800 km or more out while closing at
5 km/s ~40 GJ, and a head-on launch at 26 km/s closure ~93 GJ - roughly 20 spinal
rounds in one hit. Once the torpedo's No-Escape-Zone test says a
3g-limited target can no longer escape, it commits and can only be blinded or tanked. A
launch at an evading ship that opens range at 3 km/s or more is wasted: it outruns the round.
Torpedo boats live or die by the geometry of the run.

**Damage Path Notes:**
- **Nose hits**: Spinal weapon → Forward hull → Bridge [CRITICAL] → Reactor [CRITICAL]
- **Lateral hits**: Only affect middle ~50% of ship (cannot reach nose/tail extremes), armored bulkheads protect criticals
- **Tail hits**: Engine → Fuel → Aft hull → Reactor [CRITICAL]

---

## Tactical Recommendations

### Best Approach Angles

1. **Nose-first attack run** - Enemy must present nose (strongest) armor
2. **Tail chase** - Target thinnest armor, but hard to maintain angle
3. **Lateral passes** - Highest hit probability (70%), thinnest armor

### Weapon Selection

| Scenario | Best Weapon |
|----------|-------------|
| Opening long-range salvos | Spinal Coiler (900 km range) |
| Sustained broadside fire | Heavy Coilgun Battery |
| Finishing damaged ships | Coilgun Battery (conserve heavy ammo) |
| Light ships/corvettes | Light Coilgun or Torpedo |

### Key Vulnerabilities

- **Frigates** are extremely fragile - any weapon penetrates in 1-5 hits
- **Lateral armor** is thin on all ships - broadside attacks are devastating
- **Corvettes** have heavy nose armor but paper-thin sides
- **Dreadnoughts** carry the thickest sides (80 cm), still less than a quarter of their nose (350 cm), and turn slowest

---

*Data extracted from Terra Invicta game mechanics. Calculations assume perpendicular impacts; impact areas mirror the simulation engine (0.1-0.3 m² for gun rounds by mass, 0.1 m² for torpedo penetrators).*

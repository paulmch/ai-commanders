# Torpedo balance

**Retuned 23 December 2026. The match that raised the question (13 December
2026) is kept below as the baseline.**

## What changed

A torpedo cruiser no longer wins by cruising. It has to attack.

`scripts/torpedo_attack_run.py --seeds 8`: one torpedo cruiser (48 rounds)
against five unescorted dreadnoughts that hold their nose on it with their guns
cold. Dreadnoughts killed, mean of 8 seeds, dreadnoughts coasting / dodging:

| Approach | Closing speed at launch | 13 December | 23 December | Now |
|---|---:|---:|---:|---:|
| Cruise, fire from 2000 km | 3.7 km/s | 4.0 / 4.0 | 0.4 / 0.2 | **0.4 / 0.0** |
| Cruise, fire from 1200 km | 3.7 km/s | 5.0 / 5.0 | 0.4 / 0.4 | **0.0 / 0.1** |
| Attack run, fire from 1200 km | 7.0 km/s | 5.0 / 3.0 | 2.4 / 2.4 | **2.5 / 2.4** |

The last column has the thicker dreadnoughts of 25 December (nose 350 cm, sides 80 cm):
they shrug off a salvo fired while cruising, and an attack run still kills two or three.

The round is as fast as it was: 14 km/s of delta-v, impacts at about 17 km/s when
cruising and 19 km/s on an attack run. Lasers do more to it instead, because it is
now an object made of something.

## The torpedo as an object

`src/torpedo_body.py`. 9.1 m long, 1.2 m across, 3,600 kg:

| Part | Metres from the tail | Made of |
|---|---:|---|
| Engine bay | 0 - 2.2 | 2 mm bare titanium |
| Aft tank | 2.2 - 4.0 | 1.5 mm white ceramic tile on a 3 mm aluminium-lithium wall |
| Forward tank (empties first) | 4.35 - 6.25 | the same |
| Guidance bay, 250 kg tungsten rod on the axis | 6.25 - 9.1 | silver mirror on 1 mm titanium, pointed |

Each lit spot has its own temperature and its own thickness left. The mirror throws
back 88% of the light until it blisters off at 950 K; then the bare metal takes in half
of it, melts and is blown away. Heat leaks inward and glows off all the while.

- **Hit in front.** The beam burns through and the guidance is gone, or the bay gets too hot
  before that. Motor and thrusters stay at their last setting, or the dying electronics open
  them at random, and the round flies on as a free body: it curves, tumbles, or both.
- **Hit in the back.** A soft or open tank wall bursts or leaks. A leak pushes the round and
  turns it, and motor and thrusters fade with the pressure until they stop. A beam that keeps
  shining into a hole, also through the wrecked nose, sets the fuel off.
- **Too much spin.** Above 4 turns a second it breaks at the joint between the tanks. The
  front half with the rod flies on and can still hit.
- **Rounds touch.** At more than 20 m/s both are wrecked, slower they bump. An exploding round
  throws fragments at its neighbours. Tubes fire and rounds light their motors at least 1 s
  apart, which keeps a salvo about 10 km apart in flight. Before, three of four lit in the same
  second and flew 30-150 m apart.

`scripts/torpedo_laser_lab.py` prints what one round takes. Blinding it needs 63 MJ per m2
of beam from ahead and 28 from the side. Range at which a round at 12 km/s goes blind:

| Turrets | 1 | 2 | 4 | 8 |
|---|---:|---:|---:|---:|
| flying straight at them | 28 km | 52 km | 76 km | 88 km |
| passing 70 km to the side | 72 km | 81 km | 87 km | 95 km |

Turrets give every live round what it takes to stop it, then fire on blind ones until their
course misses every friendly ship, and only then double up on live rounds.

What the material numbers rest on: density, heat capacity and melting point of the metals agree
with published values within about 10%. How much of the beam bare titanium, the tile and a used
mirror take in is an estimate. Constants marked "(balance)" were chosen for the table at the top.

Not modelled: roll (a turret keeps hitting the same side), fragments against ships, and a round
flying through the exhaust of the one ahead.

Replays recorded before this change have none of it in them and play as they did.

Prices followed: torpedo cruiser 121 -> 78 points, corvette 27 -> 20
([draft rules](draft_mode.md#2026-12-23-a-torpedo-made-of-something-0105---0055)).

RCS translation cannot dodge a blinded round: a dreadnought moves about 7 mm in
the 3 s it has. Turning the drive on (EVADE) can.

## A strike group out of the approach

An LLM admiral picks the ships of its second group in turn 1 of the orbital approach and may
send it ahead at full burn (4.4 km/s more per turn for a torpedo cruiser, 8.8 for a corvette).
The battle opens 75 s before the first pair passes. That number is the balance of the whole
idea. Points killed, guns on, targets dodging, mean of 3 or 4 seeds (measured on 24 December, with
the dreadnoughts and prices of that day; a dreadnought was 55 points and had thinner armour):

| Strike group | Enemy | 75 s | 110 s | 150 s |
|---|---|---:|---:|---:|
| 4 corvettes (80 pt), 17-18 km/s | 2 dreadnoughts, 2 frigates (124 pt) | 110 | 124 | 124 |
| | 2 dreadnoughts, 6 frigates (152 pt) | 92 | 124 | 124 |
| | 2 battleships, 8 frigates (142 pt) | 57 | 86 | 100 |
| 1 torpedo cruiser (78 pt), 14 km/s | 2 dreadnoughts, 2 frigates | 5 | 124 | 124 |
| | 2 dreadnoughts, 6 frigates | 0 | 32 | 39 |
| | 2 battleships, 8 frigates | 0 | 28 | 50 |

At 7 km/s and 75 s neither group killed anything. A cruiser that already has 7 km/s and is given
190 s fires nearly all its rounds, turns away and kills 68-165 points of three small fleets, usually
without being lost. Against five unescorted dreadnoughts, 19 km/s and 150 s killed all five, 75 s
about two. So a longer lead for the first pair would bring the old imbalance back, while
ships further behind do get that time: a fast group that opens the battle early buys it for them.
Escorts and distance are the answer; the enemies here held their course and only dodged.

Commanders are told the rules and that lobbing from far out while drifting does not work, not
these numbers and not how to fly a strike.

## What is still open

- Eight gun hulls that stay together blind nearly every round a rule-based torpedo
  fleet launches from a standoff. In the 150-point tournament of 25 December
  (`docs/draft_mode.md`) a torpedo fleet scores 33%, a fleet of corvettes 19%.
- At 300 points it turns round: two torpedo cruisers with six corvettes score 65% and destroy
  far more than they lose against every gun fleet except one with four dreadnoughts. It was the
  same with the hulls and prices of 24 December.
- All numbers here are scripted or rule-based, not flown by LLM commanders.
- Report ship survival, relay presence and match wins separately. In the replay
  below a ship could survive and still earn no points.

## What happened at Relay Alpha-7

In the 300-point Opus versus Sol match, OCS Marlin destroyed four of the
five Colossus dreadnoughts. The replay shows sustained point
defense activity, yet the game still recorded 29 impacts from 48 launches.
Eleven of those impacts carried the game's *blinded* status.

The follow-up experiment kept the recorded approach and split off six ships
at T+270. At the prices of that match five Colossi cost 275 draft points together, Marlin 121. We
replayed the same Marlin orders against 11 movement choices, each with the
same 24 seeds. All 264 runs matched the original launch times and targets.

**Marlin won all 264 relay contests.** At most one dreadnought was active
when scoring opened at T+720. Even two Colossi present for the entire scoring
window would earn 19,800 point-seconds against Marlin's 21,780.

| Movement choice | Mean applied throttle | Runs with a survivor at T+720 | Mean Alpha point-seconds |
|---|---:|---:|---:|
| Opus orders adapted to six ships | 2.0% | 24/24 | 9,900 |
| PADLOCK | 0.1% | 24/24 | 9,900 |
| EVADE with automatic throttle | 7.5% | 11/24 | 4,538 |
| EVADE with continuous thrust | 99.992% | 13/24 | 0 |
| Wide turns with automatic throttle | 13.5% | 0/24 | 0 |
| Wide turns with continuous thrust | 100% | 0/24 | 0 |

These are repeated runs of one opening. They show a lopsided matchup, but
they cannot isolate the contribution of point defense, ship pricing, or
relay scoring. The six-ship experiment also gives neither side a fresh
admiral decision after the split.

## Reproduce the baseline

Check out `0dad73f` first (hit resolution changed on 19 December, the torpedo on
23 December). The recorded match was flown on that engine; on
later ones the script stops because the replay no longer matches the recording.

The [offline inputs](../data/experiments/relay_movement/) include the fleet
configuration, issued game commands, reference events and opening frames.
They exclude provider requests, raw model responses and local run logs.
No API keys are needed.

From the repository root, run the following commands.

```sh
uv sync --locked --all-extras
uv run python scripts/replay_relay_movement.py --seeds 24
cd visualizer
npm ci
npm run dev
```

Open the generated comparison and 3D replays at
`http://localhost:5173/recordings/relay-experiment/index.html` on your machine.
The table covers every seed. The 3D links show the original seed, `20261212`.

The 14-ship control matched the timing of all 48 launches, 29 impacts and
four losses. Late movement differed slightly. Alpha scored 12,728 offline
versus 12,559 live, while Beta scored 54,000 in both. The table uses only
the six-ship trials.

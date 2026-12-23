# Torpedo balance

**Retuned 23 December 2026. The match that raised the question (13 December
2026) is kept below as the baseline.**

## What changed

A torpedo cruiser no longer wins by cruising. It has to attack.

`scripts/torpedo_attack_run.py --seeds 8`: one torpedo cruiser (48 rounds)
against five unescorted dreadnoughts that hold their nose on it with their guns
cold. Dreadnoughts killed, mean of 8 seeds, dreadnoughts coasting / dodging:

| Approach | Closing speed at launch | Before | Now |
|---|---:|---:|---:|
| Cruise, fire from 2000 km | 3.7 km/s | 4.0 / 4.0 | **0.6 / 0.4** |
| Cruise, fire from 1200 km | 3.7 km/s | 5.0 / 5.0 | **0.0 / 0.0** |
| Attack run, fire from 1200 km | 7.0 km/s | 5.0 / 3.0 | **2.0 / 1.8** |

The round is as fast as it was: 14 km/s of delta-v, impacts at about 17 km/s when
cruising and 19 km/s on an attack run. Lasers do more to it instead.

- **Easier to blind.** 25 MJ of beam instead of 50, so two turrets that bear blind
  a normal launch (was three). At 40 MJ, cruising still killed four of the five;
  at 30 MJ, two or three.
- **A blinded round goes wild.** Its electronics fail in a random direction at a
  random 0-60 m/s (was a fixed 11 m/s), and the fuel that takes is gone.
- **Lasers stay on it until it misses.** Turrets first give every live round what
  it takes to stop it, then fire on blinded ones until their straight course misses
  every friendly ship, and only then double up on live rounds. A round with a dry
  tank is left alone once it is sure to miss. Giving blinded and live rounds the
  same priority was worse: 1.6 dreadnoughts lost to the 2000 km cruise, not 0.6.
- **Lasers push.** A beam from the side heats the tank; once it melts through,
  5-35% of the fuel left escapes toward the laser and throws the round the other
  way, typically by ~80 m/s. Recoil from ablated casing stays as it was.
- **The attack run pays.** The last burn no longer waits for a perfect course, so a
  round fired at close range or high speed spends its tank before it hits. With the
  old rule an attack run hit at 14.4 km/s, slower than a cruise.
- **Price.** Torpedo cruiser 121 -> 91 points, corvette 27 -> 22
  ([draft rules](draft_mode.md#2026-12-23-lasers-that-finish-a-torpedo-0105---007)).
- **The replay shows it.** A blinded round's motor sputters against the direction it
  is thrown, and a breached tank blows a jet of fuel out of its side
  (`visualizer/src/render/TorpedoFaults.js`). Replays recorded before this change
  lack the direction and keep the old effect.

RCS translation cannot dodge a blinded round: a dreadnought moves about 7 mm in
the 3 s it has. Turning the drive on (EVADE) can.

## What is still open

- Eight gun hulls that stay together blind nearly every round a rule-based torpedo
  fleet launches from a standoff. In the 150-point tournament the escort and
  gunline fleets win 96% and 85%.
- Launch range still costs an attacker nothing but time.
- Commanders have not flown this yet. All numbers here are scripted or rule-based.
- Report ship survival, relay presence and match wins separately. In the replay
  below a ship could survive and still earn no points.

## What happened at Relay Alpha-7

In the 300-point Opus versus Sol match, OCS Marlin destroyed four of the
five Colossus dreadnoughts. The replay shows sustained point
defense activity, yet the game still recorded 29 impacts from 48 launches.
Eleven of those impacts carried the game's *blinded* status.

The follow-up experiment kept the recorded approach and split off six ships
at T+270. Five Colossi cost 275 draft points together. Marlin cost 121. We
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

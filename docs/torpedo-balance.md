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
| Cruise, fire from 2000 km | 3.7 km/s | 4.0 / 4.0 | **0.6 / 0.5** |
| Cruise, fire from 1200 km | 3.7 km/s | 5.0 / 5.0 | **0.9 / 0.8** |
| Attack run, fire from 1200 km | 7.0 km/s | 5.0 / 3.0 | **3.6 / 3.1** |

Why cruising was enough: the round brought its own speed. It landed 22 GJ
launched from rest and 24 GJ launched while closing at 12 km/s, so an attack run
bought nothing. The same launches now land 10 and 31 GJ.

- **Slower round.** 10 km/s of delta-v (was 14), and guidance holds 8.5 km/s of
  closure (was 12). Cruising impacts fell from 17 to 12.9 km/s.
- **Easier to blind.** 40 MJ of beam instead of 50, so two turrets that bear blind
  a round launched from rest (was three).
- **A blinded round goes wild.** Its electronics fail in a random direction at a
  random 0-60 m/s (was a fixed 11 m/s), and the fuel that takes is gone.
- **Lasers push.** A beam from the side heats the tank; once it melts through,
  5-35% of the fuel left escapes toward the laser and throws the round the other
  way, typically by ~80 m/s. Recoil from ablated casing stays as it was.
- **The attack run pays.** The last burn no longer waits for a perfect course, so a
  round fired at close range or high speed spends its tank before it hits.
- **Price.** Torpedo cruiser 121 -> 91 points, corvette 27 -> 22
  ([draft rules](draft_mode.md#2026-12-23-a-slower-torpedo-0105---014)).

RCS translation cannot dodge a blinded round: a dreadnought moves about 7 mm in
the 3 s it has. Turning the drive on (EVADE) can.

## What is still open

- Corvettes without gun hulls score 2% in the 150-point tournament (71% before).
  The rule-based captains launch from a standoff, which is now the weakest way to
  use a torpedo. Captains that close first would show what the hull is worth.
- Launch range still costs an attacker nothing but time.
- At 200 points the rule-based torpedo fleet still wins 88% (81% before).
- Commanders have not flown this yet. All numbers here are scripted or rule-based.
- Report ship survival, relay presence and match wins separately. In the replay
  below a ship could survive and still earn no points.
- Check whether the replay makes the difference between *blinded*, *missed* and
  *destroyed* clear to a player. The event log now says how hard a blinded round
  veers off and when a tank is breached; the 3D view does not show either.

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

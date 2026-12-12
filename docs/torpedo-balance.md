# Torpedo balance needs another rewrite

**Open design work · 13 December 2026**

Revisit torpedo balance in the next gameplay pass. The current build preserves
the match that raised the question so future changes can be compared against
a repeatable baseline.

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

## What the next review should establish

- Define what a fair result looks like at equal draft budgets. Compare
  several fleet compositions, starting positions and objectives.
- Report ship survival, relay presence and match wins separately. In this
  replay a ship could survive and still earn no points.
- Check whether the replay makes the difference between *blinded*, *missed*
  and *destroyed* clear to a player.
- Publish before-and-after results with matched seeds. Keep this encounter
  as one regression case alongside the wider sample.

## Reproduce the baseline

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

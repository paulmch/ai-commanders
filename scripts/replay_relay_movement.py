#!/usr/bin/env python3
"""Offline movement comparison for the recorded Opus/Sol relay match.

Replay the game's input log, including the orbital approach, with no model calls.
Run .venv/bin/python scripts/replay_relay_movement.py from the repo root.
The default fixture contains the fleet config, replay inputs, reference events
and starting frames. A full battle archive is also accepted via --folder.
The output includes a report, trial data and one viewer replay per movement
choice for the original seed. Serve through the existing visualizer.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import copy
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.firecontrol import WeaponsCommand, WeaponsOrder
from src.llm.battle_runner import BattleConfig, LLMBattleRunner, load_fleet_data
from src.llm.captain import LLMCaptainConfig
from src.llm.fleet_config import BattleFleetConfig
from src.llm.orbital_approach import (
    ApproachConfig, ApproachTurnPlan, OrbitalObjective, TaskGroupOrder, default_task_groups, run_orbital_approach,
)
from src.recording_io import load_recording, dump_recording
from src.sim_types import Maneuver, ManeuverType

SOURCE = ROOT / 'data/experiments/relay_movement'
DREADS = tuple(f'alpha_{i}' for i in range(1, 6))
CAST = (*DREADS, 'beta_1')
START = 270
RETURN = 720
END = 900
CASES = ('recorded', 'padlock', 'dodge', 'evade', 'evade_continuous', 'shallow',
         'weave', 'weave_continuous', 'forward', 'side', 'relay')


# The match was flown when port and starboard were the wrong way round.
FLIP = {'port': 'starboard', 'starboard': 'port'}


def as_flown(label):
    head, _, side = label.rpartition('_')
    return '_'.join(filter(None, [head, FLIP.get(side, side)]))


class RecordedApproach:
    def __init__(self, side, turns):
        self.side = side
        self.turns = turns

    partition_groups = staticmethod(default_task_groups)

    def decide_turn(self, brief):
        turn = self.turns[brief['turn'] - 1]
        orders = [
            TaskGroupOrder(
                group_id=row['group_id'], accel_g=row['requested_g'],
                direction=as_flown(row['direction_label']), burn_s=row['burn_s'],
                radiator_mode=row['radiator_mode'], switch_at_s=row['switch_at_s'],
                switch_to=row['switch_to'],
            )
            for row in turn[self.side + '_orders'].values()
        ]
        return ApproachTurnPlan(brief['turn'], orders, turn[self.side + '_notes'])


def decode_command(raw):
    """Round-trip the engine's serialized input types. Only replay trusted game data."""
    cmd = copy.deepcopy(raw)
    if 'maneuver_type' in cmd:
        cmd['maneuver_type'] = ManeuverType[cmd['maneuver_type']]
        return Maneuver(**cmd)
    if cmd.get('type') == 'weapons_orders':
        for order in cmd['orders']:
            order['command'] = WeaponsCommand[order['command']]
        cmd['orders'] = [WeaponsOrder(**o) for o in cmd['orders']]
    return cmd


@lru_cache(maxsize=1)
def read_match(folder):
    archive, = folder.glob('battle_*.json.gz')
    data = load_recording(archive)
    fc = BattleFleetConfig.from_json(str(folder / 'fleet_config.json'))
    roster = {ship['ship_id']: ship['ship_type'] for side in ('alpha_fleet', 'beta_fleet')
              for ship in data[side]['ships']}
    if (len(roster) != 14 or any(roster.get(sid) != 'dreadnought' for sid in DREADS)
            or roster.get('beta_1') != 'cruiser_torpedo' or fc.seed != data['provenance']['seed']
            or data['duration_s'] != END or data['provenance']['decision_interval_s'] != 30):
        raise ValueError('Expected the 14-ship Opus/Sol relay match and its matching fleet config')
    launches = signature(data['events'], 'torpedo_launched')
    if len(launches) != 48 or launches[0][0] != START or any(sid != 'beta_1' for _, sid, _ in launches):
        raise ValueError('Unexpected recorded launch schedule')
    inputs = defaultdict(list)
    for event in data['events']:
        if event['event_type'] == 'command_status' and event['data']['status'] == 'issued':
            inputs[event['timestamp']].append((event['ship_id'], event['data']['command']))
    return data, fc, inputs


def setup(data, fc, seed):
    fc = copy.deepcopy(fc)
    fc.seed = seed
    for side in [fc.alpha_fleet, fc.beta_fleet]:
        side.admiral = None
        for ship in side.ships:
            ship.model = 'heuristic'
    cfg = dict(data['provenance']['config']['approach_config'])
    # The rules of the day: any speed scored inside the zone.
    cfg['objective'] = OrbitalObjective(**{'hold_speed_kps': None, **cfg['objective']})
    approach = ApproachConfig(**cfg)
    turns = data['provenance']['approach_phase']['turns']
    assets = load_fleet_data()
    entry = run_orbital_approach(fc.alpha_fleet, fc.beta_fleet, assets, approach,
                                 RecordedApproach('alpha', turns), RecordedApproach('beta', turns))
    bc = BattleConfig.from_fleet_config(fc, enable_approach=True, approach_config=approach,
                                        verbose=False, record_predictions=False, use_notebooks=False)
    stub = LLMCaptainConfig('Offline', 'Offline', model='heuristic')
    runner = LLMBattleRunner(bc, stub, stub, client=None, fleet_config=fc)
    with patch('src.llm.orbital_approach.run_orbital_approach', return_value=entry):
        runner.setup_fleet_battle(assets)
    return runner


def errors(sim, ref):
    return [max(abs(a - b) for sid in CAST for a, b in zip(
        getattr(sim.ships[sid], attr).to_tuple(), ref['ships'][sid][key]))
        for attr, key in [('position', 'pos'), ('velocity', 'vel')]]


def warmup(data, fc, inputs, seed):
    runner = setup(data, fc, seed)
    sim = runner.simulation
    if max(errors(sim, data['sim_trace'][0])) > 0.050001:
        raise ValueError('Orbital handoff differs from the original match')
    for t in range(START):
        for sid, raw in inputs.get(t, ()):
            sim.inject_command(sid, decode_command(raw))
        sim.step()
    if max(errors(sim, data['sim_trace'][START])) > 0.050001:
        raise ValueError(f'Start state mismatch for seed {seed}')
    return runner


def helm(case, t, previous):
    """High-level movement controls only. Use the same game clock in every run."""
    args = dict(start_time=t, duration=30, throttle=1.0)
    if t >= RETURN or case == 'relay':
        return Maneuver(ManeuverType.HEADING, **args, heading_point_km=dict(x=0.0, y=0.0, z=0.0))
    if case.endswith('_continuous'):
        args['burn_mode'] = 'continuous'
        case = case.removesuffix('_continuous')
    if case == 'recorded':
        # Continue the last checkpoint order if this hull outlives its recording.
        # The only ship left to follow in this smaller cast is Marlin.
        cmd = decode_command(previous)
        cmd.start_time = t
        if cmd.maneuver_type == ManeuverType.PADLOCK:
            cmd.target_id = 'beta_1'
        return cmd
    if case in ('padlock', 'dodge'):
        return Maneuver(ManeuverType.PADLOCK, **args, target_id='beta_1',
                        evade='dodge' if case == 'dodge' else None)
    if case == 'evade':
        return Maneuver(ManeuverType.EVASIVE, **args)
    sign = (-1) ** ((t - START) // 60)
    angle = math.radians(10)
    directions = {'side': (0, 1, 0), 'forward': (1, 0, 0), 'weave': (0, sign, 0),
                  'shallow': (math.cos(angle), sign * math.sin(angle), 0)}
    return Maneuver(ManeuverType.HEADING, **args,
                    heading_direction=dict(zip(('x', 'y', 'z'), directions[case])))


def still_in(ship):
    return not (ship.is_destroyed or ship.is_dying or ship.is_surrendered)


def signature(events, event_type):
    return [(e['timestamp'], e['ship_id'], e['data'].get('target_id'))
            for e in events if e['event_type'] == event_type]


def replay_inputs(sim, inputs, t, case, last):
    for sid, raw in inputs.get(t, ()):
        if case is None:
            sim.inject_command(sid, decode_command(raw))
            continue
        if sid not in CAST or not still_in(sim.ships[sid]):
            continue
        if sid in DREADS and 'maneuver_type' in raw:
            last[sid] = raw
            continue
        # Skip orders addressed to absent ships.
        if raw.get('target_id') and raw['target_id'] not in CAST:
            continue
        sim.inject_command(sid, decode_command(raw))
    if case and t % 30 == 0:
        for sid in DREADS:
            if case == 'recorded' and t < RETURN and sid not in last:
                continue  # Keep the pre-fork helm until a recorded order arrives.
            if still_in(sim.ships[sid]):
                sim.inject_command(sid, helm(case, t, last.get(sid)))


def game(folder, seed, case, replay_path=None):
    data, fc, inputs = read_match(folder)
    runner = warmup(data, fc, inputs, seed)
    sim = runner.simulation
    if case is not None:
        for sid in set(sim.ships).difference(CAST):
            sim.remove_ship(sid)
    initial = {sid: [list(sim.ships[sid].position.to_tuple()), list(sim.ships[sid].velocity.to_tuple())]
               for sid in CAST}
    last = {}
    recorder = runner.recorder
    if replay_path:
        recorder.events.clear()
        runner._record_sim_frame()
    modes = Counter()
    throttle_sum = 0.0
    survivors = []
    at_return = None
    hp_at_return = None
    for t in range(START, END):
        replay_inputs(sim, inputs, t, case, last)
        sim.step()
        runner.objective_tracker.update(runner.approach_result.handoff_time_s + t + 1, 1.0,
                                        sim.ships.values())
        if replay_path:
            runner._record_sim_frame()
        if t < RETURN:
            for sid in DREADS:
                ship = sim.ships[sid]
                if still_in(ship):
                    modes[ship.execution_mode] += 1
                    throttle_sum += ship.applied_throttle
        if (t + 1) % 30 == 0:
            survivors.append(sum(still_in(sim.ships[sid]) for sid in DREADS))
        if t + 1 == RETURN:
            survivors_now = [sim.ships[sid] for sid in DREADS if still_in(sim.ships[sid])]
            at_return = len(survivors_now)
            hp_at_return = sum(ship.hull_integrity for ship in survivors_now)

    events = [e.to_dict() for e in recorder.events]
    launches = signature(events, 'torpedo_launched')
    checks = {kind: signature(data['events'], kind) == signature(events, kind)
              for kind in ('torpedo_launched', 'torpedo_impact', 'ship_destroyed')}
    if len(launches) != 48 or not checks['torpedo_launched'] or (case is None and not all(checks.values())):
        raise ValueError(f'{seed} {case} unmatched playback: {len(launches)} launches, {checks}')
    scores = runner.objective_tracker
    if scores.scoring_elapsed_s != 180:
        raise ValueError('Incomplete relay window')
    losses = [dict(t=e['timestamp'], ship=e['ship_id'], reason=e['data'].get('cause'),
                   by=e['data'].get('killer_id')) for e in events if e['event_type'] == 'ship_destroyed']
    row = dict(hp720=hp_at_return, losses=losses, survivors=survivors,
               seed=seed, case=case, launches=len(launches), checks=checks,
               hits=len(signature(events, 'torpedo_impact')), alive720=at_return,
               alive=sum(still_in(sim.ships[sid]) for sid in DREADS),
               alpha=scores.alpha_point_seconds, beta=scores.beta_point_seconds,
               mean_throttle=throttle_sum / sum(modes.values()), modes=dict(modes),
               marlin=still_in(sim.ships['beta_1']), initial=initial)
    if replay_path:
        save_game(runner, data, events, row, replay_path)
    return row


def save_game(runner, source, events, row, path):
    """Viewer recording of an offline fork. Exclude absent players and all LLM context."""
    rec = runner.recorder.recording
    game_result = runner.objective_tracker.to_dict()
    record = rec.to_dict()
    for side in ['alpha', 'beta']:
        group = record[side + '_fleet']
        group['ships'] = [s for s in group['ships'] if s['ship_id'] in CAST]
        record[side + '_model'] = 'offline'
    record.update(battle_name=f"Relay experiment / {row['case']}", duration_s=END, events=events,
                  winner=game_result['relay_winner'], result_reason=game_result['relay_reason'],
                  alpha_ships_remaining=row['alive'], beta_ships_remaining=int(row['marlin']),
                  total_checkpoints=(END - START) // 30, first_checkpoint_s=START)
    # Show the original six flight paths up to the fork, keeping the recorded clock.
    frames = [{**frame, 'ships': {s: frame['ships'][s] for s in CAST}}
              for frame in source['sim_trace'][:START]]
    record['sim_trace'] = frames + record['sim_trace']
    phase = copy.deepcopy(source['provenance']['approach_phase'])
    tracks = set()
    for side in ('alpha', 'beta'):
        groups = {name: [sid for sid in ids if sid in CAST]
                  for name, ids in phase[side + '_groups'].items()}
        phase[side + '_groups'] = {name: ids for name, ids in groups.items() if ids}
        tracks.update(f'{side}:{name}' for name, ids in groups.items() if ids)
        for turn in phase['turns']:
            turn[side + '_notes'] = ''
            turn[side + '_orders'] = {name: order for name, order in turn[side + '_orders'].items()
                                       if groups.get(name)}
    phase['handoff_ships'] = {s: phase['handoff_ships'][s] for s in CAST}
    phase['group_tracks'] = {k: v for k, v in phase['group_tracks'].items() if k in tracks}
    record['provenance'] = {
        'seed': row['seed'], 'objective_result': game_result,
        'approach_phase': phase,
        'source_sha256': rec.provenance['source_sha256'],
        'experiment': dict(source_battle_id=source['provenance']['battle_id'], fork_s=START,
                           return_s=RETURN, movement=row['case'], offline=True),
    }
    dump_recording(record, path)


def run_one(args):
    with open(os.devnull, 'w') as quiet, redirect_stdout(quiet):
        return game(*args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', type=Path, default=SOURCE)
    parser.add_argument('--out', type=Path, default=ROOT / 'visualizer/public/recordings/relay-experiment')
    parser.add_argument('--jobs', type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument('--seeds', type=int, default=24)
    args = parser.parse_args()
    if args.jobs < 1 or args.seeds < 1:
        parser.error('Jobs and seeds must be positive')
    args.out.mkdir(exist_ok=True, parents=True)
    data, fc, _ = read_match(args.folder)
    seed = fc.seed
    saved = data['provenance']['objective_result']
    original = dict(alpha=saved['alpha_point_seconds'], beta=saved['beta_point_seconds'],
                    source_sha256=data['provenance']['source_sha256'])
    jobs = [(args.folder, seed, None, None)]
    for i in range(args.seeds):
        for case in CASES:
            path = args.out / (case + '.json.gz') if i == 0 else None
            jobs.append((args.folder, seed + i, case, path))
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = []
        for n, result in enumerate(pool.map(run_one, jobs)):
            if not n:
                control = result
                print('Full fleet event checks', control['checks'], flush=True)
                continue
            if result['initial'] != control['initial']:
                raise ValueError('A trial started with different positions or velocities')
            del result['initial']
            results.append(result)
            if n % len(CASES) == 0:
                print(f"{n} runs complete, last seed {result['seed']}", flush=True)
    report = dict(original=original, control=control, cases=list(CASES), start=START,
                  end=END, runs=results)
    report['return'] = RETURN
    (args.out / 'results.json').write_text(json.dumps(report, indent=1) + '\n')
    shutil.copyfile(Path(__file__).with_name('relay_movement.html'), args.out / 'index.html')


if __name__ == '__main__':
    main()

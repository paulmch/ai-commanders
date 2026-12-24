import { describe, it } from 'node:test';
import assert from 'node:assert/strict';
import {
  resolveDirectionPreset,
  reconstructApproachTracks,
  sampleTrackAt,
  computeRelayScoreAt,
} from '../src/ApproachView.js';

describe('ApproachView pure helpers', () => {
  it('mirrors named direction presets cleanly between Alpha and Beta', () => {
    const aPro = resolveDirectionPreset('prograde', 'alpha');
    const bPro = resolveDirectionPreset('prograde', 'beta');
    assert.deepEqual(aPro, [1, 0, 0]);
    assert.deepEqual(bPro, [-1, 0, 0]);

    const aObl = resolveDirectionPreset('oblique_starboard', 'alpha');
    const bObl = resolveDirectionPreset('oblique_starboard', 'beta');
    assert.ok(aObl[0] > 0.7 && aObl[1] > 0.7);
    assert.ok(bObl[0] < -0.7 && bObl[1] < -0.7);

    const custom = resolveDirectionPreset([3, 4, 0], 'alpha');
    assert.ok(Math.abs(custom[0] - 0.6) < 1e-6);
    assert.ok(Math.abs(custom[1] - 0.8) < 1e-6);
  });

  it('reconstructs turn-by-turn tracks with burn cutoffs and mid-turn radiator switches', () => {
    const mockPhase = {
      initial_separation_km: 6850,
      nominal_closing_kps: 7.0,
      num_turns: 3,
      turn_duration_s: 300,
      handoff_time_s: 814,
      handoff_reason: 'majority_contact',
      handoff_range_km: 937,
      closing_speed_at_handoff_kps: 12.6,
      objective: { name: 'Orbital Relay Alpha-7', position_km: [0, 0, 0], velocity_kps: [0, 0, 0], radius_km: 250, scoring_window_s: 180 },
      alpha_groups: { main: ['alpha_1', 'alpha_2'], flank: ['alpha_3'] },
      beta_groups: { main: ['beta_1', 'beta_2'] },
      turns: [
        {
          turn: 1, start_s: 0, end_s: 300, handoff_triggered: false,
          alpha_orders: {
            main: { applied_g: 0.8, direction_label: 'prograde', burn_s: 240, radiator_mode: 'extended', switch_at_s: 280, switch_to: 'partial' },
            flank: { applied_g: 1.4, direction_label: 'oblique_starboard', burn_s: 200, radiator_mode: 'extended' },
          },
          beta_orders: {
            main: { applied_g: 0.5, direction_label: 'prograde', burn_s: 180, radiator_mode: 'extended' },
          },
        },
        {
          turn: 2, start_s: 300, end_s: 600, handoff_triggered: false,
          alpha_orders: {
            main: { applied_g: 0.6, direction_label: 'prograde', burn_s: 180, radiator_mode: 'partial' },
            flank: { applied_g: 0.9, direction_label: 'oblique_port', burn_s: 150, radiator_mode: 'partial' },
          },
          beta_orders: {
            main: { applied_g: 0.8, direction_label: 'retro_port', burn_s: 210, radiator_mode: 'extended' },
          },
        },
        {
          turn: 3, start_s: 600, end_s: 814, handoff_triggered: true,
          alpha_orders: {
            main: { applied_g: 0.4, direction_label: 'prograde', burn_s: 120, radiator_mode: 'partial', switch_at_s: 185, switch_to: 'retracted' },
            flank: { applied_g: 0.6, direction_label: 'prograde', burn_s: 120, radiator_mode: 'retracted' },
          },
          beta_orders: {
            main: { applied_g: 0.4, direction_label: 'coast', burn_s: 0, radiator_mode: 'retracted' },
          },
        },
      ],
    };

    const model = reconstructApproachTracks(mockPhase, 10);
    assert.equal(model.durationS, 814);
    assert.deepEqual(model.groupOrder, ['alpha:main', 'alpha:flank', 'beta:main']);

    const aMain = model.tracks['alpha:main'].points;
    assert.equal(aMain[0].x, -3425);
    assert.equal(aMain[0].vx, 3.5);

    // Burning during T1 [0..240], coasting at t=260, switched to partial after t=280
    const s100 = sampleTrackAt(aMain, 100);
    assert.equal(s100.burning, true);
    assert.ok(s100.vx > 3.5);
    assert.equal(s100.radMode, 'extended');

    const s260 = sampleTrackAt(aMain, 260);
    assert.equal(s260.burning, false);

    const s290 = sampleTrackAt(aMain, 290);
    assert.equal(s290.radMode, 'partial');

    // Switched to retracted late in T3 (600 + 185 = 785)
    const s800 = sampleTrackAt(aMain, 800);
    assert.equal(s800.radMode, 'retracted');

    // Flank group diverged laterally in +Y during T1 oblique_starboard
    const f300 = sampleTrackAt(model.tracks['alpha:flank'].points, 300);
    assert.ok(f300.y > 100);
  });

  it('ingests pre-recorded group_tracks directly when present', () => {
    const phase = {
      handoff_time_s: 30,
      alpha_groups: { main: ['alpha_1'] },
      beta_groups: { main: ['beta_1'] },
      group_tracks: {
        'alpha:main': [
          { t: 0, pos_km: [-1000, 0, 0], vel_kps: [5, 0, 0], burning: true, accel_g: 1.0, dir: [1, 0, 0], rad_ext: 1.0, avg_heat_pct: 5, turn: 1 },
          { t: 30, pos_km: [-800, 10, 0], vel_kps: [5.3, 0, 0], burning: false, accel_g: 0, dir: [1, 0, 0], rad_ext: 0.5, avg_heat_pct: 12, turn: 1 },
        ],
        'beta:main': [
          { t: 0, pos_km: [1000, 0, 0], vel_kps: [-5, 0, 0], burning: false, accel_g: 0, dir: [-1, 0, 0], rad_ext: 0.0, avg_heat_pct: 8, turn: 1 },
          { t: 30, pos_km: [850, 0, 0], vel_kps: [-5, 0, 0], burning: false, accel_g: 0, dir: [-1, 0, 0], rad_ext: 0.0, avg_heat_pct: 10, turn: 1 },
        ],
      },
    };
    const model = reconstructApproachTracks(phase);
    const pt = sampleTrackAt(model.tracks['alpha:main'].points, 15);
    assert.equal(pt.x, -900);
    assert.equal(pt.y, 5);
    assert.equal(pt.heatPct, 8.5);
  });

  it('computes scrub-exact Orbital Relay score and countdown during tactical playback', () => {
    const approachPhase = {
      handoff_time_s: 800,
      mission_deadline_s: 1800,
      objective: { name: 'Orbital Relay Alpha-7', position_km: [0, 0, 0], velocity_kps: [0, 0, 0], radius_km: 250, scoring_window_s: 180 },
    };
    // Scoring window starts at mission_t = 1620 -> battle_t = 820
    const shipsMeta = {
      alpha_1: { faction: 'alpha', type: 'dreadnought' }, // 55 pts
      beta_1: { faction: 'beta', type: 'cruiser' },       // 29 pts
      beta_2: { faction: 'beta', type: 'battleship' },    // 43 pts (will be outside or dying)
    };
    const trace = [
      { t: 800, ships: { alpha_1: { position: [0, 0, 0] }, beta_1: { position: [50000, 0, 0] }, beta_2: { position: [400000, 0, 0] } } },
      { t: 820, ships: { alpha_1: { position: [0, 0, 0] }, beta_1: { position: [50000, 0, 0] }, beta_2: { position: [400000, 0, 0] } } },
      { t: 840, ships: { alpha_1: { position: [0, 0, 0] }, beta_1: { position: [50000, 0, 0], dying: true }, beta_2: { position: [100000, 0, 0] } } },
    ];

    const pre = computeRelayScoreAt(trace, shipsMeta, approachPhase, 810);
    assert.equal(pre.inWindow, false);
    assert.equal(pre.secondsToWindow, 10);
    assert.equal(pre.alphaPointSeconds, 0);
    assert.equal(pre.alphaInsidePts, 55);
    assert.equal(pre.betaInsidePts, 29);

    // At t=840: 20 s elapsed in scoring window -> Alpha gets 55*20 = 1100, Beta gets 43*20 = 860 (beta_1 dying excluded!)
    const live = computeRelayScoreAt(trace, shipsMeta, approachPhase, 840);
    assert.equal(live.inWindow, true);
    assert.equal(live.alphaPointSeconds, 1100);
    assert.equal(live.betaPointSeconds, 860);
    assert.equal(live.leader, 'alpha');
  });
});

it('scores only ships that hold the relay when the recording says so', () => {
  const objective = { scoring_window_s: 2, velocity_kps: [0, 2, 0] };
  const phase = { handoff_time_s: 0, mission_deadline_s: 2, ship_point_costs: { scout: 7 }, objective };
  const meta = { a: { type: 'scout', faction: 'alpha' }, b: { type: 'scout', faction: 'beta' } };
  // The relay moves at 2 km/s: a drifts along at 0.9 km/s relative to it, b flies by at 4.
  const ships = { a: { pos: [0, 0, 0], vel: [0, 2900, 0] }, b: { pos: [0, 0, 0], vel: [4000, 2000, 0] } };
  const trace = [0, 1, 2].map(t => ({ t, ships }));
  const points = () => {
    const s = computeRelayScoreAt(trace, meta, phase, 1);
    return [s.alphaPointSeconds, s.betaPointSeconds, s.alphaInsidePts, s.betaInsideCount];
  };
  assert.deepEqual(points(), [7, 7, 7, 1]);       // before the rule: any speed
  objective.hold_speed_kps = 1;
  assert.deepEqual(points(), [7, 0, 7, 0]);
});

it('seeks to completed scoring ticks and withholds legacy results until the deadline', () => {
  const phase = {
    handoff_time_s: 9, mission_deadline_s: 12, ship_point_costs: { scout: 7 },
    objective: { scoring_window_s: 1.5, attacker_faction: 'beta' },
  };
  const meta = { a: { type: 'scout', faction: 'alpha' } };
  const inside = { a: { pos: [0, 0, 0] } };
  const trace = [{ t: 0, ships: {} }, { t: 2, ships: inside },
    { t: 3, ships: { a: { ...inside.a, surrendered: true } } }];
  const verdict = { alpha_point_seconds: 10, beta_point_seconds: 2 };
  const seek = t => computeRelayScoreAt(trace, meta, phase, t, verdict);
  assert.equal(seek(1.99).alphaPointSeconds, 0);
  assert.equal(seek(2.8).alphaPointSeconds, 3.5);
  assert.equal(seek(2.8).alphaInsidePts, 7);
  assert.equal(seek(2.8).finalResult, null);
  assert.equal(seek(3).alphaPointSeconds, 10);
  assert.equal(seek(3).alphaInsidePts, 0);
  assert.equal(seek(3).defender, 'alpha');
  assert.equal(seek(3).windowProgress, 1);
  trace[2].relay_pt_s = [3.5, 1.25];
  assert.equal(seek(3).betaPointSeconds, 1.25);
  assert.equal(seek(2.9).betaPointSeconds, 0);
});

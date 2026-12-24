import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { demos } from '../src/ReplayGallery.js';
import { decodeRecordingText } from '../src/RecordingCodec.js';
import { BattleLoader } from '../src/BattleLoader.js';
import { ApproachView } from '../src/ApproachView.js';

test('every public demo is a readable, checked-in sample battle', async () => {
  const samples = new URL('../../data/recordings/', import.meta.url);
  for (const [id, { url, preview, ships, duration }] of demos) {
    assert.equal(new URL('.', url).href, samples.href);
    const text = await decodeRecordingText(readFileSync(url));
    // Avoid printing the contents of a rejected recording in a public CI log.
    const homePath = /\/(?:home|Users)\/|[a-z]:[\\/]+Users[\\/]/i;
    assert.ok(!homePath.test(text), `${id} contains a local home directory`);
    const loader = new BattleLoader();
    loader.parse(JSON.parse(text));
    assert.equal(loader.duration, duration, id);
    assert.equal(Object.keys(loader.ships).length, ships, id);
    const still = readFileSync(preview);
    assert.equal(still.toString('ascii', 0, 4), 'RIFF');
    assert.equal(still.toString('ascii', 8, 12), 'WEBP');
    assert.ok(still.length < (id === 'opus-sol' ? 240000 : 35000), id);
  }
});

for (const [id, alpha, beta, decisions, seconds = 900, approachTurns = 3, handoff = 900] of [
  ['opus-sol', 8, 6, 373], ['sonnet-qwen', 7, 6, 385], ['sonnet-gemini', 8, 8, 285, 540],
  ['opus-neon', 8, 8, 253, 480, 4, 960]
]) {
  test(`${id} keeps the full game sequence without provider logs`, async () => {
    const { url, params } = demos.get(id);
    assert.equal(params.sequence, '1');
    const data = JSON.parse(await decodeRecordingText(readFileSync(url)));
    const { draft, approach_phase: approach, objective_result: score } = data.provenance;
    assert.equal(draft.alpha.ships.length, alpha);
    assert.equal(draft.beta.ships.length, beta);
    assert.deepEqual(approach.turns.map(t => t.start_s), [0, 300, 600, 900].slice(0, approachTurns));
    assert.equal(approach.handoff_time_s, handoff);
    assert.equal(Object.keys(approach.handoff_ships).length, alpha + beta);
    assert.equal(data.duration_s, seconds);
    assert.equal(data.sim_trace.length, seconds + 1);
    assert.equal(data.events.filter(e => e.event_type === 'captain_decision').length, decisions);
    if (demos.get(id).note) {
      // Ended early: no verdict, and the recording says why
      assert.equal(data.winner, null);
      assert.match(data.result_reason, /^Stopped at 480 of 600 s/);
    } else assert.equal(score.relay_winner, data.winner);
    assert.equal(Object.keys(data.assets).length, 0);
    assert.ok(!data.provenance.config && !data.provenance.llm);
    const ids = new Set(data.events.map(e => e.event_id));
    for (const { event_type, data: event } of data.events) {
      assert.notEqual(event_type, 'model_call');
      assert.ok(!event.tool_calls && !event.model_call_event_id && !event.tool_call_id);
      assert.ok((event.parent_event_ids || []).every(id => ids.has(id)));
    }
  });
}

test('the approach hands off once, then supports ordinary inspection', t => {
  let tick;
  globalThis.requestAnimationFrame = fn => { tick = fn; return 1; };
  globalThis.cancelAnimationFrame = () => { tick = null; };
  t.after(() => {
    delete globalThis.requestAnimationFrame;
    delete globalThis.cancelAnimationFrame;
  });
  let entries = 0;
  const view = new ApproachView({ onEnterBattle: () => { entries++; } });
  view.setData({ handoff_time_s: 900, turns: [] });
  view.startSequence();
  assert.equal(view.currentTime, 0);
  assert.ok(view.open && view.playing);
  view.pause();
  assert.equal(tick, null);
  view.seek(899);
  view.play();
  tick(performance.now() + 100);
  assert.equal(entries, 1);
  assert.ok(!view.open && !view.playing);
  view.setOpen(true);
  view.seek(899);
  view.play();
  tick(performance.now() + 100);
  assert.equal(entries, 1);
  assert.ok(view.open && !view.playing);
});

test('README replay links open known demos without a local server', () => {
  const readme = readFileSync(new URL('../../README.md', import.meta.url), 'utf8');
  assert.doesNotMatch(readme, /\]\(https?:\/\/(localhost|127\.0\.0\.1)\b/);
  const linked = new Set();
  for (const [, href] of readme.matchAll(/\]\((https:\/\/paulmch\.github\.io\/ai-commanders\/[^)]*)\)/g)) {
    const { searchParams } = new URL(href);
    if (!searchParams.size) continue;
    const id = searchParams.get('demo');
    assert.ok(demos.has(id), href);
    linked.add(id);
  }
  assert.deepEqual(linked, new Set(demos.keys()));
});

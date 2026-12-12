import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { demos } from '../src/ReplayGallery.js';
import { decodeRecordingText } from '../src/RecordingCodec.js';
import { BattleLoader } from '../src/BattleLoader.js';

test('every public demo is a readable, checked-in sample battle', async () => {
  const samples = new URL('../../data/recordings/', import.meta.url);
  for (const [id, { url }] of demos) {
    assert.equal(new URL('.', url).href, samples.href);
    const text = await decodeRecordingText(readFileSync(url));
    // Avoid printing the contents of a rejected recording in a public CI log.
    const homePath = /\/(?:home|Users)\/|[a-z]:[\\/]+Users[\\/]/i;
    assert.ok(!homePath.test(text), `${id} contains a local home directory`);
    const loader = new BattleLoader();
    loader.parse(JSON.parse(text));
    assert.ok(loader.duration > 0 && Object.keys(loader.ships).length >= 2, id);
  }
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

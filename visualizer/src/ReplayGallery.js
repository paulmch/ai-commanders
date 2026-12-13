// Vite bundles these assets and rewrites their URLs for the project site.
// Keep the public demo IDs stable when replacing or renaming recordings.
export const demos = new Map([
  ['opus-sol', {
    name: 'Opus vs. Sol · 300 points',
    url: new URL('../../data/recordings/opus_vs_sol_relay.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['sonnet-qwen', {
    name: 'Sonnet vs. Qwen · 300 points',
    url: new URL('../../data/recordings/sonnet_vs_qwen_relay.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['fleet', {
    name: 'Mixed fleet battle',
    url: new URL('../../data/recordings/showcase_fleet_battle.json.gz', import.meta.url)
  }],
  ['strike', {
    name: 'Torpedo strike',
    url: new URL('../../data/recordings/p5_launch_sequence_demo.json.gz', import.meta.url)
  }],
  ['duel', {
    name: 'Coilgun duel',
    url: new URL('../../data/recordings/showcase_gun_duel.json.gz', import.meta.url)
  }],
  ['launch', {
    name: 'Torpedo launch sequence',
    url: new URL('../../data/recordings/p5_plume2_launch_showcase.json.gz', import.meta.url)
  }],
  ['burn', {
    name: 'Terminal burn close-up',
    url: new URL('../../data/recordings/terminal_burn_demo.json.gz', import.meta.url),
    params: { burn: 'terminal' }
  }]
]);

export function setupReplayGallery(selector) {
  selector.classList.add('gallery');
  selector.querySelector('.selector-icon').textContent = 'AI COMMANDERS';
  selector.querySelector('h2').textContent = 'Replay archive';
  selector.querySelector('p').textContent = 'Choose a battle to explore in 3D.';
  const fileButton = selector.querySelector('#selectFileBtn');
  fileButton.textContent = 'Open a local recording';

  const list = document.createElement('nav');
  list.setAttribute('aria-label', 'Featured replays');
  for (const [demo, { name, params }] of demos) {
    const link = document.createElement('a');
    link.href = '?' + new URLSearchParams({ demo, gfx: 'high', ...params });
    link.textContent = name;
    list.append(link);
  }
  selector.querySelector('.url-input-group').replaceWith(fileButton);
  selector.querySelector('.selector-options').prepend(list);
}

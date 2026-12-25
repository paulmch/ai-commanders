// Vite bundles these assets and rewrites their URLs for the project site.
// Keep the public demo IDs stable when replacing or renaming recordings.
export const demos = new Map([
  ['opus-sol', {
    name: 'Opus vs. Sol', ships: 14, duration: 900,
    preview: new URL('../assets/replays/opus-sol.webp', import.meta.url),
    url: new URL('../../data/recordings/opus_vs_sol_relay.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['opus-neon', {
    name: 'Opus vs. Gemini Neon', ships: 16, duration: 480, note: 'stopped',
    preview: new URL('../assets/replays/opus-neon.webp', import.meta.url),
    url: new URL('../../data/recordings/opus_vs_neon_relay.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['sonnet-qwen', {
    name: 'Sonnet vs. Qwen', ships: 13, duration: 900,
    preview: new URL('../assets/replays/sonnet-qwen.webp', import.meta.url),
    url: new URL('../../data/recordings/sonnet_vs_qwen_relay.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['sonnet-gemini', {
    name: 'Sonnet vs. Gemini', ships: 16, duration: 540,
    preview: new URL('../assets/replays/sonnet-gemini.webp', import.meta.url),
    url: new URL('../../data/recordings/christmas_rematch_sonnet_vs_helium.json.gz', import.meta.url),
    params: { sequence: '1' }
  }],
  ['attack', {
    name: 'Torpedo attack run', ships: 5, duration: 138,
    preview: new URL('../assets/replays/attack.webp', import.meta.url),
    url: new URL('../../data/recordings/torpedo_attack_run_demo.json.gz', import.meta.url)
  }],
  ['fleet', {
    name: 'Mixed fleet battle', ships: 10, duration: 480,
    preview: new URL('../assets/replays/fleet.webp', import.meta.url),
    url: new URL('../../data/recordings/showcase_fleet_battle.json.gz', import.meta.url)
  }],
  ['strike', {
    name: 'Torpedo strike', ships: 2, duration: 139,
    preview: new URL('../assets/replays/strike.webp', import.meta.url),
    url: new URL('../../data/recordings/p5_launch_sequence_demo.json.gz', import.meta.url)
  }],
  ['lasers', {
    name: 'Torpedoes vs. lasers', ships: 3, duration: 150,
    preview: new URL('../assets/replays/lasers.webp', import.meta.url),
    url: new URL('../../data/recordings/torpedo_lasers_demo.json.gz', import.meta.url)
  }],
  ['duel', {
    name: 'Coilgun duel', ships: 2, duration: 720,
    preview: new URL('../assets/replays/duel.webp', import.meta.url),
    url: new URL('../../data/recordings/showcase_gun_duel.json.gz', import.meta.url)
  }],
  ['launch', {
    name: 'Torpedo launch', ships: 2, duration: 75,
    preview: new URL('../assets/replays/launch.webp', import.meta.url),
    url: new URL('../../data/recordings/p5_plume2_launch_showcase.json.gz', import.meta.url)
  }],
  ['burn', {
    name: 'Terminal burn', ships: 2, duration: 153,
    preview: new URL('../assets/replays/burn.webp', import.meta.url),
    url: new URL('../../data/recordings/terminal_burn_demo.json.gz', import.meta.url),
    params: { burn: 'terminal' }
  }]
]);

export const HOSTED = import.meta.env?.MODE === 'pages';

// The archive is also the local start screen. Its static stills cost no
// WebGL contexts, and a deep link never downloads them in the first place.
export function showFileSelector(error = '') {
  document.getElementById('loading').classList.add('hidden');
  const selector = document.getElementById('fileSelector');
  selector.classList.remove('hidden');
  selector.scrollTop = 0;
  selector.querySelector('.url-input-group').hidden = HOSTED;
  selector.querySelector('#recordingError').textContent = /creating WebGL context/i.test(error)
    ? 'The browser could not start WebGL. Try closing other tabs or opening this page with graphics acceleration enabled.'
    : error ? `Unable to open recording. ${error}` : '';
  const list = selector.querySelector('nav');
  if (list.childElementCount) return;

  for (const [demo, { name, ships, duration, note, params, preview }] of demos) {
    const featured = demo === 'opus-sol';
    const link = document.createElement('a');
    link.className = featured ? 'featured-replay' : 'replay-card';
    link.href = '?' + new URLSearchParams({ demo, ...params });
    const still = new Image();
    still.alt = '';
    still.src = preview.href;
    still.decoding = 'async';
    const time = Math.floor(duration / 60) + ':' + String(duration % 60).padStart(2, '0');
    // Titles and metadata come only from the fixed catalog above.
    link.innerHTML = featured ? `
      <div class="featured-caption">
        <span class="replay-kicker">Featured battle</span>
        <h2>${name}</h2>
        <p class="replay-meta">${ships} ships · 300 points · ${time}</p>
        <p class="featured-summary">Watch two AI admirals draft their fleets and fight for control of Orbital Relay Alpha-7.</p>
        <span class="watch-replay">Watch replay</span>
      </div>` : `
      <div class="replay-caption">
        <h3>${name}</h3>
        <p class="replay-meta">${ships} ships · ${time}${note ? ` · ${note}` : ''}</p>
      </div>`;
    link.prepend(still);
    list.append(link);
    if (featured) {
      const heading = document.createElement('h2');
      heading.textContent = 'More replays';
      list.append(heading);
    }
  }
}

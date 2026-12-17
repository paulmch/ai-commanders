import { demos, HOSTED, showFileSelector } from './ReplayGallery.js';

// Browsing stills and picking a file shouldn't require downloading Three.js,
// parsing the simulation code, or allocating any scene resources.
async function openBattle(start) {
  document.getElementById('fileSelector').classList.add('hidden');
  document.getElementById('loading').classList.remove('hidden');
  try {
    const { getVisualizer } = await import('./main.js');
    await start(getVisualizer());
  } catch (error) {
    showFileSelector(error.message);
  }
}

const files = document.getElementById('fileInput');
document.getElementById('selectFileBtn').addEventListener('click', () => files.click());
files.addEventListener('change', () => {
  const file = files.files[0];
  files.value = '';
  if (file) openBattle(viewer => viewer.loadFromFile(file));
});

// The static site has no battle server. Only local development can fetch
// arbitrary recording URLs or join a live game.
if (!HOSTED) {
  const input = document.getElementById('urlInput');
  function openUrl() {
    const url = input.value.trim();
    if (url) openBattle(viewer => viewer.loadFromUrl(url));
  }
  document.getElementById('loadUrlBtn').addEventListener('click', openUrl);
  input.addEventListener('keydown', e => { if (e.key === 'Enter') openUrl(); });
  document.getElementById('liveBtn').addEventListener('click', () => { location.href = '?live=1'; });
}

const params = new URLSearchParams(location.search);
const url = (!HOSTED && params.get('recording')) || demos.get(params.get('demo'))?.url.href;
if (!HOSTED && params.get('live')) {
  openBattle(viewer => viewer.startLiveMode(params.get('live_base') || '/live'));
} else if (url) {
  openBattle(viewer => viewer.loadFromUrl(url));
} else {
  showFileSelector();
}

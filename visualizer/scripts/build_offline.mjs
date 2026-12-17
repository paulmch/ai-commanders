// One local HTML file for a browser that can run scripts from disk.
// Use the Pages catalog and exclusions, never the dev server's public/.
import { mkdir, writeFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'vite';

const root = fileURLToPath(new URL('../', import.meta.url));
const { output } = await build({
  root,
  mode: 'pages',
  build: {
    write: false,
    assetsInlineLimit: Number.MAX_SAFE_INTEGER,
    rollupOptions: { output: { inlineDynamicImports: true } }
  }
});

const entry = output.find(asset => asset.type === 'chunk' && asset.isEntry);
const style = output.find(asset => asset.fileName.endsWith('.css'));
const page = output.find(asset => asset.fileName === 'index.html');
if (!entry || !style || !page || output.length !== 3) {
  throw new Error('Expected only the page, one script and one stylesheet for offline playback.');
}

// Keep module execution deferred until the HTML is parsed. Replacement
// functions preserve literal dollar signs in the compiled source.
const scriptTag = `<script type="module" crossorigin src="./${entry.fileName}"></script>`;
const styleTag = `<link rel="stylesheet" crossorigin href="./${style.fileName}">`;
if (!page.source.includes(scriptTag) || !page.source.includes(styleTag)) {
  throw new Error('Unable to locate the script or stylesheet in the built page.');
}
const html = page.source
  .replace(scriptTag, () => `<script type="module">${entry.code.replace(/<\/script/gi, '<\\/script')}</script>`)
  .replace(styleTag, () => `<style>${style.source}</style>`);

const folder = new URL('../../build/', import.meta.url);
const file = new URL('ai-commanders.html', folder);
await mkdir(folder, { recursive: true });
await writeFile(file, html);
console.log(`Offline viewer written to ${fileURLToPath(file)}`);

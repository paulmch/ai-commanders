import { defineConfig } from 'vite';
import { fileURLToPath } from 'node:url';
import { demos } from './src/ReplayGallery.js';

export default defineConfig(({ mode }) => ({
  // The local public/ folder may contain private recordings. Only bundle
  // explicitly referenced assets for the project site under /ai-commanders/.
  base: mode === 'pages' ? './' : '/',
  publicDir: mode === 'pages' ? false : 'public',
  // The portrait tool imports its studio environment from Playwright.
  // Discover it up front so Vite won't reload the page mid-capture.
  optimizeDeps: { include: ['three/addons/environments/RoomEnvironment.js'] },
  server: {
    port: 5173,
    open: true,
    fs: {
      // Only the checked-in demos, never the surrounding recordings directory.
      allow: [fileURLToPath(new URL('.', import.meta.url)),
        ...Array.from(demos.values(), demo => fileURLToPath(demo.url))]
    },
    proxy: {
      '/live': { target: 'http://localhost:8765', changeOrigin: true }
    }
  },
  build: {
    outDir: mode === 'pages' ? 'dist-pages' : 'dist'
  }
}));

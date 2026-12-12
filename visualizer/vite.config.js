import { defineConfig } from 'vite';

export default defineConfig(({ mode }) => ({
  // The local public/ folder may contain private recordings. Only bundle
  // explicitly referenced assets for the project site under /ai-commanders/.
  base: mode === 'pages' ? './' : '/',
  publicDir: mode === 'pages' ? false : 'public',
  server: {
    port: 5173,
    open: true,
    proxy: {
      '/live': { target: 'http://localhost:8765', changeOrigin: true }
    }
  },
  build: {
    outDir: mode === 'pages' ? 'dist-pages' : 'dist'
  }
}));

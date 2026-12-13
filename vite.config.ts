import { defineConfig } from 'vite';
import { browserCheckPages } from './config/pages.ts';

export default defineConfig({
  publicDir: 'tests/fixtures/public',
  optimizeDeps: { exclude: ['watlas'], entries: browserCheckPages },
  build: {
    target: 'es2022',
    outDir: 'dist/checks/browser',
    rollupOptions: { input: browserCheckPages },
  },
});

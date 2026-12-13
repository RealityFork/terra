import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  publicDir: 'tests/fixtures/public',
  optimizeDeps: { exclude: ['watlas'] },
  build: {
    outDir: 'dist/checks/baked-gi',
    rollupOptions: {
      input: [
        'tests/terra-baked-gi-integration.browser.html',
        'tests/terra-baked-gi-trace.browser.html',
        'tests/terra-baked-gi-integrator.browser.html',
      ],
    },
  },
});

import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';

const path = (relative: string) => fileURLToPath(new URL('../' + relative, import.meta.url));

const output = process.env.TERRA_GALLERY_OUT_DIR;

export default defineConfig({
  root: path('examples/gallery'),
  base: './',
  publicDir: path('examples/gallery/media'),
  resolve: {
    alias: {
      '@realityfork/terra/runtime': path('packages/terra-experimental/dist/terra/runtime/index.js'),
      '@realityfork/terra/render': path('packages/terra-experimental/dist/terra/render.js'),
      '@realityfork/terra/performance': path('packages/terra-experimental/dist/terra/performance.js'),
      '@realityfork/terra/ecs': path('packages/terra-experimental/dist/terra/modules/ecs.js'),
      '@realityfork/terra/vfx': path('packages/terra-experimental/dist/terra/vfx/index.js'),
      '@realityfork/terra': path('packages/terra-experimental/dist/terra/index.js'),
    },
  },
  server: {
    host: '127.0.0.1',
    fs: {
      allow: [
        path('examples/gallery'), path('docs/agent/code'), path('docs/agent/recipes/game-systems.md'),
        path('packages/terra-experimental/dist'), path('node_modules'),
        path('src/terra/lighting/environment/specular-ibl.ts'),
        path('src/terra/postprocess/bloom-texture-quality.ts'),
      ],
    },
  },
  build: {
    target: 'es2022', outDir: output || path('dist/gallery'), emptyOutDir: !output,
    rollupOptions: {
      input: {
        gallery: path('examples/gallery/index.html'),
        credits: path('examples/gallery/credits.html'),
        stage: path('examples/gallery/stage.html'),
        runner: path('examples/gallery/runner.html'),
        'black-fairway': path('examples/gallery/black-fairway.html'),
        fourier: path('examples/gallery/fourier.html'),
        horizon: path('examples/gallery/horizon.html'),
        'tokyo': path('examples/gallery/tokyo.html'),
        'light': path('examples/gallery/light.html'),
        'light-player': path('examples/gallery/light-player.html'),
        'gatebreaker': path('examples/gallery/gatebreaker.html'),
      },
    },
  },
});

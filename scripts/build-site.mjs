import { resolve } from 'node:path';
import { readFile } from 'node:fs/promises';
import { build, preview } from 'vite';

const outDir = resolve(process.env.TERRA_SITE_OUT_DIR || 'dist/site');
const root = resolve('examples/site');
const pkg = JSON.parse(await readFile('packages/terra-experimental/package.json', 'utf8'));
const api = JSON.parse(await readFile('packages/terra-experimental/dist/agent-kit/api.json', 'utf8'));
if (api.version !== pkg.version || api.package !== pkg.name) throw new Error('Rebuild Terra before building the site.');

const repo = process.env.GITHUB_REPOSITORY;
const github = repo ? 'https://github.com/' + repo : 'https://github.com/RealityFork';

await build({
  configFile: false, root, base: './', publicDir: false,
  plugins: [{
    name: 'terra-site-metadata',
    transformIndexHtml: html => html.replaceAll('__VERSION__', pkg.version).replaceAll('__GITHUB__', github),
  }],
  build: {
    outDir, emptyOutDir: !process.env.TERRA_SITE_OUT_DIR, target: 'es2022',
    rollupOptions: { input: { home: resolve(root, 'index.html'), api: resolve(root, 'api.html') } },
  },
});

// Preserve the gallery's relative routes, workers, assets and standalone pages.
await build({
  configFile: 'config/vite.gallery.config.ts',
  build: { outDir: resolve(outDir, 'gallery'), emptyOutDir: false },
});

if (process.argv.includes('--serve')) {
  const server = await preview({
    configFile: false, base: '/terra/', appType: 'mpa', build: { outDir },
    preview: { host: '127.0.0.1', port: 5201, strictPort: true, open: false },
  });
  server.printUrls();
}

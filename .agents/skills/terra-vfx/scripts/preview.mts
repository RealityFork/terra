import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { extname, isAbsolute, relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { compileVfxInput } from './author.mts';

const [, , input] = process.argv;
if (!input) throw new Error('Usage: node --import tsx .agents/skills/terra-vfx/scripts/preview.mts <brief.json|@template>');
const compiled = compileVfxInput(input);
const dist = fileURLToPath(new URL('../../../../packages/terra-experimental/dist/', import.meta.url));
const client = readFileSync(new URL('./preview-browser.mjs', import.meta.url));
const html = readFileSync(new URL('./preview.html', import.meta.url));
const spriteSources = { ...compiled.full.report.textures, ...compiled.low.report.textures };
const data = JSON.stringify({
  id: compiled.id,
  intent: compiled.intent,
  layerBudget: compiled.budget.layersPerFrame,
  variants: [compiled.full, compiled.low].map((variant, index) => ({
    name: index === 0 ? 'Full' : 'Low',
    recipe: variant.recipe,
    duration: variant.report.duration,
    review: variant.report.review,
  })),
  sprites: Object.fromEntries(Object.entries(spriteSources).map(([name, { rect }]) => [name, { rect }])),
});

try {
  readFileSync(resolve(dist, 'terra/vfx/index.js'));
} catch {
  throw new Error('Build the Terra package with npm run build before starting the preview');
}

const server = createServer((request, response) => {
  function send(contentType: string, content: Buffer | string) {
    response.writeHead(200, { 'Content-Type': contentType, 'Cache-Control': 'no-store' });
    response.end(content);
  }

  try {
    const url = new URL(request.url ?? '/', 'http://127.0.0.1');
    const path = url.pathname;
    if (request.method === 'GET') {
      if (path === '/') return send('text/html; charset=utf-8', html);
      if (path === '/preview.mjs') return send('text/javascript; charset=utf-8', client);
      if (path === '/brief.json') return send('application/json', data);
      if (path === '/sprite') {
        const id = url.searchParams.get('id') ?? '';
        if (Object.hasOwn(spriteSources, id)) return send('image/png', readFileSync(spriteSources[id].source));
      }
      if (path.startsWith('/engine/')) {
        const file = resolve(dist, decodeURIComponent(path.slice('/engine/'.length)));
        const key = relative(dist, file);
        if (key && !key.startsWith('..') && !isAbsolute(key) && extname(file) === '.js') {
          return send('text/javascript; charset=utf-8', readFileSync(file));
        }
      }
    }
    response.writeHead(404).end();
  } catch (error) {
    response.writeHead((error as NodeJS.ErrnoException).code === 'ENOENT' ? 404 : 500).end();
  }
});
server.listen(0, '127.0.0.1', () => {
  const address = server.address();
  if (address && typeof address === 'object') console.log('Terra VFX preview: http://127.0.0.1:' + address.port + '/');
});

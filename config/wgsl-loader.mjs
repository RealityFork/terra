import { readFile } from 'node:fs/promises';

export async function load(url, context, nextLoad) {
  if (!url.startsWith('file:')) return nextLoad(url, context);
  const file = new URL(url);
  if (file.search !== '?raw' || !file.pathname.endsWith('.wgsl')) return nextLoad(url, context);

  file.search = '';
  const shader = await readFile(file, 'utf8');
  return { format: 'module', shortCircuit: true, source: 'export default ' + JSON.stringify(shader) + ';' };
}

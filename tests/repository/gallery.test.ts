import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { dirname, join, relative, resolve, sep } from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import ts from 'typescript';
import vite from '../../config/vite.gallery.config.ts';
import { createHash } from 'node:crypto';
import { scenes } from '../../examples/gallery/catalog.ts';
import { collection } from '../../examples/gallery/labs/collection.ts';
import { guides, exhibitBrief } from '../../examples/gallery/labs/guide.ts';
import { agentBrief, briefs } from '../../examples/gallery/brief.ts';

const root = fileURLToPath(new URL('../../', import.meta.url));
const gallery = join(root, 'examples/gallery');
const library = join(root, 'packages/terra-experimental');
const manifest = JSON.parse(readFileSync(join(library, 'package.json'), 'utf8'));
const config = JSON.parse(readFileSync(join(root, 'config/tsconfig.gallery.json'), 'utf8'));

test('gallery development and type checking resolve the public package entry points', () => {
  const aliases = vite.resolve!.alias as Record<string, string>;
  const paths = config.compilerOptions.paths;
  assert.deepEqual(Object.keys(aliases).sort(), Object.keys(paths).sort());
  for (const [name, path] of Object.entries(aliases)) {
    assert.ok(name === manifest.name || name.startsWith(manifest.name + '/'), name);
    const entry = manifest.exports['.' + name.slice(manifest.name.length)];
    assert.ok(entry, name + ' needs a public package export');
    assert.equal(resolve(path), resolve(library, entry.import), name);
    assert.deepEqual(paths[name].map((p: string) => resolve(root, 'config', p)), [resolve(library, entry.types)], name);
  }
});

test('gallery code uses public imports, its own modules and reusable agent examples', () => {
  for (const file of readdirSync(gallery).filter(name => name.endsWith('.ts'))) {
    const source = readFileSync(join(gallery, file), 'utf8');
    for (const { fileName } of ts.preProcessFile(source, true, true).importedFiles) {
      if (!fileName.startsWith('.')) {
        assert.ok(Object.hasOwn(config.compilerOptions.paths, fileName), file + ' imports ' + fileName);
        continue;
      }
      const path = resolve(gallery, fileName.split('?')[0]);
      const location = relative(root, dirname(path)).split(sep).join('/');
      const labMetadata = ['examples/gallery/labs/collection', 'examples/gallery/labs/guide'];
      const resolved = relative(root, path).split(sep).join('/');
      assert.ok(['examples/gallery', 'docs/agent/code'].includes(location) || labMetadata.includes(resolved),
        file + ' reaches ' + fileName);
    }
  }
});

test('each gallery scene has a unique route, source module and preview', () => {
  const sources = new Set(readdirSync(gallery));
  const previews = readdirSync(join(gallery, 'previews')).filter(name => name.endsWith('.jpg'));
  const ids = scenes.map(scene => scene.id);
  assert.ok(ids.length > 0);
  assert.equal(new Set(ids).size, ids.length);
  for (const scene of scenes) {
    assert.match(scene.id, /^[a-z][a-z0-9-]*$/);
    for (const file of [scene.id + '.ts', ...(scene.sources ?? [])]) {
      assert.ok(sources.has(file), 'Missing gallery source for ' + scene.id + ' in ' + file);
    }
  }
  assert.deepEqual(previews.sort(), ids.map(id => id + '.jpg').sort());
});

test('gallery briefs cover every route and point to real examples and recipes', () => {
  const agent = join(root, 'docs/agent');
  const recipes = new Set(readdirSync(join(agent, 'recipes')));
  const helpers = new Set(readdirSync(join(agent, 'code')));
  assert.deepEqual(Object.keys(briefs).sort(), scenes.map(scene => scene.id).sort());
  for (const scene of scenes) {
    const { recipe, helper, api } = briefs[scene.id];
    assert.ok(recipes.has(recipe + '.md'), recipe);
    if (helper) assert.ok(helpers.has(helper), helper);
    const text = agentBrief(scene);
    assert.ok(text.includes('skip the gallery source paths') && text.includes('node_modules/@realityfork/terra/dist/agent-kit'));
    assert.ok(text.includes(scene.title) && text.includes('--find ' + api));
    assert.ok(text.includes('examples/gallery/' + scene.id + '.ts'));
    assert.doesNotMatch(text, /file:\/\/|localhost|127\.0\.0\.1|[A-Z]:[\\/]/);
  }
});

test('portable and opt-in exhibits have distinct routes, source guides and offline assets', () => {
  const local = collection(true);
  const portable = collection(false);
  assert.equal(portable.length, 31);
  assert.equal(local.length, 32);
  assert.ok(portable.some(exhibit => exhibit.id === 'horizon' && exhibit.page === 'horizon.html'));
  const ids = [...scenes, ...local].map(scene => scene.id);
  assert.equal(new Set(ids).size, ids.length);
  assert.deepEqual(Object.keys(guides).sort(), local.map(scene => scene.id).sort());
  assert.equal(new Set(local.map(scene => scene.page)).size, local.length);
  const files = new Set(readdirSync(join(gallery, 'labs'), { recursive: true, encoding: 'utf8' })
    .map(name => name.split(sep).join('/')));
  for (const exhibit of local) {
    assert.equal(Boolean(exhibit.online), exhibit.id === 'city');
    assert.equal(portable.includes(exhibit), !exhibit.online);
    const route = new URL(exhibit.page, 'https://example.test/terra/');
    assert.ok(route.href.startsWith('https://example.test/terra/'));
    assert.ok(readFileSync(join(gallery, route.pathname.slice('/terra/'.length)), 'utf8').includes('module'));
    assert.match(exhibit.poster, /^(previews|captures)\/[a-z-]+\.(jpg|webp)$/);
    assert.ok(readFileSync(join(gallery, 'media', exhibit.poster)).length > 1000, exhibit.poster);
    const guide = guides[exhibit.id];
    assert.ok(guide.goal && guide.check && guide.files.length);
    assert.ok(readFileSync(join(root, 'docs/agent/recipes', guide.recipe), 'utf8'));
    for (const name of guide.files) assert.ok(files.has(name), name);
    const brief = exhibitBrief(exhibit);
    assert.ok(brief.includes('skip the gallery source paths') && brief.includes('node_modules/@realityfork/terra/dist/agent-kit'));
    assert.ok(brief.includes(exhibit.title) && brief.includes(guide.check));
    assert.doesNotMatch(brief, /localhost|127\.0\.0\.1|file:\/\//);
  }
});

test('Sponza has a complete set of same-directory resources', () => {
  const folder = join(gallery, 'assets', 'sponza');
  const metadata = JSON.parse(readFileSync(join(folder, 'metadata.json'), 'utf8'));
  assert.equal(resolve(folder, metadata.path), folder);
  assert.equal(resolve(folder, metadata.screenshot), join(gallery, 'media', 'previews', 'gi.webp'));
  assert.ok(readFileSync(join(folder, metadata.screenshot)).length > 0);
  assert.ok(metadata.legal.length > 0);
  for (const { licenseUrl } of metadata.legal) {
    assert.equal(resolve(folder, licenseUrl), join(folder, 'LicenseRef-CRYENGINE-Agreement.txt'));
    assert.ok(readFileSync(join(folder, licenseUrl), 'utf8').includes('cryengine.com/ce-terms'));
  }
  const scene = JSON.parse(readFileSync(join(folder, 'Sponza.gltf'), 'utf8'));
  const uris = new Set<string>([...scene.buffers, ...scene.images].map(item => item.uri));
  assert.equal(uris.size, 70);
  for (const uri of uris) {
    assert.match(uri, /^[a-zA-Z0-9._-]+$/);
    assert.ok(readFileSync(join(folder, uri)).length > 0, uri);
  }
});

for (const name of ['media', 'assets']) test('gallery ' + name + ' match their checked-in manifest', () => {
  const folder = join(gallery, name);
  const assets = JSON.parse(readFileSync(join(folder, 'manifest.json'), 'utf8'));
  const listed = new Set([...Object.keys(assets), 'manifest.json']);
  if (name === 'media') {
    listed.add('captures/meteorites.jpg');
    listed.add('captures/million.jpg');
  } else {
    assert.ok(Object.keys(assets).length >= 84);
    for (const model of ['runner', 'infantry', 'shieldbearer']) {
      assert.ok(assets['crowd/' + model + '.glb']);
      assert.equal(assets['crowd/' + model + '.indices'].bytes % 12, 0);
    }
  }
  for (const entry of readdirSync(folder, { recursive: true, withFileTypes: true })) {
    if (!entry.isFile()) continue;
    const file = relative(folder, join(entry.parentPath, entry.name)).split(sep).join('/');
    assert.ok(listed.delete(file), file);
    if (file in assets) {
      const bytes = readFileSync(join(folder, file));
      assert.equal(bytes.length, assets[file].bytes);
      assert.equal(createHash('sha256').update(bytes).digest('hex'), assets[file].sha256, file);
    }
  }
  assert.equal(listed.size, 0);
});

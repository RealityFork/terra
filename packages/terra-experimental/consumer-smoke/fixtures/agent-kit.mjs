import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { getEventListeners } from 'node:events';
import { appendFile, readFile, stat } from 'node:fs/promises';
import { join } from 'node:path';
import { monitorFrames } from './agent-output/frame-monitor.js';
import { mountPickupGame } from './agent-output/pickup-game.js';
import { placeStaticProps } from './agent-output/place-props.js';

// Runs in the disposable offline consumer after installing the packed library.
const packageRoot = 'node_modules/@realityfork/terra';
const kit = join(packageRoot, 'dist/agent-kit');
const skill = '.agents/skills/terra/SKILL.md';
function setup(option, expected = 0) {
  const result = spawnSync(process.execPath, [join(kit, 'setup.mjs')].concat(option), { encoding: 'utf8' });
  assert.equal(result.status, expected, result.stderr || result.stdout);
  return result.stdout + result.stderr;
}
setup('--help');
const manifest = JSON.parse(await readFile(join(packageRoot, 'package.json'), 'utf8'));
const index = JSON.parse(await readFile(join(kit, 'api.json'), 'utf8'));
assert.equal(index.version, manifest.version);
assert.equal(index.package, manifest.name);
for (const key of Object.keys(manifest.exports)) {
  const entry = manifest.name + key.slice(1);
  const values = index.symbols
    .filter(item => item.kind === 'value' && !item.member && item.from.includes(entry))
    .map(item => item.name);
  assert.deepEqual(values.sort(), Object.keys(await import(entry)).sort(), 'Public values from ' + entry);
}
function find(name) {
  return JSON.parse(setup(['--find', name]));
}
const picking = find('PickRay');
assert.equal(picking.total, 1);
const [hit] = picking.matches;
assert.equal(hit.name, 'TerraStaticGlbRenderer');
assert.equal(hit.kind, 'type');
assert.equal(hit.member, 'pickRay');
assert.equal(hit.memberKind, 'method');
assert.match(hit.signature, /^pickRay\(origin: .*direction: .*\): .*null;/);
assert.match(hit.summary, /OPAQUE/);
const disposal = find('dispose');
assert.ok(disposal.total > disposal.matches.length && disposal.matches.length === 12);
assert.ok(disposal.matches.every(item => !item.summary && !item.signature), 'Keep long result lists compact');
const [capacity] = find('TerraMixedSceneOptions.drawCapacity').matches;
assert.equal(capacity.memberKind, 'property');
assert.ok(capacity.examples.includes('dist/agent-kit/docs/agent/code/pickup-game.ts'));
assert.equal(find('Node').matches.length, 1, 'An exact export takes priority over similarly named fields');
assert.ok(hit.from.includes('@realityfork/terra/render'));
const source = await readFile(join(packageRoot, hit.file), 'utf8');
assert.ok(source.split('\n')[hit.line - 1].includes('pickRay('));
assert.ok(hit.examples.includes('dist/agent-kit/docs/agent/code/pick-node.ts'));
assert.deepEqual(find('TerraStaticGlbRenderer.pickRay'), picking);
assert.deepEqual(find('createFrameCapture').matches[0].from, ['@realityfork/terra/performance']);
assert.ok(find('orbitcam').matches.some(item => item.name === 'TerraOrbitCamera'));
assert.deepEqual(find('NoSuchTerraAPI').matches, []);
setup('--find', 1);
setup(['--find', '--install'], 1);
setup('--check', 1);
await assert.rejects(stat('.agents'), { code: 'ENOENT' });
assert.match(setup('--install'), /Created/);
const template = await readFile(join(kit, 'docs/agent/consumer/terra/SKILL.md'), 'utf8');
assert.equal(await readFile(skill, 'utf8'), template);
assert.match(setup('--check'), /Verified/);
assert.match(setup('--install'), /Verified/);
await appendFile(skill, '\nProject customization\n');
assert.match(setup('--install', 1), /Left it unchanged/);
setup('--check', 1);
assert.equal(await readFile(skill, 'utf8'), template + '\nProject customization\n');
await assert.rejects(stat('AGENTS.md'), { code: 'ENOENT' });
await stat(join(kit, '.agents/skills/terra-migration/SKILL.md'));
for (const name of ['index.md', 'scenarios.md', 'code/rigid-group.ts', 'code/local-audio.ts',
  'recipes/migrate-three.md', 'recipes/migrate-pixi.md', 'code/migrate-transforms.ts']) {
  await stat(join(kit, 'docs/agent', name));
}

let draws = 0;
const reports = [];
const monitor = monitorFrames(() => { draws++; }, report => reports.push(report), 3);
for (const time of [0, 10, 20]) monitor.render(time);
assert.equal(reports.length, 0);
monitor.reset();
for (const time of [2000, 2010, 2020, 2040, 2050, 2070, 2090, 2110]) monitor.render(time);
assert.equal(draws, 11);
assert.equal(reports.length, 2);
assert.equal(reports[0].fps, 75);
assert.equal(reports[0].frameIntervalMs.p95, 20);
assert.equal(reports[1].fps, 50);
console.log('PASS public API lookup, project skill opt-in, conflict protection and frame monitoring across a pause');

// Keep the actual input, capsule, fixed loop, event queue and transforms.
// Stand in only for GPU resources and submission in this Node process.
const instances = new Map(), assets = new Set(), batches = [];
const renderer = {
  async loadSceneAsset(id) { assets.add(id); return id; },
  applySceneInstanceChanges({ creates = [], removes = [], updates }) {
    if (updates) batches.push(updates);
    for (const id of removes) assert.ok(instances.delete(id));
    for (const { id, node } of creates) instances.set(id, node);
    return creates.map(({ id }) => id);
  },
  async releaseSceneAsset(asset) {
    assert.ok(![...instances.keys()].some(id => id.startsWith(asset + '/')));
    assert.ok(assets.delete(asset));
  },
  render() { assert.equal(instances.size, 4); },
};
const matrix = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const props = await placeStaticProps(renderer, 'belt', new Uint8Array(), [matrix, matrix]);
const moves = [1, 0].map(index => ({ index, worldMatrix: matrix.with(12, index + 1) }));
props.moveMany(moves);
assert.deepEqual(batches, [moves.map(({ index, worldMatrix }) => ({ handle: 'belt/' + index, worldMatrix }))]);
assert.throws(() => props.moveMany([...moves, { index: 2, worldMatrix: matrix }]), RangeError);
assert.equal(batches.length, 1, 'Invalid indices do not submit a partial batch');
await props.dispose();
assert.throws(() => props.move(0, matrix), RangeError);

const input = new EventTarget();
const scores = [];
const args = [renderer, { clientWidth: 640, clientHeight: 360 }, input, score => scores.push(score), assert.fail];
const game = await mountPickupGame(...args);
function press(code) { input.dispatchEvent(Object.assign(new Event('keydown'), { code })); }
function replay(rate) {
  scores.length = 0;
  press('KeyD');
  for (let i = 0; i < rate; i++) game.app.step(1 / rate);
  assert.deepEqual(scores, [1, 2]);
  assert.equal(game.read().status, 'won');
  const { feet } = game.read().player;
  assert.ok(Math.abs(instances.get('player/0').worldMatrix[12] - feet[0]) < 1e-5);
  assert.ok(instances.get('orbs/1').worldMatrix[13] > 1.5);
  return feet;
}
try {
  const feet = replay(30);
  game.restart();
  assert.equal(getEventListeners(input, 'keydown').length, 1);
  game.app.step(1 / 60);
  assert.equal(game.read().player.feet[0], 0);
  assert.deepEqual(replay(120), feet);
  game.restart();
  press('Space');
  game.app.step(1 / 30);
  assert.ok(game.read().player.feet[1] > 0);
  for (let i = 0; i < 60; i++) game.app.step(1 / 60);
  assert.ok(game.read().player.grounded);
} finally { await game.dispose(); }
assert.equal(getEventListeners(input, 'keydown').length, 0);
assert.equal(instances.size + assets.size, 0);
const load = renderer.loadSceneAsset;
renderer.loadSceneAsset = async id => {
  if (id === 'orbs') throw new Error('Rejected asset');
  return load(id);
};
await assert.rejects(mountPickupGame(...args), /Rejected asset/);
assert.equal(instances.size + assets.size, 0, 'Partial mount releases all earlier groups');
console.log('PASS pickup game: matching fixed poses at 30/120 Hz, reset, jump, landing and failed mount');

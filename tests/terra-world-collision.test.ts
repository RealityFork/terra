import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import test from 'node:test';
import { setImmediate, setTimeout as delay } from 'node:timers/promises';
import { createApp } from '../src/terra/runtime/index.ts';
import { createWorldStreamingModule } from '../src/terra/modules/world.ts';
import { createTerraWorldCollision, encodeTerraWorldCollisionMesh } from '../src/terra/modules/world-collision.ts';
import { openTerraWorldPack, parseTerraWorldPackCatalog } from '../src/terra/world/world-pack.ts';

const anchor = 1e9;
const floor = encodeTerraWorldCollisionMesh(new Float32Array([.125, 0, .125, .875, 0, .125, .125, 0, .875]), new Uint32Array([0, 2, 1]));
const empty = encodeTerraWorldCollisionMesh(new Float32Array(), new Uint32Array());
const down = { origin: [anchor + .375, 3, anchor + .375], direction: [0, -10, 0], maxDistance: 5 } as const;
function bounds(x: number, z: number, width = 1) {
  return { min: [anchor + x, 0, anchor + z], max: [anchor + x + width, 4, anchor + z + width] } as const;
}

function fixture(badCharge = false) {
  const visual = new ArrayBuffer(1);
  const payloads = [visual, visual, visual, visual, floor.bytes, empty.bytes];
  const ids = ['root', 'floor', 'undocumented', 'empty', 'floor-col', 'empty-col'];
  let offset = 0;
  const resources = payloads.map((data, i) => {
    const result = {
      id: ids[i]!, kind: i === 0 ? 'hlod' : i < 4 ? 'detail' : 'collision',
      file: 0, offset, origin: [anchor, 0, anchor], byteLength: data.byteLength,
      sha256: createHash('sha256').update(new Uint8Array(data)).digest('hex'),
      cpuBytes: i === 4 && !badCharge ? floor.cpuBytes : i === 5 ? empty.cpuBytes : data.byteLength,
      gpuBytes: i < 4 ? 1 : 0, uploadBytes: i < 4 ? 1 : 0,
    };
    offset += data.byteLength;
    return result;
  });
  const manifest = {
    format: 'terra-world-pack', version: 1, root: '1/0/0',
    files: [{ path: 'world.pack', byteLength: offset }], resources,
    nodes: [
      { address: { level: 1, x: 0, z: 0 }, bounds: bounds(0, 0, 2), geometricError: 0, visual: 'root',
        children: ['0/0/0', '0/1/0', '0/1/1'] },
      { address: { level: 0, x: 0, z: 0 }, bounds: bounds(0, 0), geometricError: 0, visual: 'floor', collision: 'floor-col' },
      { address: { level: 0, x: 1, z: 0 }, bounds: bounds(1, 0), geometricError: 0, visual: 'undocumented' },
      { address: { level: 0, x: 1, z: 1 }, bounds: bounds(1, 1), geometricError: 0, visual: 'empty', collision: 'empty-col' },
    ],
  };
  const requests: string[] = [];
  return {
    manifest, requests,
    open: () => openTerraWorldPack(new URL('https://terra.invalid/world.json'), {
      async fetch(input, init) {
        if (String(input).endsWith('/world.json')) return Response.json(manifest);
        const range = new Headers(init?.headers).get('range');
        const index = resources.findIndex(block => range === 'bytes=' + block.offset + '-' + (block.offset + block.byteLength - 1));
        assert.ok(index >= 0, 'loads must request an authored pack block');
        const block = resources[index]!;
        requests.push(block.id);
        return new Response(payloads[index]!.slice(0), { status: 206, headers: {
          'Content-Range': 'bytes ' + block.offset + '-' + (block.offset + block.byteLength - 1) + '/' + offset,
        } });
      },
    }),
  };
}

async function advance(app: ReturnType<typeof createApp>, ready: () => boolean) {
  // Region loads await native SHA-256 work between runtime publication steps.
  const deadline = performance.now() + 5000;
  while (!ready()) {
    assert.ok(performance.now() < deadline, 'region publication did not settle');
    app.step(1 / 60);
    await delay(1);
  }
}

test('headless runtime streams CPU collision by independent demand and retires scoped hits', async () => {
  const pack = fixture(), provider = await pack.open();
  const collision = createTerraWorldCollision(provider);
  const app = createApp();
  let demand = false;
  const world = createWorldStreamingModule({
    provider, regions: collision.adapter,
    residency: { maxCpuBytes: 4096, maxGpuBytes: 0, maxConcurrentLoads: 2 },
    budget: { uploadBytes: 0, integrations: 2, loadStarts: 2 },
    sources: () => demand ? [{ id: 'physics', bounds: bounds(0, 0, 2), domains: ['collision'], priority: 1 }] : [],
  });
  const session = app.root.child('world session');
  app.use(world.module, { scope: session });
  try {
    assert.deepEqual(collision.raycast(world, down), { hit: undefined, complete: false, missingRegions: ['0/0/0'] });
    await setImmediate();
    assert.deepEqual(pack.requests, [], 'query must not trigger a load');

    const diagonal = { origin: [anchor + .25, 2, anchor + .625], direction: [1, 0, .8], maxDistance: 1.8 } as const;
    demand = true;
    await advance(app, () => collision.raycast(world, diagonal).complete);
    assert.deepEqual(pack.requests.sort(), ['empty-col', 'floor-col']);
    const result = collision.raycast(world, down);
    assert.equal(result.complete, true);
    assert.deepEqual(result.hit, {
      regionId: '0/0/0', resourceId: 'floor-col', distance: 3, point: [anchor + .375, 0, anchor + .375],
      normal: [0, 1, 0], triangleIndex: 0,
    });
    assert.equal(collision.raycast(world, { ...down, maxDistance: 2 }).hit, undefined);
    assert.equal(collision.raycast(world, { ...down, maxDistance: 3 }).hit?.distance, 3);
    assert.deepEqual(collision.raycast(world, { ...down, origin: [anchor + 1.5, 3, anchor + 1.5] }),
      { hit: undefined, complete: true, missingRegions: [] }, 'empty authored regions are known to have no hits');
    assert.deepEqual(collision.raycast(world, { ...down, origin: [anchor + 1.5, 3, anchor + .5] }).missingRegions, ['0/1/0']);
    assert.deepEqual(world.renderCut, []);

    demand = false;
    await advance(app, () => !collision.raycast(world, down).complete);
    assert.equal(collision.raycast(world, down).hit, undefined);
    demand = true;
    await advance(app, () => collision.raycast(world, down).hit?.distance === 3);
    session.dispose();
    await world.settle();
    assert.equal(collision.raycast(world, down).hit, undefined);
  } finally {
    app.dispose();
    await world.settle();
  }
});

test('a failed visual tile releases its budget and can be retried under continuous demand', async () => {
  const provider = await fixture().open(), app = createApp();
  let attempts = 0, errors = 0;
  const released: string[] = [];
  const world = createWorldStreamingModule({
    provider, renderer: {
      async loadWorldTile() { if (++attempts === 1) throw new Error('temporary upload failure'); },
      async releaseWorldTile(id) { released.push(id); }, setWorldRenderCut() {}, setWorldShadowCut() {},
    },
    camera: () => ({ kind: 'orthographic', viewHeight: 10, heightPx: 20 }),
    quality: { mergePx: 1, splitPx: 2 },
    residency: { maxCpuBytes: 1, maxGpuBytes: 1, maxConcurrentLoads: 1 },
    budget: { uploadBytes: 1, integrations: 1, loadStarts: 1 },
    onTileError() { errors++; },
  });
  app.use(world.module);
  try {
    await advance(app, () => errors === 1);
    assert.deepEqual(world.renderCut, []);
    assert.deepEqual(released, []);
    assert.equal(world.retry('root'), true);
    assert.equal(world.retry('root'), false);
    await advance(app, () => world.renderCut.includes('root'));
    assert.equal(attempts, 2);
    assert.equal(errors, 1);
  } finally { app.dispose(); await world.settle(); }
  assert.deepEqual(released, ['root']);
});

test('packed collision blocks use CPU budget and never go to the visual tile loader', async () => {
  const pack = fixture(), provider = await pack.open();
  const collision = createTerraWorldCollision(provider);
  const app = createApp();
  const rendered: string[] = [], released: string[] = [];
  const world = createWorldStreamingModule({
    provider, regions: collision.adapter,
    renderer: {
      async loadWorldTile(id) { rendered.push(id); },
      async releaseWorldTile(id) { released.push(id); },
      setWorldRenderCut() {}, setWorldShadowCut() {},
    },
    camera: () => ({ kind: 'orthographic', viewHeight: 10, heightPx: 20 }),
    quality: { mergePx: 1, splitPx: 2 },
    residency: { maxCpuBytes: 4096, maxGpuBytes: 4, maxConcurrentLoads: 2 },
    budget: { uploadBytes: 1, integrations: 2, loadStarts: 2 },
    sources: () => [{ id: 'physics', bounds: bounds(0, 0), domains: ['collision'], priority: 1 }],
  });
  app.use(world.module);
  try {
    await advance(app, () => world.renderCut.length === 1 && collision.raycast(world, down).complete);
    assert.deepEqual(rendered, ['root']);
    assert.ok(pack.requests.includes('floor-col'));
  } finally {
    app.dispose();
    await world.settle();
  }
  assert.deepEqual(released, ['root']);
});

test('collision pack references and understated CPU charges fail closed', async () => {
  const pack = fixture(true);
  const provider = await pack.open();
  const collision = createTerraWorldCollision(provider);
  await assert.rejects(collision.adapter.load('floor-col', new AbortController().signal), /CPU charge/);
  assert.throws(() => parseTerraWorldPackCatalog({
    ...pack.manifest, nodes: pack.manifest.nodes.map(node =>
      node.collision === 'floor-col' ? { ...node, collision: 'floor' } : node),
  }), /cell resources/);
  assert.throws(() => encodeTerraWorldCollisionMesh(new Float32Array(9), new Uint32Array([0, 1, 3])), /index/);
});

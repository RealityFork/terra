import assert from 'node:assert/strict';
import test from 'node:test';
import { setImmediate } from 'node:timers/promises';
import { TerraWorldResidencyManager, type TerraWorldResource } from '../src/terra/world/world-residency.ts';
import { planTerraWorldPrefetch } from '../src/terra/world/world-prefetch.ts';
import {
  TerraWorldHierarchy, terraWorldCellAddress, terraWorldCellKey, terraWorldRelativeOrigin, type TerraWorldNode,
} from '../src/terra/world/world-streaming-hierarchy.ts';

test('the render cut replaces the whole occupied child set and keeps hysteresis', () => {
  const children: TerraWorldNode[] = [
    { address: { level: 0, x: -2, z: 0 }, visual: 'west', collision: 'wall',
      bounds: { min: [-512, 0, 0], max: [-256, 60, 256] }, geometricError: 0 },
    { address: { level: 0, x: -1, z: 0 }, visual: 'east',
      bounds: { min: [-256, 0, 0], max: [0, 60, 256] }, geometricError: 0 },
  ];
  const root: TerraWorldNode = { address: { level: 1, x: -1, z: 0 }, visual: 'root', geometricError: 2,
    bounds: { min: [-512, 0, 0], max: [0, 60, 512] }, children: children.map(node => terraWorldCellKey(node.address)) };
  const hierarchy = new TerraWorldHierarchy([root, ...children], '1/-1/0');
  const select = (viewHeight: number) => hierarchy.select({ kind: 'orthographic', viewHeight, heightPx: 1000 },
    { mergePx: 1.5, splitPx: 2.5 });
  const ready = new Set(['root', 'west']);
  const cut = (selection: ReturnType<typeof select>) => selection.buildRenderCut(id => ready.has(id)).map(node => node.visual);
  const current = select(1000);
  assert.deepEqual(current.desired.map(node => node.visual), ['root']);
  const quality = { mergePx: 1.5, splitPx: 2.5 };
  const forecast = { kind: 'orthographic', viewHeight: 600, heightPx: 1000 } as const;
  const resources = [resource('root', 10), resource('west', 10, ['common']), resource('east', 10), resource('common', 8)];
  const predicted = planTerraWorldPrefetch(hierarchy, quality, current.demands,
    [{ secondsUntil: .5, camera: forecast }], new Map(resources.map(value => [value.id, value])),
    { maxResources: 2, maxCpuBytes: 20, maxGpuBytes: 10 });
  assert.deepEqual(predicted.map(node => node.id), ['east']);
  assert.deepEqual(select(1000).desired.map(node => node.visual), ['root']);
  const near = select(600);
  assert.deepEqual(near.desired.map(node => node.visual), ['west', 'east']);
  assert.deepEqual(cut(near), ['root']);
  ready.add('east');
  assert.deepEqual(cut(near), ['west', 'east']);
  assert.deepEqual(cut(select(1000)), ['west', 'east']);
  assert.deepEqual(cut(select(1500)), ['root']);
  assert.equal(hierarchy.query({ min: [-480, 15, 1], max: [-450, 20, 4] }, 0)[0]?.collision, 'wall');
  assert.deepEqual(hierarchy.query({ min: [-480, 70, 1], max: [-450, 80, 4] }, 0), []);
  assert.equal(terraWorldCellKey(terraWorldCellAddress(-256.001, 5, [0, 0], 256)), '0/-2/0');
  assert.equal(terraWorldRelativeOrigin([1e9 + .125, 0, 0], [1e9, 0, 0])[0], .125);
});

function resource(id: string, gpuBytes: number, dependencies?: string[]): TerraWorldResource {
  return { id, cpuBytes: gpuBytes * 2, gpuBytes, uploadBytes: gpuBytes, dependencies };
}

const budget = { uploadBytes: 30, integrations: 1, loadStarts: 4 };
const demand = (...ids: string[]) => ids.map((id, index) => ({ id, priority: ids.length - index }));

test('the current working set keeps priority over forecast downloads and reservations', async () => {
  const downloads: string[] = [];
  const manager = new TerraWorldResidencyManager([
    resource('root', 10), resource('forecast', 15), resource('urgent', 15), resource('needed', 15),
  ], { maxCpuBytes: 80, maxGpuBytes: 40, maxConcurrentLoads: 3 }, {
    async load(item) { downloads.push(item.id); return item.id; },
    integrate(_item, data) { return data; },
    retire() {},
  });
  try {
    manager.advance(demand('root'), budget, demand('forecast'));
    await setImmediate();
    assert.deepEqual(downloads, ['root', 'forecast']);
    manager.advance(demand('root', 'urgent', 'needed'), budget, demand('forecast'));
    await setImmediate();
    assert.deepEqual(downloads, ['root', 'forecast', 'urgent', 'needed']);
    assert.equal(manager.isReady('forecast'), false);
    assert.equal(manager.snapshot().gpuBytes, 40);
  } finally {
    await manager.dispose();
  }
});

test('a failed prefetch is retried once the resource is needed by the current frame', async () => {
  let attempts = 0;
  const needed = demand('tile');
  const manager = new TerraWorldResidencyManager([resource('tile', 10)],
    { maxCpuBytes: 20, maxGpuBytes: 10, maxConcurrentLoads: 2 }, {
      async load(item) {
        if (++attempts === 1) throw new Error('network');
        return item.id;
      },
      integrate(_item, data) { return data; },
      retire() {},
    });
  try {
    manager.advance([], budget, needed);
    await setImmediate();
    assert.equal(manager.snapshot().failures.size, 0);
    assert.equal(manager.advance([], budget, needed).started, 0);
    assert.equal(manager.advance(needed, budget, needed).started, 1);
    await setImmediate();
    manager.advance(needed, budget);
    assert.equal(manager.get('tile'), 'tile');
    assert.equal(attempts, 2);
  } finally {
    await manager.dispose();
  }
});

test('shared dependencies and retiring GPU bytes remain charged until retirement resolves', async () => {
  const loaded: string[] = [];
  const retiring = new Map<string, () => void>();
  const manager = new TerraWorldResidencyManager([
    resource('fallback', 10), resource('common', 10), resource('detail', 25, ['common']), resource('gi', 25, ['common']),
  ], { maxCpuBytes: 100, maxGpuBytes: 50, maxConcurrentLoads: 4 }, {
    async load(item) { loaded.push(item.id); return item.id; },
    integrate(item, data, dependencies) {
      if (item.dependencies?.length) assert.equal(dependencies.get('common'), 'common');
      return data;
    },
    retire(item) {
      if (item.id === 'detail') return new Promise(resolve => retiring.set(item.id, resolve));
    },
  });
  const wanted = demand('fallback', 'detail', 'gi');
  manager.advance(wanted, budget);
  await setImmediate();
  assert.deepEqual(manager.snapshot().phases, { loading: 0, staged: 2, resident: 0, retiring: 0 });
  assert.equal(manager.advance(wanted, { ...budget, uploadBytes: 9 }).integrated, 0);
  assert.equal(manager.advance(wanted, budget).integrated, 1);
  manager.advance(wanted, budget);
  await setImmediate();
  manager.advance(wanted, budget);
  assert.deepEqual(loaded, ['fallback', 'common', 'detail']);
  assert.equal(manager.snapshot().gpuBytes, 45);
  assert.equal(manager.advance(demand('fallback', 'gi'), budget).started, 0);
  await setImmediate();
  assert.equal(manager.snapshot().bytes.retiring.gpuBytes, 25);
  assert.equal(manager.isReady('common'), true);
  retiring.get('detail')!();
  await setImmediate();
  manager.advance(demand('fallback', 'gi'), budget);
  await setImmediate();
  manager.advance(demand('fallback', 'gi'), budget);
  assert.equal(manager.get('gi'), 'gi');
  assert.deepEqual(loaded, ['fallback', 'common', 'detail', 'gi']);
  await manager.dispose();
  assert.equal(manager.snapshot().gpuBytes, 0);
});

test('pending integration blocks dependent admission and retains its budget until cancellation settles', async () => {
  const starts: string[] = [], retired: string[] = [];
  let finish!: () => void;
  const manager = new TerraWorldResidencyManager([resource('root', 10), resource('child', 10, ['root'])],
    { maxCpuBytes: 40, maxGpuBytes: 20, maxConcurrentLoads: 2 }, {
      async load(item) { starts.push(item.id); return item.id; },
      integrate(_item, data) { return data; },
      integrationStatus() { return 'pending'; },
      async retire(item) { retired.push(item.id); await new Promise<void>(resolve => { finish = resolve; }); },
    });
  manager.advance(demand('child'), budget);
  await setImmediate();
  manager.advance(demand('child'), budget);
  manager.advance(demand('child'), budget);
  assert.deepEqual(starts, ['root']);
  assert.equal(manager.isReady('root'), false);
  assert.equal(manager.snapshot().bytes.reserved.gpuBytes, 10);
  manager.advance([], budget);
  await setImmediate();
  assert.equal(manager.snapshot().bytes.retiring.gpuBytes, 10);
  assert.deepEqual(retired, ['root']);
  finish();
  await manager.dispose();
  assert.equal(manager.snapshot().gpuBytes, 0);
});

test('a canceled load retains its reservation until the adapter settles', async () => {
  let complete!: (data: string) => void;
  let signal!: AbortSignal;
  const discarded: string[] = [];
  const manager = new TerraWorldResidencyManager([resource('old', 30), resource('next', 30)],
    { maxCpuBytes: 60, maxGpuBytes: 30, maxConcurrentLoads: 2 }, {
      load(item, token) {
        if (item.id === 'next') return Promise.resolve('next');
        signal = token;
        return new Promise(resolve => { complete = resolve; });
      },
      integrate(_item, data) { return data; },
      discard(_item, data) { discarded.push(data); },
      retire() {},
    });
  manager.advance(demand('old'), budget);
  await setImmediate();
  assert.equal(manager.advance(demand('next'), budget).started, 0);
  assert.equal(signal.aborted, true);
  assert.equal(manager.snapshot().bytes.reserved.gpuBytes, 30);
  complete('old payload');
  await setImmediate();
  assert.deepEqual(discarded, ['old payload']);
  assert.equal(manager.snapshot().gpuBytes, 0);
  manager.advance(demand('next'), budget);
  await setImmediate();
  manager.advance(demand('next'), budget);
  assert.equal(manager.get('next'), 'next');
  await manager.dispose();
});

test('dispose releases a staged child before its resident dependency', async () => {
  const cleaned: string[] = [];
  const manager = new TerraWorldResidencyManager([resource('shared', 10), resource('cell', 20, ['shared'])],
    { maxCpuBytes: 100, maxGpuBytes: 50, maxConcurrentLoads: 1 }, {
      async load(item) { return item.id; },
      integrate(_item, data) { return data; },
      discard(item) { cleaned.push(item.id); },
      retire(item) { cleaned.push(item.id); },
    });
  manager.advance(demand('cell'), budget);
  await setImmediate();
  manager.advance(demand('cell'), budget);
  await setImmediate();
  assert.equal(manager.snapshot().phases.staged, 1);
  await manager.dispose();
  assert.deepEqual(cleaned, ['cell', 'shared']);
});

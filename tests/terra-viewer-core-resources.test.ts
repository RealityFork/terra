import assert from 'node:assert/strict';
import test from 'node:test';
import { createViewerCoreResources, createViewerPublishedCoreOwner } from '../src/terra/viewer/viewer-core-resources.ts';

function makeDevice(options: { failBuffer?: number; specularUnavailable?: boolean } = {}) {
  Object.defineProperties(globalThis, {
    GPUBufferUsage: { configurable: true, value: { UNIFORM: 1, COPY_DST: 2 } },
    GPUShaderStage: { configurable: true, value: { VERTEX: 1, FRAGMENT: 2 } },
  });
  const buffers: Array<{ destroyed: boolean; destroy(): void }> = [];
  const writes: Uint8Array[] = [];
  const scopes: string[] = [];
  const device = {
    lost: new Promise(() => {}), limits: { maxBindGroups: options.specularUnavailable ? 3 : 4 },
    pushErrorScope: (scope: string) => scopes.push(scope), popErrorScope: async () => { scopes.pop(); return null; },
    createBuffer() {
      if (buffers.length === options.failBuffer) throw new Error('allocation failed');
      const buffer = { destroyed: false, destroy() { this.destroyed = true; } }; buffers.push(buffer); return buffer;
    },
    createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}), createBindGroup: () => ({}),
    queue: { writeBuffer(_buffer: unknown, _offset: number, data: ArrayBufferView) {
      writes.push(new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice());
    }, onSubmittedWorkDone: async () => undefined },
  } as unknown as GPUDevice;
  return { device, buffers, writes, scopes };
}
const sizes = { sceneUniformBytes: 112, shadowUniformBytes: 96, diffuseShUniformBytes: 160,
  materialUniformBytes: 160, modelUniformBytes: 144 };

test('published core detaches old buffers before waiting for fence and preserves replacement', async () => {
  const old = makeDevice();
  const candidate = await createViewerCoreResources(old.device, sizes, () => true);
  assert.equal(candidate.status, 'ready');
  if (candidate.status !== 'ready') return;
  const owner = createViewerPublishedCoreOwner();
  owner.install(candidate.owner);
  let resolve!: () => void;
  const fence = new Promise<void>(done => { resolve = done; });
  const retired = owner.retire(fence);
  assert.equal(owner.resources, undefined);
  const next = makeDevice();
  const replacement = await createViewerCoreResources(next.device, sizes, () => true);
  assert.equal(replacement.status, 'ready');
  if (replacement.status !== 'ready') return;
  owner.install(replacement.owner);
  assert.ok(old.buffers.every(buffer => !buffer.destroyed));
  resolve();
  await retired;
  assert.ok(old.buffers.every(buffer => buffer.destroyed));
  assert.ok(next.buffers.every(buffer => !buffer.destroyed));
  const release = owner.detach(); release(); release();
  assert.ok(next.buffers.every(buffer => buffer.destroyed));
});
test('transfers initialized core buffers while optional specular failure remains isolated', async () => {
  const mock = makeDevice({ specularUnavailable: true });
  const result = await createViewerCoreResources(mock.device, sizes, () => true);
  assert.equal(result.status, 'ready');
  if (result.status !== 'ready') return;
  const resources = result.owner.transfer();
  assert.ok(resources.specularError);
  assert.equal(resources.specularLayouts, undefined);
  const shadow = new Float32Array(mock.writes[0]!.buffer);
  assert.deepEqual(Array.from(shadow.slice(0, 16)), [1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
  assert.ok(Math.abs(shadow[16]! - 1 / Math.sqrt(3)) < 1e-6);
  await result.owner.dispose();
  assert.ok(mock.buffers.every(buffer => !buffer.destroyed), 'transferred buffers belong to caller');
  assert.equal(mock.scopes.length, 0);
});
test('partial and stale candidates release every created buffer', async () => {
  const partial = makeDevice({ failBuffer: 2 });
  await assert.rejects(createViewerCoreResources(partial.device, sizes, () => true), /allocation failed/);
  assert.ok(partial.buffers.every(buffer => buffer.destroyed));
  assert.equal(partial.scopes.length, 0);
  const stale = makeDevice();
  let checks = 0;
  const result = await createViewerCoreResources(stale.device, sizes, () => ++checks === 1);
  assert.equal(result.status, 'stale');
  assert.ok(stale.buffers.every(buffer => buffer.destroyed));
});

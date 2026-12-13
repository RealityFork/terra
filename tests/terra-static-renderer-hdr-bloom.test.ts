import test from 'node:test';
import assert from 'node:assert/strict';
import { createTerraStaticHdrBloomOwner } from '../src/terra/renderer/static/static-renderer-hdr-bloom.ts';
import { createTerraTextureBloom } from '../src/terra/postprocess/bloom-texture.ts';

function harness() {
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { TEXTURE_BINDING: 4 } });
  let lose!: () => void, release!: () => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { lose = () => resolve({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo); });
  let fence = Promise.resolve();
  const retired: number[] = [], created: number[] = [];
  const device = { lost, limits: { maxTextureDimension2D: 8192 }, queue: { onSubmittedWorkDone: () => fence } } as unknown as GPUDevice;
  const makeTarget = (width: number, height: number) => {
    const texture = { width, height, format: 'rgba16float', usage: 4 } as GPUTexture;
    return { texture, width, height, bytes: width * height * 8, view: {} as GPUTextureView };
  };
  const createBloom = (async (_device: GPUDevice, width: number, height: number) => {
    const id = created.push(width * height);
    return { width, height, outputView: {} as GPUTextureView, encode() {}, dispose() { retired.push(id); } };
  }) as any;
  return { device, makeTarget, createBloom, retired, created, lose, holdFence() {
    fence = new Promise<void>(resolve => { release = resolve; }); return () => release();
  }, failFence() { fence = Promise.reject(new Error('fence failure')); } };
}
const options = { threshold: 1, knee: .5, radius: 3, intensity: .7 };

test('bloom overlap admission, fence retirement and source identity', async () => {
  const h = harness(), owner = createTerraStaticHdrBloomOwner(h.device, { maxBytes: 456, options, createBloom: h.createBloom });
  const a = h.makeTarget(3, 3), b = h.makeTarget(4, 4), c = h.makeTarget(3, 3);
  assert.equal((await owner.prepare(a, () => true)).bytes, 200);
  const release = h.holdFence();
  const next = await owner.prepare(b, () => true);
  assert.equal(next.source, b.texture); assert.equal(owner.allocatedBytes, 456);
  const priorCount = h.created.length;
  await assert.rejects(owner.prepare(c, () => true), /budget/);
  assert.equal(h.created.length, priorCount);
  assert.deepEqual(h.retired, []);
  release(); await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(owner.allocatedBytes, 256); assert.deepEqual(h.retired, [1]);
  const disposal = owner.dispose(); await disposal;
  assert.deepEqual(h.retired, [1, 2]); assert.equal(owner.allocatedBytes, 0);
});

test('stale candidate is disposed and previous bloom remains active', async () => {
  const h = harness(); let deliver!: (value: any) => void, count = 0;
  const pending = new Promise<any>(resolve => { deliver = resolve; });
  const createBloom = ((...args: any[]) => ++count === 1 ? h.createBloom(...args) : pending) as any;
  const owner = createTerraStaticHdrBloomOwner(h.device, { maxBytes: 1024, options, createBloom });
  const first = await owner.prepare(h.makeTarget(3, 3), () => true);
  let current = true, destroyed = 0;
  const prep = owner.prepare(h.makeTarget(4, 4), () => current);
  await new Promise<void>(resolve => setImmediate(resolve));
  current = false; deliver({ outputView: {}, encode() {}, dispose() { destroyed++; } });
  await assert.rejects(prep, /stale/);
  assert.equal(owner.current, first); assert.equal(owner.allocatedBytes, 200); assert.equal(destroyed, 1);
  await owner.dispose();
});

test('initial bloom parameter scope failure destroys its allocated buffer', async () => {
  Object.defineProperty(globalThis, 'GPUTextureUsage', { configurable: true, value: { TEXTURE_BINDING: 4 } });
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { UNIFORM: 64, COPY_DST: 8 } });
  let destroyed = 0, pops = 0;
  const device = { limits: { maxTextureDimension2D: 1024 },
    createShaderModule() { return { async getCompilationInfo() { return { messages: [] }; } }; },
    pushErrorScope() {}, async popErrorScope() { return ++pops === 1 ? { message: 'injected validation' } : null; },
    createBuffer() { return { destroy() { destroyed++; } }; },
  } as unknown as GPUDevice;
  const texture = { width: 4, height: 4, format: 'rgba16float', usage: 4 } as GPUTexture;
  await assert.rejects(createTerraTextureBloom(device, 4, 4, texture, options), /validation/);
  assert.equal(destroyed, 1);
});

test('loss settles late candidate and preserves cleanup', async () => {
  const h = harness(); let deliver!: (value: any) => void;
  const pending = new Promise<any>(resolve => { deliver = resolve; });
  const owner = createTerraStaticHdrBloomOwner(h.device, { maxBytes: 1024, options, createBloom: (() => pending) as any });
  const prep = owner.prepare(h.makeTarget(3, 3), () => true);
  await new Promise<void>(resolve => setImmediate(resolve));
  h.lose();
  await assert.rejects(prep, /lost/);
  await owner.dispose();
  let destroyed = 0;
  deliver({ outputView: {}, encode() {}, dispose() { destroyed++; } });
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.equal(destroyed, 1); assert.equal(owner.allocatedBytes, 0);
});

test('rejected retirement fence retains bloom until device loss', async () => {
  const h = harness(), owner = createTerraStaticHdrBloomOwner(h.device, { maxBytes: 456, options, createBloom: h.createBloom });
  await owner.prepare(h.makeTarget(3, 3), () => true);
  h.failFence(); await owner.prepare(h.makeTarget(4, 4), () => true);
  await new Promise<void>(resolve => setImmediate(resolve));
  assert.deepEqual(h.retired, []); assert.equal(owner.allocatedBytes, 456);
  h.lose(); await owner.dispose();
  assert.equal(owner.allocatedBytes, 0); assert.deepEqual(h.retired.sort(), [1, 2]);
});

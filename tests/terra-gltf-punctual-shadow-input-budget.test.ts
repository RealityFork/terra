import assert from 'node:assert/strict';
import test from 'node:test';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  buildTerraPunctualLightDemoGlb,
} from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import {
  createTerraPunctualShadowSceneAdapter,
} from '../src/terra/gltf/lighting/gltf-punctual-shadow-scene-adapter.ts';

function rewriteGlbJson(
  source: ArrayBuffer | Uint8Array,
  mutate: (json: Record<string, unknown>) => void,
): Uint8Array<ArrayBuffer> {
  const parsed = parseGLB(source);
  const json = structuredClone(parsed.json);
  mutate(json);
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = (jsonBytes.byteLength + 3) & ~3;
  const bin = parsed.bin ?? new Uint8Array(new ArrayBuffer(0));
  const binLength = (bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + (binLength ? 8 + binLength : 0);
  const result = new Uint8Array(new ArrayBuffer(totalLength));
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(jsonBytes, 20);
  if (binLength) {
    const binHeader = 20 + jsonLength;
    view.setUint32(binHeader, binLength, true);
    view.setUint32(binHeader + 4, 0x004e4942, true);
    result.set(bin.subarray(0, Math.min(bin.byteLength, binLength)), binHeader + 8);
  }
  return result;
}

function preflightOnlyDevice() {
  let bufferCreations = 0;
  return {
    device: {
      lost: new Promise<GPUDeviceLostInfo>(() => {}),
      queue: {},
      limits: {},
      createBuffer() { bufferCreations++; throw new Error('preflight must reject before GPU allocation'); },
    } as unknown as GPUDevice,
    bufferCreations: () => bufferCreations,
  };
}

test('oversized GLB is rejected before parser import or GPU resource creation', async () => {
  const { device, bufferCreations } = preflightOnlyDevice();
  const oversized = new ArrayBuffer(32 * 1024 * 1024 + 1);
  await assert.rejects(
    createTerraPunctualShadowSceneAdapter(device, oversized),
    /32 MiB preflight limit/,
  );
  assert.equal(bufferCreations(), 0);
});

test('aggregate accessor decode estimate is bounded before scene controller allocation', async () => {
  const source = buildTerraPunctualLightDemoGlb();
  const oversizedAccessor = rewriteGlbJson(source, (json) => {
    const accessors = json.accessors as Array<Record<string, unknown>>;
    accessors[0] = { ...accessors[0], count: 20_000_000 };
  });
  const { device, bufferCreations } = preflightOnlyDevice();
  await assert.rejects(
    createTerraPunctualShadowSceneAdapter(device, oversizedAccessor),
    /decoded accessor aggregate exceeds the 24 MiB shadow import preflight limit/,
  );
  assert.equal(bufferCreations(), 0);
});

test('Uint8Array subclass cannot spoof the input byteLength or iterator to bypass the cap', async () => {
  class HostileView extends Uint8Array {
    *[Symbol.iterator](): IterableIterator<number> {
      for (let index = 0; index < 100_000; index++) yield 0;
    }
  }
  const backing = new ArrayBuffer(32 * 1024 * 1024 + 1);
  const hostile = new HostileView(backing);
  Object.defineProperty(hostile, 'byteLength', { get: () => 1 });
  const { device, bufferCreations } = preflightOnlyDevice();
  await assert.rejects(
    createTerraPunctualShadowSceneAdapter(device, hostile),
    /32 MiB preflight limit/,
  );
  assert.equal(bufferCreations(), 0);
});

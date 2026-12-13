import assert from 'node:assert/strict';
import test from 'node:test';
import { createTerraStaticShadowCasters, fitTerraStaticDirectionalShadow } from '../src/terra/renderer/static/static-renderer-shadow-casters.ts';
import type { StaticPrimitive } from '../src/terra/gltf/gltf-static-mesh.ts';

const primitive = {
  positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]),
  indices: new Uint32Array([0, 1, 2]),
} as StaticPrimitive;
function matrix(x = 0): Float32Array {
  const out = new Float32Array(16);
  out[0] = out[5] = out[10] = out[15] = 1;
  out[12] = x;
  return out;
}
function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>(done => { resolve = done; });
  return { promise, resolve };
}
function mockDevice() {
  Object.defineProperty(globalThis, 'GPUBufferUsage', { configurable: true, value: { VERTEX: 32, COPY_DST: 8 } });
  const buffers: any[] = [];
  let fence = Promise.resolve();
  let scope: Promise<null> = Promise.resolve(null);
  const device = {
    limits: { maxBufferSize: 4096 },
    pushErrorScope() {},
    popErrorScope() { return scope; },
    createBuffer(descriptor: GPUBufferDescriptor) {
      const buffer = { size: descriptor.size, data: new Uint8Array(descriptor.size), destroyed: 0,
        destroy() { this.destroyed += 1; } };
      buffers.push(buffer);
      return buffer;
    },
    queue: {
      writeBuffer(buffer: any, offset: number, data: ArrayBuffer, dataOffset: number, size: number) {
        buffer.data.set(new Uint8Array(data, dataOffset, size), offset);
      },
      onSubmittedWorkDone() { return fence; },
    },
  } as unknown as GPUDevice;
  return { device, buffers, setFence(value: Promise<void>) { fence = value; }, setScope(value: Promise<null>) { scope = value; } };
}
const caps = { maxCpuBytes: 1024, maxGpuBytes: 1024, isCurrent: () => true };

test('shared indexed geometry packs each effective instance and retires after a fence', async () => {
  const mock = mockDevice();
  const result = await createTerraStaticShadowCasters(mock.device, {
    ...caps, draws: [{ primitive, worldMatrix: matrix(2) }, { primitive, worldMatrix: matrix(-3) }],
  });
  assert.equal(result.state, 'ready', result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  assert.equal(result.vertexCount, 6);
  assert.deepEqual(Array.from(new Float32Array(mock.buffers[0].data.buffer)), [2, 0, 0, 3, 0, 0, 2, 1, 0, -3, 0, 0, -2, 0, 0, -3, 1, 0]);
  assert.deepEqual(result.center, [0, 0.5, 0]);
  const fence = deferred<void>();
  mock.setFence(fence.promise);
  const first = result.dispose();
  assert.equal(first, result.dispose());
  assert.equal(mock.buffers[0].destroyed, 0);
  fence.resolve();
  await first;
  assert.equal(mock.buffers[0].destroyed, 1);
});

test('caster ranges retain sidedness and mirrored instance orientation', async () => {
  const mock = mockDevice(), mirrored = matrix(1); mirrored[0] = -1;
  const result = await createTerraStaticShadowCasters(mock.device, { ...caps, draws: [
    { primitive, worldMatrix: matrix(), doubleSided: false },
    { primitive, worldMatrix: mirrored, doubleSided: false },
    { primitive, worldMatrix: mirrored, doubleSided: true },
    { primitive, worldMatrix: matrix() },
  ] });
  assert.equal(result.state, 'ready');
  if (result.state !== 'ready') return;
  assert.deepEqual(result.drawRanges, [
    { firstVertex: 0, vertexCount: 3, doubleSided: false, mirrored: false },
    { firstVertex: 3, vertexCount: 3, doubleSided: false, mirrored: true },
    { firstVertex: 6, vertexCount: 3, doubleSided: true, mirrored: true },
    { firstVertex: 9, vertexCount: 3, doubleSided: true, mirrored: false },
  ]);
  assert.ok(Object.isFrozen(result.drawRanges) && result.drawRanges.every(Object.isFrozen));
  await result.dispose();
});

test('mixed OPAQUE caster ranges preserve source winding after world expansion', async () => {
  const mock = mockDevice();
  const reverse = { ...primitive, indices:new Uint32Array([0,2,1]) } as StaticPrimitive;
  const mirrored = matrix(3); mirrored[0] = -1;
  const draws = [
    { primitive, worldMatrix:matrix(-3), doubleSided:false },
    { primitive, worldMatrix:mirrored, doubleSided:false },
    { primitive:reverse, worldMatrix:matrix(1), doubleSided:true },
    { primitive:reverse, worldMatrix:mirrored, doubleSided:true },
  ];
  const result = await createTerraStaticShadowCasters(mock.device,{ ...caps, draws });
  assert.equal(result.state,'ready',result.state === 'fallback' ? result.reason : '');
  if (result.state !== 'ready') return;
  const packed = new Float32Array(mock.buffers[0].data.buffer);
  for (let drawIndex=0;drawIndex<draws.length;drawIndex++) {
    const draw=draws[drawIndex]!, range=result.drawRanges[drawIndex]!;
    assert.equal(range.firstVertex,drawIndex*3); assert.equal(range.vertexCount,3);
    assert.equal(range.doubleSided,draw.doubleSided); assert.equal(range.mirrored,draw.worldMatrix[0]! < 0);
    for (let v=0;v<3;v++) {
      const index=draw.primitive.indices[v]!, p=index*3, out=(range.firstVertex+v)*3;
      assert.deepEqual(Array.from(packed.slice(out,out+3)),[
        draw.worldMatrix[0]! * draw.primitive.positions[p]! + draw.worldMatrix[12]!,
        draw.primitive.positions[p+1]!,draw.primitive.positions[p+2]!,
      ]);
    }
    const p=range.firstVertex*3;
    const signed=(packed[p+3]!-packed[p]!)*(packed[p+7]!-packed[p+1]!)-
      (packed[p+4]!-packed[p+1]!)*(packed[p+6]!-packed[p]!);
    const sourceSign=draw.primitive === reverse ? -1 : 1;
    assert.equal(Math.sign(signed),sourceSign * (range.mirrored ? -1 : 1));
  }
  await result.dispose();
});

test('budget and stale async candidates fail closed and release buffers', async () => {
  const mock = mockDevice();
  const draws = [{ primitive, worldMatrix: matrix() }];
  const budget = await createTerraStaticShadowCasters(mock.device, { ...caps, draws, maxCpuBytes: 71 });
  assert.equal(budget.state, 'fallback');
  assert.equal(mock.buffers.length, 0);
  let current = true;
  const scope = deferred<null>();
  mock.setScope(scope.promise);
  const pending = createTerraStaticShadowCasters(mock.device, { ...caps, draws, isCurrent: () => current });
  current = false;
  scope.resolve(null);
  assert.equal((await pending).state, 'fallback');
  assert.equal(mock.buffers[0].destroyed, 1);
});

test('directional shadow matrix covers bounds with WebGPU depth for arbitrary and vertical lights', () => {
  const center: [number, number, number] = [3, -2, 5], radius = 4;
  for (const light of [[0, 1, 0], [0, -1, 0], [1, 2, -3]]) {
    const m = fitTerraStaticDirectionalShadow(center, radius, light);
    const length = Math.hypot(...light);
    for (const side of [-1, 1]) {
      const point = center.map((value, axis) => value + side * radius * light[axis]! / length);
      const clip = [0, 1, 2, 3].map(row => m[row]! * point[0]! + m[4 + row]! * point[1]! +
        m[8 + row]! * point[2]! + m[12 + row]!);
      assert.ok(clip[3]! > 0);
      assert.ok(clip[0]! / clip[3]! >= -1 && clip[0]! / clip[3]! <= 1);
      assert.ok(clip[1]! / clip[3]! >= -1 && clip[1]! / clip[3]! <= 1);
      assert.ok(clip[2]! / clip[3]! >= 0 && clip[2]! / clip[3]! <= 1);
    }
  }
  assert.throws(() => fitTerraStaticDirectionalShadow(center, radius, [0, 0, 0]), /nonzero/);
  assert.throws(() => fitTerraStaticDirectionalShadow([1e30, 0, 0], 1, [0, 1, 0]), /representable|cover/);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  CLUSTER_CULL_INPUT_STRIDE_BYTES,
  CLUSTER_CULL_WGSL,
  DRAW_INDEXED_INDIRECT_STRIDE_BYTES,
  ClusterCullValidationError,
  packClusterCullInputUpdate,
  packClusterCullInputs,
  packFrustumPlanes,
  type ClusterCullInput,
  type FrustumPlane,
} from '../src/terra/geometry/cluster-cull-gpu.ts';

const planes: readonly FrustumPlane[] = [
  [1, 0, 0, 1],
  [-1, 0, 0, 1],
  [0, 1, 0, 1],
  [0, -1, 0, 1],
  [0, 0, 1, 0],
  [0, 0, -1, 1],
];

function readInput(bytes: Uint8Array, index: number) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const base = index * CLUSTER_CULL_INPUT_STRIDE_BYTES;
  return {
    center: [
      view.getFloat32(base, true),
      view.getFloat32(base + 4, true),
      view.getFloat32(base + 8, true),
    ],
    radius: view.getFloat32(base + 12, true),
    firstIndex: view.getUint32(base + 16, true),
    indexCount: view.getUint32(base + 20, true),
    reserved: [view.getUint32(base + 24, true), view.getUint32(base + 28, true)],
  };
}

test('packs two cluster records at the documented 32-byte mixed-float/u32 layout', () => {
  const clusters: readonly ClusterCullInput[] = [
    { center: [0.1, -2, 0.3], radius: 0.25, firstIndex: 12, indexCount: 6 },
    { center: [4, 5, 6], radius: 1.5, firstIndex: 18, indexCount: 3 },
  ];
  const packed = packClusterCullInputs(clusters);

  assert.equal(CLUSTER_CULL_INPUT_STRIDE_BYTES, 32);
  assert.equal(packed.byteLength, 64);
  const first = readInput(packed, 0);
  const second = readInput(packed, 1);
  assert.deepEqual(first.center, [Math.fround(0.1), -2, Math.fround(0.3)]);
  assert.ok(first.radius >= 0.25);
  assert.ok(Math.hypot(
    first.center[0]! - 0.1,
    first.center[1]! + 2,
    first.center[2]! - 0.3,
  ) <= first.radius);
  assert.deepEqual([first.firstIndex, first.indexCount, ...first.reserved], [12, 6, 0, 0]);
  assert.deepEqual(second, {
    center: [4, 5, 6],
    radius: Math.fround(1.5),
    firstIndex: 18,
    indexCount: 3,
    reserved: [0, 0],
  });
  assert.equal(DRAW_INDEXED_INDIRECT_STRIDE_BYTES, 20);
  assert.equal(DRAW_INDEXED_INDIRECT_STRIDE_BYTES % 4, 0);
});

test('updates sphere data only when the cluster count and draw ranges remain fixed', () => {
  const original: readonly ClusterCullInput[] = [
    { center: [0, 0, 0], radius: 1, firstIndex: 0, indexCount: 3 },
    { center: [4, 0, 0], radius: 2, firstIndex: 3, indexCount: 6 },
  ];
  const layout = original.map(({ firstIndex, indexCount }) => ({ firstIndex, indexCount }));
  const originalBytes = packClusterCullInputs(original);
  const snapshot = originalBytes.slice();
  const updated = [
    { ...original[0]!, center: [10, 1, 2] as const, radius: 0.5 },
    { ...original[1]!, center: [-7, 0, 1] as const, radius: 3 },
  ];

  const updatedBytes = packClusterCullInputUpdate(updated, layout);
  assert.deepEqual([readInput(updatedBytes, 0).firstIndex, readInput(updatedBytes, 0).indexCount], [0, 3]);
  assert.deepEqual([readInput(updatedBytes, 1).firstIndex, readInput(updatedBytes, 1).indexCount], [3, 6]);
  assert.deepEqual(readInput(updatedBytes, 0).center, [10, 1, 2]);
  assert.deepEqual(readInput(updatedBytes, 1).center, [-7, 0, 1]);
  assert.throws(() => packClusterCullInputUpdate(updated.slice(0, 1), layout), /count must match/);
  assert.throws(() => packClusterCullInputUpdate(null as never, layout), /count must match/);
  assert.throws(() => packClusterCullInputUpdate([
    updated[0]!, { ...updated[1]!, firstIndex: 6 },
  ], layout), /preserve firstIndex\/indexCount/);
  assert.throws(() => packClusterCullInputUpdate([
    updated[0]!, { ...updated[1]!, indexCount: 3 },
  ], layout), /preserve firstIndex\/indexCount/);
  assert.throws(() => packClusterCullInputUpdate([
    updated[0]!, { ...updated[1]!, radius: Number.NaN },
  ], layout), /radius/);
  assert.deepEqual(originalBytes, snapshot, 'failed packing cannot mutate the currently uploaded input snapshot');
});

test('packs six normalized inward planes as 96 bytes of aligned vec4<f32>', () => {
  const packed = packFrustumPlanes(planes);
  assert.equal(packed.byteLength, 96);
  const view = new DataView(packed.buffer, packed.byteOffset, packed.byteLength);
  assert.deepEqual(
    Array.from({ length: 6 }, (_, i) => Array.from({ length: 4 }, (_, j) => view.getFloat32(i * 16 + j * 4, true))),
    planes,
  );
});

test('keeps a tangent sphere visible with an accepted f32 plane-normal deviation', () => {
  assert.match(CLUSTER_CULL_WGSL, /radius \* length\(plane\.xyz\)/);
  assert.match(CLUSTER_CULL_WGSL, /signedDistance < -planeRadius - margin/);

  const packed = packFrustumPlanes([[1.0009, 0, 0, 0], ...planes.slice(1)]);
  const normalX = new DataView(packed.buffer, packed.byteOffset, packed.byteLength).getFloat32(0, true);
  const centerX = -1;
  const radius = 1;
  const signedDistance = normalX * centerX;
  const planeRadius = radius * Math.hypot(normalX, 0, 0);
  const conservativeMagnitude = Math.abs(normalX * centerX) + planeRadius + 1;
  const conservativeMargin = conservativeMagnitude * 0.000001;
  const legacyMargin = (Math.abs(normalX * centerX) + radius + 1) * 0.000001;

  assert.ok(signedDistance < -radius - legacyMargin, 'legacy unscaled-radius threshold would cull this tangent sphere');
  assert.ok(signedDistance >= -planeRadius - conservativeMargin, 'scaled plane radius keeps the tangent sphere');
  assert.match(CLUSTER_CULL_WGSL, /magnitude \* 0\.000001/);
  assert.match(CLUSTER_CULL_WGSL, /firstInstance = 0u/);
  assert.match(CLUSTER_CULL_WGSL, /baseVertex = 0/);
  assert.equal(DRAW_INDEXED_INDIRECT_STRIDE_BYTES, 5 * Uint32Array.BYTES_PER_ELEMENT);
});

test('rejects malformed cluster ranges, non-finite bounds, and malformed planes', () => {
  const valid: ClusterCullInput = {
    center: [0, 0, 0],
    radius: 0.5,
    firstIndex: 0,
    indexCount: 3,
  };
  assert.throws(() => packClusterCullInputs([]), ClusterCullValidationError);
  assert.throws(() => packClusterCullInputs([{ ...valid, center: [0, 1] as unknown as [number, number, number] }]), /three values/);
  assert.throws(() => packClusterCullInputs([{ ...valid, radius: Number.NaN }]), /radius/);
  assert.throws(() => packClusterCullInputs([{ ...valid, center: [Infinity, 0, 0] }]), /center.x/);
  assert.throws(() => packClusterCullInputs([{ ...valid, firstIndex: -1 }]), /firstIndex/);
  assert.throws(() => packClusterCullInputs([{ ...valid, indexCount: 4 }]), /multiple of three/);
  assert.throws(() => packClusterCullInputs([{ ...valid, indexCount: 0 }]), /multiple of three/);
  assert.throws(() => packFrustumPlanes(planes.slice(0, 5)), /exactly six/);
  assert.throws(() => packFrustumPlanes([
    [2, 0, 0, 1], ...planes.slice(1),
  ]), /normalized/);
  assert.throws(() => packFrustumPlanes([
    [Number.NaN, 0, 0, 1], ...planes.slice(1),
  ]), /finite/);
});

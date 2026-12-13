import assert from 'node:assert/strict';
import test from 'node:test';
import { computeSsaoReference, type SsaoInput } from '../src/terra/postprocess/ssao.ts';

const width = 32;
const height = 24;
const pixels = width * height;
const projection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -1 / 9, 0,
  0, 0, -1 / 9, 1,
]);
const inverseProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, -9, 0,
  0, 0, -1, 1,
]);
const normals = new Float32Array(pixels * 3);
for (let i = 0; i < pixels; i += 1) normals.set([0, 0, 1], i * 3);
function makeInput(depth: Float32Array): SsaoInput {
  return { width, height, depth, normals, projection, inverseProjection };
}
const options = { radius: 0.75, bias: 0.02 };
const center = 12 * width + 15;

test('background and flat depth return unoccluded AO, including image borders', () => {
  const emptyNormals = new Float32Array(pixels * 3);
  const empty = computeSsaoReference({ ...makeInput(new Float32Array(pixels).fill(1)), normals: emptyNormals }, options);
  assert.ok(empty.every((value) => value === 1));
  const flat = computeSsaoReference(makeInput(new Float32Array(pixels).fill(4 / 9)), options);
  assert.equal(flat[center], 1);
  assert.equal(flat[12 * width], 1);
  assert.equal(flat[12 * width + width - 1], 1);
});

test('nearby foreground depth lowers AO; radius and bias affect the result', () => {
  const depth = new Float32Array(pixels).fill(4 / 9);
  depth[12 * width + 21] = 3.3 / 9;
  const defaultAo = computeSsaoReference(makeInput(depth), options);
  const smallRadius = computeSsaoReference(makeInput(depth), { radius: 0.2, bias: 0.02 });
  const largerBias = computeSsaoReference(makeInput(depth), { radius: 0.75, bias: 0.2 });
  assert.ok(defaultAo[center]! < 1, `expected occlusion at receiver, got ${defaultAo[center]}`);
  assert.ok(smallRadius[center]! > defaultAo[center]!);
  assert.ok(largerBias[center]! > defaultAo[center]!);
});

test('background disocclusion removes the local occluder contribution', () => {
  const depth = new Float32Array(pixels).fill(4 / 9);
  depth[12 * width + 21] = 3.3 / 9;
  const occluded = computeSsaoReference(makeInput(depth), options);
  depth[12 * width + 21] = 1;
  const disoccluded = computeSsaoReference(makeInput(depth), options);
  assert.ok(occluded[center]! < 1);
  assert.equal(disoccluded[center], 1);
  assert.ok(disoccluded.every((value) => Number.isFinite(value) && value >= 0 && value <= 1));
});

test('rejects malformed buffers, normals, projection pairs and parameters', () => {
  const validDepth = new Float32Array(pixels).fill(4 / 9);
  assert.throws(() => computeSsaoReference({ ...makeInput(validDepth), width: 31 }, options), /depth|normals/);
  assert.throws(() => computeSsaoReference({ ...makeInput(validDepth), depth: new Float32Array(2) }, options), /depth/);
  const zeroNormals = new Float32Array(pixels * 3);
  assert.throws(() => computeSsaoReference({ ...makeInput(validDepth), normals: zeroNormals }, options), /normal/);
  assert.throws(() => computeSsaoReference({ ...makeInput(validDepth), projection: new Float32Array(16) }, options), /inverse/);
  assert.throws(() => computeSsaoReference(makeInput(validDepth), { radius: 0, bias: 0 }), /radius/);
  assert.throws(() => computeSsaoReference(makeInput(validDepth), { radius: 1, bias: 1 }), /bias/);
  const badDepth = validDepth.slice();
  badDepth[0] = Number.NaN;
  assert.throws(() => computeSsaoReference(makeInput(badDepth), options), /depth/);
  const badNormal = normals.slice();
  badNormal[0] = Number.NaN;
  assert.throws(() => computeSsaoReference({ ...makeInput(validDepth), normals: badNormal }, options), /normal/);
});

test('finite perspective projection reconstructs forward WebGPU ZO depth and responds to a near patch', () => {
  const near = 1;
  const far = 20;
  const focal = 1 / Math.tan(Math.PI / 6);
  const aspect = width / height;
  const a = far / (near - far);
  const b = (near * far) / (near - far);
  const perspectiveProjection = new Float32Array([
    focal / aspect, 0, 0, 0,
    0, focal, 0, 0,
    0, 0, a, -1,
    0, 0, b, 0,
  ]);
  const perspectiveInverse = new Float32Array([
    aspect / focal, 0, 0, 0,
    0, 1 / focal, 0, 0,
    0, 0, 0, 1 / b,
    0, 0, -1, a / b,
  ]);
  const depthFromViewZ = (viewZ: number): number => far / (far - near) * (1 - near / -viewZ);
  const flat = new Float32Array(pixels).fill(depthFromViewZ(-5));
  const flatAo = computeSsaoReference(
    { ...makeInput(flat), projection: perspectiveProjection, inverseProjection: perspectiveInverse },
    options,
  );
  assert.ok(Math.abs(flatAo[center]! - 1) < 1e-6);
  const occluder = flat.slice();
  for (let y = 9; y <= 15; y += 1) {
    for (let x = 17; x <= 22; x += 1) occluder[y * width + x] = depthFromViewZ(-4.3);
  }
  const tiltedNormals = normals.slice();
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    tiltedNormals.set([0.35, 0, Math.sqrt(1 - 0.35 * 0.35)], pixel * 3);
  }
  const perspectiveInput = {
    ...makeInput(occluder),
    projection: perspectiveProjection,
    inverseProjection: perspectiveInverse,
    normals,
  };
  const ao = computeSsaoReference(perspectiveInput, options);
  const smallerRadius = computeSsaoReference(perspectiveInput, { radius: 0.2, bias: 0.02 });
  const largerBias = computeSsaoReference(perspectiveInput, { radius: 0.75, bias: 0.2 });
  assert.ok(ao[center]! < 1, `perspective receiver should be occluded, got ${ao[center]}`);
  assert.ok(smallerRadius[center]! > ao[center]!);
  assert.ok(largerBias[center]! > ao[center]!);
});

test('rejects reverse-Z projection', () => {
  const reverseProjection = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1 / 9, 0,
    0, 0, 10 / 9, 1,
  ]);
  const reverseInverse = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 9, 0,
    0, 0, -10, 1,
  ]);
  assert.throws(() => computeSsaoReference({
    ...makeInput(new Float32Array(pixels).fill(0.5)),
    projection: reverseProjection,
    inverseProjection: reverseInverse,
  }, options), /reverse-Z/);
});

test('rejects an infinite-far perspective projection', () => {
  const infiniteFarProjection = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, -1, -1,
    0, 0, -1, 0,
  ]);
  const infiniteFarInverse = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 0, -1,
    0, 0, -1, 1,
  ]);
  const depth = new Float32Array(pixels).fill(0.5);
  const input: SsaoInput = {
    ...makeInput(depth),
    projection: infiniteFarProjection,
    inverseProjection: infiniteFarInverse,
  };
  assert.throws(() => computeSsaoReference(input, options), /finite-far.*infinite-far/);
});

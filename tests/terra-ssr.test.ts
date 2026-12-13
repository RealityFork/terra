import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TERRA_SSR_MAX_STEPS,
  TERRA_SSR_MAX_PIXELS,
  TERRA_SSR_ROUGHNESS_FADE_START,
  TERRA_SSR_ROUGHNESS_FADE_END,
  TerraSsrError,
  terraSsrCpu,
  validateTerraSsrCapacity,
  validateTerraSsrOptions,
  type TerraSsrCpuInput,
  type TerraSsrOptions,
} from '../src/terra/postprocess/ssr.ts';

const width = 64;
const height = 32;
const near = 1;
const far = 10;
const perspectiveZ = far / (near - far);
const perspectiveW = far * near / (near - far);
const projection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, perspectiveZ, -1,
  0, 0, perspectiveW, 0,
]);
const inverseProjection = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 0, 1 / perspectiveW,
  0, 0, -1, perspectiveZ / perspectiveW,
]);
const options: TerraSsrOptions = {
  maxSteps: 64,
  maxDistance: 3,
  stepLength: 0.05,
  thickness: 0.05,
  selfBias: 0.25,
  strength: 0.8,
  edgeFadePixels: 0,
  roughness: TERRA_SSR_ROUGHNESS_FADE_START,
};

function makeInput(): TerraSsrCpuInput {
  const depth = new Float32Array(width * height).fill(1);
  const normals = new Float32Array(width * height * 3);
  const hdr = new Float32Array(width * height * 4);
  const normal = [Math.sqrt(0.75), 0, 0.5] as const;
  const centerNdcX = ((20 + 0.5) / width) * 2 - 1;
  const centerNdcY = 1 - ((16 + 0.5) / height) * 2;
  const centerPoint = [centerNdcX * 2, centerNdcY * 2, -2] as const;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixel = y * width + x;
      const ndcX = ((x + 0.5) / width) * 2 - 1;
      const ndcY = 1 - ((y + 0.5) / height) * 2;
      const ray = [ndcX, ndcY, -1];
      const numerator = normal[0] * centerPoint[0] + normal[2] * centerPoint[2];
      const denominator = normal[0] * ray[0] + normal[2] * ray[2];
      const distance = numerator / denominator;
      const viewZ = -distance;
      const clipZ = perspectiveZ * viewZ + perspectiveW;
      const sceneDepth = clipZ / distance;
      if (sceneDepth >= 0 && sceneDepth < 1) depth[pixel] = sceneDepth;
      normals.set(normal, pixel * 3);
      hdr.set([0.05, 0.1, 0.2, 1], pixel * 4);
    }
  }
  // Source plane is positioned on the reflected ray from pixel (20,16).
  const view = [-centerPoint[0], -centerPoint[1], -centerPoint[2]];
  const viewLength = Math.hypot(...view);
  const incident = view.map((value) => -value / viewLength);
  const dot = incident[0]! * normal[0] + incident[2]! * normal[2];
  const ray = [
    incident[0]! - 2 * dot * normal[0],
    incident[1]!,
    incident[2]! - 2 * dot * normal[2],
  ];
  const rayLength = Math.hypot(...ray);
  const hitPoint = centerPoint.map((value, axis) => value + ray[axis]! / rayLength * 2);
  const hitDistance = -hitPoint[2]!;
  const hitDepth = (perspectiveZ * hitPoint[2]! + perspectiveW) / hitDistance;
  const hitNdcX = hitPoint[0]! / hitDistance;
  const hitNdcY = hitPoint[1]! / hitDistance;
  const hitX = Math.floor((hitNdcX * 0.5 + 0.5) * width);
  const hitY = Math.floor((0.5 - hitNdcY * 0.5) * height);
  const hit = hitY * width + hitX;
  depth[hit] = hitDepth;
  normals.set([0, 0, 1], hit * 3);
  hdr.set([3, 0.25, 0.05, 1], hit * 4);
  return { width, height, depth, normals, hdr, projection, inverseProjection };
}

test('SSR capacity and option contracts are bounded', () => {
  assert.deepEqual(
    validateTerraSsrCapacity(65, 33, {
      maxTextureDimension2D: 1024,
      maxUniformBufferBindingSize: 256,
      maxComputeWorkgroupsPerDimension: 128,
      maxSampledTexturesPerShaderStage: 16,
      maxStorageTexturesPerShaderStage: 4,
    }),
    { pixelCount: 2145, workgroupsX: 9, workgroupsY: 5 },
  );
  assert.throws(() => validateTerraSsrCapacity(2049, 1024, {
    maxTextureDimension2D: 4096,
    maxUniformBufferBindingSize: 256,
    maxComputeWorkgroupsPerDimension: 1024,
    maxSampledTexturesPerShaderStage: 16,
    maxStorageTexturesPerShaderStage: 4,
  }), TerraSsrError);
  assert.throws(() => validateTerraSsrOptions({ ...options, maxSteps: TERRA_SSR_MAX_STEPS + 1 }), TerraSsrError);
  assert.throws(() => validateTerraSsrOptions({ ...options, selfBias: 0 }), TerraSsrError);
  assert.throws(() => validateTerraSsrOptions({ ...options, selfBias: 0.02 }), TerraSsrError);
  assert.throws(() => validateTerraSsrOptions({ ...options, maxDistance: 1e30 }), TerraSsrError);
  assert.equal(TERRA_SSR_MAX_PIXELS, 2_097_152);
});

test('roughness fades hit confidence at bounded endpoints without blurring hit radiance', () => {
  const input = makeInput();
  const pixel = (16 * width + 20) * 4;
  const low = terraSsrCpu(input, { ...options, roughness: TERRA_SSR_ROUGHNESS_FADE_START });
  const midRoughness = (TERRA_SSR_ROUGHNESS_FADE_START + TERRA_SSR_ROUGHNESS_FADE_END) * 0.5;
  const mid = terraSsrCpu(input, { ...options, roughness: midRoughness });
  const high = terraSsrCpu(input, { ...options, roughness: TERRA_SSR_ROUGHNESS_FADE_END });
  assert.ok(low[pixel + 3]! > 0);
  assert.ok(Math.abs(mid[pixel + 3]! - low[pixel + 3]! * 0.5) < 1e-6,
    'smoothstep midpoint should halve confidence');
  assert.equal(mid[pixel]!, low[pixel]!, 'roughness fade must not blur or replace sampled RGB');
  assert.equal(high[pixel + 3], 0, 'fade end returns zero confidence');
  assert.deepEqual(Array.from(high.slice(pixel, pixel + 4)), [0, 0, 0, 0]);
  assert.deepEqual(Array.from(terraSsrCpu(input, { ...options, roughness: 1 }).slice(pixel, pixel + 4)), [0, 0, 0, 0]);
  for (const roughness of [-Number.EPSILON, Number.NaN, 1 + Number.EPSILON]) {
    assert.throws(() => validateTerraSsrOptions({ ...options, roughness }), TerraSsrError);
  }
});

test('CPU reference finds geometry radiance along the reflected ray', () => {
  const output = terraSsrCpu(makeInput(), options);
  const receiver = (16 * width + 20) * 4;
  assert.ok(output[receiver]! > 2.9, 'hit layer should carry the red HDR source radiance');
  assert.ok(output[receiver + 1]! > 0.24);
  assert.ok(output[receiver + 2]! > 0.04);
  assert.ok(output[receiver + 3]! > 0 && output[receiver + 3]! <= options.strength);
});

test('background, back-facing rays, misses and edge confidence return no substitute color', () => {
  const input = makeInput();
  const output = terraSsrCpu(input, options);
  const backgroundPixel = 0;
  assert.deepEqual(Array.from(output.slice(backgroundPixel * 4, backgroundPixel * 4 + 4)), [0, 0, 0, 0]);

  const backFacing = makeInput();
  for (let pixel = 0; pixel < width * height; pixel += 1) backFacing.normals.set([0, 0, -1], pixel * 3);
  const backOutput = terraSsrCpu(backFacing, options);
  assert.deepEqual(Array.from(backOutput.slice((16 * width + 20) * 4, (16 * width + 20) * 4 + 4)), [0, 0, 0, 0]);

  const miss = makeInput();
  miss.depth.fill(5 / 9); // Flat z=-2 plane with a +Z normal reflects toward the camera.
  for (let pixel = 0; pixel < width * height; pixel += 1) miss.normals.set([0, 0, 1], pixel * 3);
  const missOutput = terraSsrCpu(miss, options);
  assert.deepEqual(Array.from(missOutput.slice((16 * width + 20) * 4, (16 * width + 20) * 4 + 4)), [0, 0, 0, 0]);

  const selfSurface = makeInput();
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    if (selfSurface.hdr[pixel * 4]! > 1) {
      selfSurface.depth[pixel] = 1;
      selfSurface.normals.fill(0, pixel * 3, pixel * 3 + 3);
      selfSurface.hdr.fill(0, pixel * 4, pixel * 4 + 4);
    }
  }
  const selfOutput = terraSsrCpu(selfSurface, options);
  assert.deepEqual(Array.from(selfOutput.slice((16 * width + 20) * 4, (16 * width + 20) * 4 + 4)), [0, 0, 0, 0],
    'receiver must not reflect its own depth surface');

  const edgeMiss = { ...makeInput(), depth: new Float32Array(width * height).fill(1), normals: new Float32Array(width * height * 3), hdr: new Float32Array(width * height * 4) };
  const edgePixel = 16 * width + 60;
  const edgeDepth = 5 / 9;
  edgeMiss.depth[edgePixel] = edgeDepth;
  const pixelNdcX = ((60 + 0.5) / width) * 2 - 1;
  const pixelNdcY = 1 - ((16 + 0.5) / height) * 2;
  const surface = [pixelNdcX * 2, pixelNdcY * 2, -2];
  const incident = [-surface[0], -surface[1], -surface[2]];
  const incidentLength = Math.hypot(...incident);
  for (let axis = 0; axis < 3; axis += 1) incident[axis] = incident[axis]! / incidentLength;
  const wantedRay = [1, 0, 0];
  const edgeNormal = [incident[0]! - wantedRay[0]!, incident[1]! - wantedRay[1]!, incident[2]! - wantedRay[2]!];
  const edgeNormalLength = Math.hypot(...edgeNormal);
  let facingNormal = edgeNormal.map((value) => value / edgeNormalLength);
  if (facingNormal[0]! * -incident[0]! + facingNormal[1]! * -incident[1]! + facingNormal[2]! * -incident[2]! < 0) {
    facingNormal = facingNormal.map((value) => -value);
  }
  edgeMiss.normals.set(facingNormal, edgePixel * 3);
  edgeMiss.hdr.set([0.2, 0.2, 0.2, 1], edgePixel * 4);
  const edgeOutput = terraSsrCpu(edgeMiss, options);
  assert.deepEqual(Array.from(edgeOutput.slice(edgePixel * 4, edgePixel * 4 + 4)), [0, 0, 0, 0],
    'ray leaving the viewport must return a miss without edge clamping');

  const faded = terraSsrCpu(input, { ...options, edgeFadePixels: 64 });
  const receiver = (16 * width + 20) * 4;
  assert.ok(faded[receiver + 3]! < output[receiver + 3]!, 'edge fade should reduce hit confidence');
  assert.equal(faded[receiver]!, output[receiver]!, 'confidence fade must not alter sampled radiance');
});

test('CPU reference rejects malformed matrices, array sizes and non-finite source values', () => {
  const input = makeInput();
  assert.throws(() => terraSsrCpu({ ...input, projection: [1, 2] }, options), TerraSsrError);
  const reverseZ = new Float32Array(input.projection);
  reverseZ[11] = 1;
  assert.throws(() => terraSsrCpu({ ...input, projection: reverseZ }, options), TerraSsrError);
  const mismatchedInverse = new Float32Array(input.inverseProjection);
  mismatchedInverse[0] = 2;
  assert.throws(() => terraSsrCpu({ ...input, inverseProjection: mismatchedInverse }, options), TerraSsrError);
  assert.throws(() => terraSsrCpu({ ...input, depth: new Float32Array(1) }, options), TerraSsrError);
  assert.throws(() => terraSsrCpu({
    ...input,
    width: 1.5,
    height: 2,
    depth: new Float32Array(3).fill(1),
    normals: new Float32Array(9),
    hdr: new Float32Array(12),
  }, options), TerraSsrError, 'CPU input dimensions must be positive integers like the GPU path');
  assert.throws(() => terraSsrCpu({ ...input, width: 0 }, options), TerraSsrError);
  const invalid = makeInput();
  invalid.hdr[0] = Number.NaN;
  assert.throws(() => terraSsrCpu(invalid, options), TerraSsrError);
});

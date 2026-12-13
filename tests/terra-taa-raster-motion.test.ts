import assert from 'node:assert/strict';
import test from 'node:test';
import {
  packTerraTaaRasterMotionMatrices,
  rasterizeTerraTaaGBufferReference,
  rasterizeTerraTaaMotionReference,
  TERRA_TAA_RASTER_MOTION_MAX_BYTES,
  TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES,
  validateTerraTaaRasterMotionGpuLimits,
  validateTerraTaaRasterMotionInput,
  type TerraTaaRasterMotionInput,
} from '../src/terra/postprocess/taa-raster-motion.ts';
import { TERRA_TAA_MOTION_INVALID_SENTINEL } from '../src/terra/postprocess/taa-motion-vectors.ts';

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function perspectiveLike(): Float32Array {
  // x'=x, y'=y, z'=z-0.1, w'=z. This gives valid 0..1 depth and a
  // simple perspective divisor for checking the perspective varying.
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 1,
    0, 0, -0.1, 0,
  ]);
}
function translatedX(value: number): Float32Array {
  const matrix = identity();
  matrix[12] = value;
  return matrix;
}
function scene(overrides: Partial<TerraTaaRasterMotionInput> = {}): TerraTaaRasterMotionInput {
  return {
    width: 8,
    height: 8,
    // Far triangle first, then a nearer triangle with the same projected
    // footprint. The depth test must retain near motion in their overlap.
    positions: new Float32Array([
      -1, -1, 2,  1, -1, 2,  0, 1, 2,
      -0.5, -0.5, 1,  0.5, -0.5, 1,  0, 0.5, 1,
      -1.1, -0.5, 1, -1.1, -1, 2, -3, 1.6, 4,
    ]),
    indices: new Uint16Array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
    currentModel: translatedX(0.2),
    previousModel: identity(),
    currentViewProjection: perspectiveLike(),
    previousViewProjection: perspectiveLike(),
    ...overrides,
  };
}

test('perspective previous-clip interpolation produces depth-dependent backward motion', () => {
  const result = rasterizeTerraTaaMotionReference(scene());
  const nearCenter = (4 * 8 + 4) * 2;
  const farOnly = (4 * 8 + 3) * 2;
  assert.ok(Math.abs(result[nearCenter]! - -0.8) < 1e-5, 'near surface should win depth and move about -0.8 pixels');
  assert.ok(Math.abs(result[nearCenter + 1]!) < 1e-5);
  assert.ok(Math.abs(result[farOnly]! - -0.4) < 1e-5, 'far-only region should retain its perspective-scaled motion');
  const varyingDepthPixel = (4 * 8 + 1) * 2;
  assert.ok(Math.abs(result[varyingDepthPixel]! - -0.37963) < 1e-4,
    'varying-w triangle should interpolate previous clip before dividing');
  assert.ok(Math.abs(result[varyingDepthPixel]! - -0.60537) > 0.15,
    'the result must differ from perspective-interpolating already-divided previous NDC');
  assert.equal(result[0], TERRA_TAA_MOTION_INVALID_SENTINEL, 'uncovered pixels keep a TAA-rejected sentinel');
});

test('CPU G-buffer oracle matches depth winner and interpolates positive view depth', () => {
  const colors = new Float32Array([
    0.1, 0.2, 0.9, 1,  0.1, 0.2, 0.9, 1,  0.1, 0.2, 0.9, 1,
    0.9, 0.2, 0.1, 1,  0.9, 0.2, 0.1, 1,  0.9, 0.2, 0.1, 1,
    0.1, 0.9, 0.2, 1,  0.1, 0.9, 0.2, 1,  0.1, 0.9, 0.2, 1,
  ]);
  const gbuffer = rasterizeTerraTaaGBufferReference({ ...scene(), vertexColors: colors });
  const nearPixel = 4 * 8 + 4;
  const farPixel = 4 * 8 + 3;
  for (const [pixel, expected] of [
    [nearPixel, [0.9, 0.2, 0.1, 1]],
    [farPixel, [0.1, 0.2, 0.9, 1]],
  ] as const) {
    for (let channel = 0; channel < 4; channel += 1) {
      assert.ok(Math.abs(gbuffer.color[pixel * 4 + channel]! - expected[channel]!) < 1e-6);
    }
  }
  assert.ok(Math.abs(gbuffer.viewDepth[nearPixel]! - 1) < 1e-6);
  assert.ok(Math.abs(gbuffer.viewDepth[farPixel]! - 2) < 1e-6);
  assert.equal(gbuffer.viewDepth[0], 0, 'untouched background uses depth zero');
});

test('behind previous clip preserves nearest current depth but rejects history motion', () => {
  const input = scene({ previousModel: new Float32Array([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, -3, 1,
  ]) });
  const output = rasterizeTerraTaaMotionReference(input);
  const center = (4 * 8 + 4) * 2;
  assert.equal(output[center], TERRA_TAA_MOTION_INVALID_SENTINEL);
  assert.equal(output[center + 1], TERRA_TAA_MOTION_INVALID_SENTINEL);
});

test('strict geometry validation rejects malformed indices, nonfinite positions and unbounded matrices', () => {
  assert.throws(() => validateTerraTaaRasterMotionInput(scene({
    indices: new Uint16Array([0, 1]),
  })), /triangle-list/);
  assert.throws(() => validateTerraTaaRasterMotionInput(scene({
    indices: new Uint16Array([0, 1, 9]),
  })), /exceeds the vertex count/);
  const badPositions = new Float32Array(scene().positions);
  badPositions[0] = Infinity;
  assert.throws(() => validateTerraTaaRasterMotionInput(scene({ positions: badPositions })), /finite coordinates/);
  const badMatrix = identity();
  badMatrix[0] = 1e5;
  assert.throws(() => validateTerraTaaRasterMotionInput(scene({ currentModel: badMatrix })), /bounded to 1e4/);
});

test('resource bound and GPU dimension, uniform, storage and attachment limits are enforced', () => {
  const input = scene();
  const validated = validateTerraTaaRasterMotionInput(input);
  assert.equal(validated.vertexCount, 9);
  assert.equal(validated.indexCount, 9);
  assert.equal(validated.pixelCount, 64);
  assert.ok(validated.bytes <= TERRA_TAA_RASTER_MOTION_MAX_BYTES);
  const limits = {
    maxBufferSize: 16 * 1024 * 1024,
    maxStorageBufferBindingSize: 16 * 1024 * 1024,
    maxUniformBufferBindingSize: 512,
    maxTextureDimension2D: 8192,
    maxComputeWorkgroupsPerDimension: 65535,
    maxStorageBuffersPerShaderStage: 4,
    maxColorAttachmentBytesPerSample: 16,
  };
  assert.equal(validateTerraTaaRasterMotionGpuLimits(input, limits).pixelCount, 64);
  assert.throws(() => validateTerraTaaRasterMotionGpuLimits(input, { ...limits, maxTextureDimension2D: 4 }), /maxTextureDimension2D/);
  assert.throws(() => validateTerraTaaRasterMotionGpuLimits(input, { ...limits, maxUniformBufferBindingSize: 256 }), /maxUniformBufferBindingSize/);
  assert.throws(() => validateTerraTaaRasterMotionGpuLimits(input, { ...limits, maxStorageBufferBindingSize: 64 }), /maxStorageBufferBindingSize/);
  assert.throws(() => validateTerraTaaRasterMotionGpuLimits(input, { ...limits, maxColorAttachmentBytesPerSample: 4 }), /maxColorAttachmentBytesPerSample/);
  assert.throws(() => validateTerraTaaRasterMotionGpuLimits(input, { ...limits, maxColorAttachmentBytesPerSample: NaN }), /maxColorAttachmentBytesPerSample/);
});

test('raster matrix uniform packs matrix columns plus viewport at exact offsets', () => {
  const input = scene();
  const bytes = packTerraTaaRasterMotionMatrices(input, input.width, input.height);
  assert.equal(bytes.byteLength, TERRA_TAA_RASTER_MOTION_UNIFORM_BYTES);
  const floats = new Float32Array(bytes.buffer, bytes.byteOffset, 64);
  assert.ok(Math.abs(floats[12]! - 0.2) < 1e-7);
  assert.ok(Math.abs(floats[62]! - -0.1) < 1e-7);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  assert.equal(view.getUint32(256, true), 8);
  assert.equal(view.getUint32(260, true), 8);
});

test('WGSL uses perspective previous clip interpolation, depth-tested raster output and packed vec2 conversion', async () => {
  const { TERRA_TAA_RASTER_MOTION_WGSL, TERRA_TAA_RASTER_MOTION_UNPACK_WGSL } =
    await import('../src/terra/postprocess/taa-raster-motion.ts');
  assert.ok(TERRA_TAA_RASTER_MOTION_WGSL.includes('@interpolate(perspective) previousClip: vec4<f32>'));
  assert.ok(TERRA_TAA_RASTER_MOTION_WGSL.includes('previousPixel - input.position.xy'));
  assert.ok(TERRA_TAA_RASTER_MOTION_UNPACK_WGSL.includes('array<vec2<f32>>'));
});

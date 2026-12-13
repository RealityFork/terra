import assert from 'node:assert/strict';
import test from 'node:test';
import { floatToHalf } from '../src/terra/gi/atlas.ts';
import { createWorldSurfaceGiLodStreams, projectWorldSurfaceGiLevel, SURFACE_GI_VERTEX_BYTES } from '../src/terra/renderer/static/static-renderer-world-surface-gi-lod.ts';
import type { TerraStaticGpuLodReady } from '../src/terra/renderer/static/static-renderer-gpu-lod-scene.ts';
import type { DrawPrimitive } from '../src/terra/renderer/static/static-renderer-state.ts';

test('signed baked coefficients follow the compact vertex order and preserve independent collapse groups', () => {
  const stride = SURFACE_GI_VERTEX_BYTES / 2;
  const source = new Uint16Array(stride * 4);
  source[0] = floatToHalf(6);
  source[stride] = floatToHalf(-2);
  source[stride * 2] = floatToHalf(99);
  source[stride * 3] = floatToHalf(-4);
  source[26] = floatToHalf(-.25);
  source[stride + 26] = floatToHalf(-.75);

  const packed = projectWorldSurfaceGiLevel(source, {
    vertexCount: 2, sourceVertexToOutputVertex: new Uint32Array([1, 1, 0xffffffff, 0]),
  });
  assert.equal(packed.length, stride * 2);
  assert.equal(packed[0], floatToHalf(-4));
  assert.equal(packed[stride], floatToHalf(2));
  assert.equal(packed[stride + 26], floatToHalf(-.5));
  assert.equal(packed[stride + 27], 0);

  assert.throws(() => projectWorldSurfaceGiLevel(source, {
    vertexCount: 2, sourceVertexToOutputVertex: new Uint32Array([1, 1, 1, 1]),
  }), /no source coefficients/);
});

test('reduced GI declines a partial tile when its full set of streams exceeds the GPU budget', async () => {
  const primitive = {};
  const draw = { primitive } as unknown as DrawPrimitive;
  const source = new Uint16Array(SURFACE_GI_VERTEX_BYTES);
  const level = { vertexCount: 1, sourceVertexToOutputVertex: new Uint32Array([0, 0]) };
  const lod = { surfaceGiLevels: new Map([[primitive, [level, level]]]) } as unknown as TerraStaticGpuLodReady;
  let allocations = 0;
  const device = {
    limits: { maxBufferSize: 1024 },
    createBuffer() { allocations++; throw new Error('Unexpected allocation'); },
  } as unknown as GPUDevice;
  assert.equal(await createWorldSurfaceGiLodStreams(device, lod, new Map([[draw, source]]), SURFACE_GI_VERTEX_BYTES * 2 - 1, () => true), undefined);
  assert.equal(allocations, 0);
});

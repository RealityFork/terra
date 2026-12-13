import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraStaticGlbRenderer, TerraStaticGlbRendererError, type TerraStaticGlbRendererOptions,
} from '../src/terra/renderer/static/static-glb-renderer.ts';
import {
  preflightStaticRendererOptions, resolveStaticRendererOptions,
} from '../src/terra/renderer/static/static-renderer-options.ts';

function resolve(options: TerraStaticGlbRendererOptions, vertexStorageBuffers = 8) {
  return resolveStaticRendererOptions(options, preflightStaticRendererOptions(options), vertexStorageBuffers);
}

test('scene, input, LOD and HDR budgets stay independent through device negotiation', () => {
  const limits = {
    maxInputBytes: 11, maxSceneCpuBytes: 22, maxSceneGpuBytes: 33, maxSceneTextureBytes: 44,
    maxSceneImageBytes: 55, maxPendingInputBytes: 66, maxDrawCount: 77,
  };
  const config = resolve({
    ...limits, gpuLod: true, gpuLodCompaction: true,
    maxGpuLodBytes: 88, maxGpuLodCpuSnapshotBytes: 99, maxGpuLodDrawCount: 111,
    outputColor: 'hdr-reinhard', maxHdrTargetBytes: 222, maxHdrBloomBytes: 333,
    hdrBloom: { threshold: 1, knee: 0.1, radius: 3, intensity: 1 },
  });
  assert.deepEqual(config.limits, limits);
  assert.equal(config.lod.maxGpuLodBytes, 88);
  assert.equal(config.lod.maxGpuLodCpuSnapshotBytes, 99);
  assert.equal(config.lod.maxGpuLodDrawCount, 111);
  assert.equal(config.output.maxHdrTargetBytes, 222);
  assert.equal(config.output.maxHdrBloomBytes, 333);
});

test('world GI validates density and precision and retains its own budget snapshot', () => {
  const multiRange = { maxTrianglesPerRange: 21_845, maxRanges: 1024, maxGpuBuffers: 7 };
  const worldGiBvh = { maxBytes: 8192, maxPackedBytes: 1024, multiRange };
  assert.throws(() => resolve({ worldGiBvh }), /multiRange limits/);
  const sparseReceivers = { maxSamples: 128, maxBytes: 8192, reasonDiagnostics: true as const };
  const config = resolve({ worldGiBvh: { ...worldGiBvh, sparseReceivers } });
  multiRange.maxRanges = 16;
  sparseReceivers.maxBytes = 8193;
  assert.equal(config.worldGiOptions?.multiRange?.maxRanges, 1024);
  assert.equal(config.worldGiOptions?.sparseReceivers?.maxBytes, 8192);
  assert.throws(() => resolve({ worldGiBvh: { ...worldGiBvh, sparseReceivers } }), /sparse receiver budget/);
  assert.throws(() => resolve({
    worldGiBvh: { ...worldGiBvh, alphaAwareMask: { uncertaintyBand: Number.MIN_VALUE } },
  }), /alpha-aware MASK/);
});

test('mixed instancing falls back as a unit on low vertex storage, explicit LOD cannot fall back', () => {
  const mixedScene = { instancing: true, gpuFrustumCulling: true } as const;
  const fallback = resolve({ mixedScene, maxDrawCount: 7 }, 1).mixed;
  assert.equal(fallback.mixedDrawCapacity, 7);
  assert.equal(fallback.mixedInstancing, undefined);
  assert.equal(fallback.mixedGpuFrustumCulling, undefined);
  const gpuLod = { pixelTolerance: 1.1 };
  const options = { mixedScene: { ...mixedScene, gpuLod, drawCapacity: 4097 } };
  assert.throws(() => resolve(options, 1), /two vertex storage buffers/);
  const accelerated = resolve(options, 2).mixed;
  assert.equal(accelerated.mixedDrawCapacity, 4097);
  assert.equal(accelerated.mixedInstancing, true);
  assert.equal(accelerated.mixedGpuFrustumCulling, true);
  assert.equal(accelerated.mixedLodTolerance, Math.fround(1.1));
});

test('material parsing follows the selected direct-light pipeline', () => {
  const ordinary = resolve({}).materials;
  assert.equal(ordinary.iorClearcoatHandling, 'reject');
  assert.equal(ordinary.iorSpecularHandling, 'reject');
  const individual = resolve({ iorClearcoat: 'factor-only-direct', iorSpecular: 'textured-direct' }).materials;
  assert.equal(individual.iorClearcoatHandling, 'external');
  assert.equal(individual.iorSpecularHandling, 'textured-external');
  const layered = resolve({ layeredMaterials: 'textured-direct' }).materials;
  assert.equal(layered.iorClearcoatHandling, 'textured-external');
  assert.equal(layered.iorSpecularHandling, 'textured-external');
  assert.throws(() => resolve({ layeredMaterials: 'textured-direct', textureTransform: 'pbr-uv1' }), /texture transforms/);
});

test('preflight rejects bad options before any canvas access', async () => {
  let accesses = 0;
  const canvas = { getContext() { accesses++; return null; } } as unknown as HTMLCanvasElement;
  await assert.rejects(createTerraStaticGlbRenderer(canvas, {
    device: {} as GPUDevice, gpuTiming: { coverage: 'lod-passes' },
  }), { name: TerraStaticGlbRendererError.name, message: /requires gpuLod/ });
  assert.equal(accesses, 0);
});

test('a late capability failure releases the canvas without configuring it or destroying a borrowed device', async () => {
  let configured = 0;
  let destroyed = 0;
  const context = { configure() { configured++; } } as unknown as GPUCanvasContext;
  const canvas = { getContext() { return context; } } as unknown as HTMLCanvasElement;
  const device = {
    limits: { maxStorageBuffersInVertexStage: 1, maxStorageBuffersPerShaderStage: 8 },
    destroy() { destroyed++; },
  } as unknown as GPUDevice;
  for (let attempt = 0; attempt < 2; attempt++) {
    await assert.rejects(createTerraStaticGlbRenderer(canvas, {
      device, format: 'rgba8unorm',
      mixedScene: { instancing: true, gpuFrustumCulling: true, gpuLod: {} },
    }), /two vertex storage buffers/);
  }
  assert.equal(configured, 0);
  assert.equal(destroyed, 0);
});

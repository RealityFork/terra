import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerCascadedShadowController,
  VIEWER_CSM_MAX_PACKED_CASTER_BYTES,
  type ViewerCsmCasterBatch,
  type ViewerCsmConfig,
  type ViewerCsmGpuResourceFactory,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import type {
  CascadedShadowExtraCasterEncoder,
  CascadedShadowGpuMapSet,
} from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';
import { fitCascadedShadowBlendMaps } from '../src/terra/lighting/shadows/cascaded-shadow-blend-fit.ts';
import {
  TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION,
  type CascadedShadowWorldAabb,
} from '../src/terra/lighting/shadows/cascaded-shadow-caster-expansion.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason?: unknown) => void;
  const promise = new Promise<T>((resolvePromise, rejectPromise) => { resolve = resolvePromise; reject = rejectPromise; });
  return { promise, resolve, reject };
}
function mockDevice(fences: Array<Promise<void>> = []) {
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>(resolve => { resolveLost = resolve; });
  let fenceCalls = 0;
  const events: string[] = [];
  const device = {
    limits: {
      maxTextureDimension2D: 8192,
      maxUniformBufferBindingSize: 65536,
      maxSampledTexturesPerShaderStage: 16,
      maxSamplersPerShaderStage: 16,
      maxBindingsPerBindGroup: 1000,
    },
    lost,
    createCommandEncoder: () => ({ finish: () => { events.push('finish'); return {} as GPUCommandBuffer; } }),
    queue: {
      onSubmittedWorkDone: () => { fenceCalls += 1; return fences.shift() ?? Promise.resolve(); },
      submit() { events.push('submit'); },
    },
  } as unknown as GPUDevice;
  return {
    device,
    events,
    get fenceCalls() { return fenceCalls; },
    lose: () => resolveLost({ message: 'mock device loss', reason: 'unknown' } as GPUDeviceLostInfo),
  };
}
function fakeMaps(
  name: string,
  encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }>,
  disposed: string[],
  width = 64,
  height = 64,
  cascadeCount = 2,
) {
  return {
    width,
    height,
    cascadeCount,
    depthViews: [{} as GPUTextureView, {} as GPUTextureView],
    comparisonSampler: {} as GPUSampler,
    receiverBindGroupLayout: {} as GPUBindGroupLayout,
    receiverBindGroup: {} as GPUBindGroup,
    renderCastersAndSubmit(
      casters: readonly { positions: GPUBuffer; vertexCount: number }[],
      matrices: readonly Float32Array[],
      encodeAdditionalCasters?: CascadedShadowExtraCasterEncoder,
    ) {
      encoded.push({ casters: casters.map(item => ({ ...item })), matrices: matrices.map(matrix => new Float32Array(matrix)) });
      if (encodeAdditionalCasters) {
        matrices.forEach((_matrix, cascadeIndex) =>
          encodeAdditionalCasters({} as GPURenderPassEncoder, {} as GPUBindGroup, cascadeIndex));
      }
    },
    destroy() { disposed.push(name); },
  } as unknown as CascadedShadowGpuMapSet;
}
const config: ViewerCsmConfig = {
  width: 64, height: 64, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 2,
};
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 3, aspect: 1.5, nearDistance: 1, farDistance: 20,
};
const casterBatch = (byteLength = 36): ViewerCsmCasterBatch => ({
  positions: { size: byteLength } as GPUBuffer,
  vertexCount: byteLength / 12,
  casterCount: byteLength === 0 ? 0 : 3,
});

test('encodes camera-derived splits/fits into every map with bounded packed static caster input', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const maps = fakeMaps('initial', encoded, disposed);
  const factory: ViewerCsmGpuResourceFactory = async () => maps;
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  assert.equal(controller.enabled, false);
  assert.equal(controller.status, 'ready');
  assert.equal(controller.mapBytes, 64 * 64 * 2 * 4);
  assert.equal(controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {}), undefined);

  controller.setEnabled(true);
  const packedBatch = casterBatch();
  let callbackPlan: unknown;
  const plan = controller.submitFrame(camera, [0, 0, -1], packedBatch, (encoder, framePlan) => {
    assert.ok(encoder);
    gpu.events.push('callback');
    callbackPlan = framePlan;
  })!;
  assert.equal(callbackPlan, plan);
  assert.deepEqual(gpu.events, ['callback', 'finish', 'submit']);
  assert.equal(plan.splits.ranges.length, 2);
  assert.deepEqual(plan.farDepths, plan.splits.boundaries.slice(1));
  assert.equal(plan.fits.length, 2);
  assert.equal(plan.receiverBindGroup, maps.receiverBindGroup);
  assert.equal(plan.casterCount, 3);
  assert.equal(plan.casterBoundsStatus, 'not-requested');
  assert.equal(encoded.length, 1);
  assert.equal(encoded[0]!.casters.length, 2);
  assert.ok(encoded[0]!.casters.every(item => item.positions === packedBatch.positions && item.vertexCount === packedBatch.vertexCount));
  assert.deepEqual(encoded[0]!.matrices.map(matrix => matrix.length), [16, 16]);

  const before = encoded.length;
  assert.throws(() => controller.submitFrame(camera, [0, 0, -1], {
    positions: { size: VIEWER_CSM_MAX_PACKED_CASTER_BYTES + 1 } as GPUBuffer,
    vertexCount: 3, casterCount: 1,
  }, () => {}), /12,000,000-byte/);
  assert.throws(() => controller.submitFrame(camera, [0, 0, -1], {
    positions: { size: 12 } as GPUBuffer, vertexCount: 3, casterCount: 8193,
  }, () => {}), /casterCount/);
  assert.equal(encoded.length, before);
  controller.dispose();
  assert.deepEqual(disposed, [], 'submitted maps remain live until queue work completes');
  await Promise.resolve();
  assert.deepEqual(disposed, ['initial']);
});

test('optional caster bounds expand depth fits shared by depth and receiver, while failures keep baseline fits', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const maps = fakeMaps('initial', encoded, disposed);
  const controller = await createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => maps,
  });
  controller.setEnabled(true);

  const baselinePlan = controller.submitFrame(camera, [1, 0, -1], casterBatch(), () => {})!;
  assert.equal(baselinePlan.casterBoundsStatus, 'not-requested');
  const baselineMatrices = encoded[0]!.matrices;

  const bounds: CascadedShadowWorldAabb[] = [{
    min: [-14.1, -0.1, 9.9],
    max: [-13.9, 0.1, 10.1],
  }];
  const expandedPlan = controller.submitFrame(camera, [1, 0, -1], casterBatch(), () => {}, bounds)!;
  assert.equal(expandedPlan.casterBoundsStatus, 'applied');
  assert.ok(expandedPlan.fits.every((fit, index) => fit.lightSpaceBounds.minDepth < baselinePlan.fits[index]!.lightSpaceBounds.minDepth));
  assert.deepEqual(encoded[1]!.matrices, expandedPlan.fits.map(fit => fit.lightViewProjection),
    'depth pass and receiver plan must use the same expanded matrices');

  const tooMany = Array.from({ length: TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION + 1 }, () => bounds[0]!);
  const fallbackPlan = controller.submitFrame(camera, [1, 0, -1], casterBatch(), () => {}, tooMany)!;
  assert.equal(fallbackPlan.casterBoundsStatus, 'baseline-fallback');
  assert.match(fallbackPlan.casterBoundsFallbackReason ?? '', /4096-item/);
  assert.deepEqual(fallbackPlan.fits.map(fit => fit.lightViewProjection), baselinePlan.fits.map(fit => fit.lightViewProjection));
  assert.deepEqual(encoded[2]!.matrices, baselineMatrices,
    'invalid expansion must preserve the original unexpanded depth matrices');
  controller.dispose();
});

test('overlap receiver fits precede caster expansion and survive bounded fallback', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const maps = fakeMaps('overlap', encoded, disposed);
  let factoryCalls = 0;
  const controller = await createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => { factoryCalls += 1; return maps; },
  });
  controller.setEnabled(true);
  assert.equal(controller.config.overlapFraction, 0, 'missing overlap option normalizes to hard split');

  const overlapConfig = { ...config, overlapFraction: 0.5 };
  assert.equal(await controller.reconfigure(overlapConfig), true);
  assert.equal(factoryCalls, 1, 'a per-frame overlap setting must not reallocate depth maps');
  assert.equal(gpu.fenceCalls, 0, 'an overlap-only change does not replace GPU resources');
  assert.equal(controller.config.overlapFraction, 0.5);

  const expected = fitCascadedShadowBlendMaps(camera, [0, 0, -1], {
    nearDistance: camera.nearDistance,
    farDistance: camera.farDistance,
    cascadeCount: overlapConfig.cascadeCount,
    logarithmicBlend: overlapConfig.logarithmicBlend,
    width: overlapConfig.width,
    height: overlapConfig.height,
    lightDepthPadding: overlapConfig.lightDepthPadding,
    overlapFraction: 0.5,
  });
  const receiverPlan = controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {})!;
  assert.equal(receiverPlan.casterBoundsStatus, 'not-requested');
  assert.deepEqual(receiverPlan.ranges, expected.splits.ranges, 'hard routing boundaries remain unchanged');
  assert.deepEqual(receiverPlan.receiverRanges, expected.receiverRanges);
  assert.deepEqual(receiverPlan.blendHalfWidths, expected.halfWidths);
  assert.deepEqual(receiverPlan.fits.map(fit => [fit.nearDistance, fit.farDistance]),
    expected.receiverRanges.map(range => [range.nearDistance, range.farDistance]));
  assert.deepEqual(encoded[0]!.matrices, receiverPlan.fits.map(fit => fit.lightViewProjection),
    'submitted depth matrices and receiver plan must use the same overlap fits');

  const validBounds: CascadedShadowWorldAabb[] = [{
    min: [-0.1, -0.1, 5],
    max: [0.1, 0.1, 6],
  }];
  const expandedPlan = controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {}, validBounds)!;
  assert.equal(expandedPlan.casterBoundsStatus, 'applied');
  assert.deepEqual(expandedPlan.receiverRanges, expected.receiverRanges);
  for (let index = 0; index < expected.fits.length; index += 1) {
    assert.equal(expandedPlan.fits[index]!.nearDistance, expected.receiverRanges[index]!.nearDistance);
    assert.equal(expandedPlan.fits[index]!.farDistance, expected.receiverRanges[index]!.farDistance);
    assert.ok(expandedPlan.fits[index]!.lightSpaceBounds.maxDepth >
      expected.fits[index]!.lightSpaceBounds.maxDepth ||
      expandedPlan.fits[index]!.lightSpaceBounds.minDepth <
      expected.fits[index]!.lightSpaceBounds.minDepth,
    'caster bounds must expand the already overlap-fitted light-space bounds');
  }
  assert.deepEqual(encoded[1]!.matrices, expandedPlan.fits.map(fit => fit.lightViewProjection));

  const tooMany = Array.from({ length: TERRA_CSM_MAX_CASTER_AABBS_PER_EXPANSION + 1 }, () => validBounds[0]!);
  const fallbackPlan = controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {}, tooMany)!;
  assert.equal(fallbackPlan.casterBoundsStatus, 'baseline-fallback');
  assert.deepEqual(fallbackPlan.receiverRanges, expected.receiverRanges);
  assert.deepEqual(fallbackPlan.fits.map(fit => fit.lightViewProjection),
    expected.fits.map(fit => fit.lightViewProjection),
    'failed caster expansion keeps blend receiver fits rather than reverting to hard splits');
  assert.deepEqual(encoded[2]!.matrices, fallbackPlan.fits.map(fit => fit.lightViewProjection));
  controller.dispose();
});

test('forwards MASK depth callbacks with final overlap/bounds fits and skips receiver submission on failure', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const maps = fakeMaps('mask-callback', encoded, disposed);
  const controller = await createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => maps,
  });
  controller.setEnabled(true);
  assert.equal(await controller.reconfigure({ ...config, overlapFraction: 0.4 }), true);

  const observed: Array<{ pass: GPURenderPassEncoder; group: GPUBindGroup; cascade: number }> = [];
  let receivedPlan: unknown;
  const bounds: CascadedShadowWorldAabb[] = [{
    min: [-0.1, -0.1, -7],
    max: [0.1, 0.1, -6],
  }];
  const plan = controller.submitFrame(
    camera,
    [0, 0, -1],
    casterBatch(),
    (_encoder, framePlan) => {
      gpu.events.push('receiver');
      receivedPlan = framePlan;
    },
    bounds,
    (pass, matrixGroup, cascadeIndex) => {
      observed.push({ pass, group: matrixGroup, cascade: cascadeIndex });
    },
  )!;
  assert.equal(receivedPlan, plan);
  assert.equal(plan.casterBoundsStatus, 'applied');
  assert.equal(plan.config.overlapFraction, Math.fround(0.4));
  assert.equal(plan.receiverRanges.length, 2);
  assert.deepEqual(encoded[0]!.matrices, plan.fits.map((fit) => fit.lightViewProjection));
  assert.deepEqual(observed.map((item) => item.cascade), [0, 1]);
  assert.deepEqual(gpu.events, ['receiver', 'finish', 'submit']);

  gpu.events.length = 0;
  let receiverCalled = false;
  const rejected = controller.submitFrame(
    camera,
    [0, 0, -1],
    casterBatch(),
    () => { receiverCalled = true; gpu.events.push('receiver'); },
    bounds,
    () => { throw new Error('MASK draw rejected an unsupported texture binding'); },
  );
  assert.equal(rejected, undefined, 'a failed depth callback must return the no-frame/no-submit result');
  assert.equal(receiverCalled, false);
  assert.deepEqual(gpu.events, [], 'receiver command buffer must not be created or submitted after MASK failure');
  assert.match(String(controller.error), /unsupported texture binding/);
  controller.dispose();
});

test('MASK-only frame accepts an empty baseline batch and still encodes the prepared MASK callback', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const maps = fakeMaps('mask-only', encoded, disposed);
  const controller = await createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => maps,
  });
  controller.setEnabled(true);
  const emptyBatch: ViewerCsmCasterBatch = {
    positions: { size: 12 } as GPUBuffer,
    vertexCount: 0,
    casterCount: 0,
  };
  let maskDraws = 0;
  let receiverCalls = 0;
  const plan = controller.submitFrame(
    camera,
    [0, 0, -1],
    emptyBatch,
    () => { receiverCalls += 1; gpu.events.push('receiver'); },
    undefined,
    (_pass, _matrixGroup, cascade) => { assert.ok(cascade === 0 || cascade === 1); maskDraws += 1; },
  );
  assert.ok(plan);
  assert.equal(plan.casterCount, 0);
  assert.equal(maskDraws, 2, 'the MASK encoder still runs once per cascade');
  assert.equal(receiverCalls, 1, 'the receiver still sees the CSM map set');
  assert.deepEqual(gpu.events, ['receiver', 'finish', 'submit']);
  controller.dispose();
});

test('failed resize retains old map/config and permits continued encoding', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  let allocationCount = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => {
    allocationCount += 1;
    if (allocationCount === 1) return initial;
    throw new Error('simulated resize OOM');
  };
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  controller.setEnabled(true);
  assert.equal(await controller.resize(128, 64), false);
  assert.equal(controller.status, 'retained-old');
  assert.match(String(controller.error), /resize OOM/);
  assert.equal(controller.config.width, 64);
  const plan = controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {});
  assert.equal(plan?.config.width, 64);
  assert.deepEqual(disposed, []);
  controller.dispose();
  assert.deepEqual(disposed, [], 'submitted maps remain live until queue work completes');
  await Promise.resolve();
  assert.deepEqual(disposed, ['initial']);
});

test('successful resize waits for prior queue work, then atomically replaces maps', async () => {
  const fence = deferred<void>();
  const gpu = mockDevice([fence.promise]);
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  const candidate = fakeMaps('resized', encoded, disposed, 128, 64);
  let count = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => (++count === 1 ? initial : candidate);
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  controller.setEnabled(true);
  const resize = controller.resize(128, 64);
  for (let tick = 0; tick < 10 && gpu.fenceCalls === 0; tick += 1) await new Promise(resolve => setImmediate(resolve));
  assert.equal(gpu.fenceCalls, 1);
  assert.equal(controller.status, 'reconfiguring');
  assert.equal(controller.config.width, 64);
  assert.equal(controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {}), undefined);
  assert.deepEqual(disposed, []);
  fence.resolve();
  assert.equal(await resize, true);
  assert.equal(controller.config.width, 128);
  assert.equal(controller.status, 'ready');
  assert.deepEqual(disposed, ['initial']);
  controller.dispose();
  assert.deepEqual(disposed, ['initial', 'resized']);
});

test('concurrent reconfigures serialize allocation and only latest request commits', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  const candidateA = fakeMaps('stale-A', encoded, disposed, 128, 64);
  const candidateB = fakeMaps('latest-B', encoded, disposed, 256, 64);
  const allocA = deferred<CascadedShadowGpuMapSet>();
  let factoryCalls = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => {
    factoryCalls += 1;
    if (factoryCalls === 1) return initial;
    if (factoryCalls === 2) return allocA.promise;
    return candidateB;
  };
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  const requestA = controller.reconfigure({ ...config, width: 128 });
  await Promise.resolve();
  const requestB = controller.reconfigure({ ...config, width: 256 });
  assert.equal(factoryCalls, 2);
  allocA.resolve(candidateA);
  assert.equal(await requestA, false);
  assert.equal(await requestB, true);
  assert.equal(controller.config.width, 256);
  assert.deepEqual(disposed, ['stale-A', 'initial']);
  controller.dispose();
  assert.deepEqual(disposed, ['stale-A', 'initial', 'latest-B']);
});

test('invalid configs reject before candidate allocation and do not affect the active resource', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  let factoryCalls = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => { factoryCalls += 1; return initial; };
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  assert.throws(() => controller.reconfigure({ ...config, logarithmicBlend: 2 }), /logarithmicBlend/);
  assert.throws(() => controller.reconfigure({ ...config, overlapFraction: 0.5001 }), /overlapFraction/);
  assert.throws(() => controller.reconfigure({ ...config, overlapFraction: Number.NaN }), /overlapFraction/);
  assert.equal(factoryCalls, 1);
  assert.equal(controller.config.logarithmicBlend, config.logarithmicBlend);
  assert.equal(controller.status, 'ready');
  controller.dispose();
});

test('mismatched candidate dimensions are rejected without destroying the active maps', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  const wrong = fakeMaps('wrong-size', encoded, disposed);
  let calls = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => (++calls === 1 ? initial : wrong);
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  assert.equal(await controller.resize(128, 64), false);
  assert.equal(controller.status, 'retained-old');
  assert.match(String(controller.error), /does not match/);
  assert.equal(controller.config.width, 64);
  assert.deepEqual(disposed, ['wrong-size']);
  controller.dispose();
  assert.deepEqual(disposed, ['wrong-size', 'initial']);
});

test('initial factory result must match the configured map dimensions', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const wrong = fakeMaps('wrong-initial', encoded, disposed, 128, 64);
  await assert.rejects(createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => wrong,
  }), /initial config/);
  assert.deepEqual(disposed, ['wrong-initial']);
});

test('device loss releases active maps and blocks future frame preparation', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  const controller = await createViewerCascadedShadowController(gpu.device, config, {
    resourceFactory: async () => initial,
  });
  controller.setEnabled(true);
  gpu.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(controller.status, 'device-lost');
  assert.equal(controller.enabled, false);
  assert.equal(controller.mapBytes, 0);
  assert.equal(controller.submitFrame(camera, [0, 0, -1], casterBatch(), () => {}), undefined);
  assert.deepEqual(disposed, ['initial']);
});

test('dispose invalidates a pending map candidate and releases it after it resolves', async () => {
  const gpu = mockDevice();
  const encoded: Array<{ casters: readonly { positions: GPUBuffer; vertexCount: number }[]; matrices: readonly Float32Array[] }> = [];
  const disposed: string[] = [];
  const initial = fakeMaps('initial', encoded, disposed);
  const candidate = fakeMaps('late', encoded, disposed, 128, 64);
  const deferredCandidate = deferred<CascadedShadowGpuMapSet>();
  let count = 0;
  const factory: ViewerCsmGpuResourceFactory = async () => (++count === 1 ? initial : deferredCandidate.promise);
  const controller = await createViewerCascadedShadowController(gpu.device, config, { resourceFactory: factory });
  const pending = controller.resize(128, 64);
  await Promise.resolve();
  controller.dispose();
  deferredCandidate.resolve(candidate);
  assert.equal(await pending, false);
  assert.deepEqual(disposed.sort(), ['initial', 'late']);
  assert.equal(controller.status, 'disposed');
});

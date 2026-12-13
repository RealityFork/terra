import assert from 'node:assert/strict';
import test from 'node:test';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerPatchGiEmissiveSampleGlb } from './support/terra/viewer/viewer-patch-gi-emissive-sample.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import {
  createTerraPatchGiGlbGpuFrameCoordinator,
  TerraPatchGiGlbGpuFrameCoordinatorError,
  validateTerraPatchGiGlbGpuFrameCapacity,
  type TerraPatchGiGlbGpuFrameLimits,
} from '../src/terra/gi/patch/patch-gi-glb-gpu-frame-coordinator.ts';
import type { TerraPatchGiSurfaceSample } from '../src/terra/gi/patch/patch-diffuse-gi-interpolation.ts';

const limits: TerraPatchGiGlbGpuFrameLimits = {
  maxBufferSize: 1 << 20,
  maxStorageBufferBindingSize: 1 << 19,
  maxUniformBufferBindingSize: 256,
  maxComputeWorkgroupsPerDimension: 65535,
  maxStorageBuffersPerShaderStage: 8,
};
const options = {
  patchCapacity: 16,
  blockerCapacity: 32,
  surfaceSampleCapacity: 16,
  spatialFilter: { radius: 4, minNormalDot: -0.25 },
  surfaceInterpolation: { radius: 4, minNormalDot: -0.25 },
};

function mockDevice(config: {
  readonly compileError?: boolean;
  readonly frameValidationError?: boolean;
  readonly deferredFrameScopes?: boolean;
  readonly bufferFailureAt?: number;
  readonly timestampDiagnostics?: boolean;
} = {}) {
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, COPY_SRC: 4, UNIFORM: 8, QUERY_RESOLVE: 0x0200, MAP_READ: 1 },
  });
  Object.defineProperty(globalThis, 'GPUMapMode', {
    configurable: true,
    value: { READ: 1 },
  });
  const events: string[] = [];
  const writes: Array<{ readonly label: string; readonly bytes: Uint8Array }> = [];
  const buffers: {
    label: string; size: number; usage: number; destroyCount: number;
    mapState: GPUBufferMapState; destroy(): void; mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
    getMappedRange(offset?: number, size?: number): ArrayBuffer; unmap(): void;
  }[] = [];
  const scopeStack: GPUErrorFilter[] = [];
  const deferredPops: Array<() => void> = [];
  let lostResolve!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { lostResolve = resolve; });
  let submissionCount = 0;
  const device = {
    limits,
    features: { has: (name: string) => name === 'timestamp-query' && config.timestampDiagnostics === true },
    lost,
    queue: {
      writeBuffer(buffer: GPUBuffer, offset: number, data: ArrayBuffer | ArrayBufferView) {
        const label = (buffer as unknown as { label: string }).label;
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data.slice(0))
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength).slice();
        writes.push({ label, bytes });
        events.push('write:' + label + ':' + offset + ':' + bytes.byteLength);
      },
      submit(commands: readonly GPUCommandBuffer[]) {
        submissionCount += 1;
        events.push('submit:' + submissionCount);
      },
    },
    pushErrorScope(filter: GPUErrorFilter) {
      scopeStack.push(filter);
      events.push('push:' + filter);
    },
    popErrorScope() {
      const filter = scopeStack.pop();
      events.push('pop:' + filter);
      const result = config.frameValidationError && filter === 'validation' && events.includes('submit:1')
        ? { message: 'deferred validation failure' } as GPUError
        : null;
      if (config.deferredFrameScopes && events.includes('submit:1') && !events.includes('submit:2')) {
        return new Promise<GPUError | null>((resolve) => {
          deferredPops.push(() => resolve(result));
        });
      }
      return Promise.resolve(result);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      if (config.bufferFailureAt === buffers.length + 1) throw new Error('mock buffer allocation failed');
      const buffer = {
        label: descriptor.label ?? '',
        size: descriptor.size,
        usage: descriptor.usage,
        destroyCount: 0,
        mapState: 'unmapped' as GPUBufferMapState,
        destroy() { this.destroyCount += 1; },
        mapAsync() {
          events.push('map:' + (descriptor.label ?? ''));
          this.mapState = 'mapped';
          return Promise.resolve();
        },
        getMappedRange() {
          const bytes = new ArrayBuffer(64);
          new BigUint64Array(bytes).set([10n, 15n, 20n, 27n, 30n, 39n, 50n, 65n]);
          return bytes;
        },
        unmap() { this.mapState = 'unmapped'; events.push('unmap:' + (descriptor.label ?? '')); },
      };
      buffers.push(buffer);
      return buffer;
    },
    createQuerySet(descriptor: GPUQuerySetDescriptor) {
      events.push('query:' + descriptor.count);
      return { destroy() { events.push('destroy-query'); } };
    },
    createShaderModule(descriptor: GPUShaderModuleDescriptor) {
      return {
        async getCompilationInfo() {
          assert.equal(scopeStack.length, 0);
          return {
            messages: config.compileError && descriptor.label === 'Terra GI temporal pass'
              ? [{ type: 'error', message: 'synthetic compile failure' }]
              : [],
          };
        },
      };
    },
    createComputePipeline() {
      return { getBindGroupLayout() { return {}; } };
    },
    createBindGroup() { return {}; },
    createCommandEncoder() {
      events.push('encoder');
      return {
        beginComputePass(descriptor: GPUComputePassDescriptor) {
          events.push('begin:' + descriptor.label);
          if (descriptor.timestampWrites) {
            events.push('timestamp:' + descriptor.label + ':' +
              descriptor.timestampWrites.beginningOfPassWriteIndex + ':' +
              descriptor.timestampWrites.endOfPassWriteIndex);
          }
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups(count: number) { events.push('dispatch:' + count); },
            end() { events.push('end'); },
          };
        },
        resolveQuerySet(_querySet: GPUQuerySet, first: number, count: number, _buffer: GPUBuffer, _offset: number) {
          events.push('resolve:' + first + ':' + count);
        },
        copyBufferToBuffer(_source: GPUBuffer, _sourceOffset: number, _target: GPUBuffer, _targetOffset: number, size: number) {
          events.push('copy:' + size);
        },
        finish() { events.push('finish'); return {} as GPUCommandBuffer; },
      };
    },
  } as unknown as GPUDevice;
  return {
    device, events, buffers, writes, scopeStack,
    get submissionCount() { return submissionCount; },
    releaseDeferredScopes() { for (const release of deferredPops.splice(0)) release(); },
    lose() { lostResolve({ message: 'test device lost' } as GPUDeviceLostInfo); },
  };
}

function sceneAndSamples(): { scene: ReturnType<typeof parseStaticSceneGLB>; samples: TerraPatchGiSurfaceSample[] } {
  const scene = parseStaticSceneGLB(
    createViewerPatchGiEmissiveSampleGlb(),
    undefined,
    { emissiveStrengthHandling: 'external' },
  );
  const patches = prepareViewerPatchGiScene(scene).patches;
  const samples = patches.map(patch => ({
    position: [
      Math.fround(patch.center[0] + patch.normal[0] * 0.05),
      Math.fround(patch.center[1] + patch.normal[1] * 0.05),
      Math.fround(patch.center[2] + patch.normal[2] * 0.05),
    ] as const,
    normal: patch.normal,
  }));
  return { scene, samples };
}

function pointLight(x = 0) {
  return { kind: 'point' as const, light: {
    position: [x, 0, 0] as const,
    intensity: [8, 6, 4] as const,
  } };
}

test('frame capacity bounds buffers, bindings, dispatch and an explicit owned-memory budget', () => {
  const capacity = validateTerraPatchGiGlbGpuFrameCapacity(options, limits);
  assert.equal(capacity.patchBytes, 16 * 64);
  assert.equal(capacity.blockerBytes, 32 * 48);
  assert.equal(capacity.recordsBytes, 32 * 64);
  assert.ok(capacity.ownedBytes < 128 * 1024);
  assert.throws(() => validateTerraPatchGiGlbGpuFrameCapacity(
    { ...options, surfaceSampleCapacity: 129 }, limits,
  ), /surfaceSampleCapacity/);
  assert.throws(() => validateTerraPatchGiGlbGpuFrameCapacity(
    { ...options, samplesPerReceiver: 65 }, limits,
  ), /sample budget/);
  assert.throws(() => validateTerraPatchGiGlbGpuFrameCapacity(
    options, { ...limits, maxStorageBuffersPerShaderStage: 3 },
  ), /four storage buffers/);
  assert.throws(() => validateTerraPatchGiGlbGpuFrameCapacity(
    { ...options, maxOwnedBytes: 100 }, limits,
  ), /maxOwnedBytes/);
  assert.throws(() => validateTerraPatchGiGlbGpuFrameCapacity(
    { ...options, maxOwnedBytes: 128 * 1024 + 4 }, limits,
  ), /maxOwnedBytes/);
});

test('real GLB snapshot records solve→temporal→spatial→interpolation in one encoder and one submit', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  mock.events.length = 0;
  const frame = await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  assert.equal(frame.frameIndex, 0);
  assert.equal(frame.sceneIndex, scene.scene.sceneIndex);
  assert.equal(frame.surfaceSampleCount, samples.length);
  assert.equal(frame.usedTemporalHistory, false);
  assert.equal(mock.submissionCount, 1);
  assert.equal(mock.events.filter(event => event === 'encoder').length, 1);
  assert.deepEqual(
    mock.events.filter(event => event.startsWith('begin:')),
    [
      'begin:Terra GI one-bounce solve',
      'begin:Terra GI temporal accumulation',
      'begin:Terra GI spatial filter',
      'begin:Terra GI surface interpolation',
    ],
  );
  assert.equal(mock.events.filter(event => event.startsWith('dispatch:')).length, 4);
  assert.ok(frame.surfaceRadianceBuffer);
  assert.equal(mock.events.some(event => event.includes('mapAsync')), false);
  assert.equal(mock.scopeStack.length, 0);
  await coordinator.dispose();
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1));
});

test('opt-in coordinator diagnostics report unavailable without the feature and preserve normal GI operation', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, {
    ...options,
    diagnostics: { readbackSlots: 2, maxAgeFrames: 5 },
  });
  const { scene, samples } = sceneAndSamples();
  const frame = await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  assert.deepEqual(frame.diagnostics, {
    status: 'unavailable',
    reason: 'timestamp-query is unsupported or was not enabled on the device',
  });
  assert.equal(mock.submissionCount, 1);
  assert.equal(mock.events.some(event => event.startsWith('timestamp:')), false);
  assert.deepEqual(coordinator.pollDiagnostics(), []);
  await coordinator.dispose();
});

test('enabled coordinator timestamps all four passes and uses async mapped readback', async () => {
  const mock = mockDevice({ timestampDiagnostics: true });
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, {
    ...options,
    diagnostics: { readbackSlots: 1 },
  });
  const { scene, samples } = sceneAndSamples();
  const frame = await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  assert.deepEqual(frame.diagnostics, { status: 'pending', frameIndex: 0 });
  assert.deepEqual(mock.events.filter(event => event.startsWith('timestamp:')), [
    'timestamp:Terra GI one-bounce solve:0:1',
    'timestamp:Terra GI temporal accumulation:2:3',
    'timestamp:Terra GI spatial filter:4:5',
    'timestamp:Terra GI surface interpolation:6:7',
  ]);
  assert.ok(mock.events.includes('resolve:0:8'));
  assert.ok(mock.events.includes('copy:64'));
  assert.equal(mock.events.some(event => event.startsWith('map:Terra GI diagnostic readback')), true);
  const results = coordinator.pollDiagnostics();
  assert.equal(results.length, 1);
  assert.deepEqual(results[0], {
    status: 'available',
    frameIndex: 0,
    unit: 'nanoseconds',
    passes: [
      { label: 'solve', durationNanoseconds: 5 },
      { label: 'temporal', durationNanoseconds: 7 },
      { label: 'spatial', durationNanoseconds: 9 },
      { label: 'interpolation', durationNanoseconds: 15 },
    ],
  });
  await coordinator.dispose();
});

test('exact same scene/light keeps history; changed light or scene invalidates it', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const a = sceneAndSamples();
  const first = await coordinator.submitFrame(a.scene, a.samples, { directLight: pointLight() });
  const stable = await coordinator.submitFrame(a.scene, a.samples, { directLight: pointLight() });
  const movedLight = await coordinator.submitFrame(a.scene, a.samples, { directLight: pointLight(0.5) });
  assert.equal(first.usedTemporalHistory, false);
  assert.equal(stable.usedTemporalHistory, true);
  assert.equal(movedLight.usedTemporalHistory, false);
  coordinator.invalidate();
  const afterExplicitReset = await coordinator.submitFrame(a.scene, a.samples, { directLight: pointLight(0.5) });
  assert.equal(afterExplicitReset.usedTemporalHistory, false);
  await coordinator.dispose();
});

test('GPU coordinator invalidates history when only point range changes', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  const source = pointLight();
  const withRange = (range: number) => ({ ...source, light: { ...source.light, range } });
  const first = await coordinator.submitFrame(scene, samples, { directLight: withRange(5) });
  const stable = await coordinator.submitFrame(scene, samples, { directLight: withRange(5) });
  const changed = await coordinator.submitFrame(scene, samples, { directLight: withRange(1) });
  assert.equal(first.usedTemporalHistory, false);
  assert.equal(stable.usedTemporalHistory, true);
  assert.equal(changed.usedTemporalHistory, false);
  await coordinator.dispose();
});

test('GPU frame source snapshot and temporal signature include every bounded light', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  const sources = [
    pointLight(),
    { kind: 'directional' as const, light: {
      directionToLight: [0, 1, 0] as const,
      irradiance: [2, 1, 0.5] as const,
    } },
  ];
  const first = await coordinator.submitFrame(scene, samples, { directLights: sources });
  const stable = await coordinator.submitFrame(scene, samples, { directLights: sources });
  const changedSecond = await coordinator.submitFrame(scene, samples, {
    directLights: [sources[0]!, {
      kind: 'directional',
      light: { directionToLight: [0, 1, 0], irradiance: [3, 1, 0.5] },
    }],
  });
  assert.equal(first.directLights.length, 2);
  assert.ok(Object.isFrozen(first.directLights));
  assert.equal(first.usedTemporalHistory, false);
  assert.equal(stable.usedTemporalHistory, true);
  assert.equal(changedSecond.usedTemporalHistory, false);
  await assert.rejects(coordinator.submitFrame(scene, samples, {
    directLights: Array.from({ length: 9 }, () => pointLight()),
  }), /at most 8/);
  const afterRejected = await coordinator.submitFrame(scene, samples, { directLights: sources });
  assert.equal(afterRejected.usedTemporalHistory, false, 'invalid list clears history');
  await coordinator.dispose();
});

test('concurrent multi-source and emissive snapshots invalidate history and preserve queue order', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  const mixedSources = (pointX: number, directionalR: number, spotX: number) => [
    pointLight(pointX),
    { kind: 'directional' as const, light: {
      directionToLight: [0, 1, 0] as const,
      irradiance: [directionalR, 1, 0.5] as const,
    } },
    { kind: 'spot' as const, light: {
      type: 'spot' as const,
      position: [spotX, 3, 0] as const,
      emissionDirection: [0, -1, 0] as const,
      color: [1, 0.5, 0.25] as const,
      intensity: 4,
      range: 8,
      innerConeAngle: 0.2,
      outerConeAngle: 0.5,
    } },
  ] as const;
  const callerSources = mixedSources(0, 2, 0);
  const emissiveMaterial = scene.materials.find(material => material.emissiveFactor.some(value => value > 0));
  assert.ok(emissiveMaterial);
  mock.events.length = 0;

  const firstPending = coordinator.submitFrame(scene, samples, { directLights: callerSources });
  (callerSources[0]!.light.position as unknown as number[])[0] = 0.25;
  (callerSources[1]!.light.irradiance as unknown as number[])[0] = 3;
  (callerSources[2]!.light.position as unknown as number[])[0] = 0.25;
  emissiveMaterial.emissiveFactor[0] = Math.fround(emissiveMaterial.emissiveFactor[0]! * 0.5);
  const secondPending = coordinator.submitFrame(scene, samples, { directLights: callerSources });
  const [first, second] = await Promise.all([firstPending, secondPending]);

  assert.equal(first.frameIndex, 0);
  assert.equal(second.frameIndex, 1);
  assert.equal(first.usedTemporalHistory, false);
  assert.equal(second.usedTemporalHistory, false,
    'the changed light packet and emissive factor must not blend history from the previous snapshot');
  assert.equal(first.directLights.length, 3);
  assert.equal(first.directLights[0]!.kind, 'point');
  if (first.directLights[0]!.kind === 'point') assert.equal(first.directLights[0]!.light.position[0], 0);
  if (second.directLights[0]!.kind === 'point') assert.equal(second.directLights[0]!.light.position[0], 0.25);
  assert.notDeepEqual(first.directLights, second.directLights,
    'the first frame keeps its pre-mutation light snapshot while the second sees edits');
  const initialPatchUploads = mock.writes.filter(write => write.label === 'Terra GI frame patches');
  assert.equal(initialPatchUploads.length, 2);
  assert.notDeepEqual(
    Array.from(initialPatchUploads[0]!.bytes),
    Array.from(initialPatchUploads[1]!.bytes),
    'the queued patch uploads retain distinct source/emissive snapshots in frame order',
  );

  const writeIndices = mock.events.flatMap((event, index) => event.startsWith('write:') ? [index] : []);
  const encoderIndices = mock.events.flatMap((event, index) => event === 'encoder' ? [index] : []);
  const submitIndices = mock.events.flatMap((event, index) => event.startsWith('submit:') ? [index] : []);
  assert.equal(mock.submissionCount, 2);
  assert.equal(encoderIndices.length, 2);
  assert.equal(submitIndices.length, 2);
  assert.equal(writeIndices.length, 14);
  assert.ok(writeIndices.slice(0, 7).every(index => index < encoderIndices[0]!),
    'frame 0 input writes precede its encoder');
  assert.ok(encoderIndices[0]! < submitIndices[0]!);
  assert.ok(submitIndices[0]! < writeIndices[7]!,
    'frame 1 does not overwrite shared inputs until frame 0 has been submitted');
  assert.ok(writeIndices.slice(7).every(index => index < encoderIndices[1]!));
  assert.ok(encoderIndices[1]! < submitIndices[1]!);

  const stable = await coordinator.submitFrame(scene, samples, { directLights: callerSources });
  assert.equal(stable.usedTemporalHistory, true);
  const patchUploadsBeforeFactor = mock.writes.filter(write => write.label === 'Terra GI frame patches');
  const previousPatchUpload = patchUploadsBeforeFactor[patchUploadsBeforeFactor.length - 1]!;
  emissiveMaterial.emissiveFactor[1] = Math.fround(emissiveMaterial.emissiveFactor[1]! * 0.5);
  const changedFactor = await coordinator.submitFrame(scene, samples, { directLights: callerSources });
  assert.equal(changedFactor.usedTemporalHistory, false);
  const patchUploadsAfterFactor = mock.writes.filter(write => write.label === 'Terra GI frame patches');
  const changedFactorUpload = patchUploadsAfterFactor[patchUploadsAfterFactor.length - 1]!;
  assert.notDeepEqual(Array.from(changedFactorUpload.bytes), Array.from(previousPatchUpload.bytes),
    'an emissive channel change is reflected in uploaded source patches and invalidates history');

  const stableFactor = await coordinator.submitFrame(scene, samples, { directLights: callerSources });
  assert.equal(stableFactor.usedTemporalHistory, true);
  const patchUploadsBeforeStrength = mock.writes.filter(write => write.label === 'Terra GI frame patches');
  const previousStrengthUpload = patchUploadsBeforeStrength[patchUploadsBeforeStrength.length - 1]!;
  emissiveMaterial.emissiveStrength = Math.fround((emissiveMaterial.emissiveStrength ?? 1) * 0.5);
  const changedStrength = await coordinator.submitFrame(scene, samples, { directLights: callerSources });
  assert.equal(changedStrength.usedTemporalHistory, false,
    'KHR_materials_emissive_strength changes also invalidate temporal history');
  const patchUploadsAfterStrength = mock.writes.filter(write => write.label === 'Terra GI frame patches');
  const changedStrengthUpload = patchUploadsAfterStrength[patchUploadsAfterStrength.length - 1]!;
  assert.notDeepEqual(Array.from(changedStrengthUpload.bytes), Array.from(previousStrengthUpload.bytes),
    'the updated emissive strength reaches the GPU patch upload');

  const movedPoint = await coordinator.submitFrame(scene, samples, {
    directLights: mixedSources(0.5, 3, 0.25),
  });
  assert.equal(movedPoint.usedTemporalHistory, false, 'moving point source invalidates history');
  const stablePoint = await coordinator.submitFrame(scene, samples, {
    directLights: mixedSources(0.5, 3, 0.25),
  });
  assert.equal(stablePoint.usedTemporalHistory, true);

  const changedDirectional = await coordinator.submitFrame(scene, samples, {
    directLights: mixedSources(0.5, 4, 0.25),
  });
  assert.equal(changedDirectional.usedTemporalHistory, false, 'changing directional source invalidates history');
  const stableDirectional = await coordinator.submitFrame(scene, samples, {
    directLights: mixedSources(0.5, 4, 0.25),
  });
  assert.equal(stableDirectional.usedTemporalHistory, true);

  const movedSpot = await coordinator.submitFrame(scene, samples, {
    directLights: mixedSources(0.5, 4, 0.5),
  });
  assert.equal(movedSpot.usedTemporalHistory, false, 'moving spot source invalidates history');
  await coordinator.dispose();
});

test('zero history weight never reports temporal history as used', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, {
    ...options, historyWeight: 0,
  });
  const { scene, samples } = sceneAndSamples();
  assert.equal((await coordinator.submitFrame(scene, samples)).usedTemporalHistory, false);
  assert.equal((await coordinator.submitFrame(scene, samples)).usedTemporalHistory, false);
  await coordinator.dispose();
});

test('snapshot is copied before queued GPU execution and concurrent frames serialize to one reusable output', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  const first = coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  const original = scene.primitives[0]!.positions[0]!;
  scene.primitives[0]!.positions[0] = Math.fround(original + 0.25);
  const second = coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  const [a, b] = await Promise.all([first, second]);
  assert.equal(a.frameIndex, 0);
  assert.equal(b.frameIndex, 1);
  assert.equal(a.usedTemporalHistory, false);
  assert.equal(b.usedTemporalHistory, false, 'mutation changed the second canonical scene snapshot');
  assert.equal(a.surfaceRadianceBuffer, b.surfaceRadianceBuffer);
  assert.equal(mock.submissionCount, 2);
  await coordinator.dispose();
});

test('invalid frames are rejected before GPU writes and clear history', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  const writesBefore = mock.events.filter(event => event.startsWith('write:')).length;
  await assert.rejects(coordinator.submitFrame(scene, [], { directLight: pointLight() }), /surface sample count/);
  assert.equal(mock.events.filter(event => event.startsWith('write:')).length, writesBefore);
  const afterError = await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  assert.equal(afterError.usedTemporalHistory, false);
  await coordinator.dispose();
});

test('deferred frame validation failure releases resources and fails closed', async () => {
  const mock = mockDevice({ frameValidationError: true });
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  await assert.rejects(coordinator.submitFrame(scene, samples), /deferred validation failure/);
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount >= 1));
  assert.equal(coordinator.disposed, false);
  assert.equal(coordinator.faulted, true);
  await assert.rejects(coordinator.submitFrame(scene, samples), /faulted/);
  await coordinator.dispose();
});

test('invalidation during deferred frame scopes cannot resurrect stale history', async () => {
  const mock = mockDevice({ deferredFrameScopes: true });
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  const { scene, samples } = sceneAndSamples();
  const pending = coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  await Promise.resolve();
  assert.equal(mock.submissionCount, 1);
  coordinator.invalidate();
  mock.releaseDeferredScopes();
  await assert.rejects(pending, /invalidated while it was being submitted/);
  assert.equal(mock.scopeStack.length, 0);
  const next = await coordinator.submitFrame(scene, samples, { directLight: pointLight() });
  assert.equal(next.usedTemporalHistory, false);
  await coordinator.dispose();
});

test('device loss destroys owned buffers and prevents further submissions', async () => {
  const mock = mockDevice();
  const coordinator = await createTerraPatchGiGlbGpuFrameCoordinator(mock.device, options);
  mock.lose();
  await new Promise(resolve => setTimeout(resolve, 0));
  assert.equal(coordinator.deviceLost, true);
  assert.ok(mock.buffers.length > 0);
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1), 'device-loss cleanup destroys each owned buffer once');
  const { scene, samples } = sceneAndSamples();
  await assert.rejects(coordinator.submitFrame(scene, samples), /device is lost/);
  await coordinator.dispose();
  assert.ok(mock.buffers.every(buffer => buffer.destroyCount === 1), 'dispose after loss does not destroy buffers again');
});

test('allocation, WGSL and temporal contracts fail closed with cleanup', async () => {
  const allocation = mockDevice({ bufferFailureAt: 3 });
  await assert.rejects(
    createTerraPatchGiGlbGpuFrameCoordinator(allocation.device, options),
    /GI coordinator buffer and shader allocation failed/,
  );
  assert.equal(allocation.buffers.length, 2);
  assert.ok(allocation.buffers.every(buffer => buffer.destroyCount === 1));

  const compilation = mockDevice({ compileError: true });
  await assert.rejects(
    createTerraPatchGiGlbGpuFrameCoordinator(compilation.device, options),
    /temporal WGSL compilation failed/,
  );
  assert.ok(compilation.buffers.every(buffer => buffer.destroyCount === 1));
});

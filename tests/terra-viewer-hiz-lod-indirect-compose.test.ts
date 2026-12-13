import assert from 'node:assert/strict';
import test from 'node:test';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import {
  createViewerHiZLodIndirectComposer,
  multiplyViewerHiZMatrices,
  snapshotViewerHiZLodFrame,
  summarizeViewerHiZLodIndirectReadback,
  ViewerHiZLodComposeError,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-indirect-compose.ts';

test('viewer color multiplication matches the same Float32 camera snapshot', () => {
  const projection = new Float32Array([1.7, 0.11, 0, 0, 0.17, 2.1, 0, 0, 0, 0, -1.01, -1, 0, 0, -0.11, 0]);
  const view = new Float32Array([0.91, 0.23, 0.29, 0, -0.31, 0.88, 0.18, 0, -0.14, -0.26, 0.94, 0, 1.23, -3.21, -7.77, 1]);
  const world = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
  const snapshot = snapshotViewerHiZLodFrame({
    timestampSeconds: 1, projectionFromView: projection, viewFromWorld: view,
    worldMatrices: [world], localSpheres: [{ center: [0, 0, 0], radius: 1 }],
    verticalFovRadians: 1, viewportHeightPixels: 480, nearPlane: 0.1, pixelTolerance: 2,
  });
  assert.deepEqual(snapshot.clipFromWorld, multiplyViewerHiZMatrices(projection, view));
});

function installConstants(): () => void {
  const oldUsage = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, INDIRECT: 4, COPY_SRC: 8, UNIFORM: 16, VERTEX: 32, INDEX: 64 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', {
    configurable: true,
    value: { COMPUTE: 4 },
  });
  return () => {
    if (oldUsage) Object.defineProperty(globalThis, 'GPUBufferUsage', oldUsage);
    else Reflect.deleteProperty(globalThis, 'GPUBufferUsage');
    if (oldStage) Object.defineProperty(globalThis, 'GPUShaderStage', oldStage);
    else Reflect.deleteProperty(globalThis, 'GPUShaderStage');
  };
}

interface MockBuffer {
  readonly size: number;
  readonly usage: number;
  destroyed: boolean;
  destroy(): void;
}

function mockDevice() {
  const buffers: MockBuffer[] = [];
  const dispatches: number[] = [];
  const parameterWrites: number[][] = [];
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1024 * 1024,
      maxBufferSize: 1024 * 1024,
      maxUniformBufferBindingSize: 256,
      maxComputeWorkgroupsPerDimension: 65_535,
    },
    lost,
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
      const buffer: MockBuffer = {
        size: descriptor.size!,
        usage: descriptor.usage!,
        destroyed: false,
        destroy() { this.destroyed = true; },
      };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createShaderModule: () => ({} as GPUShaderModule),
    createBindGroupLayout: () => ({} as GPUBindGroupLayout),
    createPipelineLayout: () => ({} as GPUPipelineLayout),
    createComputePipeline: () => ({} as GPUComputePipeline),
    createBindGroup: () => ({} as GPUBindGroup),
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    queue: {
      writeBuffer: (_buffer: GPUBuffer, _offset: number, source: BufferSource) => {
        const copy = source instanceof ArrayBuffer
          ? new Uint32Array(source.slice(0))
          : new Uint32Array(source.buffer.slice(source.byteOffset, source.byteOffset + source.byteLength));
        parameterWrites.push(Array.from(copy));
      },
      onSubmittedWorkDone: async () => undefined,
    },
    createCommandEncoder: () => ({
      beginComputePass: () => ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: (count: number) => { dispatches.push(count); },
        end: () => undefined,
      }),
    }),
  };
  return {
    device: device as unknown as GPUDevice,
    buffers,
    dispatches,
    parameterWrites,
    lose() { resolveLost({ reason: 'unknown', message: 'lost' } as GPUDeviceLostInfo); },
  };
}

function matrix(tx = 0, ty = 0, tz = 0): Float32Array {
  const value = new Float32Array(16);
  value[0] = value[5] = value[10] = value[15] = 1;
  value[12] = tx; value[13] = ty; value[14] = tz;
  return value;
}

test('captures one Float32 camera/world snapshot for selector and current-frame Hi-Z inputs', () => {
  const world = matrix(3, 4, -9);
  const view = matrix(-1, 2, 0);
  const projection = matrix();
  const snapshot = snapshotViewerHiZLodFrame({
    timestampSeconds: 1.25,
    projectionFromView: projection,
    viewFromWorld: view,
    worldMatrices: [world],
    localSpheres: [{ center: [0.25, 0.5, 0], radius: 2 }],
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 720,
    nearPlane: 0.1,
    pixelTolerance: 2,
  });
  world[12] = 999;
  view[12] = 999;
  projection[0] = 999;
  assert.equal(snapshot.worldMatrices[0]![12], 3);
  assert.equal(snapshot.selectorInput.instances[0]!.modelView[12], 2);
  assert.equal(snapshot.clipFromWorld[0], 1);
  assert.equal(snapshot.clipFromWorld[12], -1);
  assert.equal(snapshot.timestampSeconds, 1.25);
  assert.equal(snapshot.selectorInput.instances.length, 1);
  assert.throws(() => snapshotViewerHiZLodFrame({
    timestampSeconds: 0,
    projectionFromView: matrix(),
    viewFromWorld: matrix(),
    worldMatrices: [matrix(), matrix()],
    localSpheres: [{ center: [0, 0, 0], radius: 1 }],
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 720,
    nearPlane: 0.1,
    pixelTolerance: 2,
  }), /equally sized/);
  assert.throws(() => snapshotViewerHiZLodFrame({
    timestampSeconds: 0,
    projectionFromView: matrix(),
    viewFromWorld: matrix(),
    worldMatrices: [matrix()],
    localSpheres: [{ center: [0, 0, 0], radius: 1 }],
    verticalFovRadians: Math.PI - 1e-9,
    viewportHeightPixels: 720,
    nearPlane: 0.1,
    pixelTolerance: 2,
  }), /FOV/);
});

test('preflights bounded command output and encodes one gate per per-instance LOD command', async () => {
  const restore = installConstants();
  const mock = mockDevice();
  try {
    await assert.rejects(
      createViewerHiZLodIndirectComposer(mock.device, { maxInstances: 4, maxLevels: 3, maxTotalBytes: 1 }),
      ViewerHiZLodComposeError,
    );
    assert.equal(mock.buffers.length, 0);
    await assert.rejects(
      createViewerHiZLodIndirectComposer(mock.device, { maxInstances: 2, maxLevels: 3, maxTotalBytes: 135 }),
      /configured or device limits/,
    );
    assert.equal(mock.buffers.length, 0);
    const composer = await createViewerHiZLodIndirectComposer(mock.device, {
      maxInstances: 2,
      maxLevels: 3,
      maxTotalBytes: 136,
    });
    const lod = { size: 2 * 3 * 20, usage: 1 } as GPUBuffer;
    const hiz = { size: 2 * 20, usage: 1 } as GPUBuffer;
    const selectorFrame = {
      commandsBuffer: lod,
      selectedLevelBuffer: {} as GPUBuffer,
      instanceCount: 2,
      levelCount: 3,
      releaseAfter: async () => undefined,
    };
    const encoder = {
      beginComputePass: () => ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: (count: number) => { mock.dispatches.push(count); },
        end: () => undefined,
      }),
    } as unknown as GPUCommandEncoder;
    assert.throws(() => composer.encode(encoder, selectorFrame, hiz, 1), /command range/);
    assert.throws(() => composer.encode(encoder, selectorFrame, hiz, 2, 1), /command range/);
    const frame = composer.encode(encoder, selectorFrame, hiz, 2, 0);
    assert.equal(frame.commandCount, 6);
    assert.equal(frame.getByteOffset(0, 0), 0);
    assert.equal(frame.getByteOffset(1, 2), 100);
    assert.throws(() => frame.getByteOffset(2, 0), /outside/);
    assert.deepEqual(mock.dispatches, [1]);
    assert.throws(() => composer.encode(encoder, selectorFrame, hiz, 2), /released before reuse/);
    let finish!: () => void;
    const completion = new Promise<void>((resolve) => { finish = resolve; });
    const releasing = frame.releaseAfter(completion);
    finish();
    await releasing;
    const frame2 = composer.encode(encoder, selectorFrame, hiz, 2, 0);
    await frame2.releaseAfter(Promise.resolve());
    const oneInstance = { ...selectorFrame, instanceCount: 1 };
    const frame3 = composer.encode(encoder, oneInstance, hiz, 2, 1);
    assert.equal(mock.parameterWrites.at(-1)?.[2], 1);
    await frame3.releaseAfter(Promise.resolve());
    await composer.dispose();
    assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
  } finally {
    restore();
  }
});

test('async readback diagnostics report actual visible draw and triangle-instance counts', () => {
  const bytes = new ArrayBuffer(3 * 3 * 20);
  const view = new DataView(bytes);
  const counts = [100, 50, 20];
  for (let instance = 0; instance < 3; instance += 1) {
    for (let level = 0; level < 3; level += 1) {
      const offset = (instance * 3 + level) * 20;
      view.setUint32(offset, counts[level]! * 3, true);
      view.setUint32(offset + 4, instance === 0 && level === 1 || instance === 2 && level === 2 ? 1 : 0, true);
      view.setUint32(offset + 8, 0, true);
      view.setInt32(offset + 12, 0, true);
      view.setUint32(offset + 16, 0, true);
    }
  }
  assert.deepEqual(summarizeViewerHiZLodIndirectReadback(bytes, 3, counts), {
    visibleDrawCount: 2,
    drawnTriangleInstances: 70,
    selectedLevelByVisibleInstance: [1, -1, 2],
  });
  view.setUint32((1 * 3) * 20 + 4, 1, true);
  view.setUint32((1 * 3 + 1) * 20 + 4, 1, true);
  assert.throws(() => summarizeViewerHiZLodIndirectReadback(bytes, 3, counts), /multiple active/);
});

test('actual imported GLB keeps per-instance LOD order and shared Float32 transform snapshot', () => {
  const imported = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  assert.equal(imported.scene.meshInstances.length, 2);
  assert.equal(imported.primitives.length, 1);
  const prepared = prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(imported.primitives[0]!),
    { targetTriangleCounts: [180, 120, 60] },
  );
  assert.ok(prepared.levels.length >= 2);
  assert.equal(prepared.levels[0]!.triangleCount, prepared.sourceTriangleCount);
  for (let index = 1; index < prepared.levels.length; index += 1) {
    assert.ok(prepared.levels[index - 1]!.triangleCount > prepared.levels[index]!.triangleCount);
  }
  const worldMatrices = imported.scene.meshInstances.map((entry) => entry.node.worldMatrix);
  const view = matrix();
  const projection = matrix();
  const snapshot = snapshotViewerHiZLodFrame({
    timestampSeconds: 0,
    projectionFromView: projection,
    viewFromWorld: view,
    worldMatrices,
    localSpheres: imported.scene.meshInstances.map(() => ({ center: [0, 0, 0], radius: 2 })),
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 240,
    nearPlane: 0.1,
    pixelTolerance: 64,
  });
  assert.equal(snapshot.selectorInput.instances.length, 2);
  assert.deepEqual(
    snapshot.selectorInput.instances.map((entry) => entry.modelView[14]),
    snapshot.worldMatrices.map((entry) => entry[14]),
  );
  assert.notEqual(snapshot.selectorInput.instances[0]!.modelView[14], snapshot.selectorInput.instances[1]!.modelView[14]);
});

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerInstanceLodGpuSelector,
  ViewerInstanceLodGpuSelectorError,
  type ViewerInstanceLodGpuFrameInput,
  type ViewerInstanceLodGpuLevel,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-selector.ts';
import {
  planViewerInstanceLodGpuIntegration,
  tryDispatchViewerInstanceLodGpuPrimitive,
  type ViewerInstanceLodGpuIntegrationGate,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-integration-plan.ts';

interface MockBuffer {
  readonly size: number;
  readonly usage: number;
  readonly contents: Uint8Array;
  destroyed: boolean;
  destroy(): void;
}
interface MockControl {
  readonly device: GPUDevice;
  readonly buffers: MockBuffer[];
  readonly writes: number[];
  readonly payloads: Uint8Array[];
  readonly shaders: string[];
  readonly operations: string[];
  readonly computeDescriptors: GPUComputePassDescriptor[];
  submits: number;
  loseDevice(): void;
}
function installGpuConstants(): () => void {
  const globals = globalThis as typeof globalThis & {
    GPUBufferUsage?: Record<string, number>;
    GPUShaderStage?: Record<string, number>;
  };
  const oldBuffer = Object.getOwnPropertyDescriptor(globalThis, 'GPUBufferUsage');
  const oldStage = Object.getOwnPropertyDescriptor(globalThis, 'GPUShaderStage');
  Object.defineProperty(globalThis, 'GPUBufferUsage', {
    configurable: true,
    value: { STORAGE: 1, COPY_DST: 2, INDIRECT: 4, COPY_SRC: 8, UNIFORM: 16 },
  });
  Object.defineProperty(globalThis, 'GPUShaderStage', { configurable: true, value: { COMPUTE: 4, VERTEX: 1 } });
  return () => {
    if (oldBuffer) Object.defineProperty(globalThis, 'GPUBufferUsage', oldBuffer);
    else Reflect.deleteProperty(globals, 'GPUBufferUsage');
    if (oldStage) Object.defineProperty(globalThis, 'GPUShaderStage', oldStage);
    else Reflect.deleteProperty(globals, 'GPUShaderStage');
  };
}
function mockDevice(): MockControl {
  const buffers: MockBuffer[] = [];
  const writes: number[] = [];
  const payloads: Uint8Array[] = [];
  const shaders: string[] = [];
  const operations: string[] = [];
  const computeDescriptors: GPUComputePassDescriptor[] = [];
  let submits = 0;
  let resolveLost!: (info: GPUDeviceLostInfo) => void;
  const lost = new Promise<GPUDeviceLostInfo>((resolve) => { resolveLost = resolve; });
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1024 * 1024,
      maxBufferSize: 1024 * 1024,
      maxUniformBufferBindingSize: 256,
    },
    features: { has: () => false },
    lost,
    createBuffer(descriptor: GPUBufferDescriptor): GPUBuffer {
      const buffer: MockBuffer = { size: descriptor.size!, usage: descriptor.usage,
        contents: new Uint8Array(descriptor.size!), destroyed: false, destroy() { this.destroyed = true; } };
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createShaderModule: (descriptor: GPUShaderModuleDescriptor) => {
      shaders.push(descriptor.code);
      return {} as GPUShaderModule;
    },
    createBindGroupLayout: () => ({} as GPUBindGroupLayout),
    createPipelineLayout: () => ({} as GPUPipelineLayout),
    createComputePipeline: () => ({} as GPUComputePipeline),
    createBindGroup: () => ({} as GPUBindGroup),
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    queue: {
      writeBuffer(_buffer: GPUBuffer, _offset: number, data: GPUAllowSharedBufferSource): void {
        writes.push(data.byteLength);
        operations.push('write');
        const bytes = ArrayBuffer.isView(data)
          ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
          : new Uint8Array(data);
        payloads.push(bytes.slice());
      },
      submit: () => { submits += 1; },
      onSubmittedWorkDone: async () => undefined,
    },
    createCommandEncoder: () => ({
      clearBuffer: (buffer: MockBuffer) => { operations.push('clear'); buffer.contents.fill(0); },
      beginComputePass: (descriptor: GPUComputePassDescriptor) => {
        computeDescriptors.push(descriptor);
        return ({
        setPipeline: () => undefined,
        setBindGroup: () => undefined,
        dispatchWorkgroups: () => { operations.push('dispatch'); },
        end: () => undefined,
      }); },
      finish: () => ({} as GPUCommandBuffer),
    }),
    destroy: () => undefined,
  };
  return {
    device: device as unknown as GPUDevice,
    buffers,
    writes,
    payloads,
    shaders,
    operations,
    computeDescriptors,
    loseDevice() { resolveLost({ reason: 'unknown', message: 'mock lost' } as GPUDeviceLostInfo); },
    get submits() { return submits; },
  };
}
const levels: readonly ViewerInstanceLodGpuLevel[] = [
  { indexCount: 300, triangleCount: 100, objectSpaceErrorBound: 0 },
  { indexCount: 150, triangleCount: 50, objectSpaceErrorBound: 0.25 },
  { indexCount: 60, triangleCount: 20, objectSpaceErrorBound: 0.8 },
];
function frame(overrides: Partial<ViewerInstanceLodGpuFrameInput> = {}): ViewerInstanceLodGpuFrameInput {
  const modelView = new Float32Array(16);
  modelView[0] = modelView[5] = modelView[10] = modelView[15] = 1;
  modelView[14] = -30;
  return {
    instances: [{ modelView, localSphere: { center: [0, 0, 0], radius: 7 } }],
    verticalFovRadians: Math.PI / 3,
    viewportHeightPixels: 512,
    nearPlane: 0.1,
    pixelTolerance: 8,
    ...overrides,
  };
}

test('preflights level/instance/budget caps before any GPU allocation', async () => {
  const restore = installGpuConstants();
  try {
    const mock = mockDevice();
    await assert.rejects(
      createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 2, maxTotalBytes: 1 }),
      ViewerInstanceLodGpuSelectorError,
    );
    assert.equal(mock.buffers.length, 0);

    await assert.rejects(
      createViewerInstanceLodGpuSelector(mock.device, [
        levels[0]!,
        { ...levels[1]!, triangleCount: 49 },
      ]),
      /descending actual triangle counts/,
    );
    assert.equal(mock.buffers.length, 0);
    await assert.rejects(
      createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 4097 }),
      /maxInstances/,
    );
    assert.equal(mock.buffers.length, 0);
  } finally {
    restore();
  }
});

test('rejects FOV that rounds to or beyond PI and finite values that overflow f32 before GPU writes', async () => {
  const restore = installGpuConstants();
  const mock = mockDevice();
  let selector: Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>> | undefined;
  try {
    selector = await createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 2 });
    const writesBefore = mock.writes.length;
    assert.throws(
      () => selector!.dispatch(frame({ verticalFovRadians: Math.PI - 1e-9 })),
      /below PI after f32 rounding/,
    );
    assert.throws(
      () => selector!.dispatch(frame({ viewportHeightPixels: 1e100 })),
      /finite f32/,
    );
    assert.throws(
      () => selector!.dispatch(frame({ pixelTolerance: 1e100 })),
      /finite f32/,
    );
    assert.throws(
      () => selector!.dispatch(frame({ nearPlane: 1e100 })),
      /finite f32/,
    );
    const badMatrix = new Float32Array(16);
    badMatrix[0] = badMatrix[5] = badMatrix[10] = badMatrix[15] = 1;
    badMatrix[12] = 1e100;
    assert.throws(
      () => selector!.dispatch(frame({ instances: [{ modelView: badMatrix, localSphere: { center: [0, 0, 0], radius: 1 } }] })),
      /finite f32 values/,
    );
    assert.equal(mock.writes.length, writesBefore, 'invalid frame values must be rejected before queue writes');
    assert.equal(mock.submits, 0);
  } finally {
    await selector?.dispose();
    restore();
  }
});

test('dispose preserves leased buffers until releaseAfter completion and is idempotent', async () => {
  const restore = installGpuConstants();
  const mock = mockDevice();
  let selector: Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>> | undefined;
  try {
    selector = await createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 2 });
    const frameLease = selector.dispatch(frame());
    await assert.rejects(selector.dispose(), /active without releaseAfter completion/);
    assert.ok(mock.buffers.every((buffer) => !buffer.destroyed), 'an unfenced frame must keep every GPU buffer alive');

    let resolveCompletion!: () => void;
    const completion = new Promise<void>((resolve) => { resolveCompletion = resolve; });
    const release = frameLease.releaseAfter(completion);
    const firstDispose = selector.dispose();
    const secondDispose = selector.dispose();
    assert.equal(firstDispose, secondDispose, 'concurrent disposal callers share one teardown promise');
    await Promise.resolve();
    assert.ok(mock.buffers.every((buffer) => !buffer.destroyed), 'dispose must wait for registered GPU consumers');
    resolveCompletion();
    await Promise.all([release, firstDispose]);
    assert.ok(mock.buffers.every((buffer) => buffer.destroyed));
    await selector.dispose();
  } finally {
    await selector?.dispose().catch(() => undefined);
    restore();
  }
});

test('device loss resolves an unsubmitted frame lease before selector buffer cleanup', async () => {
  const restore = installGpuConstants();
  const mock = mockDevice();
  const selector = await createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 2 });
  selector.dispatch(frame());
  mock.loseDevice();
  await new Promise<void>((resolve) => setTimeout(resolve, 0));
  assert.ok(mock.buffers.every((buffer) => buffer.destroyed), 'device loss must clean buffers after abandoning consumers');
  assert.throws(() => selector.dispatch(frame()), /disposed or lost/);
  await selector.dispose();
  restore();
});


test('integration dispatch uses the real selector lease and falls back synchronously', async () => {
  const restore = installGpuConstants();
  const mock = mockDevice();
  const sceneIdentity = {};
  const primitiveIdentity = {};
  const instanceIdentity = {};
  const geometryIdentities = levels.map(() => ({}));
  const materialBindingIdentity = {};
  const gate: ViewerInstanceLodGpuIntegrationGate = {
    enabled: true,
    directPath: true,
    staticScene: true,
    opaqueMaterials: true,
    animationActive: false,
    skinActive: false,
    morphActive: false,
    ssaoActive: false,
    shadowsActive: false,
    hizActive: false,
    clusterActive: false,
    compactActive: false,
    materialPipelinesCompatible: true,
    sourceArraysStable: true,
    selectorReady: true,
    gpuFrameAvailable: true,
  };
  let selector: Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>> | undefined;
  try {
    selector = await createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 1 });
    const plan = planViewerInstanceLodGpuIntegration({
      sceneIdentity,
      sceneGeneration: 1,
      gate,
      draws: [{
        primitiveIdentity,
        sourceGeometryIdentity: geometryIdentities[0]!,
        instanceIdentity,
        materialBindingIdentity,
        alphaMode: 'OPAQUE',
        visible: true,
        levels: levels.map((level, index) => ({
          geometryIdentity: geometryIdentities[index]!,
          indexCount: level.indexCount,
          triangleCount: level.triangleCount,
          objectSpaceErrorBound: level.objectSpaceErrorBound,
        })),
      }],
    });
    assert.equal(plan.mode, 'gpu-indirect');

    const firstFrame = selector.dispatch(frame());
    const busy = tryDispatchViewerInstanceLodGpuPrimitive(
      selector,
      plan,
      sceneIdentity,
      1,
      0,
      frame(),
    );
    assert.equal(busy instanceof Promise, false, 'busy fallback must be synchronous');
    assert.equal(busy.mode, 'cpu-hysteresis');
    if (busy.mode === 'cpu-hysteresis') assert.equal(busy.reason, 'gpu-frame-in-flight');

    await firstFrame.releaseAfter(mock.device.queue.onSubmittedWorkDone());
    const recovered = tryDispatchViewerInstanceLodGpuPrimitive(
      selector,
      plan,
      sceneIdentity,
      1,
      0,
      frame(),
    );
    assert.equal(recovered.mode, 'gpu-indirect');
    if (recovered.mode === 'gpu-indirect') {
      assert.equal(recovered.draws.length, levels.length);
      assert.equal(recovered.draws[1]!.geometryIdentity, geometryIdentities[1]);
      assert.equal(recovered.draws[1]!.materialBindingIdentity, materialBindingIdentity);
      await recovered.frame.releaseAfter(mock.device.queue.onSubmittedWorkDone());
    }
  } finally {
    await selector?.dispose();
    restore();
  }
});

test('dispatch emits bounded frames and prevents shared indirect-buffer reuse until consumers complete', async () => {
  const restore = installGpuConstants();
  const mock = mockDevice();
  let selector: Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>> | undefined;
  try {
    selector = await createViewerInstanceLodGpuSelector(mock.device, levels, { maxInstances: 2 });
    const timestampWrites = { querySet: {} as GPUQuerySet, beginningOfPassWriteIndex: 2, endOfPassWriteIndex: 3 };
    const activeFrame = selector.dispatch(frame(), timestampWrites);
    assert.equal(mock.computeDescriptors[0]!.timestampWrites, timestampWrites);
    assert.equal(mock.submits, 1);
    assert.equal(activeFrame.instanceCount, 1);
    assert.equal(activeFrame.levelCount, levels.length);
    assert.equal(activeFrame.commandsBuffer.size, 2 * levels.length * 20);
    const packedLevels = new DataView(mock.payloads[0]!.buffer);
    for (let index = 0; index < levels.length; index++) {
      assert.equal(packedLevels.getUint32(index * 16, true), levels[index]!.indexCount);
      assert.equal(packedLevels.getUint32(index * 16 + 4, true), levels[index]!.triangleCount);
      assert.ok(packedLevels.getFloat32(index * 16 + 8, true) >= levels[index]!.objectSpaceErrorBound);
    }
    const params = new DataView(mock.payloads.at(-1)!.buffer);
    assert.equal(params.getUint32(0, true), 1);
    assert.equal(params.getUint32(4, true), levels.length);
    assert.equal(params.getFloat32(8, true), 512);
    assert.ok(Math.abs(params.getFloat32(12, true) - Math.PI / 3) < 1e-6);
    assert.ok(Math.abs(params.getFloat32(16, true) - 0.1) < 1e-6);
    assert.equal(params.getFloat32(20, true), 8);
    const shader = mock.shaders[0]!;
    assert.match(shader, /min\(params\.levelCount, min\(arrayLength\(&levels\), 8u\)\)/);
    assert.match(shader, /arrayLength\(&instances\)/);
    assert.match(shader, /arrayLength\(&selectedLevels\)/);
    assert.match(shader, /arrayLength\(&commands\) \/ levelCount/);
    assert.doesNotMatch(shader, /levelIndex < params\.levelCount/);
    assert.throws(() => selector!.dispatch(frame()), /outputs must be released/);
    await activeFrame.releaseAfter(mock.device.queue.onSubmittedWorkDone());
    const commandBuffer = activeFrame.commandsBuffer as unknown as MockBuffer;
    assert.ok(commandBuffer.usage & GPUBufferUsage.COPY_DST);
    commandBuffer.contents.fill(0xff);
    const otherBuffer = mock.buffers[0]!;
    otherBuffer.contents.fill(0x5a);
    mock.operations.length = 0;
    const next = selector.dispatch(frame());
    assert.equal(mock.computeDescriptors[1]!.timestampWrites, undefined);
    assert.deepEqual(mock.operations, ['write', 'write', 'clear', 'dispatch']);
    assert.ok(commandBuffer.contents.every(value => value === 0));
    assert.ok(otherBuffer.contents.every(value => value === 0x5a));
    assert.equal(mock.submits, 2);
    await next.releaseAfter(mock.device.queue.onSubmittedWorkDone());
  } finally {
    await selector?.dispose();
    restore();
  }
});

import assert from 'node:assert/strict';
import test from 'node:test';
import { createGltfPunctualLightGpuBuffer } from '../src/terra/gltf/lighting/gltf-punctual-light-gpu.ts';
import {
  createTerraGltfPunctualPbrRendererPipeline,
  type TerraGltfPunctualPbrSceneBuffers,
} from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((done) => { resolve = done; });
  return { promise, resolve };
}

const extension = 'KHR_lights_punctual';
const identity = (): number[] => [
  1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
];
const scene = {
  extensionsUsed: [extension],
  extensions: { [extension]: { lights: [{ type: 'point', intensity: 2 }] } },
  nodes: [{ extensions: { [extension]: { light: 0 } } }],
};

function mockDevice() {
  let failNextWrite = false;
  const stack: string[] = [];
  const device = {
    limits: { maxBufferSize: 65536, maxStorageBufferBindingSize: 65536, maxStorageBuffersPerShaderStage: 4 },
    queue: {
      writeBuffer() {
        if (failNextWrite) {
          failNextWrite = false;
          throw new Error('injected queue.writeBuffer failure');
        }
      },
      onSubmittedWorkDone: async () => {},
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope(kind: string) { stack.push(kind); },
    popErrorScope() { assert.ok(stack.length > 0); stack.pop(); return Promise.resolve(null); },
    createBuffer(descriptor: { size: number }) {
      return { size: descriptor.size, destroy() {} };
    },
    createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createBindGroupLayout(descriptor: unknown) { return { descriptor }; },
    createPipelineLayout(descriptor: unknown) { return { descriptor }; },
    createRenderPipeline(descriptor: unknown) { return { descriptor }; },
    createBindGroup(descriptor: unknown) { return { descriptor }; },
    failNextWrite() { failNextWrite = true; },
  } as unknown as GPUDevice & { failNextWrite(): void };
  return device;
}

test('PBR pipeline creation rejects if device loss occurs during shader compilation', async () => {
  const compilation = deferred<{ messages: [] }>();
  const compilationStarted = deferred<void>();
  const lost = deferred<GPUDeviceLostInfo>();
  const stack: string[] = [];
  let pipelineCreations = 0;
  const device = {
    limits: { maxBufferSize: 65536, maxStorageBufferBindingSize: 65536, maxStorageBuffersPerShaderStage: 4 },
    queue: { writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    lost: lost.promise,
    pushErrorScope(kind: string) { stack.push(kind); },
    popErrorScope() { assert.ok(stack.length > 0); stack.pop(); return Promise.resolve(null); },
    createShaderModule() {
      return { getCompilationInfo() { compilationStarted.resolve(); return compilation.promise; } };
    },
    createBindGroupLayout(descriptor: unknown) { return { descriptor }; },
    createPipelineLayout(descriptor: unknown) { return { descriptor }; },
    createRenderPipeline(descriptor: unknown) { pipelineCreations += 1; return { descriptor }; },
    createBindGroup(descriptor: unknown) { return { descriptor }; },
  } as unknown as GPUDevice;

  const setup = createTerraGltfPunctualPbrRendererPipeline(device, {
    format: 'rgba16float',
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    }],
  });
  await compilationStarted.promise;
  lost.resolve({ reason: 'destroyed', message: 'mock lost during shader compilation' });
  await Promise.resolve();
  compilation.resolve({ messages: [] });
  await assert.rejects(setup, /device lost/i);
  assert.equal(pipelineCreations, 0, 'must not create and publish pipeline resources after loss');
});

test('PBR pipeline creation rejects if device loss occurs while setup scopes are pending', async () => {
  const lost = deferred<GPUDeviceLostInfo>();
  const popStarted = deferred<void>();
  const deferredPops = [deferred<GPUError | null>(), deferred<GPUError | null>()];
  const stack: string[] = [];
  let popIndex = 0;
  let pipelineCreations = 0;
  const device = {
    limits: { maxBufferSize: 65536, maxStorageBufferBindingSize: 65536, maxStorageBuffersPerShaderStage: 4 },
    queue: { writeBuffer() {}, onSubmittedWorkDone: async () => {} },
    lost: lost.promise,
    pushErrorScope(kind: string) { stack.push(kind); },
    popErrorScope() {
      assert.ok(stack.length > 0);
      stack.pop();
      const pending = deferredPops[popIndex++]!;
      if (popIndex === 2) popStarted.resolve();
      return pending.promise;
    },
    createShaderModule() { return { getCompilationInfo: async () => ({ messages: [] }) }; },
    createBindGroupLayout(descriptor: unknown) { return { descriptor }; },
    createPipelineLayout(descriptor: unknown) { return { descriptor }; },
    createRenderPipeline(descriptor: unknown) { pipelineCreations += 1; return { descriptor }; },
    createBindGroup(descriptor: unknown) { return { descriptor }; },
  } as unknown as GPUDevice;

  const setup = createTerraGltfPunctualPbrRendererPipeline(device, {
    format: 'rgba16float',
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    }],
  });
  await popStarted.promise;
  lost.resolve({ reason: 'destroyed', message: 'mock lost during pipeline scope resolution' });
  await Promise.resolve();
  deferredPops.forEach((entry) => entry.resolve(null));
  await assert.rejects(setup, /device lost/i);
  assert.equal(pipelineCreations, 1, 'the candidate pipeline may have been created, but must not be published after loss');
});

test('punctual PBR selects fallback after failed light upload and recovers after a successful update', async () => {
  const device = mockDevice();
  const lights = await createGltfPunctualLightGpuBuffer(device, scene, [identity()], { capacity: 1 });
  const renderer = await createTerraGltfPunctualPbrRendererPipeline(device, {
    format: 'rgba16float',
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    }],
  });
  const sceneBuffers: TerraGltfPunctualPbrSceneBuffers = {
    sceneUniformBuffer: { size: 112 } as GPUBuffer,
    diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
    lights,
  };
  const fallback = {
    pipeline: { fallback: true } as unknown as GPURenderPipeline,
    sceneBindGroup: { fallback: true } as unknown as GPUBindGroup,
  };

  assert.equal(renderer.selectSceneBinding(sceneBuffers, { fallback }).lightingMode, 'punctual-direct');
  device.failNextWrite();
  assert.throws(() => lights.update(scene, [identity()]), /injected queue.writeBuffer failure/);
  assert.ok(lights.error);
  assert.equal(renderer.selectSceneBinding(sceneBuffers, { fallback }).lightingMode, 'fallback');

  lights.update(scene, [identity()]);
  assert.equal(lights.error, undefined);
  assert.equal(renderer.selectSceneBinding(sceneBuffers, { fallback }).lightingMode, 'punctual-direct');
  await lights.dispose();
});

test('PBR pipeline selects fallback after failed CPU preparation and recovers after valid data', async () => {
  const device = mockDevice();
  const lights = await createGltfPunctualLightGpuBuffer(device, scene, [identity()], { capacity: 1 });
  const renderer = await createTerraGltfPunctualPbrRendererPipeline(device, {
    format: 'rgba16float',
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    }],
  });
  const sceneBuffers: TerraGltfPunctualPbrSceneBuffers = {
    sceneUniformBuffer: { size: 112 } as GPUBuffer,
    diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
    lights,
  };
  const fallback = {
    pipeline: { fallback: true } as unknown as GPURenderPipeline,
    sceneBindGroup: { fallback: true } as unknown as GPUBindGroup,
  };
  const invalid = {
    ...scene,
    extensions: { [extension]: { lights: [{ type: 'point', intensity: -1 }] } },
  };

  assert.throws(() => lights.update(invalid, [identity()]));
  assert.ok(lights.error);
  assert.equal(renderer.selectSceneBinding(sceneBuffers, { fallback }).lightingMode, 'fallback');

  lights.update(scene, [identity()]);
  assert.equal(lights.error, undefined);
  assert.equal(renderer.selectSceneBinding(sceneBuffers, { fallback }).lightingMode, 'punctual-direct');
  await lights.dispose();
});

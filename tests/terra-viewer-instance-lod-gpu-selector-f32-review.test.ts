import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createViewerInstanceLodGpuSelector,
  type ViewerInstanceLodGpuSelector,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-selector.ts';

const previousGlobals = () => [globalThis.GPUBufferUsage, globalThis.GPUShaderStage];

function installGlobals(): void {
  Object.assign(globalThis, {
    GPUBufferUsage: { STORAGE: 1, COPY_DST: 2, INDIRECT: 4, COPY_SRC: 8, UNIFORM: 16 },
    GPUShaderStage: { COMPUTE: 4 },
  });
}

function restoreGlobals(previous: unknown[]): void {
  [globalThis.GPUBufferUsage, globalThis.GPUShaderStage] = previous as never[];
}

function mockDevice(): GPUDevice {
  const scopes: GPUErrorFilter[] = [];
  const neverLost = new Promise<GPUDeviceLostInfo>(() => {});
  const device = {
    limits: {
      maxStorageBufferBindingSize: 1 << 20,
      maxBufferSize: 1 << 20,
      maxUniformBufferBindingSize: 65536,
    },
    lost: neverLost,
    pushErrorScope(filter: GPUErrorFilter) { scopes.push(filter); },
    popErrorScope() {
      if (!scopes.pop()) throw new Error('error-scope underflow');
      return Promise.resolve(null);
    },
    createBuffer(descriptor: GPUBufferDescriptor) {
      return { size: descriptor.size, destroy() {} } as GPUBuffer;
    },
    createShaderModule() { return {} as GPUShaderModule; },
    createBindGroupLayout() { return {} as GPUBindGroupLayout; },
    createPipelineLayout() { return {} as GPUPipelineLayout; },
    createComputePipeline() { return {} as GPUComputePipeline; },
    createBindGroup() { return {} as GPUBindGroup; },
    queue: {
      writeBuffer() {},
      submit() {},
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {},
            end() {},
          } as unknown as GPUComputePassEncoder;
        },
        finish() { return {} as GPUCommandBuffer; },
      } as unknown as GPUCommandEncoder;
    },
  };
  return device as unknown as GPUDevice;
}

async function makeSelector(): Promise<ViewerInstanceLodGpuSelector> {
  return createViewerInstanceLodGpuSelector(mockDevice(), [
    { indexCount: 300, triangleCount: 100, objectSpaceErrorBound: 0 },
    { indexCount: 3, triangleCount: 1, objectSpaceErrorBound: 0.1 },
  ], { maxInstances: 1 });
}

function frame(overrides: Partial<{
  verticalFovRadians: number;
  viewportHeightPixels: number;
  nearPlane: number;
  pixelTolerance: number;
}> = {}) {
  const modelView = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, -10, 1,
  ]);
  return {
    instances: [{ modelView, localSphere: { center: [0, 0, 0] as const, radius: 1 } }],
    verticalFovRadians: overrides.verticalFovRadians ?? Math.PI / 3,
    viewportHeightPixels: overrides.viewportHeightPixels ?? 240,
    nearPlane: overrides.nearPlane ?? 0.1,
    pixelTolerance: overrides.pixelTolerance ?? 0,
  };
}

test('GPU LOD selector rejects a FOV that rounds across the Float32 tangent pole at PI', async () => {
  const previous = previousGlobals();
  installGlobals();
  const selector = await makeSelector();
  try {
    assert.throws(
      () => selector.dispatch(frame({ verticalFovRadians: Math.PI - 1e-9 })),
      /Float32|FOV|fov|projection/i,
    );
  } finally {
    selector.dispose();
    restoreGlobals(previous);
  }
});

test('GPU LOD selector rejects finite frame parameters that overflow Float32 uniforms', async () => {
  const previous = previousGlobals();
  installGlobals();
  const selector = await makeSelector();
  try {
    assert.throws(
      () => selector.dispatch(frame({ viewportHeightPixels: 1e100, pixelTolerance: 1e100 })),
      /Float32|representable|viewport|tolerance/i,
    );
  } finally {
    selector.dispose();
    restoreGlobals(previous);
  }
});


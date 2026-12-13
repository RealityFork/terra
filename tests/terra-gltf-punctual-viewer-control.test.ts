import assert from 'node:assert/strict';
import test from 'node:test';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { createTerraGltfPunctualPbrRendererPipeline } from '../src/terra/gltf/lighting/gltf-punctual-pbr-renderer.ts';
import { createTerraPunctualLightSceneController } from '../src/terra/gltf/lighting/gltf-punctual-light-scene-controller.ts';

class MockGpuBuffer {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}
function mockDevice(): GPUDevice {
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxStorageBuffersPerShaderStage: 4,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    createBuffer: (descriptor: GPUBufferDescriptor) => new MockGpuBuffer(descriptor.size) as unknown as GPUBuffer,
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: (descriptor: unknown) => ({ descriptor }),
    createPipelineLayout: (descriptor: unknown) => ({ descriptor }),
    createRenderPipeline: (descriptor: unknown) => ({ descriptor }),
    createBindGroup: (descriptor: unknown) => ({ descriptor }),
    queue: {
      writeBuffer: (target: GPUBuffer, offset: number, source: ArrayBuffer | ArrayBufferView) => {
        const bytes = source instanceof ArrayBuffer
          ? new Uint8Array(source)
          : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
        (target as unknown as MockGpuBuffer).bytes.set(bytes, offset);
      },
      onSubmittedWorkDone: async () => undefined,
    },
  };
  return device as unknown as GPUDevice;
}

test('selected-scene control selects direct only when eligible, falls back per viewer gate, and recovers', async () => {
  const device = mockDevice();
  const controller = await createTerraPunctualLightSceneController(device, buildTerraPunctualLightDemoGlb(), { sceneIndex: 0 });
  const renderer = await createTerraGltfPunctualPbrRendererPipeline(device, {
    format: 'rgba8unorm',
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    }],
  });
  const sceneUniformBuffer = { size: 112 } as GPUBuffer;
  const diffuseShUniformBuffer = { size: 160 } as GPUBuffer;
  const fallbackPipeline = { fallback: 'existing viewer mode pipeline' } as unknown as GPURenderPipeline;
  const fallbackGroup = { fallback: 'existing viewer scene group' } as unknown as GPUBindGroup;
  const fallback = { pipeline: fallbackPipeline, sceneBindGroup: fallbackGroup };
  try {
    assert.equal(controller.importedScene?.scene.sceneIndex, 0);
    assert.equal(controller.importedScene?.scene.meshInstances.length, 1);

    const initial = controller.updateFrame({ directLightingEligible: true });
    assert.equal(initial.mode, 'punctual-direct');
    assert.ok(initial.lights);
    const direct = renderer.selectSceneBinding({
      sceneUniformBuffer,
      diffuseShUniformBuffer,
      lights: initial.lights!,
    }, { fallback });
    assert.equal(direct.lightingMode, 'punctual-direct');
    assert.equal(direct.pipeline, renderer.pipeline);

    const supportedGates = [
      ['directional shadow', 'shadow pipeline active'],
      ['cascaded shadow', 'cascaded shadow pipeline active'],
      ['SSAO', 'SSAO pipeline active'],
      ['cluster draw', 'cluster mode active'],
      ['workgroup compact draw', 'workgroup compact mode active'],
    ] as const;
    for (const [label, reason] of supportedGates) {
      const frame = controller.updateFrame({ directLightingEligible: false, fallbackReason: reason });
      assert.equal(frame.mode, 'fallback', `${label} must disable imported direct lighting`);
      assert.equal(frame.reason, reason);
      assert.equal(frame.lights, undefined, `${label} must not expose a stale direct buffer`);
      assert.equal(controller.lightBuffer, undefined);

      const selection = renderer.selectSceneBinding(undefined, { fallback });
      assert.equal(selection.lightingMode, 'fallback');
      assert.equal(selection.pipeline, fallbackPipeline);
      assert.equal(selection.sceneBindGroup, fallbackGroup);

      const resumed = controller.updateFrame({ directLightingEligible: true });
      assert.equal(resumed.mode, 'punctual-direct');
      assert.equal(resumed.uploaded, false, `${label} recovery should reuse unchanged transforms`);
      const resumedSelection = renderer.selectSceneBinding({
        sceneUniformBuffer,
        diffuseShUniformBuffer,
        lights: resumed.lights!,
      }, { fallback });
      assert.equal(resumedSelection.lightingMode, 'punctual-direct');
    }

    controller.importedScene!.scene.getNode(3)!.setLocalMatrix(
      new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,2,2,1]),
    );
    const moved = controller.updateFrame({ directLightingEligible: true });
    assert.equal(moved.mode, 'punctual-direct');
    assert.equal(moved.uploaded, true);
    assert.equal(renderer.selectSceneBinding({
      sceneUniformBuffer,
      diffuseShUniformBuffer,
      lights: moved.lights!,
    }, { fallback }).lightingMode, 'punctual-direct');

    const closing = await controller.dispose();
    assert.equal(controller.status, 'disposed');
    const closedFrame = controller.updateFrame({ directLightingEligible: true });
    assert.equal(closedFrame.mode, 'fallback');
    assert.equal(closedFrame.lights, undefined);
    assert.equal(renderer.selectSceneBinding(undefined, { fallback }).pipeline, fallbackPipeline);
    await closing;
  } finally {
    await controller.dispose();
  }
});

test('scene replacement creates a fresh selected-scene controller and does not reuse old GPU state', async () => {
  const device = mockDevice();
  const first = await createTerraPunctualLightSceneController(device, buildTerraPunctualLightDemoGlb());
  const oldBuffer = first.lightBuffer?.buffer;
  assert.ok(oldBuffer);
  await first.dispose();

  const replacement = await createTerraPunctualLightSceneController(device, buildTerraPunctualLightDemoGlb());
  try {
    assert.equal(replacement.status, 'direct-ready');
    assert.ok(replacement.lightBuffer);
    assert.notEqual(replacement.lightBuffer!.buffer, oldBuffer);
    assert.equal(replacement.uploadCount, 1);
  } finally {
    await replacement.dispose();
  }
});

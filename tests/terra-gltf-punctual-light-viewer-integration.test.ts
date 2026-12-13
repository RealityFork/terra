import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPunctualLightViewerIntegration,
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  type TerraPunctualViewerModeState,
} from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

class MockBuffer {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}

function mockDevice(options: { failPipeline?: boolean } = {}): GPUDevice {
  return {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxStorageBuffersPerShaderStage: 4,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    createBuffer: (descriptor: GPUBufferDescriptor) => new MockBuffer(descriptor.size) as unknown as GPUBuffer,
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: (descriptor: unknown) => ({ descriptor }),
    createPipelineLayout: (descriptor: unknown) => ({ descriptor }),
    createRenderPipeline: (descriptor: unknown) => {
      if (options.failPipeline) throw new Error('mock pipeline failure');
      return { descriptor };
    },
    createBindGroup: (descriptor: unknown) => ({ descriptor }),
    queue: {
      writeBuffer: (target: GPUBuffer, offset: number, source: ArrayBuffer | ArrayBufferView) => {
        const bytes = source instanceof ArrayBuffer
          ? new Uint8Array(source)
          : new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
        (target as unknown as MockBuffer).bytes.set(bytes, offset);
      },
      onSubmittedWorkDone: async () => undefined,
    },
  } as unknown as GPUDevice;
}

function defaultModes(): TerraPunctualViewerModeState {
  return {
    directPbrEnabled: true,
    directionalShadowActive: false,
    cascadedShadowActive: false,
    ssaoActive: false,
    clusterActive: false,
    workgroupCompactActive: false,
    skinningActive: false,
    morphActive: false,
    mirrorWindingCompatible: true,
    hizActive: false,
    specularIblActive: false,
    attributeAwareLodActive: false,
  };
}

function rendererOptions() {
  return {
    format: 'rgba8unorm' as GPUTextureFormat,
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 12,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' as GPUVertexFormat }],
    }],
  };
}

function fallback() {
  return {
    pipeline: { name: 'existing fallback pipeline' } as unknown as GPURenderPipeline,
    sceneBindGroup: { name: 'existing fallback scene group' } as unknown as GPUBindGroup,
  };
}

test('viewer integration requires and binds the current 160-byte material ABI', async () => {
  await assert.rejects(
    createTerraPunctualLightViewerIntegration(mockDevice(), buildTerraPunctualLightDemoGlb(), {
      renderer: rendererOptions(),
      materialUniformBindingBytes: 96,
    }),
    /requires the 160-byte viewer material ABI/,
  );

  const integration = await createTerraPunctualLightViewerIntegration(
    mockDevice(),
    buildTerraPunctualLightDemoGlb(),
    {
      renderer: rendererOptions(),
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    },
  );
  const selectedFallback = fallback();
  const frame = integration.selectFrame({
    modes: defaultModes(),
    sceneUniformBuffer: { size: 112 } as GPUBuffer,
    diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
    fallback: selectedFallback,
  });
  try {
    assert.equal(frame.lightingMode, 'punctual-direct');
    assert.equal(frame.selection.pipeline, integration.renderer!.pipeline);
    assert.equal(frame.selection.lightingMode, 'punctual-direct');
  } finally {
    await integration.dispose();
  }
});

test('replacing a selected scene creates independent light-buffer ownership', async () => {
  const device = mockDevice();
  const options = {
    renderer: rendererOptions(),
    materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  };
  const first = await createTerraPunctualLightViewerIntegration(device, buildTerraPunctualLightDemoGlb(), options);
  const oldBuffer = first.sceneController.lightBuffer?.buffer as unknown as MockBuffer | undefined;
  assert.ok(oldBuffer);
  await first.dispose();
  assert.equal(oldBuffer.destroyed, true);

  const replacement = await createTerraPunctualLightViewerIntegration(device, buildTerraPunctualLightDemoGlb(), options);
  try {
    assert.ok(replacement.sceneController.lightBuffer);
    assert.notEqual(replacement.sceneController.lightBuffer!.buffer, oldBuffer);
  } finally {
    await replacement.dispose();
  }
});

test('every unsupported viewer mode selects the caller fallback and recovery uses unchanged scene buffer', async () => {
  const integration = await createTerraPunctualLightViewerIntegration(
    mockDevice(),
    buildTerraPunctualLightDemoGlb(),
    {
      renderer: rendererOptions(),
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    },
  );
  const selectedFallback = fallback();
  const input = {
    sceneUniformBuffer: { size: 112 } as GPUBuffer,
    diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
    fallback: selectedFallback,
  };
  try {
    const initial = integration.selectFrame({ ...input, modes: defaultModes() });
    assert.equal(initial.lightingMode, 'punctual-direct');
    assert.equal(initial.controllerFrame.uploaded, false);

    const gates: readonly [keyof TerraPunctualViewerModeState, boolean, string][] = [
      ['directionalShadowActive', true, 'directional shadows'],
      ['cascadedShadowActive', true, 'cascaded shadows'],
      ['ssaoActive', true, 'SSAO'],
      ['clusterActive', true, 'cluster rendering'],
      ['workgroupCompactActive', true, 'workgroup compact'],
      ['skinningActive', true, 'skinning'],
      ['morphActive', true, 'morphing'],
      ['mirrorWindingCompatible', false, 'mixed mirrored and non-mirrored instances'],
      ['hizActive', true, 'Hi-Z draw path'],
      ['specularIblActive', true, 'specular IBL'],
      ['attributeAwareLodActive', true, 'attribute-aware LOD'],
      ['directPbrEnabled', false, 'direct PBR'],
    ];
    for (const [field, value, label] of gates) {
      const modes = defaultModes();
      (modes as unknown as Record<string, boolean>)[field] = value;
      const frame = integration.selectFrame({ ...input, modes });
      assert.equal(frame.lightingMode, 'fallback', label);
      assert.ok(frame.reason, label + ' should explain the fallback');
      assert.equal(frame.selection.pipeline, selectedFallback.pipeline);
      assert.equal(frame.selection.sceneBindGroup, selectedFallback.sceneBindGroup);
      assert.equal(frame.controllerFrame.lights, undefined);
    }

    const mixedUnlitModes = { ...defaultModes(), unlitMaterialPresent: true };
    const mixedUnlit = integration.selectFrame({ ...input, modes: mixedUnlitModes });
    assert.equal(mixedUnlit.lightingMode, 'fallback');
    assert.match(mixedUnlit.reason ?? '', /KHR_materials_unlit requires per-material shading/);
    assert.equal(mixedUnlit.selection.pipeline, selectedFallback.pipeline);
    assert.equal(mixedUnlit.selection.sceneBindGroup, selectedFallback.sceneBindGroup);
    assert.equal(mixedUnlit.controllerFrame.lights, undefined);

    const resumed = integration.selectFrame({ ...input, modes: defaultModes() });
    assert.equal(resumed.lightingMode, 'punctual-direct');
    assert.equal(resumed.controllerFrame.uploaded, false);
    assert.equal(resumed.selection.sceneBindGroup, initial.selection.sceneBindGroup);
  } finally {
    await integration.dispose();
  }
});

test('renderer setup failure remains a visible fallback', async () => {
  const integration = await createTerraPunctualLightViewerIntegration(
    mockDevice({ failPipeline: true }),
    buildTerraPunctualLightDemoGlb(),
    {
      renderer: rendererOptions(),
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    },
  );
  try {
    assert.match(integration.rendererError ?? '', /mock pipeline failure/);
    const frame = integration.selectFrame({
      modes: defaultModes(),
      sceneUniformBuffer: { size: 112 } as GPUBuffer,
      diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
      fallback: fallback(),
    });
    assert.equal(frame.lightingMode, 'fallback');
    assert.match(frame.reason ?? '', /mock pipeline failure/);
    assert.equal(frame.selection.lightingMode, 'fallback');
  } finally {
    await integration.dispose();
  }
});

test('external viewer pose drives light updates without mutating the controller scene copy', async () => {
  const device = mockDevice();
  const glb = buildTerraPunctualLightDemoGlb();
  const viewerScene = parseAnimatedSceneGLB(glb);
  const integration = await createTerraPunctualLightViewerIntegration(device, glb, {
    renderer: rendererOptions(),
    materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  });
  const ownScene = integration.sceneController.importedScene!.scene;
  const ownPointX = ownScene.getNode(3)!.worldMatrix[12]!;
  const sceneUniformBuffer = { size: 112 } as GPUBuffer;
  const diffuseShUniformBuffer = { size: 160 } as GPUBuffer;
  const selectedFallback = fallback();
  const modes = defaultModes();
  const matrices = () => Array.from(
    { length: 5 },
    (_, index) => viewerScene.scene.getNode(index)?.worldMatrix,
  );
  try {
    const first = integration.selectFrame({
      modes, sceneUniformBuffer, diffuseShUniformBuffer, fallback: selectedFallback,
      worldMatrices: matrices(),
    });
    assert.equal(first.lightingMode, 'punctual-direct');
    assert.equal(first.controllerFrame.uploaded, false);

    viewerScene.scene.getNode(3)!.setLocalMatrix(new Float32Array([
      1,0,0,0, 0,1,0,0, 0,0,1,0, 0.75,2,2,1,
    ]));
    const moved = integration.selectFrame({
      modes, sceneUniformBuffer, diffuseShUniformBuffer, fallback: selectedFallback,
      worldMatrices: matrices(),
    });
    assert.equal(moved.lightingMode, 'punctual-direct');
    assert.equal(moved.controllerFrame.uploaded, true);
    assert.equal(integration.sceneController.uploadCount, 2);
    assert.equal(ownScene.getNode(3)!.worldMatrix[12], ownPointX);

    const buffer = moved.controllerFrame.lights!.buffer as unknown as MockBuffer;
    const pointRecordFloatOffset = (16 + 80) / 4;
    assert.equal(new Float32Array(buffer.bytes.buffer)[pointRecordFloatOffset], 1.0);
  } finally {
    await integration.dispose();
  }
});

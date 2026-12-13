import assert from 'node:assert/strict';
import test from 'node:test';
import {
  createTerraPunctualLightPipelineVariantSet,
  TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
  type TerraPunctualVariantViewerModes,
} from '../src/terra/gltf/lighting/gltf-punctual-light-pipeline-variants.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';

class MockBuffer {
  readonly bytes: Uint8Array<ArrayBuffer>;
  destroyed = false;
  constructor(readonly size: number) { this.bytes = new Uint8Array(new ArrayBuffer(size)); }
  destroy(): void { this.destroyed = true; }
}

function mockDevice(options: { failPipelineAt?: number } = {}): {
  readonly device: GPUDevice;
  readonly pipelines: Array<{ descriptor: GPURenderPipelineDescriptor }>;
  readonly buffers: MockBuffer[];
} {
  const pipelines: Array<{ descriptor: GPURenderPipelineDescriptor }> = [];
  const buffers: MockBuffer[] = [];
  const device = {
    limits: {
      maxBufferSize: 1 << 20,
      maxStorageBufferBindingSize: 1 << 20,
      maxStorageBuffersPerShaderStage: 4,
    },
    lost: new Promise<GPUDeviceLostInfo>(() => {}),
    pushErrorScope: () => undefined,
    popErrorScope: async () => null,
    createBuffer: (descriptor: GPUBufferDescriptor) => {
      const buffer = new MockBuffer(descriptor.size);
      buffers.push(buffer);
      return buffer as unknown as GPUBuffer;
    },
    createShaderModule: () => ({ getCompilationInfo: async () => ({ messages: [] }) }),
    createBindGroupLayout: (descriptor: unknown) => ({ descriptor }),
    createPipelineLayout: (descriptor: unknown) => ({ descriptor }),
    createRenderPipeline: (descriptor: GPURenderPipelineDescriptor) => {
      pipelines.push({ descriptor });
      if (options.failPipelineAt === pipelines.length) throw new Error('mock variant pipeline failure');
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
  return { device, pipelines, buffers };
}

function rendererOptions() {
  return {
    format: 'rgba16float' as GPUTextureFormat,
    materialLayout: {} as GPUBindGroupLayout,
    modelLayout: {} as GPUBindGroupLayout,
    vertexBuffers: [{
      arrayStride: 64,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' as GPUVertexFormat },
        { shaderLocation: 1, offset: 12, format: 'float32x3' as GPUVertexFormat },
        { shaderLocation: 2, offset: 24, format: 'float32x2' as GPUVertexFormat },
        { shaderLocation: 3, offset: 32, format: 'float32x4' as GPUVertexFormat },
        { shaderLocation: 4, offset: 48, format: 'float32x4' as GPUVertexFormat },
      ],
    }],
  };
}

function modes(overrides: Partial<TerraPunctualVariantViewerModes> = {}): TerraPunctualVariantViewerModes {
  return {
    directPbrEnabled: true,
    directionalShadowActive: false,
    cascadedShadowActive: false,
    ssaoActive: false,
    clusterActive: false,
    workgroupCompactActive: false,
    skinningActive: false,
    morphActive: false,
    hizActive: false,
    specularIblActive: false,
    attributeAwareLodActive: false,
    ...overrides,
  };
}

function fallback() {
  return {
    pipeline: { name: 'existing viewer pipeline' } as unknown as GPURenderPipeline,
    sceneBindGroup: { name: 'existing viewer scene group' } as unknown as GPUBindGroup,
  };
}

function packDocumentLikeGlb(document: Record<string, unknown>, source: Uint8Array): Uint8Array {
  const align4 = (value: number) => Math.ceil(value / 4) * 4;
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.byteLength);
  const binLength = align4(source.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const result = new Uint8Array(totalLength);
  const view = new DataView(result.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  result.fill(0x20, 20, 20 + jsonLength);
  result.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  result.set(source, binHeader + 8);
  return result;
}

function withMixedOpaqueSidedness(): Uint8Array {
  const parsed = parseGLB(buildTerraPunctualLightDemoGlb());
  const document = structuredClone(parsed.json) as unknown as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  materials.push({
    name: 'double-sided matte',
    pbrMetallicRoughness: { baseColorFactor: [0.4, 0.5, 0.6, 1], metallicFactor: 0, roughnessFactor: 0.8 },
    doubleSided: true,
  });
  const meshes = document.meshes as Array<{ primitives: Array<Record<string, unknown>> }>;
  const first = meshes[0]!.primitives[0]!;
  meshes[0]!.primitives.push({ ...first, material: 1 });
  return packDocumentLikeGlb(document, parsed.bin!);
}

function withAlphaMode(alphaMode: 'MASK' | 'BLEND'): Uint8Array {
  const parsed = parseGLB(buildTerraPunctualLightDemoGlb());
  const document = structuredClone(parsed.json) as unknown as Record<string, unknown>;
  const materials = document.materials as Array<Record<string, unknown>>;
  materials[0]!.alphaMode = alphaMode;
  return packDocumentLikeGlb(document, parsed.bin!);
}

test('four OPAQUE sidedness/winding variants select the matching pipeline and cache its scene group', async () => {
  const mock = mockDevice();
  const set = await createTerraPunctualLightPipelineVariantSet(
    mock.device,
    withMixedOpaqueSidedness(),
    {
      renderer: rendererOptions(),
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    },
  );
  const sceneUniformBuffer = { size: 112 } as GPUBuffer;
  const diffuseShUniformBuffer = { size: 160 } as GPUBuffer;
  const frame = set.selectFrame({ modes: modes(), sceneUniformBuffer, diffuseShUniformBuffer });
  assert.equal(frame.lightingMode, 'punctual-direct');
  assert.equal(mock.pipelines.length, 4);

  const combinations = [
    { doubleSided: false, mirrored: false, name: 'single' as const, frontFace: 'ccw', cullMode: 'back' },
    { doubleSided: false, mirrored: true, name: 'singleMirrored' as const, frontFace: 'cw', cullMode: 'back' },
    { doubleSided: true, mirrored: false, name: 'double' as const, frontFace: 'ccw', cullMode: 'none' },
    { doubleSided: true, mirrored: true, name: 'doubleMirrored' as const, frontFace: 'cw', cullMode: 'none' },
  ];
  const selected = [];
  try {
    for (const combination of combinations) {
      const item = {
        material: { alphaMode: 'OPAQUE' as const, doubleSided: combination.doubleSided },
        mirrored: combination.mirrored,
      };
      const selection = frame.selectDrawItem(item, fallback());
      assert.equal(selection.lightingMode, 'punctual-direct');
      assert.equal(selection.pipeline, set.pipelines[combination.name].pipeline);
      const descriptor = (selection.pipeline as unknown as { descriptor: GPURenderPipelineDescriptor }).descriptor;
      assert.equal(descriptor.primitive?.frontFace, combination.frontFace);
      assert.equal(descriptor.primitive?.cullMode, combination.cullMode);
      selected.push(selection);
      assert.equal(frame.selectDrawItem(item, fallback()).sceneBindGroup, selection.sceneBindGroup);
    }
    assert.equal(new Set(selected.map((selection) => selection.pipeline)).size, 4);
  } finally {
    await set.dispose();
  }
  assert.equal(mock.buffers[0]!.destroyed, true);
});

test('MASK/BLEND scene materials and active render modes fail closed to the supplied fallback', async () => {
  for (const alphaMode of ['MASK', 'BLEND'] as const) {
    const set = await createTerraPunctualLightPipelineVariantSet(
      mockDevice().device,
      withAlphaMode(alphaMode),
      {
        renderer: rendererOptions(),
        materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
      },
    );
    try {
      const frame = set.selectFrame({
        modes: modes(),
        sceneUniformBuffer: { size: 112 } as GPUBuffer,
        diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
      });
      assert.equal(frame.lightingMode, 'fallback');
      assert.match(frame.reason ?? '', /not OPAQUE/);
      assert.equal(frame.selectDrawItem({
        material: { alphaMode: 'OPAQUE', doubleSided: false },
        mirrored: false,
      }, fallback()).lightingMode, 'fallback');

      const gated = set.selectFrame({
        modes: modes({ ssaoActive: true }),
        sceneUniformBuffer: { size: 112 } as GPUBuffer,
        diffuseShUniformBuffer: { size: 160 } as GPUBuffer,
      });
      assert.equal(gated.lightingMode, 'fallback');
      assert.match(gated.reason ?? '', /SSAO/);
    } finally {
      await set.dispose();
    }
  }
});

test('partial variant setup failure releases the scene light buffer', async () => {
  const mock = mockDevice({ failPipelineAt: 3 });
  await assert.rejects(
    createTerraPunctualLightPipelineVariantSet(mock.device, buildTerraPunctualLightDemoGlb(), {
      renderer: rendererOptions(),
      materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
    }),
    /unable to prepare all four punctual PBR variants/,
  );
  assert.equal(mock.buffers.length, 1);
  assert.equal(mock.buffers[0]!.destroyed, true);
});

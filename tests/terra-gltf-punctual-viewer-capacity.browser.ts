import { parseGLB } from '../src/terra/gltf/glb.ts';
import { createTerraPunctualLightViewerIntegration, TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES } from '../src/terra/gltf/lighting/gltf-punctual-light-viewer-integration.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { buildTerraPunctualLightDemoGlb } from './support/terra/fixtures/gltf-punctual-light-demo-fixture.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const LIGHTS_EXTENSION = 'KHR_lights_punctual';
const MAX_LIGHTS = 256;

function align4(value: number): number { return Math.ceil(value / 4) * 4; }
function packGlb(jsonDocument: Record<string, unknown>, binary: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(jsonDocument));
  const jsonBytes = align4(json.byteLength);
  const binBytes = align4(binary.byteLength);
  const total = 12 + 8 + jsonBytes + 8 + binBytes;
  const output = new Uint8Array(total);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonBytes, true);
  view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonBytes);
  output.set(json, 20);
  const binHeader = 20 + jsonBytes;
  view.setUint32(binHeader, binBytes, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  output.set(binary, binHeader + 8);
  return output;
}
function createLightGlb(count: number): Uint8Array {
  const base = parseGLB(buildSourceGlb());
  if (!base.bin) throw new Error('source GLB has no BIN chunk');
  const document = structuredClone(base.json) as unknown as Record<string, unknown>;
  const lightDescriptors = Array.from({ length: count }, (_, index) => ({
    name: 'Capacity test point ' + index,
    type: 'point',
    color: [0.65, 0.8, 1],
    intensity: (index + 1) * 0.0001,
    range: 12,
  }));
  const lightNodes = Array.from({ length: count }, (_, index) => ({
    name: 'Capacity test node ' + index,
    translation: [index * 0.001, 0, 2],
    extensions: { [LIGHTS_EXTENSION]: { light: index } },
  }));
  document.extensionsUsed = [LIGHTS_EXTENSION];
  document.extensions = { [LIGHTS_EXTENSION]: { lights: lightDescriptors } };
  document.scene = 0;
  document.scenes = [{ name: 'Capacity fixture scene', nodes: [0] }];
  document.nodes = [
    { name: 'Scene root', children: count === 0 ? [1] : [1, ...Array.from({ length: count }, (_, i) => i + 2)] },
    { name: 'Source geometry', mesh: 0 },
    ...lightNodes,
  ];
  return packGlb(document, base.bin);
}
function buildSourceGlb(): Uint8Array {
  // Late import via module-level fixture import is kept out of the JSON repacker.
  return buildTerraPunctualLightDemoGlb();
}
function materialLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({ entries: [
    { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 160 } },
    { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 4, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 6, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 8, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
    { binding: 9, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float', viewDimension: '2d' } },
    { binding: 10, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
  ] });
}
function renderOptions(device: GPUDevice) {
  return {
    format: 'rgba8unorm' as GPUTextureFormat,
    materialLayout: materialLayout(device),
    modelLayout: device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
        buffer: { type: 'uniform', minBindingSize: 144 } },
    ] }),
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
const modes = {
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
} as const;
function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}
function assertNear(actual: number, expected: number, tolerance: number, label: string): void {
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': got ' + actual + ', expected ' + expected + ' ± ' + tolerance);
  }
}

const READBACK_WGSL = `
struct Light {
  positionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  cone: vec4<f32>,
}
struct LightBuffer {
  header: vec4<u32>,
  lights: array<Light>,
}
@group(0) @binding(0) var<storage, read> source: LightBuffer;
@group(0) @binding(1) var<storage, read_write> result: array<u32>;
@compute @workgroup_size(1)
fn main() {
  result[0] = source.header.x;
  result[1] = source.header.y;
  result[2] = source.header.z;
  var intensitySum = 0.0;
  var firstX = 0.0;
  var lastX = 0.0;
  for (var index = 0u; index < source.header.x; index += 1u) {
    let light = source.lights[index];
    intensitySum += light.colorIntensity.w;
    if (index == 0u) { firstX = light.positionRange.x; }
    lastX = light.positionRange.x;
  }
  result[4] = bitcast<u32>(intensitySum);
  result[5] = bitcast<u32>(firstX);
  result[6] = bitcast<u32>(lastX);
}
`;

async function readGpuHeaderAndRecords(device: GPUDevice, lightsBuffer: GPUBuffer, bufferBytes: number): Promise<{
  count: number; capacity: number; version: number; intensitySum: number; firstX: number; lastX: number;
}> {
  const module = device.createShaderModule({ code: READBACK_WGSL });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const output = device.createBuffer({
    size: 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const readback = device.createBuffer({
    size: 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  try {
    const group = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: lightsBuffer, size: bufferBytes } },
        { binding: 1, resource: { buffer: output, size: 32 } },
      ],
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, 32);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const copy = readback.getMappedRange().slice(0);
    const words = new Uint32Array(copy);
    const floats = new Float32Array(copy);
    const result = {
      count: words[0]!,
      capacity: words[1]!,
      version: words[2]!,
      intensitySum: floats[4]!,
      firstX: floats[5]!,
      lastX: floats[6]!,
    };
    readback.unmap();
    return result;
  } finally {
    output.destroy();
    readback.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('navigator.gpu unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('WebGPU adapter unavailable');
  const device = await adapter.requestDevice();
  const scenes: Array<Awaited<ReturnType<typeof createTerraPunctualLightViewerIntegration>>> = [];
  const fallbackPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: device.createShaderModule({ code: `
      @vertex fn vs(@builtin(vertex_index) id: u32) -> @builtin(position) vec4<f32> {
        let p = vec2<f32>(0.0, 0.0);
        return vec4<f32>(p, 0.0, 1.0);
      }
    ` }), entryPoint: 'vs' },
    fragment: { module: device.createShaderModule({ code: `
      @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.0,0.0,0.0,1.0); }
    ` }), entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
  });
  // This fallback is routing-only in the fixture. Its scene group is never submitted.
  const fallback = {
    pipeline: fallbackPipeline,
    sceneBindGroup: {} as GPUBindGroup,
  };
  const sceneUniform = device.createBuffer({ size: 112, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const diffuseShUniform = device.createBuffer({ size: 160, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const zero = new Uint8Array(new ArrayBuffer(160));
  device.queue.writeBuffer(diffuseShUniform, 0, zero);
  device.queue.writeBuffer(sceneUniform, 0, new Uint8Array(new ArrayBuffer(112)));

  let openedScopes = 0;
  device.pushErrorScope('validation'); openedScopes += 1;
  device.pushErrorScope('out-of-memory'); openedScopes += 1;
  try {
    const reports: string[] = [];

    for (const count of [0, 1, 3, MAX_LIGHTS, MAX_LIGHTS + 1]) {
      const glb = createLightGlb(count);
      const viewerScene = parseAnimatedSceneGLB(glb);
      const nodeCount = (parseGLB(glb).json as unknown as { nodes: unknown[] }).nodes.length;
      const worldMatrices = () => Array.from(
        { length: nodeCount },
        (_, index) => viewerScene.scene.getNode(index)?.worldMatrix,
      );
      const integration = await createTerraPunctualLightViewerIntegration(device, glb, {
        scene: { maxLights: MAX_LIGHTS },
        renderer: renderOptions(device),
        materialUniformBindingBytes: TERRA_GLTF_PUNCTUAL_VIEWER_MATERIAL_ABI_BYTES,
      });
      scenes.push(integration);
      const frame = integration.selectFrame({
        modes,
        sceneUniformBuffer: sceneUniform,
        diffuseShUniformBuffer: diffuseShUniform,
        fallback,
        worldMatrices: worldMatrices(),
      });
      if (count === 0 || count > MAX_LIGHTS) {
        assert(frame.lightingMode === 'fallback', count === 0
          ? 'zero-light scene must select fallback' : 'over-capacity scene must select fallback');
        assert(frame.controllerFrame.lights === undefined, 'fallback frames must not expose a light buffer');
        assert(frame.reason !== undefined, 'fallback must explain why it is unavailable');
        reports.push(count + ' lights → fallback (' + frame.reason + ')');
        continue;
      }

      assert(frame.lightingMode === 'punctual-direct', count + ' lights should use direct renderer');
      const gpu = await readGpuHeaderAndRecords(
        device,
        frame.controllerFrame.lights!.buffer,
        frame.controllerFrame.lights!.byteLength,
      );
      assert(gpu.count === count, count + ' GPU header count');
      assert(gpu.capacity === count, count + ' GPU capacity');
      assert(gpu.version === 1, count + ' GPU layout version');
      let expectedIntensity = 0;
      for (let index = 0; index < count; index += 1) {
        expectedIntensity = Math.fround(expectedIntensity + Math.fround((index + 1) * 0.0001));
      }
      assertNear(gpu.intensitySum, expectedIntensity, 0.00005, count + ' GPU intensity sum');

      if (count === 3) {
        const oldUploadCount = integration.sceneController.uploadCount;
        const movingViewerLightNode = viewerScene.scene.getNode(2)!;
        movingViewerLightNode.setLocalMatrix(new Float32Array([
          1,0,0,0, 0,1,0,0, 0,0,1,0, 0.75,0,2,1,
        ]));
        const moved = integration.selectFrame({
          modes, sceneUniformBuffer: sceneUniform, diffuseShUniformBuffer: diffuseShUniform, fallback,
          worldMatrices: worldMatrices(),
        });
        assert(moved.lightingMode === 'punctual-direct', 'animated light update must stay direct');
        assert(moved.controllerFrame.uploaded, 'changed animated transform must upload');
        assert(integration.sceneController.uploadCount === oldUploadCount + 1, 'upload count increments once for transform change');
        const movedGpu = await readGpuHeaderAndRecords(
          device,
          moved.controllerFrame.lights!.buffer,
          moved.controllerFrame.lights!.byteLength,
        );
        assertNear(movedGpu.firstX, 0.75, 0.0001, 'moved first light x');

        const unchanged = integration.selectFrame({
          modes, sceneUniformBuffer: sceneUniform, diffuseShUniformBuffer: diffuseShUniform, fallback,
          worldMatrices: worldMatrices(),
        });
        assert(!unchanged.controllerFrame.uploaded, 'unchanged transform must not upload again');

        const ssao = integration.selectFrame({
          modes: { ...modes, ssaoActive: true },
          sceneUniformBuffer: sceneUniform, diffuseShUniformBuffer: diffuseShUniform, fallback,
        });
        assert(ssao.lightingMode === 'fallback' && ssao.selection.pipeline === fallback.pipeline, 'SSAO must route to supplied fallback');
        const disabled = integration.selectFrame({
          modes: { ...modes, directPbrEnabled: false },
          sceneUniformBuffer: sceneUniform, diffuseShUniformBuffer: diffuseShUniform, fallback,
        });
        assert(disabled.lightingMode === 'fallback', 'disabled direct PBR must route to fallback');
        const resumed = integration.selectFrame({
          modes, sceneUniformBuffer: sceneUniform, diffuseShUniformBuffer: diffuseShUniform, fallback,
          worldMatrices: worldMatrices(),
        });
        assert(resumed.lightingMode === 'punctual-direct' && !resumed.controllerFrame.uploaded,
          'direct path must recover without re-upload when modes re-enable');
      }
      reports.push(count + ' lights → direct, GPU header/records match');
    }

    const failures: string[] = [];
    while (openedScopes > 0) {
      openedScopes -= 1;
      const error = await device.popErrorScope();
      if (error) failures.push(error.message);
    }
    assert(failures.length === 0, 'WebGPU validation/OOM: ' + failures.join('; '));
    result.textContent = 'PASS · ' + reports.join(' · ') +
      ' · 3-light moved-node upload, stable-frame no-upload, SSAO and disabled fallback verified. ' +
      'GPU readback samples only bounded light-buffer metadata; this is not a benchmark and does not claim viewer integration.';
  } finally {
    const cleanup: Promise<GPUError | null>[] = [];
    while (openedScopes > 0) {
      openedScopes -= 1;
      try { cleanup.push(device.popErrorScope()); } catch { /* device already lost */ }
    }
    await Promise.allSettled(cleanup);
    for (const scene of scenes) await scene.dispose();
    sceneUniform.destroy();
    diffuseShUniform.destroy();
    device.destroy();
  }
}

void run().catch((error) => {
  result.textContent = 'FAIL · ' + (error instanceof Error ? error.stack ?? error.message : String(error));
  result.style.color = '#ff9a9a';
});

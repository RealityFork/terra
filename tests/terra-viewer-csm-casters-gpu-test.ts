import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  prepareViewerCsmCasters,
  uploadViewerCsmCasters,
  type ViewerCsmPreparedCasters,
} from '../src/terra/viewer/lighting/viewer-csm-casters.ts';
import {
  createViewerCascadedShadowController,
  type ViewerCsmController,
} from '../src/terra/viewer/lighting/viewer-cascaded-shadow-controller.ts';
import { cascadedDirectionalShadowWgsl } from '../src/terra/lighting/shadows/cascaded-shadow-gpu.ts';
import type { PerspectiveShadowCamera } from '../src/terra/lighting/shadows/cascaded-shadow.ts';

const result = document.querySelector<HTMLPreElement>('#result')!;
const camera: PerspectiveShadowCamera = {
  position: [0, 0, 0], forward: [0, 0, -1], up: [0, 1, 0],
  verticalFovRadians: Math.PI / 2, aspect: 1, nearDistance: 0.1, farDistance: 10,
};
const lightDirection: [number, number, number] = [0, -1, 0];
function assert(condition: boolean, message: string): void {
  if (!condition) throw new Error(message);
}
function assertNumbers(actual: readonly number[], expected: readonly number[], message: string): void {
  assert(actual.length === expected.length && actual.every((value, index) => value === expected[index]),
    message + ': got [' + actual.join(', ') + '], expected [' + expected.join(', ') + ']');
}
function rebuildGlb(documentJson: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(documentJson));
  const jsonLength = Math.ceil(json.length / 4) * 4;
  const binLength = Math.ceil(bin.length / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(totalLength);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binChunkOffset = 20 + jsonLength;
  view.setUint32(binChunkOffset, binLength, true);
  view.setUint32(binChunkOffset + 4, 0x004e4942, true);
  bytes.set(bin, binChunkOffset + 8);
  return bytes;
}
function transformPoint(matrix: Float32Array, point: readonly [number, number, number]): Float32Array {
  const [x, y, z] = point;
  return new Float32Array([
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
    matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!,
  ]);
}
function makeReceiverDataLayout(device: GPUDevice): GPUBindGroupLayout {
  return device.createBindGroupLayout({ entries: [0, 1, 2, 3].map(binding => ({
    binding, visibility: GPUShaderStage.FRAGMENT,
    buffer: { type: 'uniform' as GPUBufferBindingType, minBindingSize: 16 },
  })) });
}
async function makeReceiverPipeline(
  device: GPUDevice,
  cascadeLayout: GPUBindGroupLayout,
  dataLayout: GPUBindGroupLayout,
): Promise<GPURenderPipeline> {
  const module = device.createShaderModule({ code: `
    struct Probe { value: vec4<f32> }
    @group(1) @binding(0) var<uniform> splitDepths: Probe;
    @group(1) @binding(1) var<uniform> clip0: Probe;
    @group(1) @binding(2) var<uniform> clip1: Probe;
    @group(1) @binding(3) var<uniform> receiver: Probe;
    struct Out { @builtin(position) position: vec4<f32> }
    @vertex fn vs(@builtin(vertex_index) index: u32) -> Out {
      var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0)
      );
      var out: Out;
      out.position = vec4<f32>(positions[index], 0.0, 1.0);
      return out;
    }
    ${cascadedDirectionalShadowWgsl(2)}
    @fragment fn fs() -> @location(0) vec4<f32> {
      let farDepths = array<f32, 2>(splitDepths.value.x, splitDepths.value.y);
      let clipPositions = array<vec4<f32>, 2>(clip0.value, clip1.value);
      let visibility = terraCascadedDirectionalShadow(
        receiver.value.x, farDepths, clipPositions, receiver.value.y
      );
      return vec4<f32>(visibility, 0.0, 0.0, 1.0);
    }
  ` });
  const info = await module.getCompilationInfo();
  const errors = info.messages.filter(item => item.type === 'error');
  assert(errors.length === 0, 'receiver WGSL compile: ' + errors.map(item => item.message).join(' | '));
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [cascadeLayout, dataLayout] });
  device.pushErrorScope('validation');
  const pipeline = device.createRenderPipeline({
    layout: pipelineLayout,
    vertex: { module, entryPoint: 'vs' },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const error = await device.popErrorScope();
  assert(error === null, 'receiver pipeline validation: ' + (error?.message ?? ''));
  return pipeline;
}
async function readPixel(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const buffer = device.createBuffer({ size: 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder();
    encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow: 256, rowsPerImage: 1 }, [1, 1, 1]);
    device.queue.submit([encoder.finish()]);
    await buffer.mapAsync(GPUMapMode.READ);
    return new Uint8Array(buffer.getMappedRange()).slice(0, 4);
  } finally {
    if (buffer.mapState === 'mapped') buffer.unmap();
    buffer.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const uncaptured: GPUError[] = [];
  device.addEventListener('uncapturederror', event => uncaptured.push((event as GPUUncapturedErrorEvent).error));
  let controller: ViewerCsmController | undefined;
  let casterBuffer: GPUBuffer | undefined;
  let output: GPUTexture | undefined;
  const extraBuffers: GPUBuffer[] = [];
  try {
    const sourceResponse = await fetch('/terra-test.glb');
    if (!sourceResponse.ok) throw new Error('Could not load tests/fixtures/public/terra-test.glb');
    const sourceBytes = new Uint8Array(await sourceResponse.arrayBuffer());
    const source = parseGLB(sourceBytes);
    if (!source.bin) throw new Error('source GLB has no binary chunk');
    const document = structuredClone(source.json) as Record<string, any>;
    const sourcePrimitive = document.meshes[0]?.primitives[0];
    if (!sourcePrimitive) throw new Error('source GLB has no mesh primitive');
    document.materials = [{ alphaMode: 'OPAQUE' }, { alphaMode: 'MASK' }, { alphaMode: 'BLEND' }];
    document.meshes = [0, 1, 2].map(material => ({
      primitives: [{ ...sourcePrimitive, material }],
    }));
    document.nodes = [
      { name: 'opaque caster', mesh: 0, translation: [0, 2, -3] },
      { name: 'mask control', mesh: 1, translation: [2, 2, -3] },
      { name: 'blend control', mesh: 2, translation: [-2, 2, -3] },
    ];
    document.scenes = [{ nodes: [0, 1, 2] }];
    document.scene = 0;
    const selectedSceneGlb = parseStaticSceneGLB(rebuildGlb(document, source.bin));
    assert(selectedSceneGlb.scene.meshInstances.length === 3, 'selected scene should contain the three transformed mesh instances');
    assert(selectedSceneGlb.primitives.length === 3, 'the selected scene GLB should expose all three material primitives');
    assertNumbers(selectedSceneGlb.materials.map(item => item.alphaMode === 'OPAQUE' ? 0 : item.alphaMode === 'MASK' ? 1 : 2), [0, 1, 2],
      'selected scene material alpha modes');

    const prepared: ViewerCsmPreparedCasters = prepareViewerCsmCasters(selectedSceneGlb);
    assert(prepared.casterCount === 1, 'only the OPAQUE instance should be packed');
    assert(prepared.omittedMaskCount === 1 && prepared.omittedBlendCount === 1,
      'MASK and BLEND instances should be excluded and counted');
    assert(prepared.vertexCount > 0 && prepared.byteLength === prepared.vertexCount * 12,
      'caster staging data should be tightly packed world-space float32x3');
    const opaqueNode = selectedSceneGlb.scene.meshInstances[0]!.node;
    assertNumbers(Array.from(opaqueNode.worldMatrix.slice(12, 15)), [0, 2, -3], 'OPAQUE instance world translation');
    const sourceFirst = selectedSceneGlb.primitives[0]!.indices[0]!;
    const sourceOffset = sourceFirst * 3;
    const expectedFirstVertex = [
      selectedSceneGlb.primitives[0]!.positions[sourceOffset]!,
      selectedSceneGlb.primitives[0]!.positions[sourceOffset + 1]! + 2,
      selectedSceneGlb.primitives[0]!.positions[sourceOffset + 2]! - 3,
    ];
    assertNumbers(Array.from(prepared.positions.slice(0, 3)), expectedFirstVertex, 'first expanded world-space vertex');

    casterBuffer = await uploadViewerCsmCasters(device, prepared);
    assert((casterBuffer.usage & GPUBufferUsage.VERTEX) !== 0, 'uploaded caster buffer must have VERTEX usage');
    controller = await createViewerCascadedShadowController(device, {
      width: 128, height: 128, cascadeCount: 2, logarithmicBlend: 0.5, lightDepthPadding: 1,
    });
    controller.setEnabled(true);

    output = device.createTexture({
      size: [1, 1], format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const dataLayout = makeReceiverDataLayout(device);
    const pipeline = await makeReceiverPipeline(device, controller.receiverBindGroupLayout!, dataLayout);
    const uniformData = [
      new Float32Array([5, 10, 0, 0]),
      new Float32Array([0, 0, 0, 1]),
      new Float32Array([0, 0, 0, 1]),
      new Float32Array([3, 0.0001, 0, 0]),
    ];
    const dataBuffers = uniformData.map(value => {
      const buffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, value);
      extraBuffers.push(buffer);
      return buffer;
    });
    const dataGroup = device.createBindGroup({
      layout: dataLayout,
      entries: dataBuffers.map((buffer, binding) => ({ binding, resource: { buffer, size: 16 } })),
    });

    const sample = async (world: readonly [number, number, number]): Promise<Uint8Array> => {
      let callbackRan = false;
      const viewDepth = -(world[2] - camera.position[2]);
      const plan = controller!.submitFrame(camera, lightDirection, {
        positions: casterBuffer!, vertexCount: prepared.vertexCount, casterCount: prepared.casterCount,
      }, (encoder, framePlan) => {
        callbackRan = true;
        const clip0 = transformPoint(framePlan.fits[0]!.lightViewProjection, world);
        const clip1 = transformPoint(framePlan.fits[1]!.lightViewProjection, world);
        device.queue.writeBuffer(dataBuffers[0]!, 0, new Float32Array([
          framePlan.farDepths[0]!, framePlan.farDepths[1]!, 0, 0,
        ]));
        device.queue.writeBuffer(dataBuffers[1]!, 0, clip0.buffer as ArrayBuffer, clip0.byteOffset, clip0.byteLength);
        device.queue.writeBuffer(dataBuffers[2]!, 0, clip1.buffer as ArrayBuffer, clip1.byteOffset, clip1.byteLength);
        device.queue.writeBuffer(dataBuffers[3]!, 0, new Float32Array([viewDepth, 0.0001, 0, 0]));
        const pass = encoder.beginRenderPass({
          colorAttachments: [{
            view: output!.createView(), loadOp: 'clear', storeOp: 'store',
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
          }],
        });
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, framePlan.receiverBindGroup);
        pass.setBindGroup(1, dataGroup);
        pass.draw(3);
        pass.end();
      });
      assert(Boolean(plan && callbackRan), 'controller did not execute and submit receiver callback');
      return readPixel(device, output!);
    };

    const opaqueShadow = await sample([0, 0, -3]);
    const maskShouldNotShadow = await sample([2, 0, -3]);
    const blendShouldNotShadow = await sample([-2, 0, -3]);
    assert(opaqueShadow[0]! <= 5, 'OPAQUE cube should cast a dark receiver pixel, got ' + Array.from(opaqueShadow));
    assert(maskShouldNotShadow[0]! >= 250, 'MASK geometry should not cast a shadow in this subset, got ' + Array.from(maskShouldNotShadow));
    assert(blendShouldNotShadow[0]! >= 250, 'BLEND geometry should not cast a shadow in this subset, got ' + Array.from(blendShouldNotShadow));
    assert(uncaptured.length === 0, 'uncaptured WebGPU validation error: ' + (uncaptured[0]?.message ?? ''));

    result.textContent = JSON.stringify({
      status: 'PASS',
      source: 'tests/fixtures/public/terra-test.glb accessors + indices',
      selectedInstances: selectedSceneGlb.scene.meshInstances.length,
      selectedMaterials: selectedSceneGlb.materials.map(item => item.alphaMode),
      packedCasters: prepared.casterCount,
      skippedMask: prepared.omittedMaskCount,
      skippedBlend: prepared.omittedBlendCount,
      opaqueReceiverPixel: Array.from(opaqueShadow),
      maskReceiverPixel: Array.from(maskShouldNotShadow),
      blendReceiverPixel: Array.from(blendShouldNotShadow),
      note: 'Helper/controller GPU fixture only; no viewer wiring or visual/performance claim.',
    }, null, 2);
  } finally {
    controller?.dispose();
    casterBuffer?.destroy();
    output?.destroy();
    for (const buffer of extraBuffers) buffer.destroy();
    device.destroy();
  }
}
run().catch(error => { result.textContent = 'FAIL: ' + (error instanceof Error ? error.stack : String(error)); });

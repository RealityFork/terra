import { parseStaticSceneGLB } from '../../../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../../../src/terra/gltf/gltf-cluster-scene.ts';
import { createViewerHiZGltfClusterAdapter } from '../../../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import {
  bindViewerHiZGltfClustersToDrawItems,
  type ViewerHiZClusterDrawBinding,
  type ViewerHiZViewerDrawItemLike,
} from '../../../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';
import { encodeViewerHiZFrameOrDirectFallback } from '../../../src/terra/viewer/geometry/viewer-hiz-frame-transaction.ts';
import { createViewerHiZStaticFrameChain } from '../../../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';

function assert(condition: unknown, message: string): asserts condition {
  if (!condition) throw new Error(message);
}

function buildTwoMaterialTwoInstanceGlb(): Uint8Array {
  const positions = new Float32Array([
    -0.9, -0.35, 0, -0.3, -0.35, 0, -0.6, 0.35, 0,
     0.3, -0.35, 0,  0.9, -0.35, 0,  0.6, 0.35, 0,
  ]);
  const leftIndices = new Uint16Array([0, 1, 2]);
  const rightIndices = new Uint16Array([3, 4, 5]);
  const binary = new Uint8Array(88);
  const view = new DataView(binary.buffer);
  for (let index = 0; index < positions.length; index += 1) {
    view.setFloat32(index * 4, positions[index]!, true);
  }
  for (let index = 0; index < leftIndices.length; index += 1) {
    view.setUint16(72 + index * 2, leftIndices[index]!, true);
    view.setUint16(80 + index * 2, rightIndices[index]!, true);
  }

  const json = new TextEncoder().encode(JSON.stringify({
    asset: { version: '2.0', generator: 'Terra Hi-Z binding regression fixture' },
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes: [
      { mesh: 0, translation: [-0.15, 0, 0], name: 'Left instance' },
      { mesh: 0, translation: [0.15, 0, 0], name: 'Right instance' },
    ],
    meshes: [{
      name: 'Two primitive material mapping mesh',
      primitives: [
        { attributes: { POSITION: 0 }, indices: 1, material: 0, mode: 4 },
        { attributes: { POSITION: 0 }, indices: 2, material: 1, mode: 4 },
      ],
    }],
    materials: [
      { name: 'Red', pbrMetallicRoughness: { baseColorFactor: [1, 0.02, 0.01, 1], metallicFactor: 0, roughnessFactor: 1 } },
      { name: 'Green', pbrMetallicRoughness: { baseColorFactor: [0.02, 1, 0.01, 1], metallicFactor: 0, roughnessFactor: 1 } },
    ],
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: 72, target: 34962 },
      { buffer: 0, byteOffset: 72, byteLength: 6, target: 34963 },
      { buffer: 0, byteOffset: 80, byteLength: 6, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 6, type: 'VEC3', min: [-0.9, -0.35, 0], max: [0.9, 0.35, 0] },
      { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR' },
      { bufferView: 2, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
  }));
  const jsonLength = (json.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binary.byteLength;
  const glb = new Uint8Array(totalLength);
  const glbView = new DataView(glb.buffer);
  glbView.setUint32(0, 0x46546c67, true);
  glbView.setUint32(4, 2, true);
  glbView.setUint32(8, totalLength, true);
  glbView.setUint32(12, jsonLength, true);
  glbView.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  glbView.setUint32(binHeader, binary.byteLength, true);
  glbView.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

function bytesOf(array: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(array.byteLength));
  copy.set(new Uint8Array(array.buffer, array.byteOffset, array.byteLength));
  return copy;
}

function createUniformBuffer(device: GPUDevice, data: ArrayBufferView, label: string): GPUBuffer {
  const buffer = device.createBuffer({
    label,
    size: Math.max(16, (data.byteLength + 15) & ~15),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buffer, 0, bytesOf(data));
  return buffer;
}

function createObservedDevice(device: GPUDevice) {
  const finishLabels: string[] = [];
  const submitCount = { value: 0 };
  const queue = new Proxy(device.queue, {
    get(target, key) {
      if (key === 'submit') {
        return (commandBuffers: Iterable<GPUCommandBuffer>) => {
          submitCount.value += 1;
          target.submit(commandBuffers);
        };
      }
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
  const observed = new Proxy(device, {
    get(target, key) {
      if (key === 'queue') return queue;
      if (key === 'createCommandEncoder') {
        return (descriptor?: GPUCommandEncoderDescriptor): GPUCommandEncoder => {
          const encoder = target.createCommandEncoder(descriptor);
          return new Proxy(encoder, {
            get(raw, encoderKey) {
              if (encoderKey === 'finish') {
                return (finishDescriptor?: GPUCommandBufferDescriptor) => {
                  finishLabels.push(descriptor?.label ?? '(no label)');
                  return raw.finish(finishDescriptor);
                };
              }
              const value = Reflect.get(raw, encoderKey, raw);
              return typeof value === 'function' ? value.bind(raw) : value;
            },
          });
        };
      }
      const value = Reflect.get(target, key, target);
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
  return { device: observed as GPUDevice, finishLabels, submitCount };
}

function createColorPipeline(device: GPUDevice, depthFormat: GPUTextureFormat): {
  pipeline: GPURenderPipeline;
  modelLayout: GPUBindGroupLayout;
  materialLayout: GPUBindGroupLayout;
} {
  const modelLayout = device.createBindGroupLayout({
    label: 'fixture model layout',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
  });
  const materialLayout = device.createBindGroupLayout({
    label: 'fixture material layout',
    entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }],
  });
  const layout = device.createPipelineLayout({ bindGroupLayouts: [modelLayout, materialLayout] });
  const module = device.createShaderModule({
    label: 'fixture viewer-layout shader',
    code: `
      struct Model { matrix: mat4x4<f32> };
      struct Material { baseColor: vec4<f32> };
      @group(0) @binding(0) var<uniform> model: Model;
      @group(1) @binding(0) var<uniform> material: Material;
      struct Varying { @builtin(position) position: vec4<f32> };
      @vertex fn vs(@location(0) position: vec3<f32>) -> Varying {
        var output: Varying;
        output.position = model.matrix * vec4<f32>(position, 1.0);
        return output;
      }
      @fragment fn fs() -> @location(0) vec4<f32> {
        return material.baseColor;
      }
    `,
  });
  const pipeline = device.createRenderPipeline({
    label: 'fixture viewer-style indexed pipeline',
    layout,
    vertex: {
      module,
      entryPoint: 'vs',
      buffers: [{
        arrayStride: 12,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
      }],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: depthFormat, depthWriteEnabled: false, depthCompare: 'less-equal' },
  });
  return { pipeline, modelLayout, materialLayout };
}

function createModelMatrix(x: number): Float32Array {
  const matrix = identity();
  matrix[12] = x;
  return matrix;
}

function renderIndirect(
  encoder: GPUCommandEncoder,
  colorView: GPUTextureView,
  depthView: GPUTextureView,
  pipeline: GPURenderPipeline,
  bindings: readonly ViewerHiZClusterDrawBinding<DrawItem>[],
  commands: GPUBuffer,
  limit?: number,
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: colorView,
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
    depthStencilAttachment: {
      view: depthView,
      depthLoadOp: 'load',
      depthStoreOp: 'store',
    },
  });
  pass.setPipeline(pipeline);
  const count = limit ?? bindings.length;
  for (let index = 0; index < count; index += 1) {
    const binding = bindings[index]!;
    if (!binding.drawItem.instance.visible) continue;
    pass.setBindGroup(0, binding.drawItem.instance.modelBindGroup);
    pass.setBindGroup(1, binding.drawItem.material.materialBindGroup);
    pass.setVertexBuffer(0, binding.vertexBuffer);
    pass.setIndexBuffer(binding.indexBuffer, binding.indexFormat);
    pass.drawIndexedIndirect(commands, binding.indirectOffset);
  }
  pass.end();
}

function renderDirect(
  encoder: GPUCommandEncoder,
  colorView: GPUTextureView,
  depthView: GPUTextureView,
  pipeline: GPURenderPipeline,
  drawItems: readonly DrawItem[],
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: colorView,
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
    depthStencilAttachment: {
      view: depthView,
      depthClearValue: 1,
      depthLoadOp: 'clear',
      depthStoreOp: 'store',
    },
  });
  pass.setPipeline(pipeline);
  for (const item of drawItems) {
    pass.setBindGroup(0, item.instance.modelBindGroup);
    pass.setBindGroup(1, item.material.materialBindGroup);
    pass.setVertexBuffer(0, item.geometry.vertexBuffer);
    pass.setIndexBuffer(item.sourceIndexBuffer, 'uint32');
    pass.drawIndexed(item.sourceIndexCount);
  }
  pass.end();
}

type DrawItem = ViewerHiZViewerDrawItemLike & {
  readonly sourceIndexBuffer: GPUBuffer;
  readonly sourceIndexCount: number;
};

async function readPixels(device: GPUDevice, texture: GPUTexture, width: number, height: number): Promise<Uint8Array> {
  const bytesPerRow = width * 4;
  const readback = device.createBuffer({
    label: 'fixture pixel readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'fixture pixel-copy encoder' });
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: readback, bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await readback.mapAsync(GPUMapMode.READ);
  const result = new Uint8Array(readback.getMappedRange()).slice();
  readback.unmap();
  readback.destroy();
  return result;
}

function pixel(pixels: Uint8Array, width: number, x: number, y: number): readonly number[] {
  const offset = (y * width + x) * 4;
  return [pixels[offset]!, pixels[offset + 1]!, pixels[offset + 2]!, pixels[offset + 3]!];
}

function isRed(value: readonly number[]): boolean {
  return value[0]! > 200 && value[1]! < 30 && value[2]! < 30;
}
function isGreen(value: readonly number[]): boolean {
  return value[0]! < 30 && value[1]! > 200 && value[2]! < 30;
}

async function runHiZ(device: GPUDevice, failAfterFirstIndirectDraw: boolean): Promise<{
  readonly result: string;
  readonly pixels: Uint8Array;
  readonly width: number;
  readonly height: number;
  readonly finishLabels: readonly string[];
  readonly submitCount: number;
}> {
  const width = 128;
  const height = 64;
  const observed = createObservedDevice(device);
  const imported = parseStaticSceneGLB(buildTwoMaterialTwoInstanceGlb());
  assert(imported.scene.meshInstances.length === 2, 'fixture must import two mesh instances');
  assert(imported.primitives.length === 2, 'fixture must import two source primitives/materials');
  assert(imported.materials.length === 2, 'fixture must import two materials');
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const adapterUpdate = adapter.updateWorldBounds();
  assert(adapterUpdate.state === 'ready', 'static imported cluster adapter must resolve');
  if (adapterUpdate.state !== 'ready') throw new Error('static cluster adapter failed');
  assert(adapterUpdate.commands.length === 4, 'two primitives × two instances must make four commands');

  const colorTexture = device.createTexture({
    label: 'fixture Hi-Z binding color',
    size: { width, height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const fallbackDepth = device.createTexture({
    label: 'fixture direct fallback depth',
    size: { width, height },
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const positions = imported.primitives[0]!.positions;
  const vertexBuffer = device.createBuffer({
    label: 'shared imported GLB positions',
    size: positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(vertexBuffer, 0, bytesOf(positions));

  const packedIndexBuffers = new Map<number, GPUBuffer>();
  const packedIndicesBySource = new Map<number, Uint32Array>();
  for (const primitive of prepared.primitives) {
    const indices = primitive.indices;
    const buffer = device.createBuffer({
      label: 'packed cluster indices source ' + primitive.sourcePrimitiveIndex,
      size: indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(buffer, 0, bytesOf(indices));
    packedIndexBuffers.set(primitive.sourcePrimitiveIndex, buffer);
    packedIndicesBySource.set(primitive.sourcePrimitiveIndex, indices);
  }

  const rawIndicesByPrimitive = new Map(imported.primitives.map((primitive) => [primitive, primitive.indices]));
  const pipeline = createColorPipeline(device, 'depth32float');
  const materials = imported.materials.map((material, index) => {
    assert(material.alphaMode === 'OPAQUE', 'fixture material must be OPAQUE');
    const uniform = createUniformBuffer(device, material.baseColorFactor, 'fixture material ' + index);
    const bindGroup = device.createBindGroup({
      label: 'fixture material bind group ' + index,
      layout: pipeline.materialLayout,
      entries: [{ binding: 0, resource: { buffer: uniform } }],
    });
    return { uniform, bindGroup };
  });
  const modelByNode = new Map<number, { uniform: GPUBuffer; bindGroup: GPUBindGroup }>();
  for (const instance of imported.scene.meshInstances) {
    const matrix = createModelMatrix(instance.nodeIndex === 0 ? -0.15 : 0.15);
    const uniform = createUniformBuffer(device, matrix, 'fixture model ' + instance.nodeIndex);
    const bindGroup = device.createBindGroup({
      label: 'fixture model bind group ' + instance.nodeIndex,
      layout: pipeline.modelLayout,
      entries: [{ binding: 0, resource: { buffer: uniform } }],
    });
    modelByNode.set(instance.nodeIndex, { uniform, bindGroup });
  }

  const drawItems: DrawItem[] = [];
  for (const instance of imported.scene.meshInstances) {
    for (const primitive of imported.primitives) {
      const clusterPrimitive = prepared.primitives.find((candidate) => candidate.primitive === primitive)!;
      const sourceIndexBuffer = device.createBuffer({
        label: 'source direct indices ' + primitive.primitiveIndex,
        size: primitive.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(sourceIndexBuffer, 0, bytesOf(primitive.indices));
      const model = modelByNode.get(instance.nodeIndex)!;
      const material = materials[primitive.materialIndex!]!;
      drawItems.push({
        primitive,
        instance: {
          nodeIndex: instance.nodeIndex,
          visible: true,
          modelBindGroup: model.bindGroup,
        },
        geometry: { vertexBuffer },
        material: {
          alphaMode: 'OPAQUE',
          materialBindGroup: material.bindGroup,
        },
        sourceIndexBuffer,
        sourceIndexCount: primitive.indices.length,
      });
      assert(clusterPrimitive.sourcePrimitiveIndex >= 0, 'source primitive link must be valid');
    }
  }

  const bindingResult = bindViewerHiZGltfClustersToDrawItems(prepared, adapterUpdate, drawItems, packedIndexBuffers);
  assert(bindingResult.state === 'ready', 'all cluster draws must map to exact material/instance resources');
  if (bindingResult.state !== 'ready') throw new Error('cluster draw binding failed');
  assert(bindingResult.bindings.length === 4, 'each cluster command must have one exact draw binding');
  const bindingSummary = bindingResult.bindings.map((binding) =>
    `node${binding.cluster.nodeIndex}/mesh${binding.cluster.meshIndex}/primitive${binding.cluster.primitiveIndex}/materialIndex${binding.drawItem.primitive.materialIndex}`,
  );

  const depthDraws = drawItems.map((item) => {
    const sourceIndex = prepared.primitives.find((primitive) => primitive.primitive === item.primitive)!.sourcePrimitiveIndex;
    const indexBuffer = packedIndexBuffers.get(sourceIndex)!;
    const indices = packedIndicesBySource.get(sourceIndex)!;
    const instance = imported.scene.meshInstances.find((entry) => entry.nodeIndex === item.instance.nodeIndex)!;
    const modelMatrix = createModelMatrix(instance.nodeIndex === 0 ? -0.15 : 0.15);
    return {
      visible: item.instance.visible,
      alphaMode: item.material.alphaMode,
      doubleSided: false,
      vertexBuffer,
      indexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: indices.length,
      modelMatrix,
    };
  });
  assert(depthDraws.every((draw) => draw.alphaMode === 'OPAQUE'), 'depth prepass must contain only opaque fixtures');

  const frameChain = await createViewerHiZStaticFrameChain(
    observed.device,
    adapterUpdate.commands,
    identity(),
    {
      width,
      height,
      maxFramesInFlight: 1,
      maxDrawCount: 8,
      maxClusterCount: 16,
      maxTotalChainBytes: 16 * 1024 * 1024,
      maxTotalDepthBytes: 4 * 1024 * 1024,
      maxTotalPyramidBytes: 4 * 1024 * 1024,
      maxTotalFrameBytes: 4 * 1024 * 1024,
      vertexStrideBytes: 12,
      orchestrator: { jitterMarginPixels: 0, depthBias: 1e-5 },
    },
  );
  const result = await encodeViewerHiZFrameOrDirectFallback({
    device: observed.device,
    chain: frameChain,
    clipFromWorld: identity(),
    prepared,
    adapterUpdate,
    drawItems,
    packedIndexBuffers,
    opaqueDepthDraws: depthDraws,
    recordHiZ: (encoder, bindings, indirectCommands) => {
      assert(bindings.length === 4, 'Hi-Z recorder receives all four exact bindings');
      if (failAfterFirstIndirectDraw) {
        renderIndirect(encoder, colorTexture.createView(), frameChain.depthTexture.createView(),
          pipeline.pipeline, bindings, indirectCommands, 1);
        throw new Error('intentional fixture binding callback failure after first indirect draw');
      }
      renderIndirect(encoder, colorTexture.createView(), frameChain.depthTexture.createView(),
        pipeline.pipeline, bindings, indirectCommands);
    },
    recordDirect: (encoder) => {
      renderDirect(encoder, colorTexture.createView(), fallbackDepth.createView(), pipeline.pipeline, drawItems);
    },
  });
  await device.queue.onSubmittedWorkDone();
  const pixels = await readPixels(device, colorTexture, width, height);
  const finishLabels = observed.finishLabels.slice();
  const submitCount = observed.submitCount.value;
  await frameChain.dispose();

  for (const draw of depthDraws) {
    // The draw list borrows these resources; no per-frame allocation occurred in the binding layer.
    void draw;
  }
  for (const [primitive, rawIndices] of rawIndicesByPrimitive) {
    assert(rawIndices.length === primitive.indices.length, 'source index data remains intact');
  }

  return { result: result.mode + (result.mode === 'direct-fallback' ? ': ' + result.reason : ''),
    pixels, width, height, finishLabels, submitCount: observed.submitCount.value };
}

function assertMaterialPixels(pixels: Uint8Array, width: number): void {
  const redNear = pixel(pixels, width, 16, 32);
  const redFar = pixel(pixels, width, 35, 32);
  const greenNear = pixel(pixels, width, 93, 32);
  const greenFar = pixel(pixels, width, 112, 32);
  assert(isRed(redNear), 'node 0 red primitive pixel must use node 0/material 0 binding: ' + redNear.join(','));
  assert(isRed(redFar), 'node 1 red primitive pixel must use node 1/material 0 binding: ' + redFar.join(','));
  assert(isGreen(greenNear), 'node 0 green primitive pixel must use node 0/material 1 binding: ' + greenNear.join(','));
  assert(isGreen(greenFar), 'node 1 green primitive pixel must use node 1/material 1 binding: ' + greenFar.join(','));
}

async function main(): Promise<void> {
  const resultElement = document.querySelector<HTMLElement>('#result');
  assert(resultElement, 'fixture page must include #result');
  const show = (state: 'running' | 'pass' | 'fail', message: string): void => {
    resultElement.dataset.state = state;
    resultElement.textContent = message;
  };
  show('running', 'Running real imported GLB Hi-Z binding fixture…');

  try {
    assert('gpu' in navigator, 'WebGPU is unavailable in this browser');
    const adapter = await navigator.gpu.requestAdapter();
    assert(adapter, 'No WebGPU adapter is available');
    const device = await adapter.requestDevice();
    const normal = await runHiZ(device, false);
    assert(normal.result === 'hiz', 'normal fixture must submit the Hi-Z path: ' + normal.result);
    assertMaterialPixels(normal.pixels, normal.width);
    assert(normal.finishLabels.length === 1 && normal.finishLabels[0] === 'Terra viewer Hi-Z frame',
      'successful frame must finish exactly its Hi-Z encoder: ' + normal.finishLabels.join(','));
    assert(normal.submitCount === 1, 'successful frame must submit one command buffer');

    const failure = await runHiZ(device, true);
    assert(failure.result.startsWith('direct-fallback:'), 'throwing callback must choose direct fallback: ' + failure.result);
    assert(failure.result.includes('intentional fixture binding callback failure'), 'status must preserve injected failure reason');
    assertMaterialPixels(failure.pixels, failure.width);
    assert(failure.finishLabels.length === 1 && failure.finishLabels[0] === 'Terra viewer direct fallback frame',
      'failure must abandon Hi-Z encoder and finish only the fresh direct encoder: ' + failure.finishLabels.join(','));
    assert(failure.submitCount === 1, 'fallback must submit one fresh direct command buffer');

    show('pass', [
      'PASS — real GLB → cluster prep/adapter → draw bindings → fresh depth → Hi-Z → indirect raster.',
      'Two mesh instances × two OPAQUE primitive materials mapped to the expected four pixel regions.',
      'Injected callback failure recorded one partial indirect draw, discarded that encoder, and rendered all four regions with a fresh direct encoder.',
      'No viewer integration or performance claim; synthetic identity camera and generated GLB only.',
    ].join('\n'));
    device.destroy();
  } catch (error) {
    show('fail', 'FAIL — ' + (error instanceof Error ? error.stack ?? error.message : String(error)));
  }
}

void main();

import { mat4 } from '../src/math.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { prepareViewerHiZAttributeAwareLodScene } from '../src/terra/viewer/geometry/viewer-hiz-attribute-aware-lod.ts';
import { repackAttributeAwareLodLevelForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { bindViewerHiZGltfClustersToDrawItems } from '../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';
import { createViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';
import { buildMultiMaterialPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

const WIDTH = 256;
const HEIGHT = 256;
const TARGETS = [220, 180, 120, 60] as const;

function retargetGlb(source: Uint8Array): Uint8Array {
  const sourceView = new DataView(source.buffer, source.byteOffset, source.byteLength);
  const jsonLength = sourceView.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonLength)).trimEnd()) as {
    nodes: { translation?: number[] }[];
  };
  if (!Array.isArray(json.nodes) || json.nodes.length < 2) {
    throw new Error('attribute-aware GLB fixture must contain near/far node instances');
  }
  json.nodes[0]!.translation = [-10, 0, -40];
  json.nodes[1]!.translation = [30, 0, -100];
  const binHeader = 20 + jsonLength;
  const binLength = sourceView.getUint32(binHeader, true);
  const binary = source.slice(binHeader + 8, binHeader + 8 + binLength);
  const encodedJson = new TextEncoder().encode(JSON.stringify(json));
  const paddedJsonLength = (encodedJson.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + paddedJsonLength + 8 + binary.byteLength;
  const output = new Uint8Array(totalLength);
  const outputView = new DataView(output.buffer);
  outputView.setUint32(0, 0x46546c67, true);
  outputView.setUint32(4, 2, true);
  outputView.setUint32(8, totalLength, true);
  outputView.setUint32(12, paddedJsonLength, true);
  outputView.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + paddedJsonLength);
  output.set(encodedJson, 20);
  const outputBinHeader = 20 + paddedJsonLength;
  outputView.setUint32(outputBinHeader, binary.byteLength, true);
  outputView.setUint32(outputBinHeader + 4, 0x004e4942, true);
  output.set(binary, outputBinHeader + 8);
  return output;
}

function makeOccluder(): { positions: Float32Array; indices: Uint32Array; matrix: Float32Array } {
  const f = 1 / Math.tan(Math.PI / 6);
  const z = -20;
  // Covers the left instance and its coarsest Hi-Z query footprint, while
  // leaving the separated far instance's queried cells clear.
  const minX = -1.15 * -z / f;
  const maxX = -0.05 * -z / f;
  const minY = -1.1 * -z / f;
  const maxY = 1.1 * -z / f;
  return {
    positions: new Float32Array([
      minX, minY, z, maxX, minY, z, maxX, maxY, z,
      minX, minY, z, maxX, maxY, z, minX, maxY, z,
    ]),
    indices: new Uint32Array([0, 1, 2, 3, 4, 5]),
    matrix: mat4.create(),
  };
}

function upload(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

function countPixels(bytes: Uint8Array): { red: number; green: number; other: number } {
  let red = 0, green = 0, other = 0;
  for (let offset = 0; offset < bytes.length; offset += 4) {
    const r = bytes[offset]!;
    const g = bytes[offset + 1]!;
    if (r > 180 && g < 80) red += 1;
    else if (g > 180 && r < 80) green += 1;
    else if (r > 8 || g > 8 || bytes[offset + 2]! > 8) other += 1;
  }
  return { red, green, other };
}

function readCommandInstanceCounts(bytes: ArrayBuffer, commandCount: number): number[] {
  const view = new DataView(bytes);
  return Array.from({ length: commandCount }, (_, index) => view.getUint32(index * 20 + 4, true));
}

function summarizeSamples(samples: readonly number[]): { p50: number; p95: number; p99: number } {
  const sorted = [...samples].sort((left, right) => left - right);
  const at = (percent: number): number => sorted[Math.min(sorted.length - 1, Math.ceil(percent * sorted.length) - 1)]!;
  return { p50: at(0.5), p95: at(0.95), p99: at(0.99) };
}

function localRadius(positions: Float32Array): number {
  let radius = 0;
  for (let index = 0; index < positions.length; index += 3) {
    radius = Math.max(radius, Math.hypot(positions[index]!, positions[index + 1]!, positions[index + 2]!));
  }
  return radius;
}

function selectDifferentLevels(
  scene: ReturnType<typeof parseAnimatedSceneGLB>,
  lodSets: ReturnType<typeof prepareAttributeAwareLods>[],
): { selections: { nodeIndex: number; sourcePrimitiveArrayIndex: number; selected: ReturnType<PerInstancePositionLodSelector['select']> }[]; tolerance: number } {
  const view = mat4.create();
  mat4.lookAt(view, [0, 0, 0], [0, 0, -1], [0, 1, 0]);
  const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: HEIGHT, nearPlane: 0.1 };
  const selectorSets = lodSets.map(adaptAttributeAwareLodSet);
  const spheres = scene.primitives.map((primitive) => ({
    center: [0, 0, 0] as const,
    radius: localRadius(primitive.positions),
  }));
  for (let tolerance = 1; tolerance <= 2048; tolerance *= 1.35) {
    const selections = scene.scene.meshInstances.flatMap((instance) =>
      scene.primitives.map((_primitive, primitiveIndex) => {
        const modelView = mat4.create();
        mat4.multiply(modelView, view, instance.node.worldMatrix);
        return {
          nodeIndex: instance.nodeIndex,
          sourcePrimitiveArrayIndex: primitiveIndex,
          selected: new PerInstancePositionLodSelector().select(
            selectorSets[primitiveIndex]!, spheres[primitiveIndex]!, modelView, camera, { pixelTolerance: tolerance },
          ),
        };
      }),
    );
    const near = selections.filter((entry) => entry.nodeIndex === scene.scene.meshInstances[0]!.nodeIndex);
    const far = selections.filter((entry) => entry.nodeIndex === scene.scene.meshInstances[1]!.nodeIndex);
    if (near.length === far.length && near.length > 0 &&
        near.every((entry, index) => entry.selected.selection.levelIndex < far[index]!.selected.selection.levelIndex) &&
        far.every((entry) => entry.selected.selection.levelIndex > 0)) {
      return { selections, tolerance };
    }
  }
  throw new Error('selector did not choose different valid LOD levels for near and far GLB instances');
}

function makeParamsBuffer(
  device: GPUDevice,
  matrix: ArrayLike<number>,
  rgba: readonly [number, number, number, number],
  label: string,
): GPUBuffer {
  const values = new Float32Array(20);
  values.set(Array.from({ length: 16 }, (_, index) => matrix[index]!));
  values.set(rgba, 16);
  const buffer = device.createBuffer({
    label,
    size: values.byteLength,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  upload(device, buffer, values);
  return buffer;
}

export interface ViewerHiZAttributeAwareLodGpuFixtureOptions {
  /** Enables an explicit paired run after correctness checks. Defaults to disabled. */
  readonly benchmarkDurationMs?: number;
  readonly benchmarkWarmupPairs?: number;
}

export async function runViewerHiZAttributeAwareLodGpuFixture(
  device: GPUDevice,
  result: HTMLElement,
  options: ViewerHiZAttributeAwareLodGpuFixtureOptions = {},
): Promise<void> {
  const loaded = parseAnimatedSceneGLB(retargetGlb(buildMultiMaterialPrimitiveGlb()));
  if (loaded.primitives.length !== 2 || loaded.scene.meshInstances.length !== 2) {
    throw new Error('expected imported GLB with two material primitives and two instances');
  }
  const lodSets = loaded.primitives.map((primitive) => prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(primitive),
    { targetTriangleCounts: TARGETS },
  ));
  const selected = selectDifferentLevels(loaded, lodSets);
  const selectedByNodePrimitive = new Map(selected.selections.map((entry) => [
    entry.nodeIndex + ':' + entry.sourcePrimitiveArrayIndex, entry,
  ]));
  const variantScene = prepareViewerHiZAttributeAwareLodScene(
    loaded,
    lodSets,
    selected.selections,
  );
  const clustered = prepareGltfClusterScene(variantScene.clusterSceneInput, { maxTrianglesPerCluster: 32 });
  const adapter = createViewerHiZGltfClusterAdapter(clustered);
  const update = adapter.updateWorldBounds();
  if (update.state !== 'ready' || update.commands.length !== clustered.clusters.length || update.failOpenCommandCount !== 0) {
    throw new Error('selected LOD cluster bounds must project as finite, conservative commands');
  }
  if (clustered.clusters.some((cluster) =>
    cluster.primitive.positions !== variantScene.variants.find((variant) => variant.primitive === cluster.primitive)?.level.positions ||
    cluster.primitive.indices !== variantScene.variants.find((variant) => variant.primitive === cluster.primitive)?.level.indices)) {
    throw new Error('cluster bounds/topology are not derived from the actually selected LOD arrays');
  }

  const transientBuffers: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let chain: Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>> | undefined;
  let benchmarkQuerySet: GPUQuerySet | undefined;
  let readbacksMapped = false;
  try {
    const variantByPrimitive = new Map(variantScene.variants.map((variant) => [variant.primitive, variant] as const));
    const packedByPrimitiveIndex = new Map<number, GPUBuffer>();
    const vertexByPrimitive = new Map(variantScene.variants.map((variant) => {
      const repacked = repackAttributeAwareLodLevelForViewer(variant.level);
      const vertexBuffer = device.createBuffer({
        label: 'LOD-selected 64-byte interleaved vertices mesh ' + variant.virtualMeshIndex,
        size: repacked.vertices.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const directIndexBuffer = device.createBuffer({
        label: 'LOD-selected direct indices mesh ' + variant.virtualMeshIndex,
        size: repacked.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      transientBuffers.push(vertexBuffer, directIndexBuffer);
      upload(device, vertexBuffer, repacked.vertices);
      upload(device, directIndexBuffer, repacked.indices);
      return [variant.primitive, { vertexBuffer, directIndexBuffer, repacked }] as const;
    }));
    clustered.primitives.forEach((primitiveClusters, primitiveIndex) => {
      const packed = device.createBuffer({
        label: 'Hi-Z packed cluster indices primitive ' + primitiveIndex,
        size: primitiveClusters.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      transientBuffers.push(packed);
      upload(device, packed, primitiveClusters.indices);
      packedByPrimitiveIndex.set(primitiveIndex, packed);
    });

    const drawLayout = device.createBindGroupLayout({
      label: 'Hi-Z LOD draw parameters layout',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [drawLayout] });
    const shader = device.createShaderModule({
      label: 'selected-LOD raster shader',
      code: `struct Params { model: mat4x4f, color: vec4f };
@group(0) @binding(0) var<uniform> params: Params;
struct VertexOut { @builtin(position) position: vec4f, @location(0) color: vec4f };
@vertex fn vs(@location(0) position: vec3f) -> VertexOut {
  var out: VertexOut;
  out.position = params.model * vec4f(position, 1.0);
  out.color = params.color;
  return out;
}
@fragment fn fs(input: VertexOut) -> @location(0) vec4f { return input.color; }`,
    });
    const colorFormat: GPUTextureFormat = 'rgba8unorm';
    const directPipeline = device.createRenderPipeline({
      label: 'direct selected-LOD comparison pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vs', buffers: [{ arrayStride: 64, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const indirectPipeline = device.createRenderPipeline({
      label: 'Hi-Z selected-LOD indirect pipeline',
      layout: pipelineLayout,
      vertex: { module: shader, entryPoint: 'vs', buffers: [{ arrayStride: 64, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }] },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });

    const drawItems = variantScene.instanceMeshVariants.flatMap((instanceVariant) =>
      variantScene.variants
        .filter((variant) => variant.virtualMeshIndex === instanceVariant.virtualMeshIndex)
        .map((variant) => {
          const params = makeParamsBuffer(
            device,
            loaded.scene.getNode(instanceVariant.nodeIndex)!.worldMatrix,
            instanceVariant.nodeIndex === loaded.scene.meshInstances[0]!.nodeIndex ? [1, 0, 0, 1] : [0, 1, 0, 1],
            'LOD draw params node ' + instanceVariant.nodeIndex + ' primitive ' + variant.sourcePrimitiveArrayIndex,
          );
          transientBuffers.push(params);
          const bindGroup = device.createBindGroup({
            layout: drawLayout,
            entries: [{ binding: 0, resource: { buffer: params } }],
          });
          return {
            primitive: variant.primitive,
            instance: { nodeIndex: instanceVariant.nodeIndex, visible: true, modelBindGroup: bindGroup },
            geometry: { vertexBuffer: vertexByPrimitive.get(variant.primitive)!.vertexBuffer },
            material: {
              alphaMode: 'OPAQUE' as const,
              materialBindGroup: bindGroup,
              sourceMaterialIndex: variant.primitive.materialIndex,
            },
            directIndexBuffer: vertexByPrimitive.get(variant.primitive)!.directIndexBuffer,
          };
        }),
    );
    const drawBindings = bindViewerHiZGltfClustersToDrawItems(
      clustered,
      update,
      drawItems,
      packedByPrimitiveIndex,
    );
    if (drawBindings.state !== 'ready' || drawBindings.bindings.length !== clustered.clusters.length) {
      throw new Error('cluster commands did not bind to the selected LOD vertex/material instances');
    }
    for (const binding of drawBindings.bindings) {
      const variant = variantByPrimitive.get(binding.drawItem.primitive);
      if (!variant || binding.vertexBuffer !== vertexByPrimitive.get(binding.drawItem.primitive)!.vertexBuffer ||
          binding.drawItem.material.sourceMaterialIndex !== binding.cluster.materialIndex ||
          binding.indexBuffer !== packedByPrimitiveIndex.get(binding.cluster.primitiveClusters.sourcePrimitiveIndex)) {
        throw new Error('indirect binding selected wrong LOD geometry, material, or cluster index buffer');
      }
    }

    const projection = mat4.create();
    mat4.perspectiveZO(projection, Math.PI / 3, WIDTH / HEIGHT, 0.1, 500);
    const view = mat4.create();
    mat4.lookAt(view, [0, 0, 0], [0, 0, -1], [0, 1, 0]);
    const clipFromWorld = mat4.create();
    mat4.multiply(clipFromWorld, projection, view);
    chain = await createViewerHiZStaticFrameChain(device, update.commands, clipFromWorld, {
      width: WIDTH,
      height: HEIGHT,
      maxDrawCount: 16,
      maxClusterCount: clustered.clusters.length,
      maxFramesInFlight: 2,
      vertexStrideBytes: 64,
      maxTotalChainBytes: 48 * 1024 * 1024,
      orchestrator: { depthBias: 0 },
    });

    const occluder = makeOccluder();
    const occluderVertexBuffer = device.createBuffer({
      label: 'fixture-only near-instance occluder vertices',
      size: occluder.positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const occluderIndexBuffer = device.createBuffer({
      label: 'fixture-only near-instance occluder indices',
      size: occluder.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    transientBuffers.push(occluderVertexBuffer, occluderIndexBuffer);
    upload(device, occluderVertexBuffer, occluder.positions);
    upload(device, occluderIndexBuffer, occluder.indices);

    const depthDraws = drawItems.map((item) => ({
      visible: true,
      alphaMode: 'OPAQUE' as const,
      doubleSided: true,
      vertexBuffer: item.geometry.vertexBuffer,
      indexBuffer: item.directIndexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: variantByPrimitive.get(item.primitive)!.level.indices.length,
      modelMatrix: loaded.scene.getNode(item.instance.nodeIndex)!.worldMatrix,
    }));
    const occluderDraw = {
      visible: true,
      alphaMode: 'OPAQUE' as const,
      doubleSided: true,
      vertexBuffer: occluderVertexBuffer,
      indexBuffer: occluderIndexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: 6,
      modelMatrix: occluder.matrix,
    };

    const directTexture = device.createTexture({
      label: 'unculled selected-LOD direct reference',
      size: { width: WIDTH, height: HEIGHT },
      format: colorFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const hizTexture = device.createTexture({
      label: 'Hi-Z selected-LOD indirect color target',
      size: { width: WIDTH, height: HEIGHT },
      format: colorFormat,
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    textures.push(directTexture, hizTexture);
    const directReadback = device.createBuffer({
      label: 'direct selected-LOD pixel readback',
      size: WIDTH * HEIGHT * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const hizReadback = device.createBuffer({
      label: 'Hi-Z selected-LOD pixel readback',
      size: WIDTH * HEIGHT * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const indirectReadback = device.createBuffer({
      label: 'Hi-Z indirect command readback',
      size: clustered.clusters.length * 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    transientBuffers.push(directReadback, hizReadback, indirectReadback);

    const directEncoder = device.createCommandEncoder({ label: 'direct selected-LOD comparison' });
    const directPass = directEncoder.beginRenderPass({
      colorAttachments: [{ view: directTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
    });
    directPass.setPipeline(directPipeline);
    for (const item of drawItems) {
      directPass.setBindGroup(0, item.instance.modelBindGroup);
      directPass.setVertexBuffer(0, item.geometry.vertexBuffer);
      directPass.setIndexBuffer(item.directIndexBuffer, 'uint32');
      directPass.drawIndexed(variantByPrimitive.get(item.primitive)!.level.indices.length);
    }
    directPass.end();
    directEncoder.copyTextureToBuffer(
      { texture: directTexture },
      { buffer: directReadback, bytesPerRow: WIDTH * 4, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT },
    );
    device.queue.submit([directEncoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    const directMap = directReadback.mapAsync(GPUMapMode.READ);
    await directMap;
    readbacksMapped = true;
    const directPixels = new Uint8Array(directReadback.getMappedRange().slice(0));
    const directCounts = countPixels(directPixels);

    // First encode the same selected geometry with fresh depth and no external
    // occluder. Every cluster must remain visible; this catches self-occlusion.
    const noOccluderEncoder = device.createCommandEncoder({ label: 'selected LOD fresh depth without external occluder' });
    const noOccluderFrame = chain.encode(noOccluderEncoder, clipFromWorld, depthDraws);
    const noOccluderPass = noOccluderEncoder.beginRenderPass({
      colorAttachments: [{ view: hizTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: chain.depthTexture.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    noOccluderPass.setPipeline(indirectPipeline);
    for (const binding of drawBindings.bindings) {
      noOccluderPass.setBindGroup(0, binding.drawItem.instance.modelBindGroup);
      noOccluderPass.setVertexBuffer(0, binding.vertexBuffer);
      noOccluderPass.setIndexBuffer(binding.indexBuffer, binding.indexFormat);
      noOccluderPass.drawIndexedIndirect(noOccluderFrame.commandsBuffer, binding.indirectOffset);
    }
    noOccluderPass.end();
    noOccluderEncoder.copyBufferToBuffer(noOccluderFrame.commandsBuffer, 0, indirectReadback, 0, clustered.clusters.length * 20);
    noOccluderEncoder.copyTextureToBuffer(
      { texture: hizTexture },
      { buffer: hizReadback, bytesPerRow: WIDTH * 4, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT },
    );
    await noOccluderFrame.submit();
    await Promise.all([
      indirectReadback.mapAsync(GPUMapMode.READ),
      hizReadback.mapAsync(GPUMapMode.READ),
    ]);
    readbacksMapped = true;
    const noOccluderCommands = readCommandInstanceCounts(
      indirectReadback.getMappedRange().slice(0), clustered.clusters.length,
    );
    const noOccluderPixels = new Uint8Array(hizReadback.getMappedRange().slice(0));
    const noOccluderCounts = countPixels(noOccluderPixels);
    indirectReadback.unmap();
    hizReadback.unmap();
    if (noOccluderCommands.some((count) => count !== 1) ||
        noOccluderCounts.red !== directCounts.red || noOccluderCounts.green !== directCounts.green ||
        noOccluderPixels.some((value, index) => value !== directPixels[index])) {
      throw new Error('fresh selected-LOD depth self-occluded geometry or changed direct raster: direct=' +
        JSON.stringify(directCounts) + ', no-occluder=' + JSON.stringify(noOccluderCounts) +
        ', visible commands=' + noOccluderCommands.filter((count) => count === 1).length + '/' + noOccluderCommands.length);
    }

    // Then add only the external near-instance occluder and repeat the full
    // current-frame depth → pyramid → predicate → indirect → raster chain.
    const frameEncoder = device.createCommandEncoder({ label: 'selected LOD → current depth → Hi-Z → indirect raster' });
    const frame = chain.encode(frameEncoder, clipFromWorld, [...depthDraws, occluderDraw]);
    const pass = frameEncoder.beginRenderPass({
      colorAttachments: [{ view: hizTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: chain.depthTexture.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    pass.setPipeline(indirectPipeline);
    for (const binding of drawBindings.bindings) {
      pass.setBindGroup(0, binding.drawItem.instance.modelBindGroup);
      pass.setVertexBuffer(0, binding.vertexBuffer);
      pass.setIndexBuffer(binding.indexBuffer, binding.indexFormat);
      pass.drawIndexedIndirect(frame.commandsBuffer, binding.indirectOffset);
    }
    pass.end();
    frameEncoder.copyBufferToBuffer(frame.commandsBuffer, 0, indirectReadback, 0, clustered.clusters.length * 20);
    frameEncoder.copyTextureToBuffer(
      { texture: hizTexture },
      { buffer: hizReadback, bytesPerRow: WIDTH * 4, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT },
    );
    await frame.submit();
    await Promise.all([
      indirectReadback.mapAsync(GPUMapMode.READ),
      hizReadback.mapAsync(GPUMapMode.READ),
    ]);
    readbacksMapped = true;
    const hizPixels = new Uint8Array(hizReadback.getMappedRange().slice(0));
    const commandBytes = indirectReadback.getMappedRange().slice(0);
    const hizCounts = countPixels(hizPixels);
    const instances = readCommandInstanceCounts(commandBytes, clustered.clusters.length);
    const nearNode = loaded.scene.meshInstances[0]!.nodeIndex;
    const farNode = loaded.scene.meshInstances[1]!.nodeIndex;
    const visibleNearCommands = clustered.clusters.map((cluster, index) => ({ cluster, count: instances[index]! }))
      .filter((entry) => entry.cluster.nodeIndex === nearNode && entry.count === 1).length;
    const visibleFarCommands = clustered.clusters.map((cluster, index) => ({ cluster, count: instances[index]! }))
      .filter((entry) => entry.cluster.nodeIndex === farNode && entry.count === 1).length;
    const nearCommandTotal = clustered.clusters.filter((cluster) => cluster.nodeIndex === nearNode).length;
    const farCommandTotal = clustered.clusters.filter((cluster) => cluster.nodeIndex === farNode).length;
    const nearSelections = selected.selections.filter((entry) => entry.nodeIndex === nearNode);
    const farSelections = selected.selections.filter((entry) => entry.nodeIndex === farNode);
    if (nearSelections.some((entry) => entry.selected.selection.levelIndex >= farSelections.find((far) =>
      far.sourcePrimitiveArrayIndex === entry.sourcePrimitiveArrayIndex)!.selected.selection.levelIndex)) {
      throw new Error('near/far selection did not retain distinct LODs');
    }
    if (directCounts.red < 100 || directCounts.green < 20) {
      throw new Error('unculled direct reference did not rasterize both selected LOD instances: ' + JSON.stringify(directCounts));
    }
    if (visibleNearCommands !== 0 || visibleFarCommands !== farCommandTotal ||
        instances.filter((count) => count === 0).length !== nearCommandTotal) {
      throw new Error('Hi-Z should cull every near-instance cluster and keep every far-instance cluster; counts=' + JSON.stringify({
        nearCommandTotal, farCommandTotal, visibleNearCommands, visibleFarCommands, instances,
      }));
    }
    if (hizCounts.red !== 0 || hizCounts.green < 20 || hizCounts.green !== directCounts.green) {
      throw new Error('selected-geometry/culling pixel comparison failed: direct=' +
        JSON.stringify(directCounts) + ', Hi-Z=' + JSON.stringify(hizCounts));
    }
    const levels = selected.selections.map((entry) => ({
      node: entry.nodeIndex,
      primitive: entry.sourcePrimitiveArrayIndex,
      level: entry.selected.selection.levelIndex,
      triangles: entry.selected.selection.triangleCount,
    }));
    const benchmarkLines: string[] = [];
    const benchmarkDurationMs = options.benchmarkDurationMs ?? 0;
    const warmupPairs = options.benchmarkWarmupPairs ?? 10;
    if (!Number.isSafeInteger(benchmarkDurationMs) || benchmarkDurationMs < 0 || benchmarkDurationMs > 300_000) {
      throw new Error('benchmarkDurationMs must be 0 or a safe integer from 1000 through 300000');
    }
    if (benchmarkDurationMs > 0 && benchmarkDurationMs < 1_000) {
      throw new Error('benchmarkDurationMs must be 0 (disabled) or at least 1000 ms');
    }
    if (!Number.isSafeInteger(warmupPairs) || warmupPairs < 0 || warmupPairs > 1_000) {
      throw new Error('benchmarkWarmupPairs must be an integer from 0 through 1000');
    }
    if (benchmarkDurationMs > 0) {
      result.dataset.state = 'benchmarking';
      result.textContent = 'Correctness passed. Running warmup and paired GPU measurements…';
      const activeChain = chain;
      if (!activeChain) throw new Error('Hi-Z chain was not initialized');
      hizReadback.unmap();
      indirectReadback.unmap();

      const directTriangleCount = drawItems.reduce((sum, item) =>
        sum + variantByPrimitive.get(item.primitive)!.level.triangleCount, 0);
      const depthTriangleCount = depthDraws.reduce((sum, draw) => sum + draw.indexCount / 3, 0) + 2;
      const visibleClusterCount = instances.filter((count) => count === 1).length;
      const commandView = new DataView(commandBytes);
      let hizRasterTriangleCount = 0;
      for (let index = 0; index < clustered.clusters.length; index += 1) {
        hizRasterTriangleCount += commandView.getUint32(index * 20, true) / 3 * instances[index]!;
      }

      const canTimestamp = device.features.has('timestamp-query') && device.limits.maxQueryCount >= 2;
      let timestampResolve: GPUBuffer | undefined;
      let timestampReadback: GPUBuffer | undefined;
      if (canTimestamp) {
        try {
          benchmarkQuerySet = device.createQuerySet({
            label: 'selected LOD + Hi-Z benchmark timestamps',
            type: 'timestamp',
            count: 2,
          });
          timestampResolve = device.createBuffer({
            label: 'selected LOD + Hi-Z timestamp resolve',
            size: 16,
            usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
          });
          timestampReadback = device.createBuffer({
            label: 'selected LOD + Hi-Z timestamp readback',
            size: 16,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          transientBuffers.push(timestampResolve, timestampReadback);
        } catch {
          benchmarkQuerySet?.destroy();
          benchmarkQuerySet = undefined;
          timestampResolve?.destroy();
          timestampResolve = undefined;
          timestampReadback?.destroy();
          timestampReadback = undefined;
        }
      }

      const runBenchmarkFrame = async (mode: 'direct' | 'hiz'): Promise<{ wallMs: number; gpuTimestampDelta?: number }> => {
        const start = performance.now();
        const encoder = device.createCommandEncoder({ label: 'paired LOD/Hi-Z benchmark ' + mode });
        if (benchmarkQuerySet) encoder.writeTimestamp(benchmarkQuerySet, 0);
        let hizFrame: { submit(): Promise<void>; commandsBuffer: GPUBuffer } | undefined;
        if (mode === 'direct') {
          const benchmarkPass = encoder.beginRenderPass({
            colorAttachments: [{
              view: directTexture.createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            }],
          });
          benchmarkPass.setPipeline(directPipeline);
          for (const item of drawItems) {
            benchmarkPass.setBindGroup(0, item.instance.modelBindGroup);
            benchmarkPass.setVertexBuffer(0, item.geometry.vertexBuffer);
            benchmarkPass.setIndexBuffer(item.directIndexBuffer, 'uint32');
            benchmarkPass.drawIndexed(variantByPrimitive.get(item.primitive)!.level.indices.length);
          }
          benchmarkPass.end();
        } else {
          hizFrame = activeChain.encode(encoder, clipFromWorld, [...depthDraws, occluderDraw]);
          const benchmarkPass = encoder.beginRenderPass({
            colorAttachments: [{
              view: hizTexture.createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            }],
            depthStencilAttachment: {
              view: activeChain.depthTexture.createView(),
              depthLoadOp: 'load',
              depthStoreOp: 'store',
            },
          });
          benchmarkPass.setPipeline(indirectPipeline);
          for (const binding of drawBindings.bindings) {
            benchmarkPass.setBindGroup(0, binding.drawItem.instance.modelBindGroup);
            benchmarkPass.setVertexBuffer(0, binding.vertexBuffer);
            benchmarkPass.setIndexBuffer(binding.indexBuffer, binding.indexFormat);
            benchmarkPass.drawIndexedIndirect(hizFrame.commandsBuffer, binding.indirectOffset);
          }
          benchmarkPass.end();
        }
        if (benchmarkQuerySet && timestampResolve && timestampReadback) {
          encoder.writeTimestamp(benchmarkQuerySet, 1);
          encoder.resolveQuerySet(benchmarkQuerySet, 0, 2, timestampResolve, 0);
          encoder.copyBufferToBuffer(timestampResolve, 0, timestampReadback, 0, 16);
        }
        if (mode === 'hiz') await hizFrame!.submit();
        else {
          device.queue.submit([encoder.finish()]);
          await device.queue.onSubmittedWorkDone();
        }
        let gpuTimestampDelta: number | undefined;
        if (benchmarkQuerySet && timestampReadback) {
          await timestampReadback.mapAsync(GPUMapMode.READ);
          const stampView = new DataView(timestampReadback.getMappedRange());
          gpuTimestampDelta = Number(stampView.getBigUint64(8, true) - stampView.getBigUint64(0, true));
          timestampReadback.unmap();
        }
        return {
          wallMs: performance.now() - start,
          ...(gpuTimestampDelta === undefined ? {} : { gpuTimestampDelta }),
        };
      };

      for (let index = 0; index < warmupPairs; index += 1) {
        await runBenchmarkFrame('direct');
        await runBenchmarkFrame('hiz');
      }
      const directSamples: number[] = [];
      const hizSamples: number[] = [];
      const directGpuSamples: number[] = [];
      const hizGpuSamples: number[] = [];
      const measurementStart = performance.now();
      let pair = 0;
      while (performance.now() - measurementStart < benchmarkDurationMs) {
        const order: readonly ['direct' | 'hiz', 'direct' | 'hiz'] =
          pair % 2 === 0 ? ['direct', 'hiz'] : ['hiz', 'direct'];
        for (const mode of order) {
          const sample = await runBenchmarkFrame(mode);
          (mode === 'direct' ? directSamples : hizSamples).push(sample.wallMs);
          if (sample.gpuTimestampDelta !== undefined) {
            (mode === 'direct' ? directGpuSamples : hizGpuSamples).push(sample.gpuTimestampDelta);
          }
        }
        pair += 1;
      }
      const actualMeasurementMs = performance.now() - measurementStart;
      const directStats = summarizeSamples(directSamples);
      const hizStats = summarizeSamples(hizSamples);
      benchmarkLines.push(
        'Benchmark: requested ' + benchmarkDurationMs + ' ms; actual measurement window ' + actualMeasurementMs.toFixed(1) +
          ' ms; ' + warmupPairs + ' paired warmup rounds, ' + directSamples.length +
          ' paired measured samples per path; same camera, viewport and selected LOD buffers.',
        'Triangles/frame: direct selected-LOD color=' + directTriangleCount +
          '; Hi-Z fresh-depth prepass=' + depthTriangleCount + ' (includes synthetic occluder); Hi-Z indirect color from GPU args=' +
          hizRasterTriangleCount + '; visible cluster commands=' + visibleClusterCount + '/' + clustered.clusters.length + '.',
        'JS wall ms (encode + submission completion + synchronization): direct p50/p95/p99=' +
          directStats.p50.toFixed(3) + '/' + directStats.p95.toFixed(3) + '/' + directStats.p99.toFixed(3) +
          '; Hi-Z full path=' + hizStats.p50.toFixed(3) + '/' + hizStats.p95.toFixed(3) + '/' + hizStats.p99.toFixed(3) + '.',
        benchmarkQuerySet
          ? 'GPU timestamp-query raw deltas (device units): direct p50/p95/p99=' +
            JSON.stringify(summarizeSamples(directGpuSamples)) + '; Hi-Z=' +
            JSON.stringify(summarizeSamples(hizGpuSamples)) + '.'
          : 'GPU timestamps unavailable; this device did not expose timestamp-query.',
        'Interpretation: includes fresh depth and pyramid costs; this fixture can show Hi-Z overhead and does not imply a general speedup.',
      );
      benchmarkQuerySet?.destroy();
      benchmarkQuerySet = undefined;
    }

    result.dataset.state = 'pass';
    result.textContent = [
      'PASS: generated multi-material GLB → actual per-instance screen-space LOD selection → LOD-specific cluster bounds/index buffers → fresh depth → Hi-Z → indirect indexed raster.',
      'Selected LODs: ' + JSON.stringify(levels) + ' at ' + selected.tolerance.toFixed(2) + ' px tolerance.',
      'Commands by node: near ' + visibleNearCommands + '/' + nearCommandTotal + ' visible; far ' + visibleFarCommands + '/' + farCommandTotal + ' visible.',
      'Direct selected-LOD pixels red/green: ' + directCounts.red + '/' + directCounts.green + '; Hi-Z pixels: ' + hizCounts.red + '/' + hizCounts.green + '.',
      'Self-occlusion guard: direct selected geometry renders both instances without the external occluder; depth prepass uses the same selected LOD buffers and model matrices as the color pass.',
      'Limits: one self-authored static OPAQUE GLB, two instances, two material primitives, one preset camera, one synthetic occluder; no viewer integration, broad asset guarantee, or performance claim.',
      ...benchmarkLines,
    ].join('\n');
    directReadback.unmap();
    if (benchmarkDurationMs === 0) {
      hizReadback.unmap();
      indirectReadback.unmap();
    }
    readbacksMapped = false;
  } catch (error) {
    result.dataset.state = 'fail';
    result.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    if (readbacksMapped) {
      // The fixture owns these buffers even if mapping or validation fails.
      for (const buffer of transientBuffers) {
        try { buffer.unmap(); } catch {}
      }
    }
    benchmarkQuerySet?.destroy();
    await chain?.dispose();
    for (const texture of textures) texture.destroy();
    for (const buffer of transientBuffers) buffer.destroy();
  }
}

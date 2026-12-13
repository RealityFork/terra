import { mat4 } from '../src/math.ts';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { bindViewerHiZGltfClustersToDrawItems } from '../src/terra/viewer/geometry/viewer-hiz-draw-bindings.ts';
import { createViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';
import { prepareViewerHiZAttributeAwareLodScene } from '../src/terra/viewer/geometry/viewer-hiz-attribute-aware-lod.ts';
import { repackAttributeAwareLodLevelForViewer } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-repack.ts';
import { prepareViewerPbrTextureUv1, packViewerPbrUv1MaterialRows, withTerraViewerPbrTextureUv1, TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT } from '../src/terra/viewer/materials/viewer-pbr-texture-uv1.ts';
import { terraViewerShader } from '../src/terra/viewer/materials/viewer-shader.ts';
import { buildAttributeAwareLodUv1Glb } from './terra-attribute-aware-lod-uv1-fixture.ts';

const W = 256, H = 256;
function ensure(value: unknown, message: string): asserts value { if (!value) throw new Error(message); }
function bytesOf(source: ArrayBufferView): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(source.byteLength));
  copy.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  return copy;
}
function upload(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  device.queue.writeBuffer(buffer, 0, bytesOf(source).buffer);
}
function countCoveredRgba16fPixels(bytes: Uint8Array): number {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let covered = 0;
  for (let offset = 0; offset < bytes.byteLength; offset += 8) {
    if (view.getUint16(offset + 6, true) !== 0) covered++;
  }
  return covered;
}
function identity(): Float32Array {
  const out = new Float32Array(16);
  out[0] = out[5] = out[10] = out[15] = 1;
  return out;
}
function radius(positions: Float32Array): number {
  let out = 0;
  for (let i = 0; i < positions.length; i += 3) out = Math.max(out, Math.hypot(positions[i]!, positions[i + 1]!, positions[i + 2]!));
  return out;
}
function unpackCounts(bytes: ArrayBuffer, count: number): number[] {
  const view = new DataView(bytes);
  return Array.from({ length: count }, (_, i) => view.getUint32(i * 20 + 4, true));
}
function retarget(source: Uint8Array): Uint8Array {
  const view = new DataView(source.buffer, source.byteOffset, source.byteLength);
  const jsonBytes = view.getUint32(12, true);
  const json = JSON.parse(new TextDecoder().decode(source.subarray(20, 20 + jsonBytes)).trimEnd()) as { nodes: { translation?: number[] }[] };
  ensure(json.nodes.length >= 2, 'UV1 GLB must have two instances');
  json.nodes[0]!.translation = [-5.5, 0, -18];
  json.nodes[1]!.translation = [11.5, 0, -32];
  const binStart = 20 + jsonBytes;
  const binLength = view.getUint32(binStart, true);
  const bin = source.slice(binStart + 8, binStart + 8 + binLength);
  const encoded = new TextEncoder().encode(JSON.stringify(json));
  const padded = (encoded.length + 3) & ~3;
  const total = 12 + 8 + padded + 8 + bin.length;
  const out = new Uint8Array(total);
  const v = new DataView(out.buffer);
  v.setUint32(0, 0x46546c67, true); v.setUint32(4, 2, true); v.setUint32(8, total, true);
  v.setUint32(12, padded, true); v.setUint32(16, 0x4e4f534a, true); out.fill(0x20, 20, 20 + padded); out.set(encoded, 20);
  const b = 20 + padded; v.setUint32(b, bin.length, true); v.setUint32(b + 4, 0x004e4942, true); out.set(bin, b + 8);
  return out;
}
function makeTexture(device: GPUDevice, srgb: boolean, emissive: boolean): GPUTexture {
  const texture = device.createTexture({
    label: emissive ? 'fixture emissive checker' : 'fixture metallic-roughness checker',
    size: [8, 8, 1], format: srgb ? 'rgba8unorm-srgb' : 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
  });
  const pixels = new Uint8Array(8 * 8 * 4);
  for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) {
    const p = (y * 8 + x) * 4, odd = ((x >> 1) + (y >> 1)) % 2 === 1;
    pixels[p] = emissive ? (odd ? 240 : 32) : 255;
    pixels[p + 1] = emissive ? (odd ? 48 : 220) : (odd ? 220 : 55);
    pixels[p + 2] = emissive ? (odd ? 64 : 180) : (odd ? 210 : 35);
    pixels[p + 3] = 255;
  }
  device.queue.writeTexture({ texture }, pixels, { bytesPerRow: 32, rowsPerImage: 8 }, { width: 8, height: 8, depthOrArrayLayers: 1 });
  return texture;
}
function makeUniform(device: GPUDevice, values: Float32Array, label: string, usage = GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST): GPUBuffer {
  const buffer = device.createBuffer({ label, size: values.byteLength, usage });
  upload(device, buffer, values);
  return buffer;
}

export async function runViewerHiZUv1LodGpuFixture(device: GPUDevice, status: HTMLElement): Promise<void> {
  const resources: GPUBuffer[] = [];
  const textures: GPUTexture[] = [];
  let chain: Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>> | undefined;
  let mapped: GPUBuffer[] = [];
  try {
    const glb = retarget(buildAttributeAwareLodUv1Glb());
    const parsed = parseGLB(glb);
    const loaded = parseAnimatedSceneGLB(glb, undefined, {
      textureHandling: 'external',
      textureTransformHandling: 'external',
    });
    ensure(loaded.primitives.length === 1 && loaded.scene.meshInstances.length === 2, 'expected real imported UV0/UV1 GLB, one mesh and two nodes');
    const material = (parsed.json as Record<string, any>).materials[0];
    const mrInfo = material.pbrMetallicRoughness.metallicRoughnessTexture;
    const emissiveInfo = material.emissiveTexture;
    ensure(mrInfo.texCoord === 0 && mrInfo.extensions.KHR_texture_transform.texCoord === 1, 'MR must override core UV0 to effective UV1');
    ensure(emissiveInfo.texCoord === 1 && emissiveInfo.extensions.KHR_texture_transform.texCoord === 0, 'emissive must override core UV1 to effective UV0');
    const primitive = loaded.primitives[0]!;
    ensure(primitive.attributes.TEXCOORD_0 && primitive.attributes.TEXCOORD_1, 'imported GLB must carry both UV accessors');
    const preparedUv = prepareViewerPbrTextureUv1(parsed.json as any, loaded.primitives, { enabled: true, isStatic: true });
    const bindings = preparedUv.materials.get(0)!;
    ensure(bindings.metallicRoughness?.texCoord === 1 && bindings.emissive?.texCoord === 0, 'prepared material must select UV1 for MR and UV0 for emissive');
    const lodSets = loaded.primitives.map((item) => prepareAttributeAwareLods(
      adaptStaticPrimitiveForAttributeAwareLod(item), { targetTriangleCounts: [220, 180, 120, 60] },
    ));
    const view = mat4.create(); mat4.lookAt(view, [0, 0, 0], [0, 0, -1], [0, 1, 0]);
    const camera = { verticalFovRadians: Math.PI / 3, viewportHeightPixels: H, nearPlane: 0.1 };
    let selections: { nodeIndex: number; sourcePrimitiveArrayIndex: number; selected: ReturnType<PerInstancePositionLodSelector['select']> }[] = [];
    for (let tolerance = 1; tolerance <= 2048; tolerance *= 1.3) {
      selections = loaded.scene.meshInstances.map((instance) => {
        const modelView = mat4.create(); mat4.multiply(modelView, view, instance.node.worldMatrix);
        return {
          nodeIndex: instance.nodeIndex, sourcePrimitiveArrayIndex: 0,
          selected: new PerInstancePositionLodSelector().select(
            adaptAttributeAwareLodSet(lodSets[0]!), { center: [0, 0, 0], radius: radius(primitive.positions) },
            modelView, camera, { pixelTolerance: tolerance },
          ),
        };
      });
      if (selections[0]!.selected.selection.levelIndex !== selections[1]!.selected.selection.levelIndex &&
          selections.every((x) => x.selected.selection.levelIndex > 0)) break;
    }
    ensure(selections.length === 2 && selections[0]!.selected.selection.levelIndex !== selections[1]!.selected.selection.levelIndex &&
      selections.every((x) => x.selected.selection.levelIndex > 0), 'two imported instances must select different reduced LODs');
    const shader = withTerraViewerPbrTextureUv1(terraViewerShader);
    const variantScene = prepareViewerHiZAttributeAwareLodScene(loaded, lodSets, selections, {
      uv1AwareShaderSource: shader,
      uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      uv1MaterialBindings: preparedUv.materials,
    });
    ensure(variantScene.variants.length === 2, 'different instance LODs must produce two matching mesh variants');
    for (const variant of variantScene.variants) {
      ensure(variant.texcoord1Stream && variant.level.attributes.TEXCOORD_1, 'each selected LOD needs its own UV1 stream');
      ensure(variant.texcoord1Stream.length === variant.level.attributes.TEXCOORD_1.length &&
        variant.texcoord1Stream.every((value, i) => value === variant.level.attributes.TEXCOORD_1![i]),
      'UV1 stream must be from the same selected level, not a source or other-instance buffer');
    }

    const expectReject = (label: string, fn: () => unknown) => {
      let rejected = false; try { fn(); } catch { rejected = true; }
      ensure(rejected, label + ' must fail closed');
    };
    expectReject('missing UV1 layout', () => prepareViewerHiZAttributeAwareLodScene(loaded, lodSets, selections, {
      uv1AwareShaderSource: shader, uv1MaterialBindings: preparedUv.materials,
    }));
    expectReject('foreign material UV binding', () => prepareViewerHiZAttributeAwareLodScene(loaded, lodSets, selections, {
      uv1AwareShaderSource: shader, uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      uv1MaterialBindings: new Map([[0, { metallicRoughness: bindings.emissive, emissive: bindings.metallicRoughness }]]),
    }));
    const brokenLevels = lodSets.map((set) => ({
      ...set,
      levels: set.levels.map((level, i) => i ? level : ({
        ...level, attributes: { ...level.attributes, TEXCOORD_1: new Float32Array(level.attributes.TEXCOORD_1!.length).fill(0.333) },
      })),
    }));
    expectReject('foreign UV1 LOD source stream', () => prepareViewerHiZAttributeAwareLodScene(loaded, brokenLevels, selections, {
      uv1AwareShaderSource: shader, uv1VertexBufferLayout: TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
      uv1MaterialBindings: preparedUv.materials,
    }));

    const clusterScene = prepareGltfClusterScene(variantScene.clusterSceneInput, { maxTrianglesPerCluster: 32 });
    const clusterAdapter = createViewerHiZGltfClusterAdapter(clusterScene);
    const clusterUpdate = clusterAdapter.updateWorldBounds();
    ensure(clusterUpdate.state === 'ready' && clusterUpdate.failOpenCommandCount === 0, 'selected cluster bounds must be finite');
    const vertexByPrimitive = new Map<any, { vertex: GPUBuffer; index: GPUBuffer; uv1: GPUBuffer; packed: ReturnType<typeof repackAttributeAwareLodLevelForViewer> }>();
    const uv1ByPrimitive = new Map<any, GPUBuffer>();
    const packedClusterIndices = new Map<number, GPUBuffer>();
    for (const variant of variantScene.variants) {
      const packed = repackAttributeAwareLodLevelForViewer(variant.level);
      const vertex = device.createBuffer({ label: 'selected LOD viewer 64-byte vertices', size: packed.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      const index = device.createBuffer({ label: 'selected LOD direct index data', size: packed.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      const uv1 = device.createBuffer({ label: 'selected LOD matching TEXCOORD_1', size: variant.texcoord1Stream!.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      resources.push(vertex, index, uv1); upload(device, vertex, packed.vertices); upload(device, index, packed.indices); upload(device, uv1, variant.texcoord1Stream!);
      vertexByPrimitive.set(variant.primitive, { vertex, index, uv1, packed });
      uv1ByPrimitive.set(variant.primitive, uv1);
    }
    clusterScene.primitives.forEach((item, i) => {
      const buffer = device.createBuffer({ label: 'Hi-Z cluster index data ' + i, size: item.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      resources.push(buffer); upload(device, buffer, item.indices); packedClusterIndices.set(i, buffer);
    });

    const width = W, height = H;
    const projection = mat4.create(); mat4.perspectiveZO(projection, Math.PI / 3, width / height, 0.1, 100);
    const clip = mat4.create(); mat4.multiply(clip, projection, view);
    chain = await createViewerHiZStaticFrameChain(device, clusterUpdate.commands, clip, {
      width, height, maxDrawCount: 8, maxClusterCount: clusterScene.clusters.length,
      maxFramesInFlight: 2, vertexStrideBytes: 64, maxTotalChainBytes: 48 * 1024 * 1024,
    });

    const sceneUniform = new Float32Array(28);
    sceneUniform.set(clip, 0); sceneUniform.set([0, 0, 2, 1], 16);
    sceneUniform.set([0, 0, 2, 20], 20); sceneUniform.set([0.25, 0.3, 0.4, 0], 24);
    const shUniform = new Float32Array(40);
    const sceneBuffer = makeUniform(device, sceneUniform, 'scene uniforms');
    const shBuffer = makeUniform(device, shUniform, 'SH uniforms');
    resources.push(sceneBuffer, shBuffer);
    const white = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm-srgb', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const normal = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const occlusion = device.createTexture({ size: [1, 1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    const mr = makeTexture(device, false, false), emissive = makeTexture(device, true, true);
    textures.push(white, normal, occlusion, mr, emissive);
    device.queue.writeTexture({ texture: white }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    device.queue.writeTexture({ texture: normal }, new Uint8Array([128, 128, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    device.queue.writeTexture({ texture: occlusion }, new Uint8Array([255, 255, 255, 255]), { bytesPerRow: 4 }, { width: 1, height: 1, depthOrArrayLayers: 1 });
    const sampler = device.createSampler({ minFilter: 'nearest', magFilter: 'nearest' });
    const module = device.createShaderModule({ label: 'composed production viewer PBR/UV1 shader', code: shader });
    const info = await module.getCompilationInfo();
    ensure(info.messages.every((message) => message.type !== 'error'), 'composed PBR shader must compile: ' + info.messages.filter((m) => m.type === 'error').map((m) => m.message).join(' | '));
    const pipeline = device.createRenderPipeline({
      label: 'direct and Hi-Z UV1 LOD PBR pipeline', layout: 'auto',
      vertex: { module, entryPoint: 'vertexMain', buffers: [
        { arrayStride: 64, attributes: [
          { shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'float32x3' },
          { shaderLocation: 2, offset: 24, format: 'float32x2' }, { shaderLocation: 3, offset: 32, format: 'float32x4' },
          { shaderLocation: 4, offset: 48, format: 'float32x4' },
        ] },
        { arrayStride: 8, attributes: [{ shaderLocation: 5, offset: 0, format: 'float32x2' }] },
      ] },
      fragment: { module, entryPoint: 'fragmentMain', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    const materialRows = packViewerPbrUv1MaterialRows(bindings);
    ensure(materialRows[3] === 1 && materialRows[11] === 0, 'packed transform rows must retain distinct MR/emissive UV selectors');
    const prefix = new Float32Array(24);
    prefix.set([0.8, 0.65, 0.4, 1], 0); prefix.set([0.25, 0.4, 0.65, 1], 4); prefix.set([0.8, 0.7, 0, 1], 8);
    prefix.set([0, 0, 1, 0], 12); prefix.set([1, 0, 0, 0], 16); prefix.set([0, 1, 0, 0], 20);
    const materialValues = new Float32Array(40); materialValues.set(prefix); materialValues.set(materialRows, 24);
    const materialBuffer = makeUniform(device, materialValues, 'material rows with independent MR/emissive UV transforms');
    resources.push(materialBuffer);
    const modelGroups = new Map<number, GPUBindGroup>();
    const group0 = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
      { binding: 0, resource: { buffer: sceneBuffer } }, { binding: 1, resource: { buffer: shBuffer } },
    ] });
    const group1 = device.createBindGroup({ layout: pipeline.getBindGroupLayout(1), entries: [
      { binding: 0, resource: { buffer: materialBuffer } }, { binding: 1, resource: white.createView() }, { binding: 2, resource: sampler },
      { binding: 3, resource: mr.createView() }, { binding: 4, resource: sampler },
      { binding: 5, resource: emissive.createView() }, { binding: 6, resource: sampler },
      { binding: 7, resource: normal.createView() }, { binding: 8, resource: sampler },
      { binding: 9, resource: occlusion.createView() }, { binding: 10, resource: sampler },
    ] });
    for (const instance of loaded.scene.meshInstances) {
      const model = new Float32Array(36); model.set(instance.node.worldMatrix, 0); model.set(identity(), 16); model[32] = 1;
      const modelBuffer = makeUniform(device, model, 'model uniforms node ' + instance.nodeIndex);
      resources.push(modelBuffer);
      modelGroups.set(instance.nodeIndex, device.createBindGroup({ layout: pipeline.getBindGroupLayout(2), entries: [{ binding: 0, resource: { buffer: modelBuffer } }] }));
    }
    const drawItems = variantScene.instanceMeshVariants.flatMap((iv) => variantScene.variants
      .filter((variant) => variant.virtualMeshIndex === iv.virtualMeshIndex).map((variant) => {
        const buf = vertexByPrimitive.get(variant.primitive)!;
        return {
          primitive: variant.primitive,
          instance: { nodeIndex: iv.nodeIndex, visible: true, modelBindGroup: modelGroups.get(iv.nodeIndex)! },
          geometry: { vertexBuffer: buf.vertex },
          material: { alphaMode: 'OPAQUE' as const, materialBindGroup: group1, sourceMaterialIndex: variant.primitive.materialIndex },
          directIndexBuffer: buf.index,
        };
      }));
    const bindingResult = bindViewerHiZGltfClustersToDrawItems(clusterScene, clusterUpdate, drawItems, packedClusterIndices);
    ensure(bindingResult.state === 'ready' && bindingResult.bindings.length === clusterScene.clusters.length, 'all indirect commands must map to selected LOD geometry/material/UV1 owner');

    const depthDraws = drawItems.map((item) => ({
      visible: true, alphaMode: 'OPAQUE' as const, doubleSided: true,
      vertexBuffer: item.geometry.vertexBuffer,
      indexBuffer: item.directIndexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: (vertexByPrimitive.get(item.primitive)!.packed.indices.length),
      modelMatrix: loaded.scene.getNode(item.instance.nodeIndex)!.worldMatrix,
    }));
    const directTexture = device.createTexture({ size: [width, height, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    const hizTexture = device.createTexture({ size: [width, height, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
    textures.push(directTexture, hizTexture);
    const directReadback = device.createBuffer({ size: width * height * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const hizReadback = device.createBuffer({ size: width * height * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    const indirectReadback = device.createBuffer({ size: clusterScene.clusters.length * 20, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    resources.push(directReadback, hizReadback, indirectReadback);
    const direct = device.createCommandEncoder();
    const directPass = direct.beginRenderPass({
      colorAttachments: [{ view: directTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: chain.depthTexture.createView(), depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
    });
    directPass.setPipeline(pipeline);
    for (const item of drawItems) {
      directPass.setBindGroup(0, group0); directPass.setBindGroup(1, group1);
      directPass.setBindGroup(2, modelGroups.get(item.instance.nodeIndex)!);
      directPass.setVertexBuffer(0, vertexByPrimitive.get(item.primitive)!.vertex);
      directPass.setVertexBuffer(1, vertexByPrimitive.get(item.primitive)!.uv1);
      directPass.setIndexBuffer(item.directIndexBuffer, 'uint32');
      directPass.drawIndexed(vertexByPrimitive.get(item.primitive)!.packed.indices.length);
    }
    directPass.end();
    direct.copyTextureToBuffer({ texture: directTexture }, { buffer: directReadback, bytesPerRow: width * 8, rowsPerImage: height }, { width, height, depthOrArrayLayers: 1 });
    device.queue.submit([direct.finish()]);
    await device.queue.onSubmittedWorkDone();
    await directReadback.mapAsync(GPUMapMode.READ);
    mapped.push(directReadback);
    const directBytes = new Uint8Array(directReadback.getMappedRange().slice(0));
    directReadback.unmap(); mapped = [];

    const enc = device.createCommandEncoder();
    const frame = chain.encode(enc, clip, depthDraws);
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: hizTexture.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: 'clear', storeOp: 'store' }],
      depthStencilAttachment: { view: chain.depthTexture.createView(), depthLoadOp: 'load', depthStoreOp: 'store' },
    });
    pass.setPipeline(pipeline);
    for (const draw of bindingResult.bindings) {
      pass.setBindGroup(0, group0); pass.setBindGroup(1, group1);
      pass.setBindGroup(2, modelGroups.get(draw.drawItem.instance.nodeIndex)!);
      pass.setVertexBuffer(0, draw.vertexBuffer);
      const uvBuffer = uv1ByPrimitive.get(draw.drawItem.primitive);
      ensure(uvBuffer !== undefined, 'indirect draw has no matching UV1 stream');
      pass.setVertexBuffer(1, uvBuffer);
      pass.setIndexBuffer(draw.indexBuffer, draw.indexFormat);
      pass.drawIndexedIndirect(frame.commandsBuffer, draw.indirectOffset);
    }
    pass.end();
    enc.copyBufferToBuffer(frame.commandsBuffer, 0, indirectReadback, 0, clusterScene.clusters.length * 20);
    enc.copyTextureToBuffer({ texture: hizTexture }, { buffer: hizReadback, bytesPerRow: width * 8, rowsPerImage: height }, { width, height, depthOrArrayLayers: 1 });
    await frame.submit();
    await Promise.all([hizReadback.mapAsync(GPUMapMode.READ), indirectReadback.mapAsync(GPUMapMode.READ)]);
    mapped.push(hizReadback, indirectReadback);
    const hizBytes = new Uint8Array(hizReadback.getMappedRange().slice(0));
    const counts = unpackCounts(indirectReadback.getMappedRange().slice(0), clusterScene.clusters.length);
    hizReadback.unmap(); indirectReadback.unmap(); mapped = [];
    ensure(counts.every((count) => count === 1), 'fresh-depth no-occluder frame must keep every selected cluster');
    ensure(directBytes.length === hizBytes.length && directBytes.every((value, i) => value === hizBytes[i]), 'selected direct and Hi-Z indirect images must match byte-for-byte');
    const coveredPixels = countCoveredRgba16fPixels(directBytes);
    ensure(coveredPixels > 0, 'direct selected-LOD image must contain covered RGBA16F pixels');
    const levelText = selections.map((selection) => 'node ' + selection.nodeIndex + ': L' + selection.selected.selection.levelIndex +
      ' / ' + selection.selected.selection.triangleCount + ' triangles').join('; ');
    status.dataset.state = 'pass';
    status.textContent = 'PASS — actual imported UV1 GLB; MR samples effective UV1 and emissive samples effective UV0 using KHR_texture_transform overrides. Both nodes select different reduced LODs. Direct and fresh-depth Hi-Z indirect images are byte-identical (' +
      coveredPixels + ' covered RGBA16F pixels); all ' + counts.length + ' cluster commands stayed visible. ' + levelText;
  } finally {
    for (const buffer of mapped) { try { buffer.unmap(); } catch {} }
    if (chain) await chain.dispose();
    for (const resource of resources) { try { resource.destroy(); } catch {} }
    for (const texture of textures) { try { texture.destroy(); } catch {} }
  }
}

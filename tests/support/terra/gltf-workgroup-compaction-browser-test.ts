import { createClusterCullGpuResources, type FrustumPlane } from '../../../src/terra/geometry/cluster-cull-gpu.ts';
import {
  buildCpuCompactReference,
  prepareCompactIndexLayout,
} from '../../../src/terra/geometry/cluster-index-compaction.ts';
import { createClusterIndexWorkgroupCompactionResources } from '../../../src/terra/geometry/cluster-index-compaction-workgroup.ts';
import { prepareGltfClusterScene } from '../../../src/terra/gltf/gltf-cluster-scene.ts';
import { parseAnimatedSceneGLB } from '../../../src/terra/gltf/gltf-static-scene.ts';

const output = document.querySelector<HTMLPreElement>('#result');
if (!output) throw new Error('missing #result');
const WIDTH = 64;
const HEIGHT = 64;
const PADDED_ROW = 256;

function makeGlb(): Uint8Array {
  const binaryParts: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let binaryLength = 0;
  const append = (bytes: Uint8Array, componentType: number, count: number, type: string,
    bounds?: { min: number[]; max: number[] }): number => {
    const aligned = (binaryLength + 3) & ~3;
    if (aligned > binaryLength) binaryParts.push(new Uint8Array(aligned - binaryLength));
    binaryLength = aligned;
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binaryLength, byteLength: bytes.byteLength });
    binaryParts.push(bytes);
    binaryLength += bytes.byteLength;
    const accessor = accessors.length;
    accessors.push({
      bufferView,
      componentType,
      count,
      type,
      ...(bounds ? { min: bounds.min, max: bounds.max } : {}),
    });
    return accessor;
  };
  const floats = (values: number[], count: number, type: string, bounds?: { min: number[]; max: number[] }): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, i) => view.setFloat32(i * 4, value, true));
    return append(bytes, 5126, count, type, bounds);
  };

  const centers = [-0.72, -0.36, 0, 0.36, 0.72];
  const positions: number[] = [];
  const normals: number[] = [];
  const indices: number[] = [];
  for (const [triangle, center] of centers.entries()) {
    const y = triangle % 2 === 0 ? -0.16 : 0.16;
    positions.push(center - 0.075, y - 0.07, 0.5, center + 0.075, y - 0.07, 0.5, center, y + 0.08, 0.5);
    normals.push(0, 0, 1, 0, 0, 1, 0, 0, 1);
    indices.push(triangle * 3, triangle * 3 + 1, triangle * 3 + 2);
  }
  const positionsAccessor = floats(positions, 15, 'VEC3', {
    min: [-0.795, -0.23, 0.5],
    max: [0.795, 0.24, 0.5],
  });
  const normalsAccessor = floats(normals, 15, 'VEC3');
  const indexBytes = new Uint8Array(indices.length * 2);
  const indexView = new DataView(indexBytes.buffer);
  indices.forEach((value, i) => indexView.setUint16(i * 2, value, true));
  const indicesAccessor = append(indexBytes, 5123, indices.length, 'SCALAR', { min: [0], max: [14] });

  const binary = new Uint8Array(binaryLength);
  let cursor = 0;
  for (const part of binaryParts) {
    binary.set(part, cursor);
    cursor += part.byteLength;
  }
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
    bufferViews,
    accessors,
    meshes: [{ name: 'five separated triangles', primitives: [{
      attributes: { POSITION: positionsAccessor, NORMAL: normalsAccessor },
      indices: indicesAccessor,
    }] }],
    nodes: [
      { name: 'scene parent', children: [1], translation: [0.05, 0, 0], scale: [0.9, 0.9, 1] },
      { name: 'opaque mesh instance', mesh: 0 },
    ],
    scenes: [{ nodes: [0] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = (json.byteLength + 3) & ~3;
  const binLength = (binary.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

const allPlanes: readonly FrustumPlane[] = [
  [1, 0, 0, 1], [-1, 0, 0, 1],
  [0, 1, 0, 1], [0, -1, 0, 1],
  [0, 0, 1, 0], [0, 0, -1, 1],
];
const centerPlanes: readonly FrustumPlane[] = [
  [1, 0, 0, 0.12], [-1, 0, 0, 0.12],
  [0, 1, 0, 1], [0, -1, 0, 1],
  [0, 0, 1, 0], [0, 0, -1, 1],
];

function triangleGroups(indices: Uint32Array): string[] {
  const groups: string[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    groups.push(indices[i] + ',' + indices[i + 1] + ',' + indices[i + 2]);
  }
  return groups.sort();
}
function assertSameGroups(actual: Uint32Array, expected: Uint32Array, label: string): void {
  if (JSON.stringify(triangleGroups(actual)) !== JSON.stringify(triangleGroups(expected))) {
    throw new Error(label + ': triangle-group multiset differs from CPU reference');
  }
}
function makeTarget(device: GPUDevice, label: string): GPUTexture {
  return device.createTexture({
    label,
    size: [WIDTH, HEIGHT, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
}
function draw(
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  bindGroup: GPUBindGroup,
  vertexBuffer: GPUBuffer,
  indexBuffer: GPUBuffer,
  target: GPUTexture,
  issue: (pass: GPURenderPassEncoder) => void,
): void {
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: target.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.setIndexBuffer(indexBuffer, 'uint32');
  issue(pass);
  pass.end();
}
async function readTexture(device: GPUDevice, texture: GPUTexture): Promise<Uint8Array> {
  const staging = device.createBuffer({
    size: PADDED_ROW * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: staging, bytesPerRow: PADDED_ROW, rowsPerImage: HEIGHT },
    [WIDTH, HEIGHT, 1],
  );
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  await staging.mapAsync(GPUMapMode.READ);
  const bytes = new Uint8Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return bytes;
}
function countPaintedPixels(bytes: Uint8Array): number {
  let count = 0;
  for (let i = 0; i < bytes.length; i += 4) {
    if (bytes[i]! > 40 || bytes[i + 1]! > 40 || bytes[i + 2]! > 40) count += 1;
  }
  return count;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  let clusterCull: Awaited<ReturnType<typeof createClusterCullGpuResources>> | undefined;
  let compact: Awaited<ReturnType<typeof createClusterIndexWorkgroupCompactionResources>> | undefined;
  let outerScopeOpen = false;
  try {
    const imported = parseAnimatedSceneGLB(makeGlb());
    if (imported.animations.length !== 0 || imported.scene.meshInstances.length !== 1) {
      throw new Error('GLB fixture must import as one static scene instance');
    }
    const primitive = imported.primitives[0];
    if (!primitive || primitive.normals === null || primitive.positions.length !== 45) {
      throw new Error('Fixture must provide explicit FLOAT VEC3 NORMAL and five triangles');
    }
    const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
    if (prepared.clusters.length !== 5 || prepared.primitives.length !== 1 ||
        prepared.clusters.some((cluster) => cluster.indexCount !== 3)) {
      throw new Error('Expected one primitive instance split into five triangle clusters');
    }
    const sourceIndices = prepared.primitives[0]!.indices;
    const expectedFull = buildCpuCompactReference(
      sourceIndices,
      prepareCompactIndexLayout(sourceIndices, prepared.cullInputs, allPlanes),
    );
    const expectedCenter = buildCpuCompactReference(
      sourceIndices,
      prepareCompactIndexLayout(sourceIndices, prepared.cullInputs, centerPlanes),
    );
    if (expectedFull.visibleClusterIndices.length !== 5 ||
        expectedCenter.visibleClusterIndices.length !== 1) {
      throw new Error('Fixture culling planes should select all clusters and exactly one center cluster');
    }

    const worldBytes = new Uint8Array(new ArrayBuffer(64));
    worldBytes.set(new Uint8Array(
      imported.scene.getNode(1)!.worldMatrix.buffer,
      imported.scene.getNode(1)!.worldMatrix.byteOffset,
      64,
    ));
    device.pushErrorScope('validation');
    outerScopeOpen = true;
    const vertices = new Float32Array(new ArrayBuffer(primitive.positions.byteLength));
    vertices.set(primitive.positions);
    const vertexBuffer = device.createBuffer({
      label: 'imported glTF positions',
      size: vertices.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const packedIndices = new Uint32Array(new ArrayBuffer(sourceIndices.byteLength));
    packedIndices.set(sourceIndices);
    const indexBuffer = device.createBuffer({
      label: 'cluster packed source indices',
      size: packedIndices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    const worldBuffer = device.createBuffer({
      label: 'imported child world matrix',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(vertexBuffer, indexBuffer, worldBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, vertices);
    device.queue.writeBuffer(indexBuffer, 0, packedIndices);
    device.queue.writeBuffer(worldBuffer, 0, worldBytes);
    const shader = device.createShaderModule({
      label: 'workgroup compact glTF test shader',
      code: [
        'struct Draw { world: mat4x4<f32>, };',
        '@group(0) @binding(0) var<uniform> draw: Draw;',
        '@vertex fn vs(@location(0) position: vec3<f32>) -> @builtin(position) vec4<f32> {',
        '  return draw.world * vec4<f32>(position, 1.0);',
        '}',
        '@fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(0.15, 0.8, 0.95, 1.0); }',
      ].join('\n'),
    });
    const layout = device.createBindGroupLayout({
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
    });
    const bindGroup = device.createBindGroup({
      layout,
      entries: [{ binding: 0, resource: { buffer: worldBuffer } }],
    });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const pipeline = device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const directTarget = makeTarget(device, 'direct all-triangle target');
    const clusterTarget = makeTarget(device, 'per-cluster indirect target');
    const compactTarget = makeTarget(device, 'workgroup compact target');
    const cpuTarget = makeTarget(device, 'CPU selected-range control target');
    ownedTextures.push(directTarget, clusterTarget, compactTarget, cpuTarget);

    clusterCull = await createClusterCullGpuResources(device, prepared.cullInputs, allPlanes);
    compact = await createClusterIndexWorkgroupCompactionResources(
      device,
      sourceIndices,
      prepared.cullInputs,
      allPlanes,
    );
    const scenarios = [
      { name: 'all visible', planes: allPlanes, expected: expectedFull },
      { name: 'center only', planes: centerPlanes, expected: expectedCenter },
    ];
    const log: string[] = [];
    for (const scenario of scenarios) {
      clusterCull.setFrustum(scenario.planes);
      compact.setFrustum(scenario.planes);
      const encoder = device.createCommandEncoder({ label: 'GLB compaction A/B ' + scenario.name });
      clusterCull.encode(encoder);
      compact.encode(encoder);
      draw(encoder, pipeline, bindGroup, vertexBuffer, indexBuffer, directTarget, (pass) => {
        pass.drawIndexed(sourceIndices.length, 1, 0, 0, 0);
      });
      draw(encoder, pipeline, bindGroup, vertexBuffer, indexBuffer, clusterTarget, (pass) => {
        for (let i = 0; i < prepared.clusters.length; i += 1) {
          pass.drawIndexedIndirect(clusterCull!.indirectBuffer, i * 20);
        }
      });
      draw(encoder, pipeline, bindGroup, vertexBuffer, compact.compactIndexBuffer, compactTarget, (pass) => {
        pass.drawIndexedIndirect(compact!.indirectBuffer, 0);
      });
      draw(encoder, pipeline, bindGroup, vertexBuffer, indexBuffer, cpuTarget, (pass) => {
        for (const clusterIndex of scenario.expected.visibleClusterIndices) {
          const cluster = prepared.clusters[clusterIndex]!;
          pass.drawIndexed(cluster.indexCount, 1, cluster.firstIndex, 0, 0);
        }
      });

      const perClusterReadback = device.createBuffer({
        size: prepared.clusters.length * 20,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const compactCommandReadback = device.createBuffer({
        size: 24,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      const compactIndexReadback = device.createBuffer({
        size: sourceIndices.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      ownedBuffers.push(perClusterReadback, compactCommandReadback, compactIndexReadback);
      encoder.copyBufferToBuffer(clusterCull.indirectBuffer, 0, perClusterReadback, 0, prepared.clusters.length * 20);
      encoder.copyBufferToBuffer(compact.indirectBuffer, 0, compactCommandReadback, 0, 20);
      encoder.copyBufferToBuffer(compact.overflowBuffer, 0, compactCommandReadback, 20, 4);
      encoder.copyBufferToBuffer(compact.compactIndexBuffer, 0, compactIndexReadback, 0, sourceIndices.byteLength);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([
        perClusterReadback.mapAsync(GPUMapMode.READ),
        compactCommandReadback.mapAsync(GPUMapMode.READ),
        compactIndexReadback.mapAsync(GPUMapMode.READ),
      ]);
      const perCluster = new DataView(perClusterReadback.getMappedRange());
      for (let i = 0; i < prepared.clusters.length; i += 1) {
        const cluster = prepared.clusters[i]!;
        const expectedVisible = scenario.expected.visibleClusterIndices.includes(i) ? 1 : 0;
        if (perCluster.getUint32(i * 20, true) !== cluster.indexCount ||
            perCluster.getUint32(i * 20 + 4, true) !== expectedVisible ||
            perCluster.getUint32(i * 20 + 8, true) !== cluster.firstIndex ||
            perCluster.getInt32(i * 20 + 12, true) !== 0 ||
            perCluster.getUint32(i * 20 + 16, true) !== 0) {
          throw new Error(scenario.name + ': per-cluster indirect record differs from CPU culling');
        }
      }
      const command = new DataView(compactCommandReadback.getMappedRange());
      const indexCount = command.getUint32(0, true);
      const instanceCount = command.getUint32(4, true);
      const overflow = command.getUint32(20, true);
      if (overflow !== 0 || indexCount !== scenario.expected.compactedIndices.length ||
          instanceCount !== (indexCount === 0 ? 0 : 1)) {
        throw new Error(scenario.name + ': compact indirect count/instance/overflow mismatch');
      }
      const actualIndices = new Uint32Array(compactIndexReadback.getMappedRange(0, sourceIndices.byteLength).slice(0), 0, indexCount);
      assertSameGroups(actualIndices, scenario.expected.compactedIndices, scenario.name + ' compact output');
      perClusterReadback.unmap();
      compactCommandReadback.unmap();
      compactIndexReadback.unmap();
      perClusterReadback.destroy();
      compactCommandReadback.destroy();
      compactIndexReadback.destroy();

      const [directPixels, clusterPixels, compactPixels, cpuPixels] = await Promise.all([
        readTexture(device, directTarget),
        readTexture(device, clusterTarget),
        readTexture(device, compactTarget),
        readTexture(device, cpuTarget),
      ]);
      if (scenario.name === 'all visible' &&
          (directPixels.some((value, index) => value !== clusterPixels[index]) ||
           directPixels.some((value, index) => value !== compactPixels[index]))) {
        throw new Error('all-visible direct, per-cluster, and compact pixels differ');
      }
      if (clusterPixels.some((value, index) => value !== compactPixels[index]) ||
          cpuPixels.some((value, index) => value !== compactPixels[index])) {
        throw new Error(scenario.name + ': compact pixels differ from per-cluster/CPU selected-range control');
      }
      if (scenario.name === 'center only' &&
          !(countPaintedPixels(directPixels) > countPaintedPixels(compactPixels) &&
            countPaintedPixels(compactPixels) > 0)) {
        throw new Error('partial culling control should retain only center geometry while direct shows all');
      }
      log.push('PASS ' + scenario.name + ': cluster commands=' + prepared.clusters.length +
        ', selected=' + scenario.expected.visibleClusterIndices.length +
        ', output indices=' + indexCount + ', overflow=0, CPU calls=1 indirect in compact mode');
    }

    const validation = await device.popErrorScope();
    outerScopeOpen = false;
    if (validation) throw new Error('GPU validation error: ' + validation.message);
    output!.dataset.state = 'pass';
    output!.textContent = [
      'PASS GLB workgroup compaction A/B fixture',
      'Imported one static OPAQUE-ready mesh instance, child hierarchy, explicit FLOAT VEC3 NORMAL and five separated triangles.',
      'Verified source-to-cluster index multisets and indirect ranges against CPU packed-f32 culling.',
      ...log,
      'Pixel comparisons use separated triangles, so no opaque depth ties or overlapping coplanar draws are present.',
      'Workgroup compaction uses two GPU compute passes; CPU encodes one indexed indirect draw per frame.',
    ].join('\n');
  } catch (error) {
    if (outerScopeOpen) {
      try {
        const validation = await device.popErrorScope();
        if (validation) throw new Error('GPU validation error: ' + validation.message);
      } finally {
        outerScopeOpen = false;
      }
    }
    output!.dataset.state = 'fail';
    output!.textContent = 'FAIL ' + (error instanceof Error ? error.message : String(error));
  } finally {
    compact?.destroy();
    clusterCull?.destroy();
    for (const texture of ownedTextures) texture.destroy();
    for (const buffer of ownedBuffers) buffer.destroy();
    device.destroy();
  }
}
void run();

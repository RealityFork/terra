import {
  buildCpuCompactReference,
  CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL,
  CLUSTER_INDEX_COMPACTION_WGSL,
  createClusterIndexCompactionResources,
  prepareCompactIndexLayout,
} from '../../../src/terra/geometry/cluster-index-compaction.ts';
import {
  packClusterCullInputs,
  packFrustumPlanes,
  type ClusterCullInput,
  type FrustumPlane,
} from '../../../src/terra/geometry/cluster-cull-gpu.ts';
import {
  CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL,
  createClusterIndexWorkgroupCompactionResources,
} from '../../../src/terra/geometry/cluster-index-compaction-workgroup.ts';

const output = document.querySelector<HTMLPreElement>('#result');
if (!output) throw new Error('missing #result output element');
const report = (message: string) => { output.textContent = message; };
let validationDevice: GPUDevice | undefined;
let validationScopeOpen = false;
let intentionalDeviceTeardown = false;

const shader = `
@vertex
fn vertexMain(@location(0) position: vec2<f32>) -> @builtin(position) vec4<f32> {
  return vec4<f32>(position, 0.5, 1.0);
}

@fragment
fn fragmentMain() -> @location(0) vec4<f32> {
  return vec4<f32>(0.9, 0.25, 0.08, 1.0);
}
`;

const BASE_PLANES: readonly FrustumPlane[] = [
  [1, 0, 0, 1], [-1, 0, 0, 1],
  [0, 1, 0, 1], [0, -1, 0, 1],
  [0, 0, 1, 0], [0, 0, -1, 1],
];

function planesForX(left: number, right: number): readonly FrustumPlane[] {
  return [
    [1, 0, 0, -left], [-1, 0, 0, right],
    BASE_PLANES[2]!, BASE_PLANES[3]!, BASE_PLANES[4]!, BASE_PLANES[5]!,
  ];
}

function makeGeometry(): { positions: Float32Array<ArrayBuffer>; indices: Uint32Array<ArrayBuffer>; clusters: ClusterCullInput[] } {
  const centers = [-0.65, 0, 0.65];
  const positions: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(centers.length * 6 * 4));
  const indices: Uint32Array<ArrayBuffer> = new Uint32Array(new ArrayBuffer(centers.length * 3 * 4));
  const clusters: ClusterCullInput[] = [];
  for (let clusterIndex = 0; clusterIndex < centers.length; clusterIndex += 1) {
    const cx = centers[clusterIndex]!;
    const vertexBase = clusterIndex * 3;
    const coords = [cx - 0.13, -0.12, cx + 0.13, -0.12, cx, 0.16];
    positions.set(coords, clusterIndex * 6);
    indices.set([vertexBase, vertexBase + 1, vertexBase + 2], clusterIndex * 3);
    clusters.push({
      center: [cx, -0.0266666667, 0.5],
      radius: 0.19,
      firstIndex: clusterIndex * 3,
      indexCount: 3,
    });
  }
  return { positions, indices, clusters };
}

function makeStressGeometry(clusterCount = 2048): {
  positions: Float32Array<ArrayBuffer>;
  indices: Uint32Array<ArrayBuffer>;
  clusters: ClusterCullInput[];
} {
  const ranges: Array<{ centerX: number; centerY: number; firstIndex: number; indexCount: number }> = [];
  let totalIndices = 0;
  for (let clusterIndex = 0; clusterIndex < clusterCount; clusterIndex += 1) {
    const column = clusterIndex % 64;
    const row = Math.floor(clusterIndex / 64);
    const indexCount = clusterIndex % 5 === 0 ? 384 : clusterIndex % 3 === 0 ? 6 : 3;
    ranges.push({
      centerX: -0.96 + column * 0.0304,
      centerY: -0.94 + row * 0.0585,
      firstIndex: totalIndices,
      indexCount,
    });
    totalIndices += indexCount;
  }

  const positions: Float32Array<ArrayBuffer> = new Float32Array(new ArrayBuffer(totalIndices * 2 * 4));
  const indices: Uint32Array<ArrayBuffer> = new Uint32Array(new ArrayBuffer(totalIndices * 4));
  const clusters: ClusterCullInput[] = [];
  for (let clusterIndex = 0; clusterIndex < ranges.length; clusterIndex += 1) {
    const range = ranges[clusterIndex]!;
    for (let triangle = 0; triangle < range.indexCount / 3; triangle += 1) {
      const vertexStart = range.firstIndex + triangle * 3;
      const angle = triangle * 2.399963229728653;
      const offsetX = Math.cos(angle) * 0.018;
      const offsetY = Math.sin(angle) * 0.018;
      positions.set([
        range.centerX + offsetX - 0.003, range.centerY + offsetY - 0.003,
        range.centerX + offsetX + 0.003, range.centerY + offsetY - 0.003,
        range.centerX + offsetX, range.centerY + offsetY + 0.004,
      ], vertexStart * 2);
      indices.set([vertexStart, vertexStart + 1, vertexStart + 2], vertexStart);
    }
    clusters.push({
      center: [range.centerX, range.centerY, 0.5],
      radius: 0.04,
      firstIndex: range.firstIndex,
      indexCount: range.indexCount,
    });
  }
  return { positions, indices, clusters };
}

function makeTarget(device: GPUDevice): GPUTexture {
  return device.createTexture({
    size: [128, 128, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    label: 'compaction fixture offscreen image',
  });
}

function drawPixels(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  pipeline: GPURenderPipeline,
  vertexBuffer: GPUBuffer,
  target: GPUTexture,
  draw: (pass: GPURenderPassEncoder) => void,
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
  pass.setVertexBuffer(0, vertexBuffer);
  draw(pass);
  pass.end();
  void device;
}

function recordPixelsReadback(
  device: GPUDevice,
  encoder: GPUCommandEncoder,
  texture: GPUTexture,
): { read(): Promise<Uint8Array>; destroy(): void } {
  const rowBytes = 128 * 4;
  const paddedBytesPerRow = Math.ceil(rowBytes / 256) * 256;
  const staging = device.createBuffer({
    size: paddedBytesPerRow * 128,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: staging, bytesPerRow: paddedBytesPerRow, rowsPerImage: 128 },
    [128, 128, 1],
  );
  return {
    async read() {
      await device.queue.onSubmittedWorkDone();
      await staging.mapAsync(GPUMapMode.READ);
      const mapped = new Uint8Array(staging.getMappedRange());
      const pixels = new Uint8Array(rowBytes * 128);
      for (let y = 0; y < 128; y += 1) pixels.set(mapped.subarray(y * paddedBytesPerRow, y * paddedBytesPerRow + rowBytes), y * rowBytes);
      staging.unmap();
      return pixels;
    },
    destroy() { staging.destroy(); },
  };
}

function visiblePixelCount(pixels: Uint8Array): number {
  let count = 0;
  for (let offset = 0; offset < pixels.length; offset += 4) {
    if (pixels[offset]! > 0 || pixels[offset + 1]! > 0 || pixels[offset + 2]! > 0) count += 1;
  }
  return count;
}

function triangleGroups(indices: Uint32Array): string[] {
  const groups: string[] = [];
  for (let i = 0; i < indices.length; i += 3) {
    groups.push(`${indices[i]},${indices[i + 1]},${indices[i + 2]}`);
  }
  return groups.sort();
}

async function runParallelismStress(device: GPUDevice): Promise<string[]> {
  const geometry = makeStressGeometry();
  const initialFrustum = planesForX(-1, 1);
  const resources = await createClusterIndexCompactionResources(
    device,
    geometry.indices,
    geometry.clusters,
    initialFrustum,
  );
  const scenarios = [
    { name: 'all-a', frustum: planesForX(-1, 1) },
    { name: 'partial', frustum: planesForX(-0.18, 0.23) },
    { name: 'zero-reset', frustum: planesForX(2, 3) },
    { name: 'all-b-reset', frustum: planesForX(-1, 1) },
  ];
  const lines: string[] = [];
  try {
    for (const scenario of scenarios) {
      resources.setFrustum(scenario.frustum);
      const expected = buildCpuCompactReference(
        geometry.indices,
        prepareCompactIndexLayout(geometry.indices, geometry.clusters, scenario.frustum),
      );
      const encoder = device.createCommandEncoder({ label: `parallelism stress ${scenario.name}` });
      resources.encode(encoder);
      const commandReadback = device.createBuffer({
        size: 24,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'stress command and overflow readback',
      });
      const indexReadback = device.createBuffer({
        size: geometry.indices.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'stress compacted index readback',
      });
      encoder.copyBufferToBuffer(resources.indirectBuffer, 0, commandReadback, 0, 20);
      encoder.copyBufferToBuffer(resources.overflowBuffer, 0, commandReadback, 20, 4);
      encoder.copyBufferToBuffer(resources.compactIndexBuffer, 0, indexReadback, 0, geometry.indices.byteLength);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([
        commandReadback.mapAsync(GPUMapMode.READ),
        indexReadback.mapAsync(GPUMapMode.READ),
      ]);
      const commandView = new DataView(commandReadback.getMappedRange());
      const actualCount = commandView.getUint32(0, true);
      const instanceCount = commandView.getUint32(4, true);
      const overflow = commandView.getUint32(20, true);
      if (overflow !== 0) throw new Error(`${scenario.name}: overflow flag should stay zero`);
      if (actualCount !== expected.compactedIndices.length ||
          instanceCount !== (actualCount === 0 ? 0 : 1)) {
        throw new Error(`${scenario.name}: count/instance mismatch; GPU=${actualCount}/${instanceCount}, CPU=${expected.compactedIndices.length}`);
      }
      const mappedIndices = indexReadback.getMappedRange(0, geometry.indices.byteLength);
      const actualIndices = new Uint32Array(mappedIndices.slice(0), 0, actualCount);
      if (JSON.stringify(triangleGroups(actualIndices)) !== JSON.stringify(triangleGroups(expected.compactedIndices))) {
        throw new Error(`${scenario.name}: compacted triangle group multiset differs from CPU reference`);
      }
      commandReadback.unmap();
      indexReadback.unmap();
      commandReadback.destroy();
      indexReadback.destroy();
      lines.push(`PASS ${scenario.name}: ${expected.visibleClusterIndices.length}/${geometry.clusters.length} clusters, ${actualCount / 3} triangles, overflow=0`);
    }
  } finally {
    resources.destroy();
  }
  return lines;
}

async function runWorkgroupParallelismStress(device: GPUDevice): Promise<string[]> {
  const geometry = makeStressGeometry();
  const resources = await createClusterIndexWorkgroupCompactionResources(
    device,
    geometry.indices,
    geometry.clusters,
    planesForX(-1, 1),
  );
  const scenarios = [
    { name: 'wg-all-a', frustum: planesForX(-1, 1) },
    { name: 'wg-partial', frustum: planesForX(-0.18, 0.23) },
    { name: 'wg-zero-reset', frustum: planesForX(2, 3) },
    { name: 'wg-all-b-reset', frustum: planesForX(-1, 1) },
  ];
  const lines: string[] = [];
  try {
    for (const scenario of scenarios) {
      resources.setFrustum(scenario.frustum);
      const expected = buildCpuCompactReference(
        geometry.indices,
        prepareCompactIndexLayout(geometry.indices, geometry.clusters, scenario.frustum),
      );
      const encoder = device.createCommandEncoder({ label: `workgroup stress ${scenario.name}` });
      resources.encode(encoder);
      const commandReadback = device.createBuffer({
        size: 24,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'workgroup stress command and overflow readback',
      });
      const indexReadback = device.createBuffer({
        size: geometry.indices.byteLength,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
        label: 'workgroup stress compacted index readback',
      });
      encoder.copyBufferToBuffer(resources.indirectBuffer, 0, commandReadback, 0, 20);
      encoder.copyBufferToBuffer(resources.overflowBuffer, 0, commandReadback, 20, 4);
      encoder.copyBufferToBuffer(resources.compactIndexBuffer, 0, indexReadback, 0, geometry.indices.byteLength);
      device.queue.submit([encoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      await Promise.all([
        commandReadback.mapAsync(GPUMapMode.READ),
        indexReadback.mapAsync(GPUMapMode.READ),
      ]);
      const commandView = new DataView(commandReadback.getMappedRange());
      const actualCount = commandView.getUint32(0, true);
      const instanceCount = commandView.getUint32(4, true);
      const overflow = commandView.getUint32(20, true);
      if (overflow !== 0) throw new Error(`${scenario.name}: overflow flag should stay zero`);
      if (actualCount !== expected.compactedIndices.length ||
          instanceCount !== (actualCount === 0 ? 0 : 1)) {
        throw new Error(`${scenario.name}: command mismatch; GPU=${actualCount}/${instanceCount}, CPU=${expected.compactedIndices.length}`);
      }
      const actualIndices = new Uint32Array(
        indexReadback.getMappedRange(0, geometry.indices.byteLength).slice(0),
        0,
        actualCount,
      );
      if (JSON.stringify(triangleGroups(actualIndices)) !== JSON.stringify(triangleGroups(expected.compactedIndices))) {
        throw new Error(`${scenario.name}: triangle group multiset differs from CPU reference`);
      }
      commandReadback.unmap();
      indexReadback.unmap();
      commandReadback.destroy();
      indexReadback.destroy();
      lines.push(`PASS ${scenario.name}: ${expected.visibleClusterIndices.length}/${geometry.clusters.length} clusters, mixed 3/6/384 index ranges, overflow=0`);
    }
  } finally {
    resources.destroy();
  }
  return lines;
}

async function runFailClosedOverflowProbe(device: GPUDevice, useWorkgroupShader = false): Promise<void> {
  const indices = new Uint32Array([0, 1, 2, 3, 4, 5]);
  const clusters: readonly ClusterCullInput[] = [
    { center: [0, 0, 0.5], radius: 0.1, firstIndex: 0, indexCount: 3 },
    { center: [0.2, 0, 0.5], radius: 0.1, firstIndex: 3, indexCount: 3 },
  ];
  const clusterBytes = packClusterCullInputs(clusters);
  const planeBytes = packFrustumPlanes(BASE_PLANES);
  const buffers: GPUBuffer[] = [];
  const makeBuffer = (size: number, usage: GPUBufferUsageFlags, label: string) => {
    const buffer = device.createBuffer({ size, usage, label });
    buffers.push(buffer);
    return buffer;
  };
  try {
    const clusterBuffer = makeBuffer(clusterBytes.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'overflow probe cluster records');
    const planeBuffer = makeBuffer(planeBytes.byteLength, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST, 'overflow probe frustum');
    const sourceBuffer = makeBuffer(indices.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, 'overflow probe source indices');
    const compactBuffer = makeBuffer(3 * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, 'overflow probe deliberately undersized index output');
    const countBuffer = makeBuffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'overflow probe index counter');
    const overflowBuffer = makeBuffer(4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC, 'overflow probe flag');
    const indirectBuffer = makeBuffer(20, GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC, 'overflow probe indirect command');
    device.queue.writeBuffer(clusterBuffer, 0, clusterBytes);
    device.queue.writeBuffer(planeBuffer, 0, planeBytes);
    device.queue.writeBuffer(sourceBuffer, 0, indices);

    const compactModule = device.createShaderModule({
      label: useWorkgroupShader ? 'workgroup overflow probe shader' : 'overflow probe compaction shader',
      code: useWorkgroupShader ? CLUSTER_INDEX_COMPACTION_WORKGROUP_WGSL : CLUSTER_INDEX_COMPACTION_WGSL,
    });
    const compactPipeline = device.createComputePipeline({
      label: 'overflow probe cull-copy pipeline',
      layout: 'auto',
      compute: {
        module: compactModule,
        entryPoint: useWorkgroupShader ? 'compactCluster' : 'compactVisibleClusters',
      },
    });
    const compactGroup = device.createBindGroup({
      layout: compactPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: clusterBuffer } },
        { binding: 1, resource: { buffer: planeBuffer } },
        { binding: 2, resource: { buffer: sourceBuffer } },
        { binding: 3, resource: { buffer: compactBuffer } },
        { binding: 4, resource: { buffer: countBuffer } },
        { binding: 5, resource: { buffer: overflowBuffer } },
      ],
    });
    const finalizeModule = device.createShaderModule({ label: 'overflow probe finalize shader', code: CLUSTER_INDEX_COMPACTION_FINALIZE_WGSL });
    const finalizePipeline = device.createComputePipeline({
      label: 'overflow probe finalize pipeline',
      layout: 'auto',
      compute: { module: finalizeModule, entryPoint: 'finalizeCommand' },
    });
    const finalizeGroup = device.createBindGroup({
      layout: finalizePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: compactBuffer } },
        { binding: 1, resource: { buffer: countBuffer } },
        { binding: 2, resource: { buffer: overflowBuffer } },
        { binding: 3, resource: { buffer: indirectBuffer } },
      ],
    });
    const readback = makeBuffer(24, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, 'overflow probe result readback');
    const encoder = device.createCommandEncoder({ label: 'overflow fail-closed probe' });
    encoder.clearBuffer(countBuffer);
    encoder.clearBuffer(overflowBuffer);
    const cullPass = encoder.beginComputePass({
      label: useWorkgroupShader ? 'workgroup overflow probe reserve/copy' : 'overflow probe reserve/copy',
    });
    cullPass.setPipeline(compactPipeline);
    cullPass.setBindGroup(0, compactGroup);
    cullPass.dispatchWorkgroups(useWorkgroupShader ? clusters.length : 1);
    cullPass.end();
    const finalizePass = encoder.beginComputePass({ label: 'overflow probe fail-closed finalize' });
    finalizePass.setPipeline(finalizePipeline);
    finalizePass.setBindGroup(0, finalizeGroup);
    finalizePass.dispatchWorkgroups(1);
    finalizePass.end();
    encoder.copyBufferToBuffer(indirectBuffer, 0, readback, 0, 20);
    encoder.copyBufferToBuffer(overflowBuffer, 0, readback, 20, 4);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const result = new DataView(readback.getMappedRange());
    const indexCount = result.getUint32(0, true);
    const instanceCount = result.getUint32(4, true);
    const overflow = result.getUint32(20, true);
    readback.unmap();
    if (overflow !== 1 || indexCount !== 0 || instanceCount !== 0) {
      throw new Error(`overflow probe failed closed incorrectly: flag=${overflow}, draw=${indexCount}/${instanceCount}`);
    }
  } finally {
    for (const buffer of buffers) buffer.destroy();
  }
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  validationDevice = device;
  device.pushErrorScope('validation');
  validationScopeOpen = true;
  void device.lost.then((info) => {
    if (!intentionalDeviceTeardown) report(`Device lost: ${info.reason} ${info.message}`);
  });
  const { positions, indices, clusters } = makeGeometry();
  const vertexBuffer = device.createBuffer({
    size: positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    label: 'fixture triangle vertices',
  });
  const directIndexBuffer = device.createBuffer({
    size: indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    label: 'fixture direct reference indices',
  });
  device.queue.writeBuffer(vertexBuffer, 0, positions);
  device.queue.writeBuffer(directIndexBuffer, 0, indices);
  const shaderModule = device.createShaderModule({ label: 'fixture color shader', code: shader });
  const pipeline = device.createRenderPipeline({
    label: 'fixture render pipeline',
    layout: 'auto',
    vertex: {
      module: shaderModule,
      entryPoint: 'vertexMain',
      buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }],
    },
    fragment: {
      module: shaderModule,
      entryPoint: 'fragmentMain',
      targets: [{ format: 'rgba8unorm' }],
    },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
  });
  const initialFrustum = planesForX(-1, 1);
  const compact = await createClusterIndexCompactionResources(device, indices, clusters, initialFrustum);
  const workgroupCompact = await createClusterIndexWorkgroupCompactionResources(
    device,
    indices,
    clusters,
    initialFrustum,
  );
  const scenarios = [
    { name: 'zero visible', frustum: planesForX(2, 3), expectedVisible: 0 },
    { name: 'all visible', frustum: planesForX(-1, 1), expectedVisible: 3 },
    { name: 'partial visible with culled geometry still in raster viewport', frustum: planesForX(-0.35, 0.35), expectedVisible: 1 },
  ];
  const lines = ['GPU index compaction fixture'];
  for (const scenario of scenarios) {
    compact.setFrustum(scenario.frustum);
    workgroupCompact.setFrustum(scenario.frustum);
    const encoder = device.createCommandEncoder({ label: scenario.name });
    compact.encode(encoder);
    workgroupCompact.encode(encoder);

    const gpuTarget = makeTarget(device);
    const workgroupTarget = makeTarget(device);
    const cpuTarget = makeTarget(device);
    const controlTarget = makeTarget(device);
    drawPixels(device, encoder, pipeline, vertexBuffer, gpuTarget, (pass) => {
      pass.setIndexBuffer(compact.compactIndexBuffer, 'uint32');
      pass.drawIndexedIndirect(compact.indirectBuffer, 0);
    });
    drawPixels(device, encoder, pipeline, vertexBuffer, workgroupTarget, (pass) => {
      pass.setIndexBuffer(workgroupCompact.compactIndexBuffer, 'uint32');
      pass.drawIndexedIndirect(workgroupCompact.indirectBuffer, 0);
    });
    const expected = buildCpuCompactReference(
      indices,
      prepareCompactIndexLayout(indices, clusters, scenario.frustum),
    );
    drawPixels(device, encoder, pipeline, vertexBuffer, cpuTarget, (pass) => {
      pass.setIndexBuffer(directIndexBuffer, 'uint32');
      for (const clusterIndex of expected.visibleClusterIndices) {
        const cluster = clusters[clusterIndex]!;
        pass.drawIndexed(cluster.indexCount, 1, cluster.firstIndex, 0, 0);
      }
    });
    drawPixels(device, encoder, pipeline, vertexBuffer, controlTarget, (pass) => {
      pass.setIndexBuffer(directIndexBuffer, 'uint32');
      pass.drawIndexed(indices.length, 1, 0, 0, 0);
    });
    const commandReadback = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'indirect command and overflow readback',
    });
    const workgroupCommandReadback = device.createBuffer({
      size: 32,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'workgroup indirect command and overflow readback',
    });
    const indexReadback = device.createBuffer({
      size: indices.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'compacted index readback',
    });
    const workgroupIndexReadback = device.createBuffer({
      size: indices.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      label: 'workgroup compacted index readback',
    });
    encoder.copyBufferToBuffer(compact.indirectBuffer, 0, commandReadback, 0, 20);
    encoder.copyBufferToBuffer(compact.overflowBuffer, 0, commandReadback, 20, 4);
    encoder.copyBufferToBuffer(compact.compactIndexBuffer, 0, indexReadback, 0, indices.byteLength);
    encoder.copyBufferToBuffer(workgroupCompact.indirectBuffer, 0, workgroupCommandReadback, 0, 20);
    encoder.copyBufferToBuffer(workgroupCompact.overflowBuffer, 0, workgroupCommandReadback, 20, 4);
    encoder.copyBufferToBuffer(workgroupCompact.compactIndexBuffer, 0, workgroupIndexReadback, 0, indices.byteLength);
    const gpuPixelReadback = recordPixelsReadback(device, encoder, gpuTarget);
    const workgroupPixelReadback = recordPixelsReadback(device, encoder, workgroupTarget);
    const cpuPixelReadback = recordPixelsReadback(device, encoder, cpuTarget);
    const controlPixelReadback = recordPixelsReadback(device, encoder, controlTarget);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();

    await Promise.all([
      commandReadback.mapAsync(GPUMapMode.READ),
      indexReadback.mapAsync(GPUMapMode.READ),
      workgroupCommandReadback.mapAsync(GPUMapMode.READ),
      workgroupIndexReadback.mapAsync(GPUMapMode.READ),
    ]);
    const cmd = new DataView(commandReadback.getMappedRange());
    const actualIndexCount = cmd.getUint32(0, true);
    const instanceCount = cmd.getUint32(4, true);
    const overflow = cmd.getUint32(20, true);
    if (overflow !== 0) throw new Error(`${scenario.name}: baseline overflow flag ${overflow}`);
    if (actualIndexCount !== expected.compactedIndices.length || instanceCount !== (actualIndexCount === 0 ? 0 : 1)) {
      throw new Error(`${scenario.name}: baseline indirect count/instance mismatch ${actualIndexCount}/${instanceCount}; CPU expected ${expected.compactedIndices.length}`);
    }
    const compacted = new Uint32Array(indexReadback.getMappedRange(0, indices.byteLength).slice(0), 0, actualIndexCount);
    if (JSON.stringify(triangleGroups(compacted)) !== JSON.stringify(triangleGroups(expected.compactedIndices))) {
      throw new Error(`${scenario.name}: baseline compacted groups differ from CPU reference`);
    }
    const workgroupCmd = new DataView(workgroupCommandReadback.getMappedRange());
    const workgroupIndexCount = workgroupCmd.getUint32(0, true);
    const workgroupInstanceCount = workgroupCmd.getUint32(4, true);
    const workgroupOverflow = workgroupCmd.getUint32(20, true);
    if (workgroupOverflow !== 0 || workgroupIndexCount !== expected.compactedIndices.length ||
        workgroupInstanceCount !== (workgroupIndexCount === 0 ? 0 : 1)) {
      throw new Error(`${scenario.name}: workgroup command mismatch flag=${workgroupOverflow} count=${workgroupIndexCount} instances=${workgroupInstanceCount}; CPU=${expected.compactedIndices.length}`);
    }
    const workgroupIndices = new Uint32Array(
      workgroupIndexReadback.getMappedRange(0, indices.byteLength).slice(0),
      0,
      workgroupIndexCount,
    );
    if (JSON.stringify(triangleGroups(workgroupIndices)) !== JSON.stringify(triangleGroups(expected.compactedIndices))) {
      throw new Error(`${scenario.name}: workgroup compacted groups differ from CPU reference`);
    }
    commandReadback.unmap();
    indexReadback.unmap();
    workgroupCommandReadback.unmap();
    workgroupIndexReadback.unmap();
    commandReadback.destroy();
    indexReadback.destroy();
    workgroupCommandReadback.destroy();
    workgroupIndexReadback.destroy();

    const [gpuPixels, workgroupPixels, cpuPixels, controlPixels] = await Promise.all([
      gpuPixelReadback.read(),
      workgroupPixelReadback.read(),
      cpuPixelReadback.read(),
      controlPixelReadback.read(),
    ]);
    gpuPixelReadback.destroy();
    workgroupPixelReadback.destroy();
    cpuPixelReadback.destroy();
    controlPixelReadback.destroy();
    if (gpuPixels.some((value, index) => value !== cpuPixels[index]) ||
        workgroupPixels.some((value, index) => value !== cpuPixels[index])) {
      throw new Error(`${scenario.name}: compacted GPU pixels differ from CPU selected-range control`);
    }
    const selectedPixelCount = visiblePixelCount(gpuPixels);
    const workgroupPixelCount = visiblePixelCount(workgroupPixels);
    const allPixelCount = visiblePixelCount(controlPixels);
    if (scenario.expectedVisible === 0 && (selectedPixelCount !== 0 || allPixelCount === 0)) {
      throw new Error('zero-visible case lacks empty indirect output or positive full-geometry control');
    }
    if (scenario.expectedVisible > 0 && (selectedPixelCount === 0 || workgroupPixelCount === 0)) {
      throw new Error(`${scenario.name}: expected visible geometry produced no pixels`);
    }
    if (scenario.expectedVisible < clusters.length && allPixelCount <= selectedPixelCount) {
      throw new Error(`${scenario.name}: full draw control did not show the culled geometry`);
    }
    lines.push(`PASS ${scenario.name}: clusters=${expected.visibleClusterIndices.length}/${clusters.length}, indices=${actualIndexCount}, baseline/workgroup indirect instances=${instanceCount}/${workgroupInstanceCount}, pixels baseline/workgroup=${selectedPixelCount}/${workgroupPixelCount}, control=${allPixelCount}`);
    gpuTarget.destroy();
    workgroupTarget.destroy();
    cpuTarget.destroy();
    controlTarget.destroy();
  }
  lines.push(...await runParallelismStress(device));
  lines.push(...await runWorkgroupParallelismStress(device));
  await runFailClosedOverflowProbe(device);
  lines.push('PASS baseline undersized test-only buffer: overflow=1, indirect draw count/instances=0/0');
  await runFailClosedOverflowProbe(device, true);
  lines.push('PASS workgroup undersized test-only buffer: overflow=1, indirect draw count/instances=0/0');
  const validation = await device.popErrorScope();
  validationScopeOpen = false;
  if (validation) throw new Error(`WebGPU validation error: ${validation.message}`);
  compact.destroy();
  workgroupCompact.destroy();
  vertexBuffer.destroy();
  directIndexBuffer.destroy();
  intentionalDeviceTeardown = true;
  device.destroy();
  report(lines.join('\n'));
}

void run().catch(async (error: unknown) => {
  let message = error instanceof Error ? error.message : String(error);
  if (validationScopeOpen && validationDevice) {
    try {
      const validation = await validationDevice.popErrorScope();
      validationScopeOpen = false;
      if (validation) message += `; validation scope: ${validation.message}`;
    } catch (scopeError) {
      message += `; could not close validation scope: ${scopeError instanceof Error ? scopeError.message : String(scopeError)}`;
      validationScopeOpen = false;
    }
  }
  intentionalDeviceTeardown = true;
  validationDevice?.destroy();
  report(`FAIL: ${message}`);
});

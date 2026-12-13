import { adaptAttributeAwareLodSet } from '../src/terra/geometry/attribute-aware-instance-lod.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { PerInstancePositionLodSelector } from '../src/terra/geometry/instance-position-lod.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import {
  createViewerInstanceLodGpuSelector,
  VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES,
} from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-selector.ts';

const WIDTH = 320;
const HEIGHT = 240;
const FOV = Math.PI / 3;
const NEAR = 0.1;
const LEVEL_TARGETS = [180, 120, 60] as const;

function localSphere(positions: Float32Array): { center: [number, number, number]; radius: number } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let offset = 0; offset < positions.length; offset += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[offset + axis]!;
      min[axis] = Math.min(min[axis]!, value);
      max[axis] = Math.max(max[axis]!, value);
    }
  }
  const center: [number, number, number] = [
    (min[0]! + max[0]!) * 0.5,
    (min[1]! + max[1]!) * 0.5,
    (min[2]! + max[2]!) * 0.5,
  ];
  let radius = 0;
  for (let offset = 0; offset < positions.length; offset += 3) {
    radius = Math.max(radius, Math.hypot(
      positions[offset]! - center[0],
      positions[offset + 1]! - center[1],
      positions[offset + 2]! - center[2],
    ));
  }
  return { center, radius: radius * (1 + 1e-6) + 1e-6 };
}

function translatedModelView(world: ArrayLike<number>, x: number, z = world[14]!): Float32Array {
  const matrix = Float32Array.from({ length: 16 }, (_, index) => world[index]!);
  matrix[12] = x;
  matrix[13] = 0;
  matrix[14] = z;
  return matrix;
}

function multiply4(out: Float32Array, a: ArrayLike<number>, b: ArrayLike<number>): void {
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      out[column * 4 + row] =
        a[row]! * b[column * 4]! +
        a[4 + row]! * b[column * 4 + 1]! +
        a[8 + row]! * b[column * 4 + 2]! +
        a[12 + row]! * b[column * 4 + 3]!;
    }
  }
}

function perspectiveZo(fov: number, aspect: number, near: number, far: number): Float32Array {
  const output = new Float32Array(16);
  const focal = 1 / Math.tan(fov * 0.5);
  output[0] = focal / aspect;
  output[5] = focal;
  output[10] = far / (near - far);
  output[11] = -1;
  output[14] = far * near / (near - far);
  return output;
}

function chooseCpuTolerance(
  prepared: ReturnType<typeof adaptAttributeAwareLodSet>,
  instances: readonly { modelView: Float32Array; localSphere: ReturnType<typeof localSphere> }[],
): { tolerance: number; levels: number[] } {
  for (let tolerance = 0.1; tolerance <= 2048; tolerance *= 1.25) {
    const levels = instances.map((instance) => new PerInstancePositionLodSelector().select(
      prepared,
      instance.localSphere,
      instance.modelView,
      { verticalFovRadians: FOV, viewportHeightPixels: HEIGHT, nearPlane: NEAR },
      { pixelTolerance: tolerance },
    ).selection.levelIndex);
    if (levels[0]! < levels[1]! && levels[1]! > 0) return { tolerance, levels };
  }
  throw new Error('CPU selector did not produce distinct near/far selections for the imported GLB');
}

function copyArrayBufferView(
  device: GPUDevice,
  buffer: GPUBuffer,
  source: ArrayBufferView,
): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

interface Readback {
  readonly selectedLevels: number[];
  readonly instanceCounts: number[][];
  readonly commands: ArrayBuffer;
}

async function readSelectorFrame(
  device: GPUDevice,
  selectorFrame: Awaited<ReturnType<Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>>['dispatch']>>,
): Promise<Readback> {
  const commandBytes = selectorFrame.instanceCount * selectorFrame.levelCount *
    VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
  const selectedBytes = selectorFrame.instanceCount * 4;
  const commandReadback = device.createBuffer({
    label: 'LOD indirect args fixture readback',
    size: commandBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const selectedReadback = device.createBuffer({
    label: 'LOD selected-level fixture readback',
    size: selectedBytes,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const encoder = device.createCommandEncoder({ label: 'Copy GPU LOD selector results for fixture oracle' });
  encoder.copyBufferToBuffer(selectorFrame.commandsBuffer, 0, commandReadback, 0, commandBytes);
  encoder.copyBufferToBuffer(selectorFrame.selectedLevelBuffer, 0, selectedReadback, 0, selectedBytes);
  device.queue.submit([encoder.finish()]);
  await Promise.all([
    commandReadback.mapAsync(GPUMapMode.READ),
    selectedReadback.mapAsync(GPUMapMode.READ),
  ]);
  const commandCopy = commandReadback.getMappedRange().slice(0);
  const selectedCopy = selectedReadback.getMappedRange().slice(0);
  const commandView = new DataView(commandCopy);
  const selectedView = new DataView(selectedCopy);
  const levels = selectorFrame.levelCount;
  const selectedLevels = Array.from({ length: selectorFrame.instanceCount }, (_, instance) =>
    selectedView.getUint32(instance * 4, true));
  const instanceCounts = Array.from({ length: selectorFrame.instanceCount }, (_, instance) =>
    Array.from({ length: levels }, (_, level) => commandView.getUint32(
      (instance * levels + level) * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES + 4,
      true,
    )));
  commandReadback.unmap();
  selectedReadback.unmap();
  commandReadback.destroy();
  selectedReadback.destroy();
  return { selectedLevels, instanceCounts, commands: commandCopy };
}

function makeRasterPipeline(device: GPUDevice, colorFormat: GPUTextureFormat, depthFormat: GPUTextureFormat) {
  const shader = device.createShaderModule({
    label: 'GPU LOD indirect-count proof raster shader',
    code: `struct Params { mvp: mat4x4<f32>, color: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
struct Out { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs(@location(0) position: vec3<f32>) -> Out {
  var out: Out;
  out.position = params.mvp * vec4<f32>(position, 1.0);
  out.color = params.color;
  return out;
}
@fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }`,
  });
  const layout = device.createBindGroupLayout({
    label: 'LOD fixture per-instance matrix layout',
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
  });
  const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
  const pipeline = device.createRenderPipeline({
    label: 'LOD fixture indirect raster',
    layout: pipelineLayout,
    vertex: {
      module: shader,
      entryPoint: 'vs',
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
    },
    fragment: { module: shader, entryPoint: 'fs', targets: [{ format: colorFormat }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: depthFormat, depthWriteEnabled: true, depthCompare: 'less' },
  });
  return { pipeline, layout };
}

async function renderIndirect(
  device: GPUDevice,
  selectorFrame: Awaited<ReturnType<Awaited<ReturnType<typeof createViewerInstanceLodGpuSelector>>['dispatch']>>,
  levels: ReturnType<typeof prepareAttributeAwareLods>['levels'],
  instances: readonly Float32Array[],
): Promise<{ redPixels: number; bluePixels: number }> {
  const colorFormat: GPUTextureFormat = 'rgba8unorm';
  const depthFormat: GPUTextureFormat = 'depth24plus';
  const color = device.createTexture({
    label: 'LOD fixture color output',
    size: [WIDTH, HEIGHT, 1],
    format: colorFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const depth = device.createTexture({
    label: 'LOD fixture depth output',
    size: [WIDTH, HEIGHT, 1],
    format: depthFormat,
    usage: GPUTextureUsage.RENDER_ATTACHMENT,
  });
  const rowBytes = WIDTH * 4;
  const paddedRowBytes = (rowBytes + 255) & ~255;
  const readback = device.createBuffer({
    label: 'LOD fixture rendered pixel readback',
    size: paddedRowBytes * HEIGHT,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const uploaded: GPUBuffer[] = [];
  const params: GPUBuffer[] = [];
  const bindGroups: GPUBindGroup[] = [];
  try {
    const pipelineResources = makeRasterPipeline(device, colorFormat, depthFormat);
    const vertexBuffers: GPUBuffer[] = [];
    const indexBuffers: GPUBuffer[] = [];
    for (let levelIndex = 0; levelIndex < levels.length; levelIndex += 1) {
      const level = levels[levelIndex]!;
      const vertex = device.createBuffer({
        label: 'Imported GLB selected LOD positions ' + levelIndex,
        size: level.positions.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      const indices = device.createBuffer({
        label: 'Imported GLB selected LOD indices ' + levelIndex,
        size: level.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      uploaded.push(vertex, indices);
      copyArrayBufferView(device, vertex, level.positions);
      copyArrayBufferView(device, indices, level.indices);
      vertexBuffers.push(vertex);
      indexBuffers.push(indices);
    }

    const projection = perspectiveZo(FOV, WIDTH / HEIGHT, NEAR, 300);
    const { pipeline, layout } = pipelineResources;
    for (let instanceIndex = 0; instanceIndex < instances.length; instanceIndex += 1) {
      const mvp = new Float32Array(16);
      multiply4(mvp, projection, instances[instanceIndex]!);
      const uniform = new Float32Array(20);
      uniform.set(mvp, 0);
      uniform.set(instanceIndex === 0 ? [0.95, 0.2, 0.12, 1] : [0.12, 0.3, 0.98, 1], 16);
      const buffer = device.createBuffer({
        label: 'LOD fixture node ' + instanceIndex + ' raster matrix',
        size: uniform.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      params.push(buffer);
      copyArrayBufferView(device, buffer, uniform);
      bindGroups.push(device.createBindGroup({
        layout,
        entries: [{ binding: 0, resource: { buffer } }],
      }));
    }

    const passEncoder = device.createCommandEncoder({ label: 'Raster selected GPU LODs via indirect commands' });
    const pass = passEncoder.beginRenderPass({
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0.03, g: 0.04, b: 0.06, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(pipeline);
    for (let instanceIndex = 0; instanceIndex < instances.length; instanceIndex += 1) {
      for (let levelIndex = 0; levelIndex < levels.length; levelIndex += 1) {
        pass.setBindGroup(0, bindGroups[instanceIndex]!);
        pass.setVertexBuffer(0, vertexBuffers[levelIndex]!);
        pass.setIndexBuffer(indexBuffers[levelIndex]!, 'uint32');
        pass.drawIndexedIndirect(
          selectorFrame.commandsBuffer,
          (instanceIndex * levels.length + levelIndex) * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES,
        );
      }
    }
    pass.end();
    const encoder = device.createCommandEncoder({ label: 'Copy LOD fixture raster result' });
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: readback, bytesPerRow: paddedRowBytes, rowsPerImage: HEIGHT },
      [WIDTH, HEIGHT, 1],
    );
    device.queue.submit([passEncoder.finish(), encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const pixels = new Uint8Array(readback.getMappedRange());
    let redPixels = 0, bluePixels = 0;
    for (let y = 0; y < HEIGHT; y += 1) {
      for (let x = 0; x < WIDTH; x += 1) {
        const offset = y * paddedRowBytes + x * 4;
        if (pixels[offset]! > 150 && pixels[offset + 2]! < 100) redPixels += 1;
        if (pixels[offset + 2]! > 150 && pixels[offset]! < 100) bluePixels += 1;
      }
    }
    readback.unmap();
    return { redPixels, bluePixels };
  } finally {
    for (const buffer of uploaded) buffer.destroy();
    for (const buffer of params) buffer.destroy();
    readback.destroy();
    color.destroy();
    depth.destroy();
  }
}

export async function runViewerInstanceLodGpuSelectorFixture(
  device: GPUDevice,
  result: HTMLElement,
): Promise<void> {
  const loaded = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  if (loaded.primitives.length !== 1 || loaded.scene.meshInstances.length !== 2) {
    throw new Error('Expected a real imported GLB containing one mesh instanced by two nodes.');
  }
  const primitive = loaded.primitives[0]!;
  const preparedSet = prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(primitive),
    { targetTriangleCounts: LEVEL_TARGETS.filter((target) => target < primitive.indices.length / 3) },
  );
  if (preparedSet.status !== 'prepared') throw new Error('Imported fixture did not produce reduced levels.');
  const selectorSet = adaptAttributeAwareLodSet(preparedSet);
  const sphere = localSphere(primitive.positions);
  const farWorld = loaded.scene.meshInstances[1]!.node.worldMatrix;
  const nearWorld = loaded.scene.meshInstances[0]!.node.worldMatrix;
  const instances = [
    { modelView: translatedModelView(nearWorld, -6), localSphere: sphere },
    { modelView: translatedModelView(farWorld, 6), localSphere: sphere },
  ];
  const choice = chooseCpuTolerance(selectorSet, instances);
  const metadata = preparedSet.levels.map((level) => ({
    indexCount: level.indices.length,
    triangleCount: level.triangleCount,
    objectSpaceErrorBound: level.objectSpaceErrorBound,
  }));
  const selector = await createViewerInstanceLodGpuSelector(device, metadata, { maxInstances: 2 });
  const selectorFrames: Awaited<ReturnType<typeof selector.dispatch>>[] = [];
  try {
    let frameInput = {
      instances,
      verticalFovRadians: FOV,
      viewportHeightPixels: HEIGHT,
      nearPlane: NEAR,
      pixelTolerance: choice.tolerance,
    };
    let gpuFrame = selector.dispatch(frameInput);
    selectorFrames.push(gpuFrame);
    let readback = await readSelectorFrame(device, gpuFrame);
    const cpuLevelIndices = instances.map((instance) => new PerInstancePositionLodSelector().select(
      selectorSet,
      instance.localSphere,
      instance.modelView,
      { verticalFovRadians: FOV, viewportHeightPixels: HEIGHT, nearPlane: NEAR },
      { pixelTolerance: choice.tolerance },
    ).selection.levelIndex);
    if (readback.selectedLevels.some((level, index) => level !== cpuLevelIndices[index])) {
      throw new Error('GPU selected LOD indices differ from CPU selector: GPU ' +
        readback.selectedLevels.join(',') + ', CPU ' + cpuLevelIndices.join(','));
    }
    assertCommandsMatch(readback, metadata, cpuLevelIndices);
    const firstTriangleCounts = selectedTriangleCounts(readback, metadata);
    const firstPixels = await renderIndirect(device, gpuFrame, preparedSet.levels,
      instances.map((instance) => instance.modelView));
    if (!(firstPixels.redPixels > 0 && firstPixels.bluePixels > 0)) {
      throw new Error('Indirect raster did not draw both imported GLB instances.');
    }
    await gpuFrame.releaseAfter(device.queue.onSubmittedWorkDone());

    // Move the near node across the conservative source sphere's near-plane extent;
    // current-frame computation must return it to source while far stays reduced.
    const crossedNear = translatedModelView(nearWorld, -6, -1);
    frameInput = {
      ...frameInput,
      instances: [
        { modelView: crossedNear, localSphere: sphere },
        instances[1]!,
      ],
    };
    gpuFrame = selector.dispatch(frameInput);
    selectorFrames.push(gpuFrame);
    readback = await readSelectorFrame(device, gpuFrame);
    const movedCpu = [
      new PerInstancePositionLodSelector().select(selectorSet, sphere, crossedNear,
        { verticalFovRadians: FOV, viewportHeightPixels: HEIGHT, nearPlane: NEAR },
        { pixelTolerance: choice.tolerance }),
      new PerInstancePositionLodSelector().select(selectorSet, sphere, instances[1]!.modelView,
        { verticalFovRadians: FOV, viewportHeightPixels: HEIGHT, nearPlane: NEAR },
        { pixelTolerance: choice.tolerance }),
    ].map((selected) => selected.selection.levelIndex);
    if (movedCpu[0] !== 0) throw new Error('fixture transform did not cross the near-plane error boundary');
    if (readback.selectedLevels.some((level, index) => level !== movedCpu[index])) {
      throw new Error('GPU selector did not follow updated transforms/near-plane state.');
    }
    assertCommandsMatch(readback, metadata, movedCpu);
    await gpuFrame.releaseAfter(device.queue.onSubmittedWorkDone());

    result.textContent = [
      'PASS: imported GLB → prepared attribute-aware LODs → GPU screen-space selection → indexed indirect raster',
      'source/reduced triangles: ' + metadata.map((entry) => entry.triangleCount).join(' / '),
      'CPU/GPU frame 1 levels: ' + cpuLevelIndices.join(' / ') + '; indirect triangles: ' +
        firstTriangleCounts.join(' / ') + '; raster pixels red/blue: ' + firstPixels.redPixels + '/' + firstPixels.bluePixels,
      'CPU/GPU frame 2 levels after near transform: ' + movedCpu.join(' / ') +
        '; indirect triangles: ' + selectedTriangleCounts(readback, metadata).join(' / '),
      'viewport ' + WIDTH + '×' + HEIGHT + ', pixel tolerance ' + choice.tolerance.toPrecision(4),
      'This is a numerical fixture, not a viewer integration or performance benchmark.',
    ].join('\n');
  } finally {
    for (const frame of selectorFrames) {
      await frame.releaseAfter(device.queue.onSubmittedWorkDone()).catch(() => undefined);
    }
    await selector.dispose();
  }
}

function assertCommandsMatch(
  readback: Readback,
  levels: readonly { indexCount: number; triangleCount: number; objectSpaceErrorBound: number }[],
  selected: readonly number[],
): void {
  const view = new DataView(readback.commands);
  for (let instance = 0; instance < selected.length; instance += 1) {
    const active: number[] = [];
    for (let level = 0; level < levels.length; level += 1) {
      const offset = (instance * levels.length + level) * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
      if (view.getUint32(offset, true) !== levels[level]!.indexCount) {
        throw new Error('indirect indexCount does not match the imported selected-level index buffer');
      }
      const instanceCount = view.getUint32(offset + 4, true);
      if (instanceCount === 1) active.push(level);
      else if (instanceCount !== 0) throw new Error('indirect instanceCount must be 0 or 1');
      if (view.getUint32(offset + 8, true) !== 0 || view.getInt32(offset + 12, true) !== 0 ||
          view.getUint32(offset + 16, true) !== 0) {
        throw new Error('indirect args must use the supported zero base/first-instance layout');
      }
    }
    if (active.length !== 1 || active[0] !== selected[instance]) {
      throw new Error('expected one active LOD indirect command for instance ' + instance);
    }
  }
}

function selectedTriangleCounts(
  readback: Readback,
  levels: readonly { triangleCount: number }[],
): number[] {
  const view = new DataView(readback.commands);
  const levelCount = levels.length;
  const counts: number[] = [];
  for (let instance = 0; instance < readback.selectedLevels.length; instance += 1) {
    const level = readback.selectedLevels[instance]!;
    const command = (instance * levelCount + level) * VIEWER_INSTANCE_LOD_GPU_INDIRECT_STRIDE_BYTES;
    counts.push(view.getUint32(command, true) / 3);
  }
  return counts;
}

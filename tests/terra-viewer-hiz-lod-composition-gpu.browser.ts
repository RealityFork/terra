import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { parseAnimatedSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { createViewerAttributeAwareLodFixtureGlb } from './support/terra/fixtures/viewer-attribute-aware-lod-fixture.ts';
import { createViewerInstanceLodGpuSelector } from '../src/terra/viewer/geometry/viewer-instance-lod-gpu-selector.ts';
import {
  createViewerHiZLodIndirectComposer,
  snapshotViewerHiZLodFrame,
  summarizeViewerHiZLodIndirectReadback,
} from '../src/terra/viewer/geometry/viewer-hiz-lod-indirect-compose.ts';
import { createViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';
import type { ViewerHiZStaticCluster } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';

const WIDTH = 128;
const HEIGHT = 128;
const FOV = Math.PI / 3;
const NEAR = 0.1;
const FAR = 120;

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

function writeView(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const copy = new Uint8Array(new ArrayBuffer(source.byteLength));
  copy.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, copy.buffer as ArrayBuffer);
}

function localSphere(positions: Float32Array): { center: [number, number, number]; radius: number } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let offset = 0; offset < positions.length; offset += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      min[axis] = Math.min(min[axis]!, positions[offset + axis]!);
      max[axis] = Math.max(max[axis]!, positions[offset + axis]!);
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
      positions[offset]! - center[0], positions[offset + 1]! - center[1], positions[offset + 2]! - center[2],
    ));
  }
  return { center, radius: radius * (1 + 1e-5) + 1e-5 };
}

function boundsForLevels(
  levels: readonly { positions: Float32Array }[],
  world: ArrayLike<number>,
): { min: number[]; max: number[] } {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (const level of levels) {
    for (let offset = 0; offset < level.positions.length; offset += 3) {
      const x = level.positions[offset]!, y = level.positions[offset + 1]!, z = level.positions[offset + 2]!;
      const point = [
        world[0]! * x + world[4]! * y + world[8]! * z + world[12]!,
        world[1]! * x + world[5]! * y + world[9]! * z + world[13]!,
        world[2]! * x + world[6]! * y + world[10]! * z + world[14]!,
      ];
      for (let axis = 0; axis < 3; axis += 1) {
        min[axis] = Math.min(min[axis]!, point[axis]!);
        max[axis] = Math.max(max[axis]!, point[axis]!);
      }
    }
  }
  for (let axis = 0; axis < 3; axis += 1) {
    min[axis] = min[axis]! - 1e-4;
    max[axis] = max[axis]! + 1e-4;
  }
  return { min, max };
}

function pipeline(device: GPUDevice): { pipeline: GPURenderPipeline; layout: GPUBindGroupLayout } {
  const module = device.createShaderModule({
    label: 'LOD + Hi-Z composition proof raster shader',
    code: `struct Params { model: mat4x4<f32>, color: vec4<f32> };
@group(0) @binding(0) var<uniform> params: Params;
struct Out { @builtin(position) position: vec4<f32>, @location(0) color: vec4<f32> };
@vertex fn vs(@location(0) position: vec3<f32>) -> Out {
  var out: Out; out.position = params.model * vec4<f32>(position, 1.0); out.color = params.color; return out;
}
@fragment fn fs(input: Out) -> @location(0) vec4<f32> { return input.color; }`,
  });
  const layout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } }],
  });
  const pipeline = device.createRenderPipeline({
    label: 'LOD + Hi-Z composed indirect raster',
    layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
    vertex: {
      module, entryPoint: 'vs',
      buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
    },
    fragment: { module, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list', cullMode: 'none' },
    depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
  });
  return { pipeline, layout };
}

export async function runViewerHiZGpuLodCompositionFixture(
  device: GPUDevice,
  resultElement: HTMLElement,
): Promise<void> {
  const imported = parseAnimatedSceneGLB(createViewerAttributeAwareLodFixtureGlb());
  if (imported.scene.meshInstances.length !== 2 || imported.primitives.length !== 1) {
    throw new Error('expected generated GLB with one mesh shared by two static nodes');
  }
  const prepared = prepareAttributeAwareLods(
    adaptStaticPrimitiveForAttributeAwareLod(imported.primitives[0]!),
    { targetTriangleCounts: [180, 120, 60] },
  );
  if (prepared.levels.length < 2) throw new Error('generated GLB did not produce a reduced LOD');
  const levelMeta = prepared.levels.map((level) => ({
    indexCount: level.indices.length,
    triangleCount: level.triangleCount,
    objectSpaceErrorBound: level.objectSpaceErrorBound,
  }));
  const source = imported.primitives[0]!;
  const nodes = imported.scene.meshInstances;
  const world = nodes.map((instance) => new Float32Array(instance.node.worldMatrix));
  const projection = perspectiveZo(FOV, WIDTH / HEIGHT, NEAR, FAR);
  const view = new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]);
  const snapshot = snapshotViewerHiZLodFrame({
    timestampSeconds: 0,
    projectionFromView: projection,
    viewFromWorld: view,
    worldMatrices: world,
    localSpheres: nodes.map(() => localSphere(source.positions)),
    verticalFovRadians: FOV,
    viewportHeightPixels: HEIGHT,
    nearPlane: NEAR,
    pixelTolerance: 128,
  });

  const sourceVertex = device.createBuffer({
    label: 'composition fixture GLB source vertices',
    size: source.positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const sourceIndex = device.createBuffer({
    label: 'composition fixture GLB source indices',
    size: source.indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  const lodBuffers = prepared.levels.map((level, index) => {
    const vertex = device.createBuffer({
      label: 'composition fixture LOD ' + index + ' vertices',
      size: level.positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'composition fixture LOD ' + index + ' indices',
      size: level.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    writeView(device, vertex, level.positions);
    writeView(device, indexBuffer, level.indices);
    return { vertex, index: indexBuffer };
  });
  writeView(device, sourceVertex, source.positions);
  writeView(device, sourceIndex, source.indices);

  const clusters: ViewerHiZStaticCluster[] = snapshot.worldMatrices.map((worldMatrix, instance) => ({
    bounds: boundsForLevels(prepared.levels, worldMatrix),
    draw: { indexCount: source.indices.length, firstIndex: 0, baseVertex: 0 },
  }));
  const depthDraws = snapshot.worldMatrices.map((modelMatrix) => ({
    visible: true,
    alphaMode: 'OPAQUE' as const,
    doubleSided: true,
    vertexBuffer: sourceVertex,
    indexBuffer: sourceIndex,
    indexFormat: 'uint32' as const,
    indexCount: source.indices.length,
    modelMatrix,
  }));
  const selector = await createViewerInstanceLodGpuSelector(device, levelMeta, { maxInstances: 2 });
  const composer = await createViewerHiZLodIndirectComposer(device, { maxInstances: 2, maxLevels: levelMeta.length });
  const chain = await createViewerHiZStaticFrameChain(device, clusters, snapshot.clipFromWorld, {
    width: WIDTH,
    height: HEIGHT,
    maxDrawCount: 2,
    maxClusterCount: 2,
    maxFramesInFlight: 1,
    maxTotalChainBytes: 64 * 1024 * 1024,
    vertexStrideBytes: 12,
  });
  const color = device.createTexture({
    label: 'composition fixture color',
    size: { width: WIDTH, height: HEIGHT },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const colorReadback = device.createBuffer({
    label: 'composition fixture color readback',
    size: WIDTH * HEIGHT * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const commandReadback = device.createBuffer({
    label: 'composition fixture final indirect readback',
    size: 2 * levelMeta.length * 20,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const uniforms = snapshot.worldMatrices.map((worldMatrix, index) => {
    const data = new Float32Array(20);
    data.set(worldMatrix);
    data.set(index === 0 ? [1, 0.04, 0.02, 1] : [0.02, 0.08, 1, 1], 16);
    const buffer = device.createBuffer({
      label: 'composition fixture instance uniform ' + index,
      size: data.byteLength,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    writeView(device, buffer, data);
    return buffer;
  });
  let selectorFrame: Awaited<ReturnType<typeof selector.dispatch>> | undefined;
  let composerFrame: Awaited<ReturnType<typeof composer.encode>> | undefined;
  let hiZFrame: Awaited<ReturnType<typeof chain.encode>> | undefined;
  try {
    selectorFrame = selector.dispatch(snapshot.selectorInput);
    const encoder = device.createCommandEncoder({ label: 'GLB LOD + fresh Hi-Z frame' });
    hiZFrame = chain.encode(encoder, snapshot.clipFromWorld, depthDraws);
    composerFrame = composer.encode(encoder, selectorFrame, hiZFrame.commandsBuffer, 2);

    const { pipeline: renderPipeline, layout } = pipeline(device);
    const pass = encoder.beginRenderPass({
      label: 'Draw selected LODs gated by this frame Hi-Z',
      colorAttachments: [{
        view: color.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: chain.depthTexture.createView(),
        depthLoadOp: 'load',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(renderPipeline);
    for (let instance = 0; instance < 2; instance += 1) {
      pass.setBindGroup(0, device.createBindGroup({
        layout,
        entries: [{ binding: 0, resource: { buffer: uniforms[instance]! } }],
      }));
      for (let level = 0; level < levelMeta.length; level += 1) {
        pass.setVertexBuffer(0, lodBuffers[level]!.vertex);
        pass.setIndexBuffer(lodBuffers[level]!.index, 'uint32');
        pass.drawIndexedIndirect(composerFrame.commandsBuffer, composerFrame.getByteOffset(instance, level));
      }
    }
    pass.end();
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: colorReadback, bytesPerRow: WIDTH * 4, rowsPerImage: HEIGHT },
      { width: WIDTH, height: HEIGHT },
    );
    encoder.copyBufferToBuffer(composerFrame.commandsBuffer, 0, commandReadback, 0, commandReadback.size);
    const completion = hiZFrame.submit();
    await Promise.all([
      completion,
      selectorFrame.releaseAfter(completion),
      composerFrame.releaseAfter(completion),
    ]);
    await Promise.all([
      colorReadback.mapAsync(GPUMapMode.READ),
      commandReadback.mapAsync(GPUMapMode.READ),
    ]);
    const pixels = new Uint8Array(colorReadback.getMappedRange()).slice();
    const commandBytes = commandReadback.getMappedRange().slice(0);
    const diagnostics = summarizeViewerHiZLodIndirectReadback(
      commandBytes,
      2,
      prepared.levels.map((level) => level.triangleCount),
    );
    let redPixels = 0, bluePixels = 0;
    for (let offset = 0; offset < pixels.length; offset += 4) {
      if (pixels[offset]! > 180 && pixels[offset + 1]! < 100) redPixels += 1;
      if (pixels[offset + 2]! > 180 && pixels[offset]! < 100) bluePixels += 1;
    }
    colorReadback.unmap();
    commandReadback.unmap();
    const canvas = document.querySelector<HTMLCanvasElement>('#canvas');
    const context = canvas?.getContext('2d');
    if (context) context.putImageData(new ImageData(new Uint8ClampedArray(pixels), WIDTH, HEIGHT), 0, 0);
    if (diagnostics.visibleDrawCount !== 1 || diagnostics.selectedLevelByVisibleInstance[1] !== -1 ||
        diagnostics.selectedLevelByVisibleInstance[0] < 0 || redPixels === 0 || bluePixels !== 0) {
      throw new Error('combined GPU selection/culling mismatch: ' +
        JSON.stringify({ diagnostics, redPixels, bluePixels }));
    }
    resultElement.textContent =
      'PASS: actual shared-mesh GLB, one Float32 frame snapshot, selector→fresh depth→Hi-Z→gate→indirect raster. ' +
      'drawn instances=' + diagnostics.visibleDrawCount +
      ', LOD triangles submitted=' + diagnostics.drawnTriangleInstances +
      ', selected levels=' + diagnostics.selectedLevelByVisibleInstance.join(',') +
      ', red/blue pixels=' + redPixels + '/' + bluePixels +
      '. Diagnostic readback is explicit and asynchronous.';
  } catch (error) {
    try { await hiZFrame?.discard(); } catch { /* preserve primary fixture error */ }
    const fence = device.queue.onSubmittedWorkDone();
    await Promise.allSettled([
      selectorFrame?.releaseAfter(fence),
      composerFrame?.releaseAfter(fence),
    ].filter((promise): promise is Promise<void> => promise !== undefined));
    throw error;
  } finally {
    colorReadback.destroy();
    commandReadback.destroy();
    color.destroy();
    for (const buffer of uniforms) buffer.destroy();
    for (const pair of lodBuffers) { pair.vertex.destroy(); pair.index.destroy(); }
    sourceVertex.destroy();
    sourceIndex.destroy();
    await Promise.all([chain.dispose(), composer.dispose(), selector.dispose()]);
  }
}

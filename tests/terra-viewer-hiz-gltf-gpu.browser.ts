import { createViewerHiZStaticClusterOrchestrator } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import { createViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

const DEPTH_SHADER = /* wgsl */`
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  var points = array<vec2f, 6>(
    vec2f(-0.8, -0.6), vec2f(-0.2, -0.6), vec2f(-0.2, 0.6),
    vec2f(-0.8, -0.6), vec2f(-0.2, 0.6), vec2f(-0.8, 0.6),
  );
  return vec4f(points[index], 0.2, 1.0);
}
@fragment
fn fs() {}
`;

const DRAW_SHADER = /* wgsl */`
struct DrawParams {
  model: mat4x4f,
  color: vec4f,
};
@group(0) @binding(0) var<uniform> params: DrawParams;
struct Output {
  @builtin(position) position: vec4f,
  @location(0) color: vec4f,
};
@vertex
fn vs(@location(0) position: vec3f) -> Output {
  var output: Output;
  output.position = params.model * vec4f(position, 1.0);
  output.color = params.color;
  return output;
}
@fragment
fn fs(input: Output) -> @location(0) vec4f { return input.color; }
`;

function makeTwoInstanceGlb(): Uint8Array {
  const positions = new Float32Array([-0.14, -0.14, 0, 0.14, -0.14, 0, 0, 0.17, 0]);
  const indices = new Uint16Array([0, 1, 2]);
  const binLength = positions.byteLength + indices.byteLength;
  const binary = new Uint8Array(binLength);
  binary.set(new Uint8Array(positions.buffer), 0);
  binary.set(new Uint8Array(indices.buffer), positions.byteLength);
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength, target: 34962 },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: indices.byteLength, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-0.14, -0.14, 0], max: [0.14, 0.17, 0] },
      { bufferView: 1, componentType: 5123, count: 3, type: 'SCALAR', min: [0], max: [2] },
    ],
    meshes: [{ name: 'shared imported triangle', primitives: [{ attributes: { POSITION: 0 }, indices: 1 }] }],
    nodes: [
      { name: 'occluded red instance', translation: [-0.55, 0, 0.7], mesh: 0 },
      { name: 'visible green instance', translation: [0.55, 0, 0.7], mesh: 0 },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const paddedBinLength = Math.ceil(binary.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + paddedBinLength;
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
  view.setUint32(binHeader, paddedBinLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function writeArrayBuffer(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

function countPixels(bytes: Uint8Array): { red: number; green: number } {
  let red = 0;
  let green = 0;
  for (let offset = 0; offset < bytes.length; offset += 4) {
    if (bytes[offset]! > 180 && bytes[offset + 1]! < 80) red += 1;
    if (bytes[offset + 1]! > 180 && bytes[offset]! < 80) green += 1;
  }
  return { red, green };
}

export async function runViewerHiZGltfClusterBrowserFixture(
  device: GPUDevice,
  resultElement: HTMLElement,
): Promise<void> {
  const width = 64;
  const height = 64;
  let depth: GPUTexture | undefined;
  let color: GPUTexture | undefined;
  const transientBuffers: GPUBuffer[] = [];
  let pyramid: Awaited<ReturnType<typeof createViewerHiZPyramid>> | undefined;
  let orchestrator: Awaited<ReturnType<typeof createViewerHiZStaticClusterOrchestrator>> | undefined;
  let pixelMapped = false;
  let commandMapped = false;
  let pixelReadbackForCleanup: GPUBuffer | undefined;
  let commandReadbackForCleanup: GPUBuffer | undefined;
  try {
    const depthTexture = device.createTexture({
      label: 'imported GLB Hi-Z depth source',
      size: { width, height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    depth = depthTexture;
    const colorTexture = device.createTexture({
      label: 'imported GLB Hi-Z raster target',
      size: { width, height },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    color = colorTexture;
    const pixelReadback = device.createBuffer({
      label: 'imported GLB Hi-Z pixel readback',
      size: width * height * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    transientBuffers.push(pixelReadback);
    pixelReadbackForCleanup = pixelReadback;
    const commandReadback = device.createBuffer({
      label: 'imported GLB Hi-Z command readback',
      size: 2 * 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    transientBuffers.push(commandReadback);
    commandReadbackForCleanup = commandReadback;
    const imported = parseStaticSceneGLB(makeTwoInstanceGlb());
    const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
    const adapter = createViewerHiZGltfClusterAdapter(prepared);
    const adapted = adapter.updateWorldBounds();
    if (adapted.state !== 'ready' || adapted.commands.length !== 2 || adapted.failOpenCommandCount !== 0) {
      throw new Error('imported GLB adapter did not produce two finite instance commands');
    }
    const left = adapted.commands.find((command) => command.nodeIndex === 0);
    const right = adapted.commands.find((command) => command.nodeIndex === 1);
    if (!left || !right || left.bounds.min[0]! >= right.bounds.min[0]!) {
      throw new Error('imported GLB instances do not have distinct ordered world bounds');
    }

    const primitive = prepared.primitives[0]!;
    const vertexBuffer = device.createBuffer({
      label: 'imported GLB shared vertex buffer',
      size: primitive.primitive.positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'imported GLB clustered index buffer',
      size: primitive.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    transientBuffers.push(vertexBuffer, indexBuffer);
    writeArrayBuffer(device, vertexBuffer, primitive.primitive.positions);
    writeArrayBuffer(device, indexBuffer, primitive.indices);

    const paramsBuffers: GPUBuffer[] = [];
    for (const [instanceIndex, nodeIndex] of [[0, 0], [1, 1]] as const) {
      const matrix = prepared.scene.getNode(nodeIndex)!.worldMatrix;
      const colorValue = instanceIndex === 0 ? [1, 0, 0, 1] : [0, 1, 0, 1];
      const params = new Float32Array(20);
      params.set(matrix, 0);
      params.set(colorValue, 16);
      const buffer = device.createBuffer({
        label: 'imported GLB instance draw parameters ' + instanceIndex,
        size: params.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      transientBuffers.push(buffer);
      writeArrayBuffer(device, buffer, params);
      paramsBuffers.push(buffer);
    }

    pyramid = await createViewerHiZPyramid(device, width, height, depthTexture.createView());
    orchestrator = await createViewerHiZStaticClusterOrchestrator(
      device, pyramid, adapted.commands, IDENTITY, { depthBias: 0, maxFramesInFlight: 2 },
    );

    const depthModule = device.createShaderModule({ label: 'left-side Hi-Z occluder WGSL', code: DEPTH_SHADER });
    const depthPipeline = device.createRenderPipeline({
      label: 'left-side Hi-Z depth occluder',
      layout: 'auto',
      vertex: { module: depthModule, entryPoint: 'vs' },
      fragment: { module: depthModule, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    const drawModule = device.createShaderModule({ label: 'imported GLB indirect draw WGSL', code: DRAW_SHADER });
    const drawPipeline = device.createRenderPipeline({
      label: 'imported GLB indirect indexed pipeline',
      layout: 'auto',
      vertex: {
        module: drawModule,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: drawModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    const bindGroups = paramsBuffers.map((buffer) => device.createBindGroup({
      layout: drawPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer } }],
    }));

    const encoder = device.createCommandEncoder({ label: 'GLB import → Hi-Z → indirect raster' });
    const depthPass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depthTexture.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    depthPass.setPipeline(depthPipeline);
    depthPass.draw(6);
    depthPass.end();

    const frame = orchestrator.encode(encoder, IDENTITY);
    const rasterPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: colorTexture.createView(),
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depth.createView(),
        depthLoadOp: 'load',
        depthStoreOp: 'store',
      },
    });
    rasterPass.setPipeline(drawPipeline);
    rasterPass.setVertexBuffer(0, vertexBuffer);
    rasterPass.setIndexBuffer(indexBuffer, 'uint32');
    for (const command of adapted.commands) {
      rasterPass.setBindGroup(0, bindGroups[command.nodeIndex]!);
      rasterPass.drawIndexedIndirect(frame.commandsBuffer, command.commandIndex * 20);
    }
    rasterPass.end();
    encoder.copyBufferToBuffer(frame.commandsBuffer, 0, commandReadback, 0, 40);
    encoder.copyTextureToBuffer(
      { texture: colorTexture },
      { buffer: pixelReadback, bytesPerRow: width * 4, rowsPerImage: height },
      { width, height },
    );
    const submitted = frame.submit();
    await Promise.all([
      submitted,
      pixelReadback.mapAsync(GPUMapMode.READ).then(() => { pixelMapped = true; }),
      commandReadback.mapAsync(GPUMapMode.READ).then(() => { commandMapped = true; }),
    ]);
    const pixels = new Uint8Array(pixelReadback.getMappedRange().slice(0));
    const commandWords = new Uint32Array(commandReadback.getMappedRange().slice(0));
    pixelReadback.unmap();
    pixelMapped = false;
    commandReadback.unmap();
    commandMapped = false;

    const counts = countPixels(pixels);
    const expected = [3, 0, 0, 0, 0, 3, 1, 0, 0, 0];
    if (commandWords.some((value, index) => value !== expected[index])) {
      throw new Error('indirect args mismatch: ' + JSON.stringify([...commandWords]));
    }
    if (counts.red !== 0 || counts.green < 4) {
      throw new Error('expected only the right imported instance to raster; pixels=' + JSON.stringify(counts));
    }
    const summaries = frame.projectionResults.map((entry) =>
      entry.state === 'projected' ? 'projected' : entry.reason,
    );
    resultElement.dataset.state = 'pass';
    resultElement.textContent = [
      'PASS: real GLB import → prepared clusters → conservative instance world AABBs → Hi-Z predicate → indexed indirect raster.',
      'Imported instances: node 0 x=-0.55 (left, fully covered by depth .2) and node 1 x=+0.55 (right, depth clear 1).',
      'Indirect args [count, instances, firstIndex, baseVertex, firstInstance]: ' + JSON.stringify(expected),
      'Raster pixels red/green: ' + counts.red + '/' + counts.green + '; projection states: ' + summaries.join(', ') + '.',
      'Only this generated 1-triangle shared-mesh fixture was checked. It is not viewer integration, broad asset coverage, or a performance claim.',
    ].join('\n');
  } catch (error) {
    resultElement.dataset.state = 'fail';
    resultElement.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    if (pixelMapped) pixelReadbackForCleanup?.unmap();
    if (commandMapped) commandReadbackForCleanup?.unmap();
    orchestrator?.dispose();
    pyramid?.dispose();
    for (const buffer of transientBuffers) buffer.destroy();
    depth?.destroy();
    color?.destroy();
  }
}

import { createViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';

const IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function makeTwoInstanceGlb(): Uint8Array {
  const positions = new Float32Array([-0.14, -0.14, 0, 0.14, -0.14, 0, 0, 0.17, 0]);
  const indices = new Uint16Array([0, 1, 2]);
  const binary = new Uint8Array(positions.byteLength + indices.byteLength);
  binary.set(new Uint8Array(positions.buffer), 0);
  binary.set(new Uint8Array(indices.buffer), positions.byteLength);
  const document = {
    asset: { version: '2.0' },
    buffers: [{ byteLength: binary.byteLength }],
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
      { name: 'left imported GLB instance', translation: [-0.55, 0, 0.7], mesh: 0 },
      { name: 'right imported GLB instance', translation: [0.55, 0, 0.7], mesh: 0 },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const binaryLength = Math.ceil(binary.byteLength / 4) * 4;
  const totalLength = 12 + 8 + jsonLength + 8 + binaryLength;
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
  view.setUint32(binHeader, binaryLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binary, binHeader + 8);
  return glb;
}

function upload(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

function makeTranslation(x: number, y: number, z: number): Float32Array {
  const result = new Float32Array(IDENTITY);
  result[12] = x;
  result[13] = y;
  result[14] = z;
  return result;
}

const DEPTH_PROBE_SHADER = /* wgsl */`
@group(0) @binding(0) var currentDepth: texture_depth_2d;
@group(0) @binding(1) var<storage, read_write> samples: array<f32>;
@compute @workgroup_size(1)
fn main() {
  samples[0] = textureLoad(currentDepth, vec2<i32>(14, 32), 0);
  samples[1] = textureLoad(currentDepth, vec2<i32>(49, 32), 0);
}
`;

const RASTER_SHADER = /* wgsl */`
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

async function renderFrame(
  device: GPUDevice,
  encoderLabel: string,
  chain: Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>>,
  clipFromWorld: Float32Array,
  depthDraws: Parameters<Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>>['encode']>[2],
  vertexBuffer: GPUBuffer,
  indexBuffer: GPUBuffer,
  paramsGroups: readonly GPUBindGroup[],
  drawPipeline: GPURenderPipeline,
  colorTexture: GPUTexture,
  commandReadback: GPUBuffer,
  pixelReadback: GPUBuffer,
  depthReadback: GPUBuffer,
  depthProbePipeline: GPUComputePipeline,
  depthProbeBindGroup: GPUBindGroup,
  depthProbeStorage: GPUBuffer,
): Promise<{ commandInstances: number[]; redPixels: number; greenPixels: number; leftDepth: number; rightDepth: number }> {
  const encoder = device.createCommandEncoder({ label: encoderLabel });
  const frame = chain.encode(encoder, clipFromWorld, depthDraws);
  const pass = encoder.beginRenderPass({
    label: 'indirect GLB color draws after same-frame Hi-Z',
    colorAttachments: [{
      view: colorTexture.createView(),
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
  pass.setPipeline(drawPipeline);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.setIndexBuffer(indexBuffer, 'uint32');
  for (let commandIndex = 0; commandIndex < paramsGroups.length; commandIndex += 1) {
    pass.setBindGroup(0, paramsGroups[commandIndex]!);
    pass.drawIndexedIndirect(frame.commandsBuffer, commandIndex * 20);
  }
  pass.end();
  encoder.copyBufferToBuffer(frame.commandsBuffer, 0, commandReadback, 0, paramsGroups.length * 20);
  encoder.copyTextureToBuffer(
    { texture: colorTexture },
    { buffer: pixelReadback, bytesPerRow: 256, rowsPerImage: 64 },
    { width: 64, height: 64, depthOrArrayLayers: 1 },
  );
  const depthProbe = encoder.beginComputePass({ label: 'read current-frame depth samples for fixture diagnostics' });
  depthProbe.setPipeline(depthProbePipeline);
  depthProbe.setBindGroup(0, depthProbeBindGroup);
  depthProbe.dispatchWorkgroups(1);
  depthProbe.end();
  encoder.copyBufferToBuffer(depthProbeStorage, 0, depthReadback, 0, 8);
  await frame.submit();

  await commandReadback.mapAsync(GPUMapMode.READ);
  const args = new DataView(commandReadback.getMappedRange().slice(0));
  const commandInstances = [args.getUint32(4, true), args.getUint32(24, true)];
  commandReadback.unmap();
  await pixelReadback.mapAsync(GPUMapMode.READ);
  const pixels = new Uint8Array(pixelReadback.getMappedRange().slice(0));
  pixelReadback.unmap();
  let redPixels = 0;
  let greenPixels = 0;
  for (let offset = 0; offset < pixels.length; offset += 4) {
    if (pixels[offset]! > 180 && pixels[offset + 1]! < 80) redPixels += 1;
    if (pixels[offset + 1]! > 180 && pixels[offset]! < 80) greenPixels += 1;
  }
  await depthReadback.mapAsync(GPUMapMode.READ);
  const depthValues = new Float32Array(depthReadback.getMappedRange().slice(0));
  const leftDepth = depthValues[0]!;
  const rightDepth = depthValues[1]!;
  depthReadback.unmap();
  return { commandInstances, redPixels, greenPixels, leftDepth, rightDepth };
}

export async function runViewerHiZCurrentDepthBrowserFixture(device: GPUDevice, result: HTMLElement): Promise<void> {
  const width = 64;
  const height = 64;
  const imported = parseStaticSceneGLB(makeTwoInstanceGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const adapted = adapter.updateWorldBounds();
  if (adapted.state !== 'ready' || adapted.commands.length !== 2) {
    throw new Error('GLB preparation must produce two bounded instance commands');
  }

  const primitive = prepared.primitives[0]!;
  const vertexBuffer = device.createBuffer({
    label: 'current-depth imported GLB positions',
    size: primitive.primitive.positions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const indexBuffer = device.createBuffer({
    label: 'current-depth imported GLB packed indices',
    size: primitive.indices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  const occluderPositions = new Float32Array([
    -0.8, -0.6, 0, -0.2, -0.6, 0, -0.2, 0.6, 0,
    -0.8, -0.6, 0, -0.2, 0.6, 0, -0.8, 0.6, 0,
  ]);
  const occluderIndices = new Uint16Array([0, 1, 2, 3, 4, 5]);
  const occluderVertexBuffer = device.createBuffer({
    label: 'movable current-frame occluder positions',
    size: occluderPositions.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const occluderIndexBuffer = device.createBuffer({
    label: 'movable current-frame occluder indices',
    size: occluderIndices.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  const colorTexture = device.createTexture({
    label: 'current-depth GLB raster target',
    size: { width, height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const pixelReadback = device.createBuffer({
    label: 'current-depth pixel readback',
    size: width * height * 4,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const depthReadback = device.createBuffer({
    label: 'current-depth sample readback',
    size: 8,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const commandReadback = device.createBuffer({
    label: 'current-depth indirect args readback',
    size: 40,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const paramsBuffers: GPUBuffer[] = [];
  let depthProbeStorage: GPUBuffer | undefined;
  let chain: Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>> | undefined;
  try {
    upload(device, vertexBuffer, primitive.primitive.positions);
    upload(device, indexBuffer, primitive.indices);
    upload(device, occluderVertexBuffer, occluderPositions);
    upload(device, occluderIndexBuffer, occluderIndices);
    const commandsByIndex = [...adapted.commands].sort((a, b) => a.commandIndex - b.commandIndex);
    const paramsGroups: GPUBindGroup[] = [];
    const shader = device.createShaderModule({ label: 'current-depth imported GLB color WGSL', code: RASTER_SHADER });
    const drawPipeline = device.createRenderPipeline({
      label: 'current-depth imported GLB indirect raster pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });
    for (const command of commandsByIndex) {
      const matrix = prepared.scene.getNode(command.nodeIndex)!.worldMatrix;
      const params = new Float32Array(20);
      params.set(matrix, 0);
      params.set(command.nodeIndex === 0 ? [1, 0, 0, 1] : [0, 1, 0, 1], 16);
      const buffer = device.createBuffer({
        label: 'current-depth imported GLB draw params ' + command.commandIndex,
        size: params.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      paramsBuffers.push(buffer);
      upload(device, buffer, params);
      paramsGroups.push(device.createBindGroup({
        layout: drawPipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer } }],
      }));
    }
    chain = await createViewerHiZStaticFrameChain(
      device,
      adapted.commands,
      IDENTITY,
      {
        width,
        height,
        maxDrawCount: 3,
        maxClusterCount: 2,
        maxFramesInFlight: 2,
        vertexStrideBytes: 12,
        maxTotalChainBytes: 16 * 1024 * 1024,
        orchestrator: { depthBias: 0 },
      },
    );
    depthProbeStorage = device.createBuffer({
      label: 'current-depth diagnostic storage',
      size: 8,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const depthProbeShader = device.createShaderModule({
      label: 'current-depth diagnostic WGSL',
      code: DEPTH_PROBE_SHADER,
    });
    const depthProbePipeline = device.createComputePipeline({
      label: 'current-depth diagnostic pipeline',
      layout: 'auto',
      compute: { module: depthProbeShader, entryPoint: 'main' },
    });
    const depthProbeBindGroup = device.createBindGroup({
      label: 'current-depth diagnostic bind group',
      layout: depthProbePipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: chain.depthTexture.createView() },
        { binding: 1, resource: { buffer: depthProbeStorage } },
      ],
    });
    const glbDepthDraws = commandsByIndex.map((command) => ({
      visible: true as const,
      alphaMode: 'OPAQUE' as const,
      doubleSided: true,
      vertexBuffer,
      indexBuffer,
      indexFormat: 'uint32' as const,
      indexCount: command.draw.indexCount,
      firstIndex: command.draw.firstIndex,
      baseVertex: command.draw.baseVertex,
      modelMatrix: prepared.scene.getNode(command.nodeIndex)!.worldMatrix,
    }));
    const firstDraws = [
      ...glbDepthDraws,
      {
        visible: true,
        alphaMode: 'OPAQUE' as const,
        doubleSided: true,
        vertexBuffer: occluderVertexBuffer,
        indexBuffer: occluderIndexBuffer,
        indexFormat: 'uint16' as const,
        indexCount: 6,
        modelMatrix: makeTranslation(0, 0, 0.2),
      },
    ];
    const first = await renderFrame(
      device, 'current depth frame one', chain, IDENTITY, firstDraws,
      vertexBuffer, indexBuffer, paramsGroups, drawPipeline, colorTexture, commandReadback, pixelReadback, depthReadback,
      depthProbePipeline, depthProbeBindGroup, depthProbeStorage,
    );
    if (first.commandInstances[0] !== 0 || first.commandInstances[1] !== 1 ||
        first.redPixels !== 0 || first.greenPixels === 0) {
      throw new Error('frame one must cull only the left red GLB instance');
    }

    const secondDraws = [
      ...glbDepthDraws,
      {
        visible: true,
        alphaMode: 'OPAQUE' as const,
        doubleSided: true,
        vertexBuffer: occluderVertexBuffer,
        indexBuffer: occluderIndexBuffer,
        indexFormat: 'uint16' as const,
        indexCount: 6,
        // Extend past the queried coarsest Hi-Z cell footprint, not only the triangle's tight AABB.
        modelMatrix: makeTranslation(1.0, 0, 0.2),
      },
    ];
    const second = await renderFrame(
      device, 'current depth frame two after occluder moved', chain, IDENTITY, secondDraws,
      vertexBuffer, indexBuffer, paramsGroups, drawPipeline, colorTexture, commandReadback, pixelReadback, depthReadback,
      depthProbePipeline, depthProbeBindGroup, depthProbeStorage,
    );
    if (second.commandInstances[0] !== 1 || second.commandInstances[1] !== 0 ||
        second.redPixels === 0 || second.greenPixels !== 0) {
      throw new Error('frame two expected counts [1, 0] and red/green pixels red>0/green=0; got counts [' +
        second.commandInstances.join(', ') + '] and pixels ' + second.redPixels + '/' + second.greenPixels +
        ', depth samples left/right=' + second.leftDepth + '/' + second.rightDepth);
    }
    result.dataset.state = 'pass';
    result.textContent =
      'PASS: GLB indirect instance counts frame1 [0, 1], frame2 [1, 0]; frame1 pixels red/green=' +
      first.redPixels + '/' + first.greenPixels + ', frame2=' + second.redPixels + '/' + second.greenPixels +
      '. The occluder moves between frames; successful reversal confirms the chain does not reuse stale depth.';
  } finally {
    await chain?.dispose();
    for (const buffer of paramsBuffers) buffer.destroy();
    depthProbeStorage?.destroy();
    for (const buffer of [vertexBuffer, indexBuffer, occluderVertexBuffer, occluderIndexBuffer, pixelReadback, depthReadback, commandReadback]) {
      buffer.destroy();
    }
    colorTexture.destroy();
  }
}

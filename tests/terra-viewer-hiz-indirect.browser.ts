import { createViewerHiZStaticClusterOrchestrator } from '../src/terra/viewer/geometry/viewer-hiz-cluster-orchestrator.ts';
import { createViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';

const COLOR_SHADER = /* wgsl */`
struct VertexInput {
  @location(0) position: vec3f,
  @location(1) color: vec3f,
};
struct VertexOutput {
  @builtin(position) position: vec4f,
  @location(0) color: vec3f,
};
@vertex
fn vs(input: VertexInput) -> VertexOutput {
  var output: VertexOutput;
  output.position = vec4f(input.position, 1.0);
  output.color = input.color;
  return output;
}
@fragment
fn fs(input: VertexOutput) -> @location(0) vec4f {
  return vec4f(input.color, 1.0);
}
`;

const DEPTH_SHADER = /* wgsl */`
@vertex
fn vs(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
  var positions = array<vec2f, 3>(
    vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0),
  );
  return vec4f(positions[index], 0.0, 1.0);
}
@fragment
fn fs() -> @builtin(frag_depth) f32 { return 0.4; }
`;

const CLIP_IDENTITY = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

function makeGeometry(): { vertices: Float32Array; indices: Uint16Array } {
  const vertices: number[] = [];
  const indices = new Uint16Array(9);
  const clusters = [
    { x: -0.55, depth: 0.8, color: [1, 0, 0] },
    { x: 0, depth: 0.2, color: [0, 1, 0] },
    { x: 0.55, depth: 0.25, color: [0, 0, 1] },
  ];
  const tri = [[-0.16, -0.14], [0.16, -0.14], [0, 0.18]];
  for (let cluster = 0; cluster < clusters.length; cluster += 1) {
    const item = clusters[cluster]!;
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = cluster * 3 + corner;
      vertices.push(
        item.x + tri[corner]![0]!,
        tri[corner]![1]!,
        item.depth,
        item.color[0]!,
        item.color[1]!,
        item.color[2]!,
      );
      indices[vertex] = vertex;
    }
  }
  return { vertices: new Float32Array(vertices), indices };
}

function countColorPixels(bytes: Uint8Array, width: number, height: number): {
  red: number; green: number; blue: number;
} {
  let red = 0;
  let green = 0;
  let blue = 0;
  for (let pixel = 0; pixel < width * height; pixel += 1) {
    const offset = pixel * 4;
    const r = bytes[offset]!;
    const g = bytes[offset + 1]!;
    const b = bytes[offset + 2]!;
    if (r > 180 && g < 80 && b < 80) red += 1;
    if (g > 180 && r < 80 && b < 80) green += 1;
    if (b > 180 && r < 80 && g < 80) blue += 1;
  }
  return { red, green, blue };
}

export async function runViewerHiZIndirectBrowserFixture(
  device: GPUDevice,
  adapterSupportsIndirectFirstInstance: boolean,
  resultElement: HTMLElement,
): Promise<void> {
  const width = 64;
  const height = 64;
  const depth = device.createTexture({
    label: 'Hi-Z indirect fixture forward depth',
    size: { width, height },
    format: 'depth32float',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  const color = device.createTexture({
    label: 'Hi-Z indirect fixture color target',
    size: { width, height },
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const geometry = makeGeometry();
  const indexBytes = new Uint8Array(new ArrayBuffer(Math.ceil(geometry.indices.byteLength / 4) * 4));
  indexBytes.set(new Uint8Array(geometry.indices.buffer, geometry.indices.byteOffset, geometry.indices.byteLength));
  const vertexBuffer = device.createBuffer({
    label: 'Hi-Z indirect fixture vertices',
    size: geometry.vertices.byteLength,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const indexBuffer = device.createBuffer({
    label: 'Hi-Z indirect fixture indices',
    size: indexBytes.byteLength,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  const pixelBytesPerRow = width * 4;
  const pixelReadback = device.createBuffer({
    label: 'Hi-Z indirect fixture pixel readback',
    size: pixelBytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const drawReadback = device.createBuffer({
    label: 'Hi-Z indirect fixture command readback',
    size: 3 * 20,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  let pyramid: Awaited<ReturnType<typeof createViewerHiZPyramid>> | undefined;
  let orchestrator: Awaited<ReturnType<typeof createViewerHiZStaticClusterOrchestrator>> | undefined;
  try {
    device.queue.writeBuffer(vertexBuffer, 0, geometry.vertices);
    device.queue.writeBuffer(indexBuffer, 0, indexBytes.buffer as ArrayBuffer);
    pyramid = await createViewerHiZPyramid(device, width, height, depth.createView());
    const clusters = [
      {
        bounds: { min: [-0.75, -0.2, 0.8], max: [-0.3, 0.2, 0.8] },
        draw: { indexCount: 3, firstIndex: 0 },
      },
      {
        bounds: { min: [-0.2, -0.2, 0.2], max: [0.2, 0.2, 0.2] },
        draw: { indexCount: 3, firstIndex: 3 },
      },
      {
        // Loose static cluster bound crosses near z=0 while its actual triangle
        // is at z=0.25; conservative projection therefore emits fail-open.
        bounds: { min: [0.3, -0.2, -0.1], max: [0.8, 0.2, 0.3] },
        draw: { indexCount: 3, firstIndex: 6 },
      },
    ];
    orchestrator = await createViewerHiZStaticClusterOrchestrator(
      device, pyramid, clusters, CLIP_IDENTITY, { depthBias: 0 },
    );

    const depthModule = device.createShaderModule({ label: 'Hi-Z indirect fixture depth WGSL', code: DEPTH_SHADER });
    const depthPipeline = device.createRenderPipeline({
      label: 'Hi-Z indirect fixture depth writer',
      layout: 'auto',
      vertex: { module: depthModule, entryPoint: 'vs' },
      fragment: { module: depthModule, entryPoint: 'fs', targets: [] },
      primitive: { topology: 'triangle-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
    });
    const colorModule = device.createShaderModule({ label: 'Hi-Z indirect fixture color WGSL', code: COLOR_SHADER });
    const colorPipeline = device.createRenderPipeline({
      label: 'Hi-Z indirect fixture cluster renderer',
      layout: 'auto',
      vertex: {
        module: colorModule,
        entryPoint: 'vs',
        buffers: [{
          arrayStride: 24,
          attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x3' },
            { shaderLocation: 1, offset: 12, format: 'float32x3' },
          ],
        }],
      },
      fragment: { module: colorModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
      // Always-depth pass makes final pixels depend on the indirect instanceCount filter.
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'always' },
    });

    const encoder = device.createCommandEncoder({ label: 'Hi-Z projection/predicate/indirect end-to-end' });
    const secondEncoder = device.createCommandEncoder({ label: 'Hi-Z isolated second frame slot' });
    const secondFrame = orchestrator.encode(secondEncoder, CLIP_IDENTITY);
    const depthPass = encoder.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: depth.createView(),
        depthClearValue: 0.4,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    depthPass.setPipeline(depthPipeline);
    depthPass.draw(3);
    depthPass.end();

    const frame = orchestrator.encode(encoder, CLIP_IDENTITY);
    if (frame.commandsBuffer === secondFrame.commandsBuffer || frame.slotIndex === secondFrame.slotIndex) {
      throw new Error('outstanding Hi-Z frames must use isolated slots and indirect outputs');
    }
    let exhausted = false;
    try { orchestrator.encode(device.createCommandEncoder(), CLIP_IDENTITY); }
    catch (error) { exhausted = error instanceof Error && /all Hi-Z frame slots are in flight/.test(error.message); }
    if (!exhausted) throw new Error('frame-slot cap did not reject an additional outstanding frame');
    await secondFrame.discard();
    const renderPass = encoder.beginRenderPass({
      colorAttachments: [{
        view: color.createView(),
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
    renderPass.setPipeline(colorPipeline);
    renderPass.setVertexBuffer(0, vertexBuffer);
    renderPass.setIndexBuffer(indexBuffer, 'uint16');
    for (let index = 0; index < orchestrator.clusterCount; index += 1) {
      renderPass.drawIndexedIndirect(frame.commandsBuffer, index * 20);
    }
    renderPass.end();
    encoder.copyBufferToBuffer(frame.commandsBuffer, 0, drawReadback, 0, 60);
    encoder.copyTextureToBuffer(
      { texture: color },
      { buffer: pixelReadback, bytesPerRow: pixelBytesPerRow, rowsPerImage: height },
      { width, height },
    );
    const frameCompletion = frame.submit();
    await Promise.all([
      pixelReadback.mapAsync(GPUMapMode.READ),
      drawReadback.mapAsync(GPUMapMode.READ),
      frameCompletion,
    ]);
    const pixels = new Uint8Array(pixelReadback.getMappedRange().slice(0));
    const commandWords = new Uint32Array(drawReadback.getMappedRange().slice(0));
    pixelReadback.unmap();
    drawReadback.unmap();
    const colors = countColorPixels(pixels, width, height);
    const expectedCommands = [
      [3, 0, 0, 0, 0],
      [3, 1, 3, 0, 0],
      [3, 1, 6, 0, 0],
    ].flat();
    if (commandWords.some((value, index) => value !== expectedCommands[index])) {
      throw new Error(`indirect command mismatch: [${[...commandWords]}]`);
    }
    if (colors.red !== 0 || colors.green === 0 || colors.blue === 0) {
      throw new Error(`filtered render pixels unexpected: ${JSON.stringify(colors)}`);
    }
    const projectedStates = orchestrator.lastProjectionResults.map((item) =>
      item.state === 'projected' ? 'projected' : item.reason,
    );
    resultElement.dataset.state = 'pass';
    resultElement.textContent =
      'PASS: projected AABB bounds → GPU Hi-Z predicate → GPU indirect arguments → indexed indirect raster/readback.\n' +
      `Indirect args (count, instances, firstIndex, baseVertex, firstInstance): ${JSON.stringify(expectedCommands)}\n` +
      `Projection states: ${projectedStates.join(', ')}; pixels red/green/blue: ${colors.red}/${colors.green}/${colors.blue}.\n` +
      `Adapter supports indirect-first-instance: ${adapterSupportsIndirectFirstInstance}; device enabled: ${orchestrator.indirectFirstInstanceFeatureAvailable}; ` +
      'all commands use firstInstance=0, so the no-feature fallback path remains valid.\n' +
      'This is a small synthetic static-cluster fixture; no viewer integration, real-scene proof, or performance claim.';
  } catch (error) {
    resultElement.dataset.state = 'fail';
    resultElement.textContent = 'FAIL: ' + (error instanceof Error ? error.message : String(error));
    throw error;
  } finally {
    orchestrator?.dispose();
    pyramid?.dispose();
    vertexBuffer.destroy();
    indexBuffer.destroy();
    pixelReadback.destroy();
    drawReadback.destroy();
    try { color.destroy(); } catch { /* Ignore cleanup after device loss. */ }
    try { depth.destroy(); } catch { /* Ignore cleanup after device loss. */ }
  }
}

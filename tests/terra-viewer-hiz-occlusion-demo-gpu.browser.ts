import { createViewerHiZStaticFrameChain } from '../src/terra/viewer/geometry/viewer-hiz-static-frame-chain.ts';
import { createViewerHiZPyramid } from '../src/terra/viewer/geometry/viewer-hiz-pyramid.ts';
import { prepareGltfClusterScene } from '../src/terra/gltf/gltf-cluster-scene.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import {
  createViewerHiZOcclusionDemoCamera,
  createViewerHiZOcclusionDemoGlb,
  VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED,
} from './support/terra/fixtures/viewer-hiz-occlusion-demo-fixture.ts';
import { createViewerHiZGltfClusterAdapter } from '../src/terra/viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';

const COLOR_SHADER = [
  'struct DrawParams { clipFromWorld: mat4x4f, model: mat4x4f, color: vec4f, };',
  '@group(0) @binding(0) var<uniform> params: DrawParams;',
  'struct VertexOutput { @builtin(position) position: vec4f, @location(0) color: vec4f, };',
  '@vertex fn vs(@location(0) position: vec3f) -> VertexOutput {',
  '  var output: VertexOutput;',
  '  output.position = params.clipFromWorld * params.model * vec4f(position, 1.0);',
  '  output.color = params.color;',
  '  return output;',
  '}',
  '@fragment fn fs(input: VertexOutput) -> @location(0) vec4f { return input.color; }',
].join('\n');

function upload(device: GPUDevice, buffer: GPUBuffer, source: ArrayBufferView): void {
  const bytes = new Uint8Array(new ArrayBuffer(source.byteLength));
  bytes.set(new Uint8Array(source.buffer as ArrayBuffer, source.byteOffset, source.byteLength));
  device.queue.writeBuffer(buffer, 0, bytes.buffer as ArrayBuffer);
}

function countMaterialPixels(bytes: Uint8Array): { red: number; green: number; blue: number } {
  let red = 0;
  let green = 0;
  let blue = 0;
  for (let offset = 0; offset < bytes.length; offset += 4) {
    const r = bytes[offset]!;
    const g = bytes[offset + 1]!;
    const b = bytes[offset + 2]!;
    if (r > 150 && g < 100 && b < 100) red += 1;
    if (g > 150 && r < 100 && b < 100) green += 1;
    if (b > 150 && r < 100 && g < 100) blue += 1;
  }
  return { red, green, blue };
}

function inspectQuery(
  bounds: { minX: number; minY: number; maxX: number; maxY: number; nearestDepth: number },
  levels: readonly { width: number; height: number }[],
  offsets: readonly number[],
  data: Float32Array,
): unknown {
  const xStart = Math.floor(bounds.minX);
  const yStart = Math.floor(bounds.minY);
  const xEnd = Math.ceil(bounds.maxX);
  const yEnd = Math.ceil(bounds.maxY);
  let mipLevel = Math.max(0, levels.length - 1);
  for (let mip = 0; mip < levels.length; mip += 1) {
    const scale = 2 ** mip;
    const cellWidth = Math.ceil(xEnd / scale) - Math.floor(xStart / scale);
    const cellHeight = Math.ceil(yEnd / scale) - Math.floor(yStart / scale);
    if (cellWidth > 0 && cellHeight > 0 && cellWidth <= 2 && cellHeight <= 2) {
      mipLevel = mip;
      break;
    }
  }
  const scale = 2 ** mipLevel;
  const x0 = Math.floor(xStart / scale);
  const y0 = Math.floor(yStart / scale);
  const x1 = Math.ceil(xEnd / scale);
  const y1 = Math.ceil(yEnd / scale);
  const level = levels[mipLevel]!;
  const cells: Array<{ x: number; y: number; depth: number }> = [];
  for (let y = y0; y < y1; y += 1) {
    for (let x = x0; x < x1; x += 1) {
      cells.push({ x, y, depth: data[(offsets[mipLevel]! / 4) + y * level.width + x]! });
    }
  }
  return {
    mipLevel,
    cellRange: [x0, y0, x1, y1],
    cells,
    maximumDepth: Math.max(...cells.map((cell) => cell.depth)),
    candidateNearestDepth: bounds.nearestDepth,
  };
}

/**
 * Real generated GLB geometry is used for both the current-frame depth pass and
 * the indexed indirect color draws. No synthetic depth texture or screen bounds
 * are injected into this fixture.
 */
export async function runViewerHiZOcclusionDemoGpuFixture(
  device: GPUDevice,
  resultElement: HTMLElement,
): Promise<void> {
  const camera = createViewerHiZOcclusionDemoCamera(512, 288);
  const width = camera.viewportWidth;
  const height = camera.viewportHeight;
  const imported = parseStaticSceneGLB(createViewerHiZOcclusionDemoGlb());
  const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 2 });
  const adapter = createViewerHiZGltfClusterAdapter(prepared);
  const adapted = adapter.updateWorldBounds();
  if (adapted.state !== 'ready' || adapted.failOpenCommandCount !== 0 ||
      adapted.commands.length !== VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED.clusterCommands) {
    throw new Error('the imported demo GLB must produce four finite instance-cluster commands');
  }

  const primitiveGpu = new Map<number, { vertex: GPUBuffer; index: GPUBuffer }>();
  const buffers: GPUBuffer[] = [];
  let colorTexture: GPUTexture | undefined;
  let colorReadback: GPUBuffer | undefined;
  let commandReadback: GPUBuffer | undefined;
  let diagnosticReadback: GPUBuffer | undefined;
  let diagnosticPyramid: Awaited<ReturnType<typeof createViewerHiZPyramid>> | undefined;
  let diagnosticOffsets: number[] = [];
  let colorMapped = false;
  let commandMapped = false;
  let diagnosticMapped = false;
  let chain: Awaited<ReturnType<typeof createViewerHiZStaticFrameChain>> | undefined;
  try {
    for (const primitive of prepared.primitives) {
      const vertex = device.createBuffer({
        label: 'Hi-Z GLB mesh-local positions ' + primitive.sourcePrimitiveIndex,
        size: primitive.primitive.positions.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(vertex);
      upload(device, vertex, primitive.primitive.positions);
      const index = device.createBuffer({
        label: 'Hi-Z GLB packed cluster indices ' + primitive.sourcePrimitiveIndex,
        size: primitive.indices.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      buffers.push(index);
      upload(device, index, primitive.indices);
      primitiveGpu.set(primitive.sourcePrimitiveIndex, { vertex, index });
    }

    colorTexture = device.createTexture({
      label: 'Hi-Z demo GLB indexed-indirect color target',
      size: { width, height },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    colorReadback = device.createBuffer({
      label: 'Hi-Z demo GLB color readback',
      size: width * height * 4,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(colorReadback);
    commandReadback = device.createBuffer({
      label: 'Hi-Z demo GLB indirect command readback',
      size: adapted.commands.length * 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(commandReadback);

    const depthDraws = imported.scene.meshInstances.map((instance, instanceIndex) => {
      const primitive = prepared.primitives.find((entry) => entry.meshIndex === instance.meshIndex);
      if (!primitive) throw new Error('missing prepared primitive for GLB mesh ' + instance.meshIndex);
      const gpu = primitiveGpu.get(primitive.sourcePrimitiveIndex);
      if (!gpu) throw new Error('missing uploaded buffers for GLB mesh ' + instance.meshIndex);
      const material = primitive.material;
      if (!material || material.alphaMode !== 'OPAQUE') {
        throw new Error('demo depth prepass requires the fixture materials to remain OPAQUE');
      }
      return {
        visible: true,
        alphaMode: material.alphaMode,
        doubleSided: material.doubleSided,
        vertexBuffer: gpu.vertex,
        indexBuffer: gpu.index,
        indexFormat: 'uint32' as const,
        indexCount: primitive.indices.length,
        firstIndex: 0,
        baseVertex: 0,
        modelMatrix: prepared.scene.getNode(instance.nodeIndex)!.worldMatrix,
      };
    });

    chain = await createViewerHiZStaticFrameChain(
      device,
      adapted.commands,
      camera.clipFromWorld,
      {
        width,
        height,
        maxDrawCount: imported.scene.meshInstances.length,
        maxClusterCount: adapted.commands.length,
        maxFramesInFlight: 1,
        maxTotalChainBytes: 16 * 1024 * 1024,
        vertexStrideBytes: 12,
        orchestrator: { depthBias: 1e-5, jitterMarginPixels: 1 },
      },
    );

    diagnosticPyramid = await createViewerHiZPyramid(device, width, height, chain.depthTexture.createView());
    let diagnosticBytes = 0;
    for (const level of diagnosticPyramid.levels) {
      diagnosticOffsets.push(diagnosticBytes);
      diagnosticBytes += level.byteLength;
    }
    diagnosticReadback = device.createBuffer({
      label: 'Hi-Z demo actual depth pyramid diagnostic readback',
      size: diagnosticBytes,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    buffers.push(diagnosticReadback);

    const shader = device.createShaderModule({
      label: 'Hi-Z demo GLB material-color raster shader',
      code: COLOR_SHADER,
    });
    const pipeline = device.createRenderPipeline({
      label: 'Hi-Z demo GLB indexed indirect raster pipeline',
      layout: 'auto',
      vertex: {
        module: shader,
        entryPoint: 'vs',
        buffers: [{
          arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list', frontFace: 'ccw', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });

    const commandDraws = [...adapted.commands].sort((a, b) => a.commandIndex - b.commandIndex);
    const drawGroups: GPUBindGroup[] = [];
    for (const command of commandDraws) {
      const cluster = prepared.clusters[command.commandIndex]!;
      const material = cluster.material;
      const gpu = primitiveGpu.get(command.sourcePrimitiveIndex);
      if (!gpu || !material || material.alphaMode !== 'OPAQUE') {
        throw new Error('command material or primitive buffers are missing/unsupported');
      }
      const node = prepared.scene.getNode(command.nodeIndex);
      if (!node) throw new Error('command references a missing imported node');
      const params = new Float32Array(36);
      params.set(camera.clipFromWorld, 0);
      params.set(node.worldMatrix, 16);
      params.set(material.baseColorFactor, 32);
      const uniform = device.createBuffer({
        label: 'Hi-Z GLB material/model uniforms command ' + command.commandIndex,
        size: params.byteLength,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      buffers.push(uniform);
      upload(device, uniform, params);
      drawGroups.push(device.createBindGroup({
        label: 'Hi-Z GLB material/model bind group command ' + command.commandIndex,
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: uniform } }],
      }));
    }

    const encoder = device.createCommandEncoder({ label: 'GLB current depth → Hi-Z → indirect color frame' });
    const frame = chain.encode(encoder, camera.clipFromWorld, depthDraws);
    // Diagnostic pyramid reads the same just-rendered depth texture after the production chain.
    diagnosticPyramid.encode(encoder);
    const colorPass = encoder.beginRenderPass({
      label: 'GLB material-colored indexed indirect draws',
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
    colorPass.setPipeline(pipeline);
    for (const command of commandDraws) {
      const gpu = primitiveGpu.get(command.sourcePrimitiveIndex)!;
      colorPass.setBindGroup(0, drawGroups[command.commandIndex]!);
      colorPass.setVertexBuffer(0, gpu.vertex);
      colorPass.setIndexBuffer(gpu.index, 'uint32');
      colorPass.drawIndexedIndirect(frame.commandsBuffer, command.commandIndex * 20);
    }
    colorPass.end();

    encoder.copyBufferToBuffer(frame.commandsBuffer, 0, commandReadback, 0, commandDraws.length * 20);
    encoder.copyTextureToBuffer(
      { texture: colorTexture },
      { buffer: colorReadback, bytesPerRow: width * 4, rowsPerImage: height },
      { width, height },
    );
    for (let levelIndex = 0; levelIndex < diagnosticPyramid.levels.length; levelIndex += 1) {
      const level = diagnosticPyramid.levels[levelIndex]!;
      encoder.copyBufferToBuffer(level.buffer, 0, diagnosticReadback, diagnosticOffsets[levelIndex]!, level.byteLength);
    }
    await frame.submit();
    await Promise.all([
      colorReadback.mapAsync(GPUMapMode.READ).then(() => { colorMapped = true; }),
      commandReadback.mapAsync(GPUMapMode.READ).then(() => { commandMapped = true; }),
      diagnosticReadback.mapAsync(GPUMapMode.READ).then(() => { diagnosticMapped = true; }),
    ]);

    const pixels = new Uint8Array(colorReadback.getMappedRange().slice(0));
    const commandWords = new Uint32Array(commandReadback.getMappedRange().slice(0));
    const pyramidWords = new Float32Array(diagnosticReadback.getMappedRange().slice(0));
    colorReadback.unmap();
    colorMapped = false;
    commandReadback.unmap();
    commandMapped = false;
    diagnosticReadback.unmap();
    diagnosticMapped = false;

    const colors = countMaterialPixels(pixels);
    const actualCounts: Array<{ node: string; instanceCount: number; indexCount: number }> = [];
    const commandProblems: string[] = [];
    for (let index = 0; index < commandDraws.length; index += 1) {
      const command = commandDraws[index]!;
      const cluster = prepared.clusters[command.commandIndex]!;
      const offset = command.commandIndex * 5;
      const indexCount = commandWords[offset]!;
      const instanceCount = commandWords[offset + 1]!;
      const firstIndex = commandWords[offset + 2]!;
      const baseVertex = new Int32Array(commandWords.buffer, commandWords.byteOffset + (offset + 3) * 4, 1)[0]!;
      const firstInstance = commandWords[offset + 4]!;
      if (indexCount !== command.draw.indexCount ||
          instanceCount !== (cluster.node.name === 'Occluded target · green' ? 0 : 1) ||
          firstIndex !== command.draw.firstIndex || baseVertex !== (command.draw.baseVertex ?? 0) ||
          firstInstance !== 0) {
        commandProblems.push(cluster.node.name + ': ' +
          JSON.stringify({ indexCount, instanceCount, firstIndex, baseVertex, firstInstance }));
      }
      actualCounts.push({ node: cluster.node.name, instanceCount, indexCount });
    }
    const hiddenCommandIndex = commandDraws.findIndex((command) =>
      prepared.clusters[command.commandIndex]!.node.name === 'Occluded target · green');
    const hiddenProjection = frame.projectionResults[hiddenCommandIndex];
    const depthQuery = hiddenProjection?.state === 'projected'
      ? inspectQuery(hiddenProjection.bounds, diagnosticPyramid.levels, diagnosticOffsets, pyramidWords)
      : { projection: hiddenProjection };
    if (commandProblems.length || colors.red < 20 || colors.green !== 0 || colors.blue < 20) {
      throw new Error('GLB Hi-Z diagnostic mismatch: ' + JSON.stringify({
        commandProblems,
        actualCounts,
        pixels: colors,
        hiddenProjection,
        depthQuery,
        camera: { eye: camera.eye, width, height },
      }));
    }
    const expectedNames = [
      'Occluder · red',
      'Occluded target · green',
      'Left visible target · blue',
      'Right visible target · blue',
    ];
    if (actualCounts.some((entry, index) => entry.node !== expectedNames[index])) {
      throw new Error('indirect command order no longer matches fixed demo GLB node order: ' +
        JSON.stringify(actualCounts));
    }
    const visibleCount = actualCounts.filter((entry) => entry.instanceCount === 1).length;
    const occludedCount = actualCounts.filter((entry) => entry.instanceCount === 0).length;
    if (visibleCount !== VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED.visibleCommands ||
        occludedCount !== VIEWER_HIZ_OCCLUSION_DEMO_EXPECTED.occludedCommands) {
      throw new Error('expected 3 visible / 1 occluded commands');
    }

    resultElement.dataset.state = 'pass';
    resultElement.textContent = [
      'PASS: imported demo GLB geometry → current-frame opaque depth prepass → Hi-Z pyramid → GPU occlusion predicate → indirect args → indexed raster/readback.',
      'Visible/occluded commands: ' + visibleCount + '/' + occludedCount + ' (expected 3/1).',
      'Per-node indirect counts: ' + JSON.stringify(actualCounts),
      'Raster material pixels red/green/blue: ' + colors.red + '/' + colors.green + '/' + colors.blue + '.',
      'Preset camera: eye=' + JSON.stringify(camera.eye) + ', viewport=' + width + '×' + height + ', FOV=50°.',
      'This fixture uses actual geometry from the self-authored GLB for both depth and color passes; it does not inject a synthetic depth image. The color shader only displays baseColorFactor.',
      'Limits: generated static opaque triangles, one fixed camera and current frame, no viewer integration, materials beyond baseColorFactor, mask/blend, deformation, arbitrary GLBs, or performance claim.',
    ].join('\n');
  } finally {
    if (colorMapped) colorReadback?.unmap();
    if (commandMapped) commandReadback?.unmap();
    if (diagnosticMapped) diagnosticReadback?.unmap();
    try {
      await chain?.dispose();
    } finally {
      diagnosticPyramid?.dispose();
      for (const buffer of buffers) {
        try { buffer.destroy(); } catch { /* Allow cleanup after device loss. */ }
      }
      try { colorTexture?.destroy(); } catch { /* Allow cleanup after device loss. */ }
    }
  }
}

import { createClusterCullGpuResources, type FrustumPlane } from '../../../src/terra/geometry/cluster-cull-gpu.ts';
import { prepareGltfClusterScene } from '../../../src/terra/gltf/gltf-cluster-scene.ts';
import { parseAnimatedSceneGLB } from '../../../src/terra/gltf/gltf-static-scene.ts';

const result = document.querySelector<HTMLPreElement>('#result');
if (!result) throw new Error('Missing #result');

function show(message: string, ok: boolean): void {
  result!.className = ok ? 'pass' : 'fail';
  result!.textContent = message;
}

function makeAnimatedTwoInstanceGlb(): Uint8Array {
  const binaryParts: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let binaryLength = 0;

  const append = (bytes: Uint8Array, componentType: number, count: number, type: string,
    bounds?: { min: number[]; max: number[] }): number => {
    const alignedOffset = (binaryLength + 3) & ~3;
    if (alignedOffset !== binaryLength) binaryParts.push(new Uint8Array(alignedOffset - binaryLength));
    binaryLength = alignedOffset;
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
      ...(bounds === undefined ? {} : { min: bounds.min, max: bounds.max }),
    });
    return accessor;
  };

  const floats = (values: number[], type: 'SCALAR' | 'VEC3', bounds?: { min: number[]; max: number[] }): number => {
    const bytes = new Uint8Array(values.length * 4);
    const view = new DataView(bytes.buffer);
    values.forEach((value, index) => view.setFloat32(index * 4, value, true));
    return append(bytes, 5126, values.length / (type === 'SCALAR' ? 1 : 3), type, bounds);
  };
  const positions = floats(
    [-0.15, -0.15, 0.5, 0.15, -0.15, 0.5, 0, 0.15, 0.5],
    'VEC3',
    { min: [-0.15, -0.15, 0.5], max: [0.15, 0.15, 0.5] },
  );
  const times = floats([0, 0.5, 1], 'SCALAR', { min: [0], max: [1] });
  const translations = floats([0.25, 0, 0, 0.84, 0, 0, 0.25, 0, 0], 'VEC3');
  const indexBytes = new Uint8Array(6);
  const indexView = new DataView(indexBytes.buffer);
  indexView.setUint16(0, 0, true);
  indexView.setUint16(2, 1, true);
  indexView.setUint16(4, 2, true);
  const indices = append(indexBytes, 5123, 3, 'SCALAR', { min: [0], max: [2] });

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
    meshes: [{ name: 'one shared triangle', primitives: [{ attributes: { POSITION: positions }, indices }] }],
    nodes: [
      { name: 'stationary instance', mesh: 0, translation: [-0.25, 0, 0] },
      { name: 'animated instance', mesh: 0, translation: [0.25, 0, 0] },
    ],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
    animations: [{
      samplers: [{ input: times, output: translations, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 1, path: 'translation' } }],
    }],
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

// The culling volume [-0.6, 0.6] is narrower than the clip-space raster
// viewport [-1, 1]. At t=0.5 the moving triangle stays in the viewport but
// lies wholly beyond the right culling plane, making direct draw a valid control.
const planes: readonly FrustumPlane[] = [
  [1, 0, 0, 0.6],
  [-1, 0, 0, 0.6],
  [0, 1, 0, 0.6],
  [0, -1, 0, 0.6],
  [0, 0, 1, 0],
  [0, 0, -1, 1],
];

const width = 64;
const height = 64;
const bytesPerRow = width * 4;

function countColors(pixels: Uint8Array): { red: number; blue: number } {
  let red = 0;
  let blue = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixel = y * bytesPerRow + x * 4;
      if (pixels[pixel]! > 180 && pixels[pixel + 2]! < 80) red += 1;
      if (pixels[pixel + 2]! > 180 && pixels[pixel]! < 80) blue += 1;
    }
  }
  return { red, blue };
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable in this browser context');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter found');
  const device = await adapter.requestDevice();
  let culling: Awaited<ReturnType<typeof createClusterCullGpuResources>> | undefined;
  const ownedBuffers: GPUBuffer[] = [];
  const ownedTextures: GPUTexture[] = [];
  let validationOpen = false;
  try {
    const imported = parseAnimatedSceneGLB(makeAnimatedTwoInstanceGlb());
    if (imported.animations.length !== 1 || imported.scene.meshInstances.length !== 2) {
      throw new Error('Fixture GLB did not import the expected animation and two mesh instances');
    }
    const prepared = prepareGltfClusterScene(imported, { maxTrianglesPerCluster: 1 });
    if (prepared.clusters.length !== 2 || prepared.primitives.length !== 1 ||
        prepared.clusters.some((cluster) => cluster.firstIndex !== 0 || cluster.indexCount !== 3)) {
      throw new Error('Prepared cluster draw ranges do not match the imported single-triangle instances');
    }
    const clip = imported.animations[0]!;
    const node0 = imported.scene.getNode(0)!;
    const node1 = imported.scene.getNode(1)!;
    const primitive = imported.primitives[0]!;
    const preparedPrimitive = prepared.primitives[0]!;
    if (primitive.positions.length !== 9 || preparedPrimitive.indices.length !== 3) {
      throw new Error('Expected a single imported triangle for GPU raster validation');
    }

    culling = await createClusterCullGpuResources(device, prepared.cullInputs, planes);
    const vertexBuffer = device.createBuffer({
      label: 'imported glTF triangle positions',
      size: primitive.positions.byteLength,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    const indexBuffer = device.createBuffer({
      label: 'clustered imported glTF triangle indices',
      size: preparedPrimitive.indices.byteLength,
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    const uniformBuffer = device.createBuffer({
      label: 'per-instance world matrices and draw colors',
      size: 2 * 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    ownedBuffers.push(vertexBuffer, indexBuffer, uniformBuffer);
    device.queue.writeBuffer(vertexBuffer, 0, new Float32Array(primitive.positions));
    device.queue.writeBuffer(indexBuffer, 0, new Uint32Array(preparedPrimitive.indices));

    const shader = device.createShaderModule({
      label: 'imported mesh world-transform draw shader',
      code: `
        struct DrawParameters {
          world: mat4x4<f32>,
          color: vec4<f32>,
        };
        struct VertexOutput {
          @builtin(position) position: vec4<f32>,
          @location(0) color: vec4<f32>,
        };
        @group(0) @binding(0) var<uniform> draw: DrawParameters;
        @vertex
        fn vertexMain(@location(0) position: vec3<f32>) -> VertexOutput {
          var output: VertexOutput;
          output.position = draw.world * vec4<f32>(position, 1.0);
          output.color = draw.color;
          return output;
        }
        @fragment
        fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
          return input.color;
        }
      `,
    });
    const bindGroupLayout = device.createBindGroupLayout({
      label: 'dynamic per-instance transform bindings',
      entries: [{
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 80 },
      }],
    });
    const renderPipeline = device.createRenderPipeline({
      label: 'GLB cluster indirect render pipeline',
      layout: device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] }),
      vertex: {
        module: shader,
        entryPoint: 'vertexMain',
        buffers: [{
          arrayStride: 12,
          attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
        }],
      },
      fragment: { module: shader, entryPoint: 'fragmentMain', targets: [{ format: 'rgba8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const drawBindings = device.createBindGroup({
      label: 'world matrices indexed by imported scene instance',
      layout: bindGroupLayout,
      entries: [{ binding: 0, resource: { buffer: uniformBuffer, offset: 0, size: 80 } }],
    });
    const target = device.createTexture({
      label: 'culled imported scene offscreen output',
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    const controlTarget = device.createTexture({
      label: 'unculled imported scene positive control',
      size: [width, height, 1],
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    ownedTextures.push(target, controlTarget);
    const commandReadback = device.createBuffer({
      label: 'imported scene indirect command readback',
      size: culling.clusterCount * 20,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const pixelReadback = device.createBuffer({
      label: 'culled imported scene pixel readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const controlPixelReadback = device.createBuffer({
      label: 'unculled control pixel readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    ownedBuffers.push(commandReadback, pixelReadback, controlPixelReadback);

    const frames: Array<{
      time: number;
      commands: number[][];
      colors: { red: number; blue: number };
      controlColors?: { red: number; blue: number };
    }> = [];

    const runFrame = async (time: number, includeControl = false): Promise<void> => {
      clip.update(time);
      prepared.updateWorldBounds();
      culling!.updateClusters(prepared.cullInputs);

      const uniformData = new Float32Array(2 * 256 / Float32Array.BYTES_PER_ELEMENT);
      for (let instanceIndex = 0; instanceIndex < 2; instanceIndex += 1) {
        const matrix = prepared.clusters[instanceIndex]!.node.worldMatrix;
        const base = instanceIndex * (256 / Float32Array.BYTES_PER_ELEMENT);
        for (let component = 0; component < 16; component += 1) uniformData[base + component] = matrix[component]!;
        const colorOffset = base + 16;
        if (instanceIndex === 0) {
          uniformData.set([1, 0.06, 0.02, 1], colorOffset);
        } else {
          uniformData.set([0.02, 0.08, 1, 1], colorOffset);
        }
      }
      device.queue.writeBuffer(uniformBuffer, 0, uniformData);

      device.pushErrorScope('validation');
      validationOpen = true;
      try {
        const encoder = device.createCommandEncoder({ label: 'updated GLB cull and indexed indirect draw' });
        culling!.encode(encoder);
        const renderPass = encoder.beginRenderPass({
          label: 'draw both imported instance commands after culling',
          colorAttachments: [{
            view: target.createView(),
            clearValue: { r: 0, g: 0, b: 0, a: 1 },
            loadOp: 'clear',
            storeOp: 'store',
          }],
        });
        renderPass.setPipeline(renderPipeline);
        renderPass.setVertexBuffer(0, vertexBuffer);
        renderPass.setIndexBuffer(indexBuffer, 'uint32');
        for (let commandIndex = 0; commandIndex < prepared.clusters.length; commandIndex += 1) {
          renderPass.setBindGroup(0, drawBindings, [commandIndex * 256]);
          renderPass.drawIndexedIndirect(culling!.indirectBuffer, commandIndex * 20);
        }
        renderPass.end();

        if (includeControl) {
          const controlPass = encoder.beginRenderPass({
            label: 'direct draw positive control using the same imported meshes and transforms',
            colorAttachments: [{
              view: controlTarget.createView(),
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
              loadOp: 'clear',
              storeOp: 'store',
            }],
          });
          controlPass.setPipeline(renderPipeline);
          controlPass.setVertexBuffer(0, vertexBuffer);
          controlPass.setIndexBuffer(indexBuffer, 'uint32');
          for (let instanceIndex = 0; instanceIndex < prepared.clusters.length; instanceIndex += 1) {
            const cluster = prepared.clusters[instanceIndex]!;
            controlPass.setBindGroup(0, drawBindings, [instanceIndex * 256]);
            controlPass.drawIndexed(cluster.indexCount, 1, cluster.firstIndex, 0, 0);
          }
          controlPass.end();
        }

        encoder.copyBufferToBuffer(
          culling!.indirectBuffer, 0, commandReadback, 0, culling!.clusterCount * 20,
        );
        encoder.copyTextureToBuffer(
          { texture: target },
          { buffer: pixelReadback, bytesPerRow, rowsPerImage: height },
          [width, height, 1],
        );
        if (includeControl) {
          encoder.copyTextureToBuffer(
            { texture: controlTarget },
            { buffer: controlPixelReadback, bytesPerRow, rowsPerImage: height },
            [width, height, 1],
          );
        }

        device.queue.submit([encoder.finish()]);
        await device.queue.onSubmittedWorkDone();
        const validation = await device.popErrorScope();
        validationOpen = false;
        if (validation) throw new Error(`WebGPU validation failed: ${validation.message}`);

        await Promise.all([
          commandReadback.mapAsync(GPUMapMode.READ),
          pixelReadback.mapAsync(GPUMapMode.READ),
          ...(includeControl ? [controlPixelReadback.mapAsync(GPUMapMode.READ)] : []),
        ]);
        const commandWords = Array.from(new Uint32Array(commandReadback.getMappedRange().slice(0)));
        const imageColors = countColors(new Uint8Array(pixelReadback.getMappedRange()));
        const commands = Array.from({ length: culling!.clusterCount }, (_, index) =>
          commandWords.slice(index * 5, index * 5 + 5));
        let controlColors: { red: number; blue: number } | undefined;
        if (includeControl) {
          controlColors = countColors(new Uint8Array(controlPixelReadback.getMappedRange()));
          controlPixelReadback.unmap();
        }
        commandReadback.unmap();
        pixelReadback.unmap();
        frames.push({ time, commands, colors: imageColors, ...(controlColors === undefined ? {} : { controlColors }) });
      } catch (error) {
        if (validationOpen) {
          await device.popErrorScope();
          validationOpen = false;
        }
        throw error;
      }
    };

    await runFrame(0);
    await runFrame(0.5, true);
    await runFrame(1);

    const frame0 = frames[0]!;
    const frameMid = frames[1]!;
    const frame1 = frames[2]!;
    const validCommand = (command: number[], firstIndex: number, visible: number) =>
      command.length === 5 && command[0] === 3 && command[1] === visible &&
      command[2] === firstIndex && command[3] === 0 && command[4] === 0;
    const framesPass =
      validCommand(frame0.commands[0]!, 0, 1) && validCommand(frame0.commands[1]!, 0, 1) &&
      validCommand(frameMid.commands[0]!, 0, 1) && validCommand(frameMid.commands[1]!, 0, 0) &&
      validCommand(frame1.commands[0]!, 0, 1) && validCommand(frame1.commands[1]!, 0, 1);
    const renderPass =
      frame0.colors.red > 0 && frame0.colors.blue > 0 &&
      frameMid.colors.red > 0 && frameMid.colors.blue === 0 &&
      frameMid.controlColors?.red! > 0 && frameMid.controlColors?.blue! > 0 &&
      frame1.colors.red > 0 && frame1.colors.blue > 0;
    const mappingPass = prepared.clusters[0]!.node === node0 && prepared.clusters[1]!.node === node1;
    if (!framesPass || !renderPass || !mappingPass) {
      throw new Error(
        'GPU render/readback mismatch: ' + JSON.stringify({
          frames,
          mapping: prepared.clusters.map((cluster) => ({
            commandIndex: cluster.commandIndex,
            nodeIndex: cluster.nodeIndex,
            meshIndex: cluster.meshIndex,
            firstIndex: cluster.firstIndex,
            indexCount: cluster.indexCount,
          })),
          cullingVolumeIsNarrowerThanViewport: true,
        }),
      );
    }

    show(
      'PASS — GLB import → scene clusters → world bounds → GPU cull → both drawIndexedIndirect calls → pixels/readback\n' +
      'Per-command mapping: ' + prepared.clusters.map((cluster) =>
        `slot ${cluster.commandIndex} → glTF node ${cluster.nodeIndex}, firstIndex=${cluster.firstIndex}, indexCount=${cluster.indexCount}`).join('\n') + '\n' +
      frames.map((frame) =>
        `t=${frame.time}: commands=${JSON.stringify(frame.commands)}, pixels(red stationary / blue animated)=${JSON.stringify(frame.colors)}` +
        (frame.controlColors === undefined ? '' : `, direct-draw control=${JSON.stringify(frame.controlColors)}`),
      ).join('\n'),
      true,
    );
  } finally {
    if (validationOpen) await device.popErrorScope();
    culling?.destroy();
    for (const buffer of ownedBuffers) buffer.destroy();
    for (const texture of ownedTextures) texture.destroy();
    device.destroy();
  }
}

void run().catch((error: unknown) => {
  show(error instanceof Error ? `FAIL — ${error.stack ?? error.message}` : `FAIL — ${String(error)}`, false);
});

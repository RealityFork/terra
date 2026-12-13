import {
  createClusterCullGpuResources,
  type ClusterCullInput,
  type FrustumPlane,
} from '../../../src/terra/geometry/cluster-cull-gpu.ts';

const output = document.querySelector<HTMLPreElement>('#result');
if (!output) throw new Error('Missing #result element');

function report(message: string, success: boolean): void {
  output!.className = success ? 'ok' : 'fail';
  output!.textContent = message;
}

async function run(): Promise<void> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable; open this page in a WebGPU-capable secure context');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();

  // A deliberately narrow valid frustum: x in [0, 1], y/z in [0, 1].
  const planes: readonly FrustumPlane[] = [
    [1, 0, 0, 0],
    [-1, 0, 0, 1],
    [0, 1, 0, 1],
    [0, -1, 0, 1],
    [0, 0, 1, 0],
    [0, 0, -1, 1],
  ];
  const clusters: readonly ClusterCullInput[] = [
    // Both non-degenerate spheres enclose their raster-visible triangles. The
    // second is wholly left of x >= 0; the third is an exact tangent case.
    { center: [0.33, -0.1, 0.5], radius: 0.61, firstIndex: 0, indexCount: 3 },
    { center: [-0.65, -0.1, 0.5], radius: 0.61, firstIndex: 3, indexCount: 3 },
  ];
  const culling = await createClusterCullGpuResources(device, clusters, planes);
  const vertexBuffer = device.createBuffer({
    label: 'raster-visible triangles and tangent cluster',
    size: 12 * Float32Array.BYTES_PER_ELEMENT,
    usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
  });
  const vertices = new Float32Array([
    0.08, -0.65, 0.58, -0.65, 0.33, 0.45,
    -0.9, -0.65, -0.4, -0.65, -0.65, 0.45,
  ]);
  device.queue.writeBuffer(vertexBuffer, 0, vertices);
  const indexBuffer = device.createBuffer({
    label: 'cluster index data',
    size: 6 * Uint16Array.BYTES_PER_ELEMENT,
    usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(indexBuffer, 0, new Uint16Array([0, 1, 2, 3, 4, 5]));

  const shader = device.createShaderModule({
    label: 'offscreen indirect draw test shader',
    code: `
      struct VertexOutput {
        @builtin(position) position: vec4<f32>,
        @location(0) color: vec3<f32>,
      };
      @vertex
      fn vertexMain(
        @location(0) position: vec2<f32>,
        @builtin(vertex_index) vertexIndex: u32,
      ) -> VertexOutput {
        var output: VertexOutput;
        output.position = vec4<f32>(position, 0.5, 1.0);
        if (vertexIndex < 3u) {
          output.color = vec3<f32>(1.0, 0.05, 0.02);
        } else {
          output.color = vec3<f32>(0.02, 0.05, 1.0);
        }
        return output;
      }
      @fragment
      fn fragmentMain(input: VertexOutput) -> @location(0) vec4<f32> {
        return vec4<f32>(input.color, 1.0);
      }
    `,
  });
  const pipeline = device.createRenderPipeline({
    label: 'offscreen indirect draw pipeline',
    layout: 'auto',
    vertex: {
      module: shader,
      entryPoint: 'vertexMain',
      buffers: [{
        arrayStride: 8,
        attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }],
      }],
    },
    fragment: {
      module: shader,
      entryPoint: 'fragmentMain',
      targets: [{ format: 'rgba8unorm' }],
    },
    primitive: { topology: 'triangle-list' },
  });

  const width = 32;
  const height = 32;
  const texture = device.createTexture({
    label: 'cluster indirect draw offscreen result',
    size: [width, height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const controlTexture = device.createTexture({
    label: 'unculled control draw result',
    size: [width, height, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });
  const commandReadback = device.createBuffer({
    label: 'indirect command readback',
    size: 2 * 20,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const motionReadback = device.createBuffer({
    label: 'updated sphere command readback',
    size: 2 * 20,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const bytesPerRow = 256;
  const pixelReadback = device.createBuffer({
    label: 'culled offscreen pixel readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const controlPixelReadback = device.createBuffer({
    label: 'unculled control pixel readback',
    size: bytesPerRow * height,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  device.pushErrorScope('validation');
  const encoder = device.createCommandEncoder({ label: 'culling and indirect draw test' });
  culling.encode(encoder);
  const pass = encoder.beginRenderPass({
    label: 'offscreen indexed indirect render',
    colorAttachments: [{
      view: texture.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
  });
  pass.setPipeline(pipeline);
  pass.setVertexBuffer(0, vertexBuffer);
  pass.setIndexBuffer(indexBuffer, 'uint16');
  pass.drawIndexedIndirect(culling.indirectBuffer, 0);
  pass.drawIndexedIndirect(culling.indirectBuffer, 20);
  pass.end();

  const controlPass = encoder.beginRenderPass({
    label: 'unculled direct-draw positive control',
    colorAttachments: [{
      view: controlTexture.createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 1 },
      loadOp: 'clear',
      storeOp: 'store',
    }],
  });
  controlPass.setPipeline(pipeline);
  controlPass.setVertexBuffer(0, vertexBuffer);
  controlPass.setIndexBuffer(indexBuffer, 'uint16');
  controlPass.drawIndexed(6, 1, 0, 0, 0);
  controlPass.end();

  encoder.copyBufferToBuffer(culling.indirectBuffer, 0, commandReadback, 0, 40);
  encoder.copyTextureToBuffer(
    { texture },
    { buffer: pixelReadback, bytesPerRow, rowsPerImage: height },
    [width, height, 1],
  );
  encoder.copyTextureToBuffer(
    { texture: controlTexture },
    { buffer: controlPixelReadback, bytesPerRow, rowsPerImage: height },
    [width, height, 1],
  );
  device.queue.submit([encoder.finish()]);
  await device.queue.onSubmittedWorkDone();
  const validationError = await device.popErrorScope();
  if (validationError) throw new Error(`WebGPU validation error: ${validationError.message}`);

  await Promise.all([
    commandReadback.mapAsync(GPUMapMode.READ),
    pixelReadback.mapAsync(GPUMapMode.READ),
    controlPixelReadback.mapAsync(GPUMapMode.READ),
  ]);
  const words = Array.from(new Uint32Array(commandReadback.getMappedRange().slice(0)));
  const pixels = new Uint8Array(pixelReadback.getMappedRange());
  const controlPixels = new Uint8Array(controlPixelReadback.getMappedRange());
  const countTriangleColors = (image: Uint8Array) => {
    let red = 0;
    let blue = 0;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const pixel = y * bytesPerRow + x * 4;
        if (image[pixel]! > 200 && image[pixel + 2]! < 80) red += 1;
        if (image[pixel + 2]! > 200 && image[pixel]! < 80) blue += 1;
      }
    }
    return { red, blue };
  };
  const culledImageColors = countTriangleColors(pixels);
  const controlImageColors = countTriangleColors(controlPixels);

  const visibleCommand = words.slice(0, 5);
  const culledCommand = words.slice(5, 10);
  const commandPass = visibleCommand[0] === 3 && visibleCommand[1] === 1 &&
    visibleCommand[2] === 0 && visibleCommand[3] === 0 && visibleCommand[4] === 0 &&
    culledCommand[0] === 3 && culledCommand[1] === 0 &&
    culledCommand[2] === 3 && culledCommand[3] === 0 && culledCommand[4] === 0;
  const pixelPass = culledImageColors.red > 0 && culledImageColors.blue === 0 &&
    controlImageColors.red > 0 && controlImageColors.blue > 0;
  commandReadback.unmap();
  pixelReadback.unmap();
  controlPixelReadback.unmap();

  const dispatchAfterInputUpdate = async (nextClusters: readonly ClusterCullInput[]): Promise<number[]> => {
    device.pushErrorScope('validation');
    let scopeOpen = true;
    try {
      culling.updateClusters(nextClusters);
      const updateEncoder = device.createCommandEncoder({ label: 'updated cluster sphere cull' });
      culling.encode(updateEncoder);
      updateEncoder.copyBufferToBuffer(culling.indirectBuffer, 0, motionReadback, 0, 40);
      device.queue.submit([updateEncoder.finish()]);
      await device.queue.onSubmittedWorkDone();
      const error = await device.popErrorScope();
      scopeOpen = false;
      if (error) throw new Error(`Updated cull validation error: ${error.message}`);
      await motionReadback.mapAsync(GPUMapMode.READ);
      const result = Array.from(new Uint32Array(motionReadback.getMappedRange().slice(0)));
      motionReadback.unmap();
      return result;
    } catch (error) {
      if (scopeOpen) await device.popErrorScope();
      throw error;
    }
  };
  const outsideClusters: readonly ClusterCullInput[] = [
    { ...clusters[0]!, center: [-2, -0.1, 0.5] },
    clusters[1]!,
  ];
  const outsideWords = await dispatchAfterInputUpdate(outsideClusters);
  const returnedWords = await dispatchAfterInputUpdate(clusters);
  const outsideCommand = outsideWords.slice(0, 5);
  const returnedCommand = returnedWords.slice(0, 5);
  const updatePass = outsideCommand[0] === 3 && outsideCommand[1] === 0 &&
    outsideCommand[2] === 0 && outsideCommand[3] === 0 && outsideCommand[4] === 0 &&
    returnedCommand[0] === 3 && returnedCommand[1] === 1 &&
    returnedCommand[2] === 0 && returnedCommand[3] === 0 && returnedCommand[4] === 0;

  culling.destroy();
  vertexBuffer.destroy();
  indexBuffer.destroy();
  texture.destroy();
  controlTexture.destroy();
  commandReadback.destroy();
  motionReadback.destroy();
  pixelReadback.destroy();
  controlPixelReadback.destroy();
  device.destroy();

  if (!commandPass || !pixelPass || !updatePass) {
    throw new Error(`Readback mismatch: commands=${JSON.stringify(words)}, updateOutside=${JSON.stringify(outsideCommand)}, updateReturned=${JSON.stringify(returnedCommand)}, culledImageColors=${JSON.stringify(culledImageColors)}, controlImageColors=${JSON.stringify(controlImageColors)}`);
  }
  report(
    `PASS — compute + drawIndexedIndirect verified.\nVisible command: ${visibleCommand.join(', ')}\nCulled command: ${culledCommand.join(', ')}\nUpdated sphere outside: ${outsideCommand.join(', ')}\nSame sphere returned: ${returnedCommand.join(', ')}\nCulled render pixels (red visible / blue culled): ${culledImageColors.red} / ${culledImageColors.blue}\nUnculled control pixels (red / blue): ${controlImageColors.red} / ${controlImageColors.blue}`,
    true,
  );
}

void run().catch((error: unknown) => {
  report(error instanceof Error ? `FAIL — ${error.stack ?? error.message}` : `FAIL — ${String(error)}`, false);
});

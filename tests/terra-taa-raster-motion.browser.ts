import {
  packTerraTaaRasterMotionMatrices,
  rasterizeTerraTaaMotionReference,
  TERRA_TAA_RASTER_MOTION_UNPACK_WGSL,
  TERRA_TAA_RASTER_MOTION_WGSL,
  validateTerraTaaRasterMotionGpuLimits,
  type TerraTaaRasterMotionInput,
} from '../src/terra/postprocess/taa-raster-motion.ts';
import { TERRA_TAA_MOTION_INVALID_SENTINEL } from '../src/terra/postprocess/taa-motion-vectors.ts';

type Result = { status: 'pass' | 'fail' | 'skip'; details: string };
const result = document.querySelector<HTMLElement>('#result');
function report(value: Result): void {
  if (!result) return;
  result.dataset.status = value.status;
  result.textContent = value.status.toUpperCase() + ': ' + value.details;
}
function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}
function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}
function perspectiveLike(): Float32Array {
  return new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 1,
    0, 0, -0.1, 0,
  ]);
}
function translatedX(value: number): Float32Array {
  const matrix = identity();
  matrix[12] = value;
  return matrix;
}
function scene(): TerraTaaRasterMotionInput {
  return {
    width: 8,
    height: 8,
    positions: new Float32Array([
      -1, -1, 2,  1, -1, 2,  0, 1, 2,
      -0.5, -0.5, 1,  0.5, -0.5, 1,  0, 0.5, 1,
      -1.1, -0.5, 1, -1.1, -1, 2, -3, 1.6, 4,
    ]),
    indices: new Uint16Array([0, 1, 2, 3, 4, 5, 6, 7, 8]),
    currentModel: translatedX(0.2),
    previousModel: identity(),
    currentViewProjection: perspectiveLike(),
    previousViewProjection: perspectiveLike(),
  };
}
async function scoped<T>(device: GPUDevice, action: () => Promise<T> | T): Promise<T> {
  let opened = 0;
  let value: T | undefined;
  let operationError: unknown;
  try {
    device.pushErrorScope('validation'); opened++;
    device.pushErrorScope('out-of-memory'); opened++;
    value = await action();
  } catch (error) {
    operationError = error;
  }
  const pops: Promise<GPUError | null>[] = [];
  while (opened > 0) {
    opened--;
    try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); }
  }
  const scopeErrors: unknown[] = [];
  for (const settled of await Promise.allSettled(pops)) {
    if (settled.status === 'rejected') scopeErrors.push(settled.reason);
    else if (settled.value) scopeErrors.push(settled.value);
  }
  if (operationError !== undefined || scopeErrors.length > 0) {
    const causes = [...(operationError === undefined ? [] : [operationError]), ...scopeErrors];
    throw new Error(causes.map(error => error instanceof Error ? error.message : String(error)).join('; '), {
      cause: causes[0],
    });
  }
  return value as T;
}

async function run(): Promise<void> {
  if (!navigator.gpu) {
    report({ status: 'skip', details: 'WebGPU is unavailable.' });
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report({ status: 'skip', details: 'No WebGPU adapter was returned.' });
    return;
  }
  const device = await adapter.requestDevice();
  let vertexBuffer: GPUBuffer | undefined;
  let indexBuffer: GPUBuffer | undefined;
  let matrixBuffer: GPUBuffer | undefined;
  let motionTexture: GPUTexture | undefined;
  let depthTexture: GPUTexture | undefined;
  let outputBuffer: GPUBuffer | undefined;
  let unpackParams: GPUBuffer | undefined;
  let readback: GPUBuffer | undefined;

  try {
    const input = scene();
    const cpu = rasterizeTerraTaaMotionReference(input);
    const pixels = input.width * input.height;
    const motionBytes = pixels * 8;
    const indexData = new Uint32Array(input.indices);
    validateTerraTaaRasterMotionGpuLimits(input, {
      maxBufferSize: device.limits.maxBufferSize,
      maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
      maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
      maxTextureDimension2D: device.limits.maxTextureDimension2D,
      maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
      maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
      maxColorAttachmentBytesPerSample: device.limits.maxColorAttachmentBytesPerSample,
    });

    await scoped(device, () => {
      vertexBuffer = device.createBuffer({
        label: 'raster motion static positions',
        size: input.positions.byteLength,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
      });
      indexBuffer = device.createBuffer({
        label: 'raster motion static indices',
        size: indexData.byteLength,
        usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
      });
      matrixBuffer = device.createBuffer({
        label: 'raster motion matrix uniform',
        size: 272,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      motionTexture = device.createTexture({
        label: 'raster motion rg32float attachment',
        size: { width: input.width, height: input.height },
        format: 'rg32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });
      depthTexture = device.createTexture({
        label: 'raster motion depth target',
        size: { width: input.width, height: input.height },
        format: 'depth32float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      outputBuffer = device.createBuffer({
        label: 'TAA-compatible vec2 motion output',
        size: motionBytes,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      unpackParams = device.createBuffer({
        label: 'motion unpack params',
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      readback = device.createBuffer({
        label: 'motion readback',
        size: motionBytes,
        usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
    });

    device.queue.writeBuffer(vertexBuffer!, 0, bytes(input.positions));
    device.queue.writeBuffer(indexBuffer!, 0, bytes(indexData));
    device.queue.writeBuffer(matrixBuffer!, 0, packTerraTaaRasterMotionMatrices(input, input.width, input.height));
    const unpackBytes = new ArrayBuffer(16);
    const unpackView = new DataView(unpackBytes);
    unpackView.setUint32(0, input.width, true);
    unpackView.setUint32(4, input.height, true);
    device.queue.writeBuffer(unpackParams!, 0, new Uint8Array(unpackBytes));

    const { renderPipeline, unpackPipeline } = await scoped(device, async () => {
      const renderModule = device.createShaderModule({
        label: 'static perspective raster motion shader',
        code: TERRA_TAA_RASTER_MOTION_WGSL,
      });
      const renderInfo = await renderModule.getCompilationInfo();
      const renderErrors = renderInfo.messages.filter(message => message.type === 'error');
      if (renderErrors.length) throw new Error('render WGSL compilation failed: ' + renderErrors.map(x => x.message).join('; '));
      const renderPipeline = device.createRenderPipeline({
        label: 'depth-tested raster motion pipeline',
        layout: 'auto',
        vertex: {
          module: renderModule,
          entryPoint: 'vsMain',
          buffers: [{
            arrayStride: 12,
            attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
          }],
        },
        fragment: {
          module: renderModule,
          entryPoint: 'fsMain',
          targets: [{ format: 'rg32float' }],
        },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
      });

      const unpackModule = device.createShaderModule({
        label: 'raster motion vec2 storage pack',
        code: TERRA_TAA_RASTER_MOTION_UNPACK_WGSL,
      });
      const unpackInfo = await unpackModule.getCompilationInfo();
      const unpackErrors = unpackInfo.messages.filter(message => message.type === 'error');
      if (unpackErrors.length) throw new Error('unpack WGSL compilation failed: ' + unpackErrors.map(x => x.message).join('; '));
      const unpackPipeline = device.createComputePipeline({
        label: 'raster motion unpack pipeline',
        layout: 'auto',
        compute: { module: unpackModule, entryPoint: 'main' },
      });
      return { renderPipeline, unpackPipeline };
    });

    const renderBindGroup = device.createBindGroup({
      layout: renderPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: matrixBuffer! } }],
    });
    const unpackBindGroup = device.createBindGroup({
      layout: unpackPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: motionTexture!.createView() },
        { binding: 1, resource: { buffer: outputBuffer! } },
        { binding: 2, resource: { buffer: unpackParams! } },
      ],
    });
    const encoder = device.createCommandEncoder({ label: 'raster motion pass and unpack' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: motionTexture!.createView(),
        clearValue: { r: TERRA_TAA_MOTION_INVALID_SENTINEL, g: TERRA_TAA_MOTION_INVALID_SENTINEL, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: depthTexture!.createView(),
        depthClearValue: 1,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    pass.setPipeline(renderPipeline);
    pass.setBindGroup(0, renderBindGroup);
    pass.setVertexBuffer(0, vertexBuffer!);
    pass.setIndexBuffer(indexBuffer!, 'uint32');
    pass.drawIndexed(input.indices.length);
    pass.end();

    const compute = encoder.beginComputePass({ label: 'motion attachment to storage buffer' });
    compute.setPipeline(unpackPipeline);
    compute.setBindGroup(0, unpackBindGroup);
    compute.dispatchWorkgroups(Math.ceil(input.width / 8), Math.ceil(input.height / 8));
    compute.end();
    encoder.copyBufferToBuffer(outputBuffer!, 0, readback!, 0, motionBytes);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readback!.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback!.getMappedRange().slice(0));
    readback!.unmap();

    const center = (4 * input.width + 4) * 2;
    const farOnly = (4 * input.width + 3) * 2;
    const varyingDepth = (4 * input.width + 1) * 2;
    const checks = [
      ['near depth winner motion x', actual[center]!, cpu[center]!],
      ['near depth winner motion y', actual[center + 1]!, cpu[center + 1]!],
      ['far-only perspective motion x', actual[farOnly]!, cpu[farOnly]!],
      ['varying-w perspective interpolation', actual[varyingDepth]!, cpu[varyingDepth]!],
      ['uncovered sentinel x', actual[0]!, TERRA_TAA_MOTION_INVALID_SENTINEL],
    ] as const;
    let maximumDelta = 0;
    for (const [label, value, expected] of checks) {
      const delta = Math.abs(value - expected);
      maximumDelta = Math.max(maximumDelta, delta);
      if (delta > 0.01) throw new Error(label + ': expected ' + expected + ', got ' + value);
    }
    if (Math.abs(actual[center]! - -0.8) > 0.01 || Math.abs(actual[farOnly]! - -0.4) > 0.01 ||
        Math.abs(actual[varyingDepth]! - -0.37963) > 0.01) {
      throw new Error('expected near=-0.8px, far=-0.4px, and varying-w perspective motion=-0.37963px');
    }
    report({
      status: 'pass',
      details: 'Indexed depth-tested raster pass matched CPU perspective oracle at near/far interior pixels; near=' +
        actual[center] + 'px, far=' + actual[farOnly] + 'px, max selected delta=' + maximumDelta +
        '. Output is a TAA-compatible vec2<f32> buffer. No viewer, skin/morph, raster-edge, quality or performance claim.',
    });
  } finally {
    for (const buffer of [vertexBuffer, indexBuffer, matrixBuffer, outputBuffer, unpackParams, readback]) {
      try { buffer?.destroy(); } catch { /* cleanup on loss */ }
    }
    try { motionTexture?.destroy(); } catch { /* cleanup */ }
    try { depthTexture?.destroy(); } catch { /* cleanup */ }
    try { device.destroy(); } catch { /* device may already be lost */ }
  }
}

void run().catch(error => report({
  status: 'fail',
  details: error instanceof Error ? error.message : String(error),
}));

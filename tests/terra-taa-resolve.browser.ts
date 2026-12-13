import {
  resolveTerraTaaImage,
  TERRA_TAA_RESOLVE_WGSL,
} from '../src/terra/postprocess/taa-resolve.ts';

type Result = { status: 'pass' | 'fail' | 'skip'; details: string };
const output = document.querySelector<HTMLElement>('#result');
function report(result: Result): void {
  if (output) {
    output.dataset.status = result.status;
    output.textContent = result.status.toUpperCase() + ': ' + result.details;
  }
}

function bytes(view: ArrayBufferView): Uint8Array {
  return new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength);
}

async function run(): Promise<void> {
  if (!('gpu' in navigator) || !navigator.gpu) {
    report({ status: 'skip', details: 'WebGPU is unavailable in this browser.' });
    return;
  }
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) {
    report({ status: 'skip', details: 'No WebGPU adapter was returned.' });
    return;
  }
  const device = await adapter.requestDevice();
  const width = 4;
  const height = 3;
  const count = width * height;
  const currentColor = new Float32Array(count * 4);
  const historyColor = new Float32Array(count * 4);
  const currentDepth = new Float32Array(count);
  const historyDepth = new Float32Array(count);
  const motion = new Float32Array(count * 2);
  for (let i = 0; i < count; i += 1) {
    const base = i * 4;
    currentColor[base] = 0.05 + i * 0.025;
    currentColor[base + 1] = 0.15 + i * 0.02;
    currentColor[base + 2] = 0.25 + i * 0.015;
    currentColor[base + 3] = 1;
    historyColor[base] = 0.7;
    historyColor[base + 1] = 0.6;
    historyColor[base + 2] = 0.5;
    historyColor[base + 3] = 0.4;
    currentDepth[i] = 2;
    historyDepth[i] = 2;
  }
  // One depth disocclusion and one previous-frame out-of-bounds reprojection.
  historyDepth[5] = 4;
  motion[10] = 20;
  // A valid one-pixel backward reprojection to exercise integer pixel-center addressing.
  motion[2 * 6] = -1;

  const cpuInput = {
    width, height, historyWidth: width, historyHeight: height, historyValid: true,
    currentColor, historyColor, currentDepth, historyDepth, motion,
    historyWeight: 0.65, relativeDepthThreshold: 0.02, neighborhoodExpansion: 0.1,
  };
  const expected = resolveTerraTaaImage(cpuInput);

  const storage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST;
  const currentColorBuffer = device.createBuffer({ size: currentColor.byteLength, usage: storage });
  const currentDepthBuffer = device.createBuffer({ size: currentDepth.byteLength, usage: storage });
  const motionBuffer = device.createBuffer({ size: motion.byteLength, usage: storage });
  const historyColorBuffer = device.createBuffer({ size: historyColor.byteLength, usage: storage });
  const historyDepthBuffer = device.createBuffer({ size: historyDepth.byteLength, usage: storage });
  const outputBuffer = device.createBuffer({
    size: currentColor.byteLength,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  device.queue.writeBuffer(currentColorBuffer, 0, bytes(currentColor));
  device.queue.writeBuffer(currentDepthBuffer, 0, bytes(currentDepth));
  device.queue.writeBuffer(motionBuffer, 0, bytes(motion));
  device.queue.writeBuffer(historyColorBuffer, 0, bytes(historyColor));
  device.queue.writeBuffer(historyDepthBuffer, 0, bytes(historyDepth));

  device.pushErrorScope('validation');
  const module = device.createShaderModule({ label: 'standalone TAA-like resolve', code: TERRA_TAA_RESOLVE_WGSL });
  const compilation = await module.getCompilationInfo();
  const errors = compilation.messages.filter(message => message.type === 'error');
  if (errors.length) throw new Error('WGSL compilation failed: ' + errors.map(error => error.message).join('; '));
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: 'main' },
  });
  const pipelineError = await device.popErrorScope();
  if (pipelineError) throw new Error('pipeline validation failed: ' + pipelineError.message);

  async function dispatch(historyValid: boolean, expectedValues: Float32Array): Promise<number> {
    const paramsData = new ArrayBuffer(32);
    const params = new DataView(paramsData);
    params.setUint32(0, width, true);
    params.setUint32(4, height, true);
    params.setUint32(8, width, true);
    params.setUint32(12, height, true);
    params.setUint32(16, historyValid ? 1 : 0, true);
    params.setFloat32(20, 0.65, true);
    params.setFloat32(24, 0.02, true);
    params.setFloat32(28, 0.1, true);
    const uniform = device.createBuffer({
      size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(uniform, 0, new Uint8Array(paramsData));
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: currentColorBuffer } },
        { binding: 1, resource: { buffer: currentDepthBuffer } },
        { binding: 2, resource: { buffer: motionBuffer } },
        { binding: 3, resource: { buffer: historyColorBuffer } },
        { binding: 4, resource: { buffer: historyDepthBuffer } },
        { binding: 5, resource: { buffer: outputBuffer } },
        { binding: 6, resource: { buffer: uniform } },
      ],
    });
    const readback = device.createBuffer({
      size: currentColor.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(width / 8), Math.ceil(height / 8));
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, currentColor.byteLength);
    device.queue.submit([encoder.finish()]);
    await device.queue.onSubmittedWorkDone();
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    uniform.destroy();
    readback.destroy();
    let maximumDelta = 0;
    for (let i = 0; i < actual.length; i += 1) {
      maximumDelta = Math.max(maximumDelta, Math.abs(actual[i]! - expectedValues[i]!));
    }
    return maximumDelta;
  }

  const accumulatedDelta = await dispatch(true, expected);
  const resetExpected = resolveTerraTaaImage({ ...cpuInput, historyValid: false });
  const resetDelta = await dispatch(false, resetExpected);
  for (const buffer of [
    currentColorBuffer, currentDepthBuffer, motionBuffer, historyColorBuffer, historyDepthBuffer, outputBuffer,
  ]) buffer.destroy();
  device.destroy();
  const maximumDelta = Math.max(accumulatedDelta, resetDelta);
  if (maximumDelta > 0.001) {
    throw new Error('CPU/GPU max delta ' + maximumDelta + ' exceeds 0.001 (accumulated=' + accumulatedDelta + ', reset=' + resetDelta + ')');
  }
  report({
    status: 'pass',
    details: 'CPU/GPU compute readback passed; max delta ' + maximumDelta +
      '. Covered reprojection, depth disocclusion, neighborhood clamp and reset. This is a math fixture, not a TAA quality/performance claim.',
  });
}

void run().catch(error => report({ status: 'fail', details: error instanceof Error ? error.message : String(error) }));

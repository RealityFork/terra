import { edgeAaCpu, EDGE_AA_WGSL, type EdgeAaImage } from '../../../src/terra/postprocess/edge-aa.ts';

function fixture(): EdgeAaImage {
  const width = 32, height = 32, pixels = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    let rgba: readonly [number, number, number, number];
    if (x < 16 && y < 16) rgba = (x - 8) > (y - 8) ? [0.95, 0.95, 0.95, 1] : [0.04, 0.04, 0.04, 1];
    else if (x >= 16 && y < 16) rgba = [0.22, 0.42, 0.68, 1];
    else if (x < 16) rgba = x < 8 ? [0.85, 0.2, 0.1, 1] : [0.1, 0.8, 0.25, (x === 8 && y === 24) ? 0.45 : 1];
    else rgba = x === 31 || y === 31 ? [1, 0.55, 0.05, 1] : [0.03, 0.08, 0.14, 1];
    pixels.set(rgba, (y * width + x) * 4);
  }
  return { width, height, pixels, colorSpace: 'srgb' };
}
function draw(canvas: HTMLCanvasElement, pixels: Float32Array, width: number, height: number): void {
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas unavailable');
  canvas.width = width; canvas.height = height;
  const data = context.createImageData(width, height);
  for (let i = 0; i < pixels.length; i += 4) {
    data.data[i] = Math.round(pixels[i]! * 255);
    data.data[i + 1] = Math.round(pixels[i + 1]! * 255);
    data.data[i + 2] = Math.round(pixels[i + 2]! * 255);
    data.data[i + 3] = Math.round(pixels[i + 3]! * 255);
  }
  context.putImageData(data, 0, 0);
}
export async function runEdgeAaGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is not available in this browser');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const gpuResources: GPUBuffer[] = [];
  let mappedReadback: GPUBuffer | undefined;
  const gpuDiagnostics: string[] = [];
  device.addEventListener('uncapturederror', (event) => gpuDiagnostics.push((event as GPUUncapturedErrorEvent).error.message));
  void device.lost.then((info) => gpuDiagnostics.push(`device lost (${info.reason}): ${info.message}`));
  try {
  const source = fixture(), cpu = edgeAaCpu(source);
  const sourceBuffer = device.createBuffer({ label: 'edge AA input RGBA32F', size: source.pixels.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  gpuResources.push(sourceBuffer);
  const outputBuffer = device.createBuffer({ label: 'edge AA output RGBA32F', size: source.pixels.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  gpuResources.push(outputBuffer);
  const readBuffer = device.createBuffer({ label: 'edge AA readback', size: source.pixels.byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  gpuResources.push(readBuffer);
  const uniform = new ArrayBuffer(32), view = new DataView(uniform);
  view.setUint32(0, source.width, true); view.setUint32(4, source.height, true);
  view.setFloat32(8, 0.25, true); view.setFloat32(12, 0.045, true); view.setFloat32(16, 0.999, true);
  view.setUint32(20, 1, true);
  const params = device.createBuffer({ label: 'edge AA parameters', size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  gpuResources.push(params);
  device.queue.writeBuffer(sourceBuffer, 0, new Uint8Array(source.pixels.buffer as ArrayBuffer, source.pixels.byteOffset, source.pixels.byteLength));
  device.queue.writeBuffer(params, 0, uniform);
  const module = device.createShaderModule({ label: 'edge AA compute', code: EDGE_AA_WGSL });
  const compilation = await module.getCompilationInfo();
  const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
  if (shaderErrors.length) throw new Error('WGSL compilation failed: ' + shaderErrors.map((message) => message.message).join('\\n'));
  device.pushErrorScope('validation');
  let pipeline: GPUComputePipeline;
  try { pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } }); }
  catch (error) { const validation = await device.popErrorScope(); throw new Error('Compute pipeline creation failed: ' + (validation?.message ?? (error instanceof Error ? error.message : String(error)))); }
  const pipelineValidation = await device.popErrorScope();
  if (pipelineValidation) throw new Error('Compute pipeline validation failed: ' + pipelineValidation.message);
  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
    { binding: 0, resource: { buffer: sourceBuffer } }, { binding: 1, resource: { buffer: outputBuffer } }, { binding: 2, resource: { buffer: params } },
  ] });
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup); pass.dispatchWorkgroups(4, 4); pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readBuffer, 0, source.pixels.byteLength);
    device.queue.submit([encoder.finish()]);
    const dispatchValidation = await device.popErrorScope();
    if (dispatchValidation) throw new Error('Compute dispatch validation failed: ' + dispatchValidation.message);
    await readBuffer.mapAsync(GPUMapMode.READ);
    mappedReadback = readBuffer;
    const gpu = new Float32Array(readBuffer.getMappedRange().slice(0));
    readBuffer.unmap();
    mappedReadback = undefined;
    if (gpuDiagnostics.length) throw new Error('GPU runtime diagnostic: ' + gpuDiagnostics.join('; '));
    let maxError = 0;
    for (let i = 0; i < gpu.length; i += 1) {
      const error = Math.abs(gpu[i]! - cpu[i]!);
      maxError = Math.max(maxError, error);
      if (error > 2e-5) throw new Error(`GPU/CPU mismatch at component ${i}: ${gpu[i]} vs ${cpu[i]} (source=${source.pixels[i]}, colorSpace=${source.colorSpace})`);
    }
    draw(document.querySelector('#source') as HTMLCanvasElement, source.pixels, source.width, source.height);
    draw(document.querySelector('#output') as HTMLCanvasElement, gpu, source.width, source.height);
    return `PASS: WGSL compute output matches the CPU reference (max component error ${maxError.toExponential(2)}). Fixture contains a stepped diagonal, flat field, alpha edge, and frame border. This confirms implementation parity only; it does not establish visual quality or AAA readiness.`;
  } finally {
    mappedReadback?.unmap();
    for (const resource of gpuResources) resource.destroy();
    device.destroy();
  }
}

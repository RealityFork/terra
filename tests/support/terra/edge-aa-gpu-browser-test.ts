import { edgeAaCpu } from '../../../src/terra/postprocess/edge-aa.ts';
import { createEdgeAaGpuPass, type EdgeAaGpuPass } from '../../../src/terra/postprocess/edge-aa-gpu.ts';

function fixture(kind: 'zero' | 'flat' | 'diagonal' | 'alpha', width: number, height: number): Float32Array {
  const pixels = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    let rgba: readonly [number, number, number, number];
    if (kind === 'zero') rgba = [0, 0, 0, 1];
    else if (kind === 'flat') rgba = [0.24, 0.42, 0.68, 1];
    else if (kind === 'diagonal') rgba = x > y ? [0.95, 0.95, 0.95, 1] : [0.04, 0.04, 0.04, 1];
    else rgba = x < Math.floor(width / 2) ? [0.1, 0.8, 0.25, 1] : [0.85, 0.2, 0.1, (x === width / 2 && y === Math.floor(height / 2)) ? 0.45 : 1];
    pixels.set(rgba, (y * width + x) * 4);
  }
  return pixels;
}
function show(canvas: HTMLCanvasElement, values: Float32Array, width: number, height: number): void {
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not acquire fixture canvas context');
  const image = context.createImageData(width, height);
  for (let i = 0; i < values.length; i += 4) {
    image.data[i] = Math.round(values[i]! * 255);
    image.data[i + 1] = Math.round(values[i + 1]! * 255);
    image.data[i + 2] = Math.round(values[i + 2]! * 255);
    image.data[i + 3] = Math.round(values[i + 3]! * 255);
  }
  context.putImageData(image, 0, 0);
}
export async function runEdgeAaGpuReusableFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter available');
  const device = await adapter.requestDevice();
  const width = 32, height = 32, byteLength = width * height * 16;
  let pass: EdgeAaGpuPass | undefined;
  let oddPass: EdgeAaGpuPass | undefined;
  let readback: GPUBuffer | undefined;
  try {
    pass = await createEdgeAaGpuPass(device, { width, height, colorSpace: 'srgb' });
    readback = device.createBuffer({ size: byteLength, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'test-only AA readback' });
    const results: string[] = [];
    for (const kind of ['zero', 'flat', 'alpha', 'diagonal'] as const) {
      const pixels = fixture(kind, width, height);
      pass.uploadLdrPixels(pixels);
      device.pushErrorScope('validation');
      const encoder = device.createCommandEncoder({ label: 'tone-map output then edge AA fixture' });
      // The fixture supplies already tone-mapped LDR values before the AA dispatch.
      pass.encodeAfterToneMap(encoder);
      encoder.copyBufferToBuffer(pass.outputBuffer, 0, readback, 0, byteLength);
      device.queue.submit([encoder.finish()]);
      const validation = await device.popErrorScope();
      if (validation) throw new Error(kind + ' dispatch validation failed: ' + validation.message);
      await readback.mapAsync(GPUMapMode.READ);
      const gpu = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const cpu = edgeAaCpu({ width, height, pixels, colorSpace: 'srgb' });
      let maxError = 0;
      for (let i = 0; i < gpu.length; i += 1) {
        const delta = Math.abs(gpu[i]! - cpu[i]!);
        maxError = Math.max(maxError, delta);
        if (delta > 2e-5) throw new Error(kind + ' CPU/GPU mismatch at component ' + i + ': ' + gpu[i] + ' vs ' + cpu[i]);
      }
      if (kind === 'zero' && gpu.some((value, i) => i % 4 !== 3 && value !== 0)) throw new Error('zero input produced non-zero RGB output');
      if (kind === 'flat' && gpu.some((value, i) => value !== pixels[i])) throw new Error('flat input was modified');
      if (kind === 'alpha') {
        for (let i = 3; i < gpu.length; i += 4) {
          if (gpu[i] !== pixels[i]) throw new Error('alpha channel was not preserved');
        }
        const transparentX = Math.floor(width / 2), transparentY = Math.floor(height / 2);
        for (const [x, y] of [
          [transparentX, transparentY],
          [transparentX - 1, transparentY],
          [transparentX + 1, transparentY],
          [transparentX, transparentY - 1],
          [transparentX, transparentY + 1],
        ] as const) {
          const offset = (y * width + x) * 4;
          for (let channel = 0; channel < 3; channel += 1) {
            if (gpu[offset + channel] !== pixels[offset + channel]) {
              throw new Error('alpha edge modified RGB at protected pixel ' + x + ',' + y);
            }
          }
        }
      }
      if (kind === 'diagonal') {
        show(document.querySelector('#edge-aa-gpu-source') as HTMLCanvasElement, pixels, width, height);
        show(document.querySelector('#edge-aa-gpu-output') as HTMLCanvasElement, gpu, width, height);
      }
      results.push('PASS ' + kind + ': CPU/GPU max error ' + maxError.toExponential(2));
    }

    const oddWidth = 17, oddHeight = 9, oddBytes = oddWidth * oddHeight * 16;
    const oddPixels = new Float32Array(oddWidth * oddHeight * 4);
    for (let y = 0; y < oddHeight; y += 1) for (let x = 0; x < oddWidth; x += 1) {
      const edge = x === 0 || x === oddWidth - 1 || y === 0 || y === oddHeight - 1 || x >= y * 2;
      oddPixels.set(edge ? [0.91, 0.32, 0.08, 1] : [0.06, 0.12, 0.24, 1], (y * oddWidth + x) * 4);
    }
    oddPass = await createEdgeAaGpuPass(device, { width: oddWidth, height: oddHeight, colorSpace: 'linear' });
    if (oddPass.width !== oddWidth || oddPass.height !== oddHeight) throw new Error('recreated pass reports stale dimensions');
    oddPass.uploadLdrPixels(oddPixels);
    device.pushErrorScope('validation');
    const oddEncoder = device.createCommandEncoder({ label: 'odd-size border and dispatch-guard fixture' });
    oddPass.encodeAfterToneMap(oddEncoder);
    oddEncoder.copyBufferToBuffer(oddPass.outputBuffer, 0, readback, 0, oddBytes);
    device.queue.submit([oddEncoder.finish()]);
    const oddValidation = await device.popErrorScope();
    if (oddValidation) throw new Error('odd-size border dispatch validation failed: ' + oddValidation.message);
    await readback.mapAsync(GPUMapMode.READ);
    const oddGpu = new Float32Array(readback.getMappedRange(0, oddBytes).slice(0));
    readback.unmap();
    const oddCpu = edgeAaCpu({ width: oddWidth, height: oddHeight, pixels: oddPixels, colorSpace: 'linear' });
    let oddMaxError = 0;
    for (let i = 0; i < oddGpu.length; i += 1) {
      const delta = Math.abs(oddGpu[i]! - oddCpu[i]!);
      oddMaxError = Math.max(oddMaxError, delta);
      if (delta > 2e-5) throw new Error('17x9 border CPU/GPU mismatch at component ' + i + ': ' + oddGpu[i] + ' vs ' + oddCpu[i]);
      if (i % 4 === 3 && oddGpu[i] !== oddPixels[i]) throw new Error('17x9 border fixture changed alpha at component ' + i);
    }
    results.push('PASS odd 17x9 border/dispatch guard and fixed-size recreation: CPU/GPU max error ' + oddMaxError.toExponential(2));

    pass.dispose();
    if (!pass.disposed) throw new Error('dispose did not mark the helper as disposed');
    pass.dispose();
    let disposedCallRejected = false;
    try { pass.encodeAfterToneMap(device.createCommandEncoder()); } catch { disposedCallRejected = true; }
    if (!disposedCallRejected) throw new Error('disposed helper accepted another encode');
    return results.join('\n') + '\nPASS repeated encoding and idempotent disposal through one reusable helper instance. GPU readback is fixture-only.';
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    readback?.destroy();
    oddPass?.dispose();
    pass?.dispose();
    device.destroy();
  }
}

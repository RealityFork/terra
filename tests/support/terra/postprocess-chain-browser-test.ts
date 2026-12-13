import {
  createTerraPostprocessChain,
  terraPostprocessChainCpu,
  type TerraPostprocessChain,
  type TerraPostprocessChainConfig,
} from '../../../src/terra/postprocess/postprocess-chain.ts';

function fixture(width: number, height: number): Float32Array {
  const pixels = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y += 1) for (let x = 0; x < width; x += 1) {
    const index = (y * width + x) * 4;
    const bright = x >= 2 && x <= 5 && y >= 2 && y <= 5;
    pixels[index] = bright ? 8 + x * 0.2 : x * 0.08 + 0.1;
    pixels[index + 1] = bright ? 3.5 + y * 0.15 : y * 0.05 + 0.05;
    pixels[index + 2] = bright ? 1.4 : 0.02 + x * y * 0.015;
    pixels[index + 3] = (x + y) % 9 === 0 ? 0.4 : 1;
  }
  return pixels;
}
function draw(canvas: HTMLCanvasElement, values: Float32Array, width: number, height: number): void {
  canvas.width = width; canvas.height = height;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D context unavailable');
  const image = context.createImageData(width, height);
  for (let i = 0; i < values.length; i += 4) {
    image.data[i] = Math.round(Math.min(1, Math.max(0, values[i]!)) * 255);
    image.data[i + 1] = Math.round(Math.min(1, Math.max(0, values[i + 1]!)) * 255);
    image.data[i + 2] = Math.round(Math.min(1, Math.max(0, values[i + 2]!)) * 255);
    image.data[i + 3] = Math.round(Math.min(1, Math.max(0, values[i + 3]!)) * 255);
  }
  context.putImageData(image, 0, 0);
}
export async function runPostprocessChainFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter available');
  const device = await adapter.requestDevice();
  const width = 8, height = 8, bytes = width * height * 16;
  const hdr = fixture(width, height);
  const readback = device.createBuffer({ label: 'test-only final output readback', size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const scenarios: readonly { name: string; config: TerraPostprocessChainConfig }[] = [
    { name: 'no bloom + AA', config: { width, height, inputFormat: 'linear-rgba32float', toneMap: 'reinhard', bloom: false, edgeAa: { strength: 0.25, edgeThreshold: 0.02 } } },
    { name: 'zero-intensity bloom + AA', config: { width, height, inputFormat: 'linear-rgba32float', toneMap: 'reinhard', bloom: { threshold: 0.7, knee: 0.25, radius: 1, intensity: 0 }, edgeAa: { strength: 0.25, edgeThreshold: 0.02 } } },
    { name: 'active bloom + AA', config: { width, height, inputFormat: 'linear-rgba32float', toneMap: 'reinhard', bloom: { threshold: 0.7, knee: 0.25, radius: 1, intensity: 0.4 }, edgeAa: { strength: 0.25, edgeThreshold: 0.02 } } },
    { name: 'no bloom + no AA', config: { width, height, inputFormat: 'linear-rgba32float', toneMap: 'reinhard', bloom: false, edgeAa: false } },
  ];
  const lines: string[] = [];
  try {
    for (const scenario of scenarios) {
      let chain: TerraPostprocessChain | undefined;
      try {
        chain = await createTerraPostprocessChain(device, scenario.config);
        chain.uploadHdrPixels(hdr);
        const expected = terraPostprocessChainCpu(hdr, width, height, scenario.config);
        device.pushErrorScope('validation');
        const encoder = device.createCommandEncoder({ label: 'single-command-buffer HDR bloom tone-map AA chain' });
        chain.encodeAfterHdrRender(encoder);
        // This test-only copy occurs after all passes; there is no CPU transfer between passes.
        encoder.copyBufferToBuffer(chain.outputBuffer, 0, readback, 0, bytes);
        device.queue.submit([encoder.finish()]);
        const validation = await device.popErrorScope();
        if (validation) throw new Error(scenario.name + ' command validation failed: ' + validation.message);
        await readback.mapAsync(GPUMapMode.READ);
        const actual = new Float32Array(readback.getMappedRange().slice(0));
        readback.unmap();
        let maxError = 0;
        for (let i = 0; i < actual.length; i += 1) {
          const error = Math.abs(actual[i]! - expected[i]!);
          maxError = Math.max(maxError, error);
          if (!Number.isFinite(actual[i]!) || actual[i]! < 0 || actual[i]! > 1 || error > 5e-4) {
            throw new Error(scenario.name + ' GPU/CPU mismatch at component ' + i + ': GPU=' + actual[i] + ', CPU=' + expected[i] + ', delta=' + error);
          }
        }
        if (scenario.name === 'zero-intensity bloom + AA') {
          const baseline = terraPostprocessChainCpu(hdr, width, height, scenarios[0]!.config);
          if (expected.some((value, i) => value !== baseline[i])) throw new Error('zero-intensity bloom CPU result differs from no-bloom result');
        }
        if (scenario.name === 'no bloom + no AA') {
          draw(document.querySelector('#postprocess-chain-source') as HTMLCanvasElement, expected, width, height);
          draw(document.querySelector('#postprocess-chain-output') as HTMLCanvasElement, actual, width, height);
        }
        chain.resize(width, height);
        let resizeRejected = false;
        try { chain.resize(width + 1, height); } catch { resizeRejected = true; }
        if (!resizeRejected) throw new Error('chain accepted an in-place resize');
        chain.dispose();
        if (!chain.disposed) throw new Error('chain dispose did not set disposed');
        chain.dispose();
        const deviceProbe = device.createBuffer({ size: 4, usage: GPUBufferUsage.COPY_DST });
        deviceProbe.destroy();
        let rejected = false;
        try { chain.encodeAfterHdrRender(device.createCommandEncoder()); } catch { rejected = true; }
        if (!rejected) throw new Error('disposed chain accepted encode');
        lines.push('PASS ' + scenario.name + ': final GPU/CPU max delta ' + maxError.toExponential(2));
      } finally {
        chain?.dispose();
      }
    }
    return lines.join('\n') + '\nPASS stages are encoded in one command encoder with no CPU readback between them. Test-only readback is after final output. Contract is linear HDR RGBA32F → optional bloom → Reinhard linear LDR → optional edge-AA; no visual-quality/performance claim.';
  } finally {
    if (readback.mapState === 'mapped') readback.unmap();
    readback.destroy();
    device.destroy();
  }
}

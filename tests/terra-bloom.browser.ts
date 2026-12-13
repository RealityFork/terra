import { terraBloomCpu, TERRA_BLOOM_WGSL, type TerraBloomOptions } from '../src/terra/postprocess/bloom.ts';
function compare(actual: Float32Array, expected: Float32Array, label: string, epsilon = 3e-4): void {
  if (actual.length !== expected.length) throw new Error(label + ' length mismatch');
  for (let i = 0; i < actual.length; i++) if (!Number.isFinite(actual[i]!) || Math.abs(actual[i]! - expected[i]!) > epsilon) {
    throw new Error(`${label}[${i}] GPU=${actual[i]} CPU=${expected[i]}`);
  }
}
async function read(device: GPUDevice, buffer: GPUBuffer, bytes: number): Promise<Float32Array> {
  const stage = device.createBuffer({ size: bytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  try {
    const encoder = device.createCommandEncoder(); encoder.copyBufferToBuffer(buffer, 0, stage, 0, bytes);
    device.queue.submit([encoder.finish()]); await stage.mapAsync(GPUMapMode.READ);
    return new Float32Array(stage.getMappedRange().slice(0));
  } finally {
    if (stage.mapState === 'mapped') stage.unmap();
    stage.destroy();
  }
}
export async function runTerraBloomGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) throw new Error('No WebGPU adapter');
  const device = await adapter.requestDevice();
  const resources: GPUBuffer[] = [];
  const make = (label: string, size: number, usage: number) => {
    const buffer = device.createBuffer({ label, size, usage });
    resources.push(buffer);
    return buffer;
  };
  try {
    const width = 8, height = 8, hw = width / 2, hh = height / 2;
    const options: TerraBloomOptions = { threshold: 1, knee: 0.4, radius: 2, intensity: 0.75 };
    const input = new Float32Array(width * height * 4);
    for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const hot = x === 0 && y === 0;
      input[i] = hot ? 6 : 0.35 + x * 0.03; input[i + 1] = hot ? 3 : 0.2; input[i + 2] = hot ? 2 : 0.1; input[i + 3] = 1;
    }
    const expected = terraBloomCpu(input, width, height, options);
    const src = make('linear HDR input', input.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    const low = make('threshold downsample', hw * hh * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const tmp = make('horizontal blur', hw * hh * 16, GPUBufferUsage.STORAGE);
    const glow = make('vertical blur', hw * hh * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const output = make('linear additive composite', input.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC);
    const param = make('bloom parameters', 32, GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
    const values = new ArrayBuffer(32), view = new DataView(values);
    [width, height, hw, hh].forEach((v, i) => view.setUint32(i * 4, v, true));
    view.setFloat32(16, options.threshold, true); view.setFloat32(20, options.knee, true);
    view.setUint32(24, options.radius, true); view.setFloat32(28, options.intensity, true);
    device.queue.writeBuffer(src, 0, input); device.queue.writeBuffer(param, 0, values);
    const module = device.createShaderModule({ code: TERRA_BLOOM_WGSL });
    const entries = ['downsample', 'blurX', 'blurY', 'composite'] as const;
    const pipelines = await Promise.all(entries.map((entryPoint) => device.createComputePipelineAsync({
      layout: 'auto', compute: { module, entryPoint },
    })));
    const group = (pipeline: GPUComputePipeline, a: GPUBuffer, b: GPUBuffer, glowBuffer?: GPUBuffer) =>
      device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [
        { binding: 0, resource: { buffer: a } }, { binding: 1, resource: { buffer: b } },
        { binding: 2, resource: { buffer: param } },
        ...(glowBuffer ? [{ binding: 3, resource: { buffer: glowBuffer } }] : []),
      ] });
    const passes: [GPUComputePipeline, GPUBindGroup, number, number][] = [
      [pipelines[0]!, group(pipelines[0]!, src, low), hw, hh],
      [pipelines[1]!, group(pipelines[1]!, low, tmp), hw, hh],
      [pipelines[2]!, group(pipelines[2]!, tmp, glow), hw, hh],
      [pipelines[3]!, group(pipelines[3]!, src, output, glow), width, height],
    ];
    const encoder = device.createCommandEncoder();
    for (const [pipeline, bindGroup, w, h] of passes) {
      const pass = encoder.beginComputePass(); pass.setPipeline(pipeline); pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); pass.end();
    }
    device.queue.submit([encoder.finish()]);
    compare(await read(device, glow, hw * hh * 16), expected.glow, 'glow');
    compare(await read(device, output, input.byteLength), expected.composite, 'composite');
    return 'PASS: 8×8 RGBA32F WebGPU downsample + separable blur + linear additive composite matches independent CPU reference (tolerance 3e-4), including HDR input and edge impulse.';
  } finally {
    for (const resource of resources) resource.destroy();
    device.destroy();
  }
}

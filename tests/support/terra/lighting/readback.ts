import type { Vec3 } from './reference.ts';

export interface LightingProbe {
  name: string;
  expression: string;
  expected: Vec3;
  absolute: number;
  relative?: number;
}

/** One invocation per input. The alpha sentinel also catches an unwritten all-black result. */
export async function checkLighting(
  device: GPUDevice, label: string, compose: (body: string) => string, probes: LightingProbe[],
) {
  const cases = probes.map(({ expression }, i) =>
    'case ' + i + 'u: { results[i] = vec4f(' + expression + ', 1.0); }');
  const code = compose(`
@group(0) @binding(0) var<storage, read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  // y is zero for this 1D dispatch. WGSL rejects a compile-time NaN constant.
  let nanBits = 0x7fc00000u | id.y;
  switch i {
    ${cases.join('\n    ')}
    default: {}
  }
}
`);
  const module = device.createShaderModule({ label, code });
  const errors = (await module.getCompilationInfo()).messages.filter(m => m.type === 'error');
  if (errors.length) {
    throw new Error(label + ' failed to compile\n' + errors.map(m => m.lineNum + ': ' + m.message).join('\n'));
  }
  const pipeline = await device.createComputePipelineAsync({
    label, layout: 'auto', compute: { module, entryPoint: 'main' },
  });
  const size = probes.length * 16;
  const output = device.createBuffer({ label, size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  let readback: GPUBuffer | undefined;
  try {
    readback = device.createBuffer({ label, size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(probes.length);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, readback, 0, size);
    device.queue.submit([encoder.finish()]);
    await readback.mapAsync(GPUMapMode.READ);
    const values = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    compareSamples(probes, values);
    return values;
  } finally {
    readback?.destroy();
    output.destroy();
  }
}

export function compareSamples(probes: LightingProbe[], values: Float32Array) {
  for (const [i, { name, expected, absolute, relative = 0 }] of probes.entries()) {
    if (values[i * 4 + 3] !== 1) throw new Error(name + ' did not write a complete sample');
    for (let channel = 0; channel < 3; channel++) {
      const actual = values[i * 4 + channel];
      const target = expected[channel];
      const tolerance = absolute + relative * Math.abs(target);
      const difference = Math.abs(actual - target);
      if (!Number.isFinite(difference) || (tolerance === 0 ? difference !== 0 : difference >= tolerance)) {
        throw new Error(`${name} ${'RGB'[channel]}: GPU=${actual}, CPU=${target}, tolerance=${tolerance}`);
      }
    }
  }
}

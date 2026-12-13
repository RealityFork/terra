import {
  composeTerraGltfSheenShader,
  evaluateTerraGltfSheenDirect,
  type TerraGltfSheenInput,
} from '../src/terra/gltf/materials/gltf-sheen.ts';

const cases: readonly TerraGltfSheenInput[] = [
  {
    baseLayerRadiance: [0.45, 0.22, 0.08],
    incidentRadiance: [1, 0.8, 0.5],
    sheenColor: [0.9, 0.55, 0.2],
    sheenRoughness: 0.25,
    normal: [0, 0, 1],
    viewDirection: [Math.sqrt(0.75), 0, 0.5],
    lightDirection: [Math.sqrt(0.75), 0, 0.5],
  },
  {
    baseLayerRadiance: [0.08, 0.16, 0.24],
    incidentRadiance: [0.5, 0.8, 1],
    sheenColor: [0.15, 0.65, 0.35],
    sheenRoughness: 0.7,
    normal: [0, 0, 1],
    viewDirection: [Math.sqrt(1 - 0.08 ** 2), 0, 0.08],
    lightDirection: [0.96, 0.1, 0.25],
  },
  {
    baseLayerRadiance: [0.6, 0.5, 0.4],
    incidentRadiance: [0.25, 0.5, 0.75],
    sheenColor: [1, 0.2, 0.1],
    sheenRoughness: 0,
    normal: [0, 0, 1],
    viewDirection: [Math.sqrt(0.75), 0, 0.5],
    lightDirection: [Math.sqrt(0.75), 0, 0.5],
  },
  {
    baseLayerRadiance: [0.12, 0.28, 0.5],
    incidentRadiance: [0.9, 0.7, 0.4],
    sheenColor: [0.3, 0.7, 0.95],
    sheenRoughness: 1,
    normal: [0, 0, 1],
    viewDirection: [0.8, 0.36, 0.48],
    lightDirection: [0.25, -0.9, 0.36],
  },
];

function wgslVec3(value: readonly number[]): string {
  return 'vec3<f32>(' + value.join(', ') + ')';
}

function buildShaderBody(results: readonly ReturnType<typeof evaluateTerraGltfSheenDirect>[]): string {
  const stores = cases.map((input, index) => {
    const result = results[index]!;
    return `  results.values[${index}] = vec4<f32>(terraGltfSheenDirect(
    ${wgslVec3(input.baseLayerRadiance)},
    ${wgslVec3(input.incidentRadiance)},
    ${wgslVec3(input.sheenColor)},
    ${input.sheenRoughness},
    ${wgslVec3(input.normal)},
    ${wgslVec3(input.viewDirection)},
    ${wgslVec3(input.lightDirection)},
    ${result.directionalAlbedoView},
    ${result.directionalAlbedoLight}
  ), 1.0);`;
  }).join('\n');
  return `
struct Results { values: array<vec4<f32>>, }
@group(0) @binding(0) var<storage, read_write> results: Results;
@compute @workgroup_size(1)
fn main() {
${stores}
}
`;
}

function assertClose(actual: number, expected: number, label: string): void {
  const tolerance = 3e-4 + Math.abs(expected) * 5e-5;
  if (!Number.isFinite(actual) || Math.abs(actual - expected) > tolerance) {
    throw new Error(label + ': expected ' + expected + ', got ' + actual + ', tolerance ' + tolerance);
  }
}

export async function runTerraGltfSheenGpuFixture(): Promise<string> {
  if (!('gpu' in navigator)) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  let output: GPUBuffer | undefined;
  let staging: GPUBuffer | undefined;
  try {
    const expected = cases.map((input) => evaluateTerraGltfSheenDirect(input));
    const module = device.createShaderModule({
      label: 'glTF sheen Charlie GPU fixture',
      code: composeTerraGltfSheenShader(buildShaderBody(expected)),
    });
    const compilation = await module.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) {
      throw new Error('WGSL compilation failed: ' +
        errors.map((message) => `line ${message.lineNum}: ${message.message}`).join('; '));
    }
    const pipeline = await device.createComputePipelineAsync({
      label: 'glTF sheen Charlie compute fixture',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    output = device.createBuffer({
      label: 'glTF sheen fixture output',
      size: cases.length * 16,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    staging = device.createBuffer({
      label: 'glTF sheen fixture readback',
      size: cases.length * 16,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const encoder = device.createCommandEncoder({ label: 'glTF sheen direct fixture' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: output } }],
    }));
    pass.dispatchWorkgroups(1);
    pass.end();
    encoder.copyBufferToBuffer(output, 0, staging, 0, cases.length * 16);
    device.queue.submit([encoder.finish()]);
    await staging.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(staging.getMappedRange().slice(0));
    for (let index = 0; index < cases.length; index += 1) {
      const expectedRgb = expected[index]!.radiance;
      for (let channel = 0; channel < 3; channel += 1) {
        assertClose(actual[index * 4 + channel]!, expectedRgb[channel]!,
          'case ' + index + ' channel ' + channel);
      }
      if (actual[index * 4 + 3] !== 1) throw new Error('case ' + index + ' alpha marker mismatch');
    }
    if (!(expected[0]!.distribution > 0 && expected[0]!.baseAlbedoScale < 1)) {
      throw new Error('angled sheen case did not exercise both sheen and base energy scaling');
    }
    return 'PASS: Charlie distribution, fitted visibility, and two-sided sheen albedo scaling match the CPU numerical reference for varied roughness and angles.';
  } finally {
    if (staging?.mapState === 'mapped') staging.unmap();
    output?.destroy();
    staging?.destroy();
    device.destroy();
  }
}

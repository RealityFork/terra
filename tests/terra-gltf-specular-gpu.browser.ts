import { parseGLB } from '../src/terra/gltf/glb.ts';
import { TERRA_GLTF_SPECULAR_WGSL, evaluateTerraGltfSpecularDescriptor } from '../src/terra/gltf/materials/gltf-specular.ts';
import { resolveGltfSpecularMaterialDescriptors } from '../src/terra/gltf/materials/gltf-specular-materials.ts';
import { createGltfSpecularGpuFixtureGlb } from './terra-gltf-specular-fixture.ts';

const FRESNEL_WEIGHTS = [0, 0.25, 0.8, 1] as const;
const METALLIC = [0, 0.35, 1, 0.65] as const;
const BASE_COLORS = [[0.8, 0.35, 0.1], [0.2, 0.6, 0.9], [0.7, 0.2, 0.4], [0.15, 0.8, 0.25]] as const;
const FLOATS_PER_INPUT_ROW = 12;
const FLOATS_PER_OUTPUT_ROW = 16;

function shaderSource(): string {
  return TERRA_GLTF_SPECULAR_WGSL + `

struct SpecularInput {
  parameters: vec4<f32>,
  probe: vec4<f32>,
  base: vec4<f32>,
}
struct SpecularOutput {
  f0AndStrength: vec4<f32>,
  fresnelAndDiffuse: vec4<f32>,
  metalAndCombinedR: vec4<f32>,
  combinedGb: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> inputs: array<SpecularInput>;
@group(0) @binding(1) var<storage, read_write> outputs: array<SpecularOutput>;

@compute @workgroup_size(8)
fn computeSpecular(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let index = globalId.x;
  if (index >= arrayLength(&inputs)) { return; }
  let input = inputs[index];
  let strength = input.parameters.x;
  let specularColor = input.parameters.yzw;
  let fresnelWeight = input.probe.x;
  let metallic = input.probe.y;
  let baseColor = vec3<f32>(input.probe.z, input.probe.w, input.base.x);
  let f0 = min(vec3<f32>(0.04) * specularColor, vec3<f32>(1.0)) * strength;
  let f = terraGltfSpecularFresnel(strength, specularColor, fresnelWeight);
  let diffuseWeight = terraGltfSpecularDiffuseWeight(f, metallic);
  let metalFresnel = terraGltfSpecularMetalFresnel(baseColor, metallic);
  let combined = terraGltfSpecularCombinedFresnel(f, baseColor, metallic);
  var output: SpecularOutput;
  output.f0AndStrength = vec4<f32>(f0, strength);
  output.fresnelAndDiffuse = vec4<f32>(f, diffuseWeight);
  output.metalAndCombinedR = vec4<f32>(metalFresnel, combined.r);
  output.combinedGb = vec4<f32>(combined.g, combined.b, 0.0, 0.0);
  outputs[index] = output;
}
`;
}

function cpuExpected(
  descriptor: ReturnType<typeof resolveGltfSpecularMaterialDescriptors>['materials'][number],
  index: number,
): number[] {
  const weights = evaluateTerraGltfSpecularDescriptor(
    descriptor,
    FRESNEL_WEIGHTS[index]!,
    METALLIC[index]!,
    BASE_COLORS[index]!,
  );
  return [
    ...weights.dielectricF0,
    weights.dielectricF90[0],
    ...weights.dielectricFresnel,
    weights.dielectricDiffuseWeight,
    ...weights.metallicFresnel,
    ...weights.combinedFresnel,
    0,
    0,
  ];
}

export async function runGltfSpecularGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  try {
    const document = parseGLB(createGltfSpecularGpuFixtureGlb()).json;
    const descriptors = resolveGltfSpecularMaterialDescriptors(document);
    if (descriptors.materials.length !== FRESNEL_WEIGHTS.length) {
      throw new Error('Specular parser did not return the expected real GLB materials');
    }

    const inputs = new Float32Array(descriptors.materials.length * FLOATS_PER_INPUT_ROW);
    const expected: number[][] = [];
    for (let index = 0; index < descriptors.materials.length; index += 1) {
      const descriptor = descriptors.materials[index]!;
      const offset = index * FLOATS_PER_INPUT_ROW;
      inputs.set([
        descriptor.specularFactor,
        ...descriptor.specularColorFactor,
        FRESNEL_WEIGHTS[index]!,
        METALLIC[index]!,
        BASE_COLORS[index]![0],
        BASE_COLORS[index]![1],
        BASE_COLORS[index]![2],
        0,
        0,
        0,
      ], offset);
      expected.push(cpuExpected(descriptor, index));
    }

    const inputBuffer = device.createBuffer({
      label: 'real GLB KHR_materials_specular factors + shader probe inputs',
      size: inputs.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(inputBuffer);
    device.queue.writeBuffer(inputBuffer, 0, inputs);
    const outputSize = descriptors.materials.length * FLOATS_PER_OUTPUT_ROW * Float32Array.BYTES_PER_ELEMENT;
    const outputBuffer = device.createBuffer({
      label: 'specular Fresnel and energy output',
      size: outputSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(outputBuffer);
    const readback = device.createBuffer({
      label: 'specular material readback',
      size: outputSize,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);

    const shader = device.createShaderModule({ label: 'KHR_materials_specular energy WGSL', code: shaderSource() });
    const compilation = await shader.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length > 0) {
      throw new Error('Specular WGSL compilation failed: ' + errors.map((message) =>
        'line ' + message.lineNum + ': ' + message.message).join('; '));
    }

    const layout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [layout] });
    const bindGroup = device.createBindGroup({ layout, entries: [
      { binding: 0, resource: { buffer: inputBuffer } },
      { binding: 1, resource: { buffer: outputBuffer } },
    ] });

    device.pushErrorScope('validation');
    let pipeline: GPUComputePipeline | undefined;
    try {
      pipeline = device.createComputePipeline({
        label: 'specular energy compute pipeline',
        layout: pipelineLayout,
        compute: { module: shader, entryPoint: 'computeSpecular' },
      });
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('Specular pipeline creation failed: ' + (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('Specular pipeline validation failed: ' + pipelineError.message);
    if (!pipeline) throw new Error('Specular pipeline was not created');

    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'specular energy compute and readback' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(descriptors.materials.length / 8));
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, outputSize);
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('Specular dispatch failed: ' + (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const dispatchError = await device.popErrorScope();
    if (dispatchError) throw new Error('Specular dispatch validation failed: ' + dispatchError.message);
    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();

    const rows: string[] = [];
    for (let material = 0; material < expected.length; material += 1) {
      const offset = material * FLOATS_PER_OUTPUT_ROW;
      const expectedRow = expected[material]!;
      for (let channel = 0; channel < FLOATS_PER_OUTPUT_ROW; channel += 1) {
        const gpu = actual[offset + channel]!;
        const cpu = expectedRow[channel]!;
        const error = Math.abs(gpu - cpu);
        if (!Number.isFinite(gpu) || error > 2e-5) {
          throw new Error('Specular GPU mismatch material ' + material + ', channel ' + channel +
            ': GPU ' + gpu + ', CPU ' + cpu + ', absError ' + error);
        }
      }
      rows.push('material ' + material + ' f0=' + actual.slice(offset, offset + 3).join(',') +
        ' F=' + actual.slice(offset + 4, offset + 7).join(',') + ' diffuse=' + actual[offset + 7]);
    }

    return 'PASS: real GLB factors → WGSL specular Fresnel/energy, ' + rows.join('; ') +
      '. CPU tolerance 2e-5; no texture sampling or renderer integration.';
  } finally {
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}

import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  TERRA_GLTF_IOR_SPECULAR_WGSL,
  evaluateTerraGltfIorSpecularWeights,
  resolveGltfIorSpecularMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-ior-specular-pbr.ts';
import { createGltfIorSpecularFixtureGlb } from './terra-gltf-ior-specular-fixture.ts';

const PROBES = [
  { fresnelWeight: 0, metallic: 0, baseColor: [0.7, 0.2, 0.1] as const },
  { fresnelWeight: 0.4, metallic: 0.35, baseColor: [0.15, 0.6, 0.85] as const },
  { fresnelWeight: 1, metallic: 1, baseColor: [0.2, 0.5, 0.9] as const },
] as const;
const FLOATS_PER_VEC4 = 4;
const VEC4S_PER_INPUT = 3;
const VEC4S_PER_OUTPUT = 3;

function source(): string {
  return TERRA_GLTF_IOR_SPECULAR_WGSL + `

struct PbrProbeInput {
  iorSpecular: vec4<f32>,
  metallicAndWeight: vec4<f32>,
  baseColor: vec4<f32>,
}
struct PbrProbeOutput {
  dielectricAndDiffuse: vec4<f32>,
  metalFresnel: vec4<f32>,
  combinedFresnel: vec4<f32>,
}

@group(0) @binding(0) var<storage, read> inputs: array<PbrProbeInput>;
@group(0) @binding(1) var<storage, read_write> outputs: array<PbrProbeOutput>;

@compute @workgroup_size(8)
fn computeIorSpecular(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let index = globalId.x;
  if (index >= arrayLength(&inputs)) { return; }
  let input = inputs[index];
  let f0 = input.iorSpecular.xyz;
  let f90 = input.iorSpecular.w;
  let fresnelWeight = input.metallicAndWeight.x;
  let metallic = input.metallicAndWeight.y;
  let baseColor = input.baseColor.xyz;

  // The combined F0 already contains the one Khronos specularFactor
  // multiplication. Apply no additional specular attenuation here.
  let dielectricFresnel = terraGltfIorSpecularFresnel(f0, f90, fresnelWeight);
  let diffuseWeight = terraGltfIorSpecularDiffuseWeight(dielectricFresnel, metallic);
  let metalFresnel = terraGltfIorSpecularMetalFresnel(baseColor, fresnelWeight);
  let combinedFresnel = terraGltfIorSpecularCombinedFresnel(
    dielectricFresnel, baseColor, metallic, fresnelWeight
  );

  var output: PbrProbeOutput;
  output.dielectricAndDiffuse = vec4<f32>(dielectricFresnel, diffuseWeight);
  output.metalFresnel = vec4<f32>(metalFresnel, 0.0);
  output.combinedFresnel = vec4<f32>(combinedFresnel, 0.0);
  outputs[index] = output;
}
`;
}

export async function runGltfIorSpecularGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  try {
    const document = parseGLB(createGltfIorSpecularFixtureGlb()).json;
    const descriptors = resolveGltfIorSpecularMaterialDescriptors(document);
    if (descriptors.materials.length === 0) throw new Error('Fixture GLB has no parsed combined material descriptors');

    const rows: Array<{
      f0: readonly [number, number, number];
      f90: number;
      probe: typeof PROBES[number];
      expected: number[];
      materialIndex: number;
    }> = [];
    for (let materialIndex = 0; materialIndex < descriptors.materials.length; materialIndex += 1) {
      const descriptor = descriptors.materials[materialIndex]!;
      for (const probe of PROBES) {
        const expected = evaluateTerraGltfIorSpecularWeights(
          descriptor,
          probe.fresnelWeight,
          probe.metallic,
          probe.baseColor,
        );
        rows.push({
          f0: descriptor.dielectricF0,
          f90: descriptor.dielectricF90,
          probe,
          materialIndex,
          expected: [
            ...expected.dielectricFresnel,
            expected.dielectricDiffuseWeight,
            ...expected.metallicFresnel,
            0,
            ...expected.combinedFresnel,
            0,
          ],
        });
      }
    }

    const input = new Float32Array(rows.length * VEC4S_PER_INPUT * FLOATS_PER_VEC4);
    for (let index = 0; index < rows.length; index += 1) {
      const row = rows[index]!;
      const offset = index * VEC4S_PER_INPUT * FLOATS_PER_VEC4;
      input.set([...row.f0, row.f90], offset);
      input.set([row.probe.fresnelWeight, row.probe.metallic, 0, 0], offset + FLOATS_PER_VEC4);
      input.set([...row.probe.baseColor, 0], offset + FLOATS_PER_VEC4 * 2);
    }

    const outputBytes = rows.length * VEC4S_PER_OUTPUT * FLOATS_PER_VEC4 * Float32Array.BYTES_PER_ELEMENT;
    const inputBuffer = device.createBuffer({
      label: 'IOR plus specular parsed GLB inputs',
      size: input.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(inputBuffer);
    device.queue.writeBuffer(inputBuffer, 0, input);
    const outputBuffer = device.createBuffer({
      label: 'IOR plus specular Fresnel output',
      size: outputBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(outputBuffer);
    const readback = device.createBuffer({
      label: 'IOR plus specular numeric readback',
      size: outputBytes,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);

    const shader = device.createShaderModule({ label: 'KHR IOR + specular combined PBR WGSL', code: source() });
    const compilation = await shader.getCompilationInfo();
    const errors = compilation.messages.filter((message) => message.type === 'error');
    if (errors.length) {
      throw new Error('IOR+specular WGSL compilation failed: ' + errors.map((message) =>
        'line ' + message.lineNum + ': ' + message.message).join('; '));
    }

    const bindGroupLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const bindGroup = device.createBindGroup({ layout: bindGroupLayout, entries: [
      { binding: 0, resource: { buffer: inputBuffer } },
      { binding: 1, resource: { buffer: outputBuffer } },
    ] });

    device.pushErrorScope('validation');
    let pipeline: GPUComputePipeline | undefined;
    try {
      pipeline = device.createComputePipeline({
        label: 'IOR + specular combined Fresnel pipeline',
        layout: pipelineLayout,
        compute: { module: shader, entryPoint: 'computeIorSpecular' },
      });
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('IOR+specular pipeline setup failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('IOR+specular pipeline validation failed: ' + pipelineError.message);
    if (!pipeline) throw new Error('IOR+specular pipeline was not created');

    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'IOR plus specular compute/readback' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(Math.ceil(rows.length / 8));
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, outputBytes);
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('IOR+specular dispatch failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const dispatchError = await device.popErrorScope();
    if (dispatchError) throw new Error('IOR+specular dispatch validation failed: ' + dispatchError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const floatsPerOutput = VEC4S_PER_OUTPUT * FLOATS_PER_VEC4;
    let maxError = 0;
    for (let rowIndex = 0; rowIndex < rows.length; rowIndex += 1) {
      const expected = rows[rowIndex]!.expected;
      const offset = rowIndex * floatsPerOutput;
      for (let channel = 0; channel < floatsPerOutput; channel += 1) {
        const gpu = actual[offset + channel]!;
        const cpu = expected[channel]!;
        const error = Math.abs(gpu - cpu);
        maxError = Math.max(maxError, error);
        if (!Number.isFinite(gpu) || error > 2e-5) {
          throw new Error('IOR+specular mismatch at material ' + rows[rowIndex]!.materialIndex +
            ', probe ' + (rowIndex % PROBES.length) + ', output channel ' + channel +
            ': GPU ' + gpu + ', CPU ' + cpu + ', absError ' + error +
            ', F0=' + rows[rowIndex]!.f0.join(',') + ', F90=' + rows[rowIndex]!.f90);
        }
      }
    }
    return 'PASS: actual GLB IOR+specular descriptors → standalone WGSL Fresnel, diffuse energy and unchanged metal branch. ' +
      rows.length + ' probes; max absolute error ' + maxError + ' (tolerance 2e-5). ' +
      'No texture sampling, rendering, IBL or viewer integration.';
  } finally {
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}

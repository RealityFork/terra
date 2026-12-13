import { parseGLB } from '../src/terra/gltf/glb.ts';
import {
  KHR_MATERIALS_IOR,
  TERRA_GLTF_IOR_WGSL,
  gltfDielectricF0FromIor,
  resolveGltfIorMaterialDescriptors,
} from '../src/terra/gltf/materials/gltf-ior-materials.ts';
import { createGltfTextureTransformGpuFixtureGlb } from './terra-gltf-texture-transform-gpu.browser.ts';

const TEST_IORS = [0, 1, 1.5, 2.42, 3.4028234663852886e38] as const;

function align4(value: number): number { return Math.ceil(value / 4) * 4; }

function packGlb(document: Record<string, unknown>, bin: Uint8Array): Uint8Array {
  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = align4(json.length);
  const binLength = align4(bin.length);
  const total = 12 + 8 + jsonLength + 8 + binLength;
  const bytes = new Uint8Array(total);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, total, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(0x20, 20, 20 + jsonLength);
  bytes.set(json, 20);
  const binOffset = 20 + jsonLength;
  view.setUint32(binOffset, binLength, true);
  view.setUint32(binOffset + 4, 0x004e4942, true);
  bytes.set(bin, binOffset + 8);
  return bytes;
}

/** Real GLB with distinct material IOR values; source mesh still references the first valid material. */
export function createGltfIorGpuFixtureGlb(): Uint8Array {
  const parsed = parseGLB(createGltfTextureTransformGpuFixtureGlb());
  if (!parsed.bin) throw new Error('Base IOR GPU fixture GLB must contain a BIN chunk');
  const document = structuredClone(parsed.json) as Record<string, unknown>;
  const used = new Set(document.extensionsUsed as string[]);
  used.add(KHR_MATERIALS_IOR);
  document.extensionsUsed = Array.from(used);

  const sourceMaterials = document.materials as Array<Record<string, unknown>>;
  const source = sourceMaterials[0]!;
  document.materials = TEST_IORS.map((ior, index) => ({
    ...structuredClone(source),
    name: 'IOR GPU fixture material ' + index,
    extensions: {
      ...(structuredClone(source.extensions as Record<string, unknown> | undefined) ?? {}),
      [KHR_MATERIALS_IOR]: { ior },
    },
  }));
  return packGlb(document, parsed.bin);
}

function shaderSource(): string {
  return TERRA_GLTF_IOR_WGSL + `

@group(0) @binding(0) var<storage, read> iorValues: array<f32>;
@group(0) @binding(1) var<storage, read_write> f0Values: array<f32>;

@compute @workgroup_size(8)
fn computeF0(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let index = globalId.x;
  if (index >= arrayLength(&iorValues)) {
    return;
  }
  f0Values[index] = terraGltfDielectricF0FromIor(iorValues[index]);
}
`;
}

function expectedF0FromShaderInput(ior: number): number {
  if (ior === 0) return 1;
  const ratio = (ior - 1) / (ior + 1);
  return Math.fround(ratio * ratio);
}

export async function runGltfIorGpuFixture(): Promise<string> {
  if (!navigator.gpu) throw new Error('navigator.gpu is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) throw new Error('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const buffers: GPUBuffer[] = [];
  try {
    const glb = parseGLB(createGltfIorGpuFixtureGlb());
    const document = glb.json as Record<string, unknown>;
    const descriptors = resolveGltfIorMaterialDescriptors(document);
    if (descriptors.materials.length !== TEST_IORS.length) {
      throw new Error('Production IOR parser did not return all GLB fixture materials');
    }
    for (let index = 0; index < TEST_IORS.length; index += 1) {
      if (descriptors.materials[index]!.ior !== TEST_IORS[index]) {
        throw new Error('GLB material ' + index + ' IOR descriptor mismatch');
      }
    }

    // The final test value is the largest finite f32 IOR. Extremely large JSON
    // doubles are covered by CPU parsing; they cannot be passed as finite WGSL f32.
    const iorInputs = Float32Array.from(descriptors.materials, (material) => Math.fround(material.ior));
    if (!Array.from(iorInputs).every(Number.isFinite)) {
      throw new Error('Fixture IOR inputs must remain finite after Float32 conversion');
    }
    const expected = Array.from(iorInputs, expectedF0FromShaderInput);

    const iorBuffer = device.createBuffer({
      label: 'real GLB IOR descriptor values',
      size: iorInputs.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    buffers.push(iorBuffer);
    device.queue.writeBuffer(iorBuffer, 0, iorInputs);

    const outputBuffer = device.createBuffer({
      label: 'WGSL dielectric F0 output',
      size: expected.length * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    buffers.push(outputBuffer);
    const readback = device.createBuffer({
      label: 'dielectric F0 readback',
      size: expected.length * Float32Array.BYTES_PER_ELEMENT,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    buffers.push(readback);

    const shader = device.createShaderModule({
      label: 'KHR_materials_ior dielectric F0 WGSL fixture',
      code: shaderSource(),
    });
    const compilation = await shader.getCompilationInfo();
    const shaderErrors = compilation.messages.filter((message) => message.type === 'error');
    if (shaderErrors.length > 0) {
      throw new Error('IOR WGSL compilation failed: ' + shaderErrors.map((message) =>
        'line ' + message.lineNum + ': ' + message.message).join('; '));
    }

    const bindGroupLayout = device.createBindGroupLayout({ entries: [
      { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
      { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
    ] });
    const pipelineLayout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });
    const bindGroup = device.createBindGroup({
      layout: bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: iorBuffer } },
        { binding: 1, resource: { buffer: outputBuffer } },
      ],
    });

    device.pushErrorScope('validation');
    let pipeline: GPUComputePipeline | undefined;
    try {
      pipeline = device.createComputePipeline({
        label: 'KHR_materials_ior F0 compute pipeline',
        layout: pipelineLayout,
        compute: { module: shader, entryPoint: 'computeF0' },
      });
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('IOR pipeline creation failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const pipelineError = await device.popErrorScope();
    if (pipelineError) throw new Error('IOR pipeline validation failed: ' + pipelineError.message);
    if (!pipeline) throw new Error('IOR compute pipeline was not created');

    device.pushErrorScope('validation');
    try {
      const encoder = device.createCommandEncoder({ label: 'IOR F0 compute and readback' });
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, expected.length * Float32Array.BYTES_PER_ELEMENT);
      device.queue.submit([encoder.finish()]);
    } catch (error) {
      const validation = await device.popErrorScope();
      throw new Error('IOR dispatch failed: ' +
        (validation?.message ?? (error instanceof Error ? error.message : String(error))));
    }
    const dispatchError = await device.popErrorScope();
    if (dispatchError) throw new Error('IOR dispatch validation failed: ' + dispatchError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const actual = new Float32Array(readback.getMappedRange().slice(0));
    readback.unmap();
    const rows: string[] = [];
    for (let index = 0; index < expected.length; index += 1) {
      const error = Math.abs(actual[index]! - expected[index]!);
      if (!Number.isFinite(actual[index]!) || error > 1e-7) {
        throw new Error(
          'IOR GPU F0 mismatch at material ' + index +
          ' (IOR=' + iorInputs[index] + '): GPU ' + actual[index] +
          ', CPU ' + expected[index] + ', absError ' + error,
        );
      }
      const cpuDescriptor = descriptors.materials[index]!;
      const parserError = Math.abs(cpuDescriptor.dielectricF0 - expected[index]!);
      if (parserError > 1e-7) {
        throw new Error(
          'Parser F0 mismatch at material ' + index +
          ': descriptor ' + cpuDescriptor.dielectricF0 + ', shader-input CPU ' + expected[index],
        );
      }
      rows.push('IOR ' + iorInputs[index] + ' → F0 ' + actual[index]);
    }

    return 'PASS: real GLB descriptors → WGSL dielectric F0, ' + rows.join('; ') +
      '. GPU/CPU max tolerance 1e-7. IOR=0 yields constant-mode F0=1; no transmission/refraction is tested.';
  } finally {
    for (const buffer of buffers) buffer.destroy();
    device.destroy();
  }
}

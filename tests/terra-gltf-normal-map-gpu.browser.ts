import {
  evaluateTerraGltfNormalMap,
  TERRA_GLTF_NORMAL_MAP_WGSL,
  type TerraGltfNormalMapInput,
} from '../src/terra/gltf/materials/gltf-normal-map.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const MAP_READ = 0x01;
const TOLERANCE = 3e-5;

const cases: readonly { readonly name: string; readonly input: TerraGltfNormalMapInput }[] = [
  { name: 'flat +Z map', input: { encodedNormalSample: [0.5, 0.5, 1], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'scaled X tilt', input: { encodedNormalSample: [0.75, 0.5, 0.75], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'half normalScale', input: { encodedNormalSample: [0.75, 0.5, 0.75], normalScale: 0.5, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'negative normalScale', input: { encodedNormalSample: [0.75, 0.5, 0.75], normalScale: -1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'positive bitangent', input: { encodedNormalSample: [0.5, 0.75, 0.75], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'negative tangent handedness', input: { encodedNormalSample: [0.5, 0.75, 0.75], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: -1, modelOrientationSign: 1 } },
  { name: 'negative model orientation', input: { encodedNormalSample: [0.5, 0.75, 0.75], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: -1 } },
  { name: 'oblique frame', input: { encodedNormalSample: [0.68, 0.22, 0.84], normalScale: 0.7, worldNormal: [0.2, 0.8, 0.56], worldTangent: [0.94, 0.3, 0.18], tangentHandedness: -1, modelOrientationSign: -1 } },
  { name: 'zero frame fallback', input: { encodedNormalSample: [0.5, 0.5, 1], normalScale: 1, worldNormal: [0, 0, 0], worldTangent: [0, 0, 0], tangentHandedness: 0, modelOrientationSign: 0 } },
  { name: 'parallel tangent fallback', input: { encodedNormalSample: [0.5, 0.75, 0.75], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [0, 0, 1], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'invalid texel fallback', input: { encodedNormalSample: [Number.NaN, 0.5, 0.5], normalScale: 1, worldNormal: [0, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'invalid normal fallback', input: { encodedNormalSample: [0.75, 0.5, 0.75], normalScale: 1, worldNormal: [Number.POSITIVE_INFINITY, 0, 1], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'invalid scale fallback', input: { encodedNormalSample: [0.75, 0.5, 0.75], normalScale: Number.NaN, worldNormal: [0, 1, 0], worldTangent: [1, 0, 0], tangentHandedness: 1, modelOrientationSign: 1 } },
  { name: 'large bounded f32 frame', input: { encodedNormalSample: [0.5, 0.75, 0.75], normalScale: 1, worldNormal: [0, 0, 8.5070586659632215e37], worldTangent: [8.5070586659632215e37, 0, 8.5070586659632215e37], tangentHandedness: 0, modelOrientationSign: 0 } },
];

const entryPoint = `
struct CaseData { values: array<vec4<f32>>, };
@group(0) @binding(0) var<storage, read> cases: CaseData;
@group(0) @binding(1) var<storage, read_write> results: array<vec4<f32>>;

${TERRA_GLTF_NORMAL_MAP_WGSL}

@compute @workgroup_size(32)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let index = invocation.x;
  if (index >= arrayLength(&results)) { return; }
  let base = index * 3u;
  let encodedScale = cases.values[base];
  let normalHandedness = cases.values[base + 1u];
  let tangentOrientation = cases.values[base + 2u];
  let world = terraDecodeNormalMap(
    encodedScale.xyz,
    encodedScale.w,
    normalHandedness.xyz,
    tangentOrientation.xyz,
    normalHandedness.w,
    tangentOrientation.w,
  );
  results[index] = vec4<f32>(world, 1.0);
}
`;

function fail(message: string): never { throw new Error(message); }

function makePackedCases(): Float32Array {
  const packed = new Float32Array(cases.length * 12);
  for (let index = 0; index < cases.length; index += 1) {
    const item = cases[index]!.input;
    const offset = index * 12;
    packed.set([...item.encodedNormalSample, item.normalScale], offset);
    packed.set([...item.worldNormal, item.tangentHandedness], offset + 4);
    packed.set([...item.worldTangent, item.modelOrientationSign], offset + 8);
  }
  return packed;
}

export async function runTerraGltfNormalMapGpuFixture(): Promise<string> {
  if (!navigator.gpu) fail('WebGPU is unavailable');
  const adapter = await navigator.gpu.requestAdapter();
  if (!adapter) fail('No WebGPU adapter is available');
  const device = await adapter.requestDevice();
  const packed = makePackedCases();
  const inputBytes = packed.byteLength;
  const outputBytes = cases.length * 16;
  if (device.limits.maxStorageBuffersPerShaderStage < 2 ||
      inputBytes > device.limits.maxStorageBufferBindingSize ||
      outputBytes > device.limits.maxStorageBufferBindingSize ||
      inputBytes > device.limits.maxBufferSize ||
      outputBytes > device.limits.maxBufferSize ||
      Math.ceil(cases.length / 32) > device.limits.maxComputeWorkgroupsPerDimension) {
    device.destroy();
    fail('GPU device limits do not support the normal-map fixture buffers/dispatch.');
  }

  let inputBuffer: GPUBuffer | undefined;
  let outputBuffer: GPUBuffer | undefined;
  let readback: GPUBuffer | undefined;
  try {
    device.pushErrorScope('validation');
    device.pushErrorScope('out-of-memory');
    inputBuffer = device.createBuffer({
      label: 'normal map fixture inputs',
      size: inputBytes,
      usage: STORAGE | COPY_DST,
    });
    outputBuffer = device.createBuffer({
      label: 'normal map fixture GPU output',
      size: outputBytes,
      usage: STORAGE | COPY_SRC,
    });
    readback = device.createBuffer({
      label: 'normal map fixture readback',
      size: outputBytes,
      usage: COPY_DST | MAP_READ,
    });
    device.queue.writeBuffer(inputBuffer, 0, packed);
    const memoryError = device.popErrorScope();
    const validationError = device.popErrorScope();
    const scopeErrors = await Promise.all([memoryError, validationError]);
    if (scopeErrors.some(Boolean)) fail('Buffer setup failed GPU validation/OOM scope: ' +
      scopeErrors.filter(Boolean).map(error => error!.message).join('; '));

    const module = device.createShaderModule({ label: 'glTF normal-map conversion WGSL', code: entryPoint });
    const info = await module.getCompilationInfo();
    const compileErrors = info.messages.filter(message => message.type === 'error');
    if (compileErrors.length) fail('WGSL compilation failed: ' + compileErrors.map(error => error.message).join('; '));
    const pipeline = await device.createComputePipelineAsync({
      label: 'glTF normal-map conversion fixture',
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inputBuffer } },
        { binding: 1, resource: { buffer: outputBuffer } },
      ],
    });
    device.pushErrorScope('validation');
    const encoder = device.createCommandEncoder({ label: 'normal map conversion fixture encoder' });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(cases.length / 32));
    pass.end();
    encoder.copyBufferToBuffer(outputBuffer, 0, readback, 0, outputBytes);
    device.queue.submit([encoder.finish()]);
    const dispatchError = await device.popErrorScope();
    if (dispatchError) fail('Normal-map GPU validation failed: ' + dispatchError.message);

    await readback.mapAsync(GPUMapMode.READ);
    const gpu = new Float32Array(readback.getMappedRange().slice(0));
    let maximumError = 0;
    let maximumCase = '';
    for (let index = 0; index < cases.length; index += 1) {
      const expected = evaluateTerraGltfNormalMap(cases[index]!.input);
      for (let component = 0; component < 3; component += 1) {
        const actualValue = gpu[index * 4 + component]!;
        const expectedValue = expected[component]!;
        if (!Number.isFinite(actualValue) || !Number.isFinite(expectedValue)) {
          fail(cases[index]!.name + ' produced a non-finite component ' + component);
        }
        const error = Math.abs(actualValue - expectedValue);
        if (error > maximumError) {
          maximumError = error;
          maximumCase = cases[index]!.name;
        }
        if (error > TOLERANCE) {
          fail(cases[index]!.name + ' component ' + component + ' GPU=' + actualValue +
            ', CPU=' + expectedValue + ', delta=' + error);
        }
      }
    }
    return 'PASS: CPU/WGSL tangent-space normal mapping matched ' + cases.length +
      ' cases; max component delta=' + maximumError.toExponential(3) +
      ' (' + maximumCase + '), including normalScale, tangent.w, mirrored orientation, degenerate and non-finite inputs.';
  } finally {
    if (readback?.mapState === 'mapped') readback.unmap();
    try { readback?.destroy(); } catch { /* device loss */ }
    try { outputBuffer?.destroy(); } catch { /* device loss */ }
    try { inputBuffer?.destroy(); } catch { /* device loss */ }
    try { device.destroy(); } catch { /* device loss */ }
  }
}

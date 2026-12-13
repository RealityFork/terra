import {
  TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY,
  type TerraGltfSheenDirectionalAlbedoLut,
} from './gltf-sheen-directional-albedo-lut.ts';
import {
  createTerraGltfSheenDirectionalAlbedoGpuResources,
  terraGltfSheenDirectionalAlbedoWgsl,
  type TerraGltfSheenDirectionalAlbedoGpuResources,
} from './gltf-sheen-directional-albedo-gpu.ts';
import {
  TERRA_GLTF_SHEEN_WGSL,
  type TerraGltfSheenInput,
} from './gltf-sheen.ts';

const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const MAX_RECORDS = 4096;
const INPUT_STRIDE_FLOATS = 24;
const INPUT_STRIDE_BYTES = INPUT_STRIDE_FLOATS * 4;
const OUTPUT_STRIDE_BYTES = 32;
const MAX_TOTAL_BYTES = 2 * 1024 * 1024;

export class TerraGltfSheenLutDirectGpuError extends Error {
  constructor(message: string, cause?: unknown) {
    super(message, cause === undefined ? undefined : { cause });
    this.name = 'TerraGltfSheenLutDirectGpuError';
  }
}

export interface TerraGltfSheenLutDirectGpuPass {
  readonly capacity: number;
  readonly inputCount: number;
  readonly inputBuffer: GPUBuffer;
  /** Two vec4<f32> per record: (radiance.rgb, Eview), then (Elight, NdotV, NdotL, 1). */
  readonly outputBuffer: GPUBuffer;
  readonly lutResources: TerraGltfSheenDirectionalAlbedoGpuResources;
  setInputs(inputs: readonly TerraGltfSheenInput[]): number;
  /** Encodes the LUT sampling and glTF sheen direct helper; no queue submit or readback. */
  encode(encoder: GPUCommandEncoder): void;
  /** Idempotently disposes pass buffers and owned LUT resources. */
  dispose(): void;
}

export const TERRA_GLTF_SHEEN_LUT_DIRECT_GPU_POLICY = Object.freeze({
  maxRecords: MAX_RECORDS,
  maxTotalOwnedBytes: MAX_TOTAL_BYTES,
  inputStrideBytes: INPUT_STRIDE_BYTES,
  outputStrideBytes: OUTPUT_STRIDE_BYTES,
  dispatchWorkgroupSize: 64,
  lutSource: 'R32Float row-major table plus explicit nonuniform NdotV/roughness storage axes',
  sheen: 'WGSL calls terraGltfSheenDirect using LUT bilinear E(N·V) and E(N·L)',
  queue: 'LUT upload queue writes precede caller setInputs writes and subsequent submissions; no implicit submit/readback/wait',
  grazingReferenceCaveat: TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.grazingReferenceCaveat,
});

const COMPUTE_WGSL = `
struct TerraSheenRecord {
  baseRadiance: vec4<f32>,
  incidentRadiance: vec4<f32>,
  sheenColorRoughness: vec4<f32>,
  normal: vec4<f32>,
  viewDirection: vec4<f32>,
  lightDirection: vec4<f32>,
};
struct TerraSheenRecords { values: array<TerraSheenRecord>, };
struct TerraSheenResult {
  radianceAndViewAlbedo: vec4<f32>,
  lightAlbedoAndCosines: vec4<f32>,
};
struct TerraSheenResults { values: array<TerraSheenResult>, };
struct TerraSheenCount { value: u32, padding0: u32, padding1: u32, padding2: u32, };

@group(0) @binding(3) var<storage, read> terraSheenRecords: TerraSheenRecords;
@group(0) @binding(4) var<storage, read_write> terraSheenResults: TerraSheenResults;
@group(0) @binding(5) var<uniform> terraSheenCount: TerraSheenCount;

${TERRA_GLTF_SHEEN_WGSL}
${terraGltfSheenDirectionalAlbedoWgsl(0, 0)}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) invocation: vec3<u32>) {
  let recordIndex = invocation.x;
  if (recordIndex >= terraSheenCount.value) { return; }
  let record = terraSheenRecords.values[recordIndex];
  let normal = terraGltfSheenSafeNormalize(record.normal.xyz);
  let view = terraGltfSheenSafeNormalize(record.viewDirection.xyz);
  let light = terraGltfSheenSafeNormalize(record.lightDirection.xyz);
  let noV = clamp(dot(normal, view), 0.0, 1.0);
  let noL = clamp(dot(normal, light), 0.0, 1.0);
  let roughness = record.sheenColorRoughness.w;
  let albedoView = terraSampleSheenDirectionalAlbedo(noV, roughness);
  let albedoLight = terraSampleSheenDirectionalAlbedo(noL, roughness);
  let radiance = terraGltfSheenDirect(
    record.baseRadiance.xyz,
    record.incidentRadiance.xyz,
    record.sheenColorRoughness.xyz,
    roughness,
    record.normal.xyz,
    record.viewDirection.xyz,
    record.lightDirection.xyz,
    albedoView,
    albedoLight,
  );
  terraSheenResults.values[recordIndex] = TerraSheenResult(
    vec4<f32>(radiance, albedoView),
    vec4<f32>(albedoLight, noV, noL, 1.0),
  );
}
`;

function readRgb(value: readonly number[], label: string, maximum: number): readonly [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfSheenLutDirectGpuError(label + ' must be an RGB tuple');
  }
  for (let index = 0; index < 3; index += 1) {
    const component = value[index]!;
    if (!Number.isFinite(component) || component < 0 || component > maximum ||
        !Number.isFinite(Math.fround(component))) {
      throw new TerraGltfSheenLutDirectGpuError(label + ' must contain finite values in [0,' + maximum + ']');
    }
  }
  return [value[0]!, value[1]!, value[2]!];
}

function readDirection(value: readonly number[], label: string): readonly [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraGltfSheenLutDirectGpuError(label + ' must be a vec3 tuple');
  }
  for (let index = 0; index < 3; index += 1) {
    const component = value[index]!;
    if (!Number.isFinite(component) || Math.abs(component) > 1e20 ||
        !Number.isFinite(Math.fround(component))) {
      throw new TerraGltfSheenLutDirectGpuError(label + ' components must be finite with magnitude at most 1e20');
    }
  }
  return [value[0]!, value[1]!, value[2]!];
}

export function packTerraGltfSheenLutDirectInputs(
  inputs: readonly TerraGltfSheenInput[],
  capacity = MAX_RECORDS,
): Float32Array<ArrayBuffer> {
  if (!Array.isArray(inputs)) throw new TerraGltfSheenLutDirectGpuError('inputs must be an array');
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > MAX_RECORDS) {
    throw new TerraGltfSheenLutDirectGpuError('capacity must be a safe integer in [1,' + MAX_RECORDS + ']');
  }
  if (inputs.length > capacity) throw new TerraGltfSheenLutDirectGpuError('input count exceeds configured capacity');
  const packed = new Float32Array(new ArrayBuffer(inputs.length * INPUT_STRIDE_BYTES));
  for (let index = 0; index < inputs.length; index += 1) {
    const record = inputs[index]!;
    if (record === null || typeof record !== 'object') {
      throw new TerraGltfSheenLutDirectGpuError('input record ' + index + ' must be an object');
    }
    const base = readRgb(record.baseLayerRadiance, 'baseLayerRadiance', 1e20);
    const incident = readRgb(record.incidentRadiance, 'incidentRadiance', 1e20);
    const color = readRgb(record.sheenColor, 'sheenColor', 1);
    const roughness = record.sheenRoughness;
    if (!Number.isFinite(roughness) || roughness < 0 || roughness > 1 ||
        !Number.isFinite(Math.fround(roughness))) {
      throw new TerraGltfSheenLutDirectGpuError('sheenRoughness must be finite and in [0,1]');
    }
    const normal = readDirection(record.normal, 'normal');
    const view = readDirection(record.viewDirection, 'viewDirection');
    const light = readDirection(record.lightDirection, 'lightDirection');
    const offset = index * INPUT_STRIDE_FLOATS;
    packed.set([base[0], base[1], base[2], 0], offset);
    packed.set([incident[0], incident[1], incident[2], 0], offset + 4);
    packed.set([color[0], color[1], color[2], roughness], offset + 8);
    packed.set([normal[0], normal[1], normal[2], 0], offset + 12);
    packed.set([view[0], view[1], view[2], 0], offset + 16);
    packed.set([light[0], light[1], light[2], 0], offset + 20);
  }
  return packed;
}

function errorText(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error !== null && typeof error === 'object' && 'message' in error && typeof error.message === 'string') return error.message;
  return String(error);
}

async function withGpuScopes<T>(device: GPUDevice, operation: () => T): Promise<T> {
  let validation = false;
  let outOfMemory = false;
  let operationFailed = false;
  let operationError: unknown;
  let value!: T;
  const scopeErrors: unknown[] = [];
  try {
    device.pushErrorScope('validation');
    validation = true;
    device.pushErrorScope('out-of-memory');
    outOfMemory = true;
    value = operation();
  } catch (error) {
    operationFailed = true;
    operationError = error;
  }
  const pending: Promise<GPUError | null>[] = [];
  if (outOfMemory) {
    outOfMemory = false;
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  if (validation) {
    validation = false;
    try { pending.push(device.popErrorScope()); } catch (error) { scopeErrors.push(error); }
  }
  for (const result of await Promise.allSettled(pending)) {
    if (result.status === 'rejected') scopeErrors.push(result.reason);
    else if (result.value) scopeErrors.push(result.value);
  }
  if (operationFailed || scopeErrors.length > 0) {
    const reason = operationFailed ? errorText(operationError) : scopeErrors.map(errorText).join('; ');
    throw new TerraGltfSheenLutDirectGpuError(
      'Sheen LUT direct GPU setup failed: ' + reason,
      operationFailed ? operationError : scopeErrors[0],
    );
  }
  return value;
}

/** Creates one GPU-resident LUT→sheen direct pass. No viewer or CPU readback is involved. */
export async function createTerraGltfSheenLutDirectGpuPass(
  device: GPUDevice,
  lut: TerraGltfSheenDirectionalAlbedoLut,
  options: { readonly capacity?: number } = {},
): Promise<TerraGltfSheenLutDirectGpuPass> {
  const capacity = options.capacity ?? 64;
  if (!Number.isSafeInteger(capacity) || capacity < 1 || capacity > MAX_RECORDS) {
    throw new TerraGltfSheenLutDirectGpuError('capacity must be a safe integer in [1,' + MAX_RECORDS + ']');
  }
  const inputBytes = capacity * INPUT_STRIDE_BYTES;
  const outputBytes = capacity * OUTPUT_STRIDE_BYTES;
  const ownedBytes = inputBytes + outputBytes + 16;
  if (!Number.isSafeInteger(ownedBytes) || ownedBytes > MAX_TOTAL_BYTES) {
    throw new TerraGltfSheenLutDirectGpuError('pass buffers exceed the bounded allocation budget');
  }
  if (!device?.limits || device.limits.maxStorageBuffersPerShaderStage < 4 ||
      device.limits.maxUniformBuffersPerShaderStage < 1 ||
      device.limits.maxSampledTexturesPerShaderStage < 1 ||
      inputBytes > device.limits.maxBufferSize || outputBytes > device.limits.maxBufferSize ||
      inputBytes > device.limits.maxStorageBufferBindingSize ||
      outputBytes > device.limits.maxStorageBufferBindingSize ||
      Math.ceil(capacity / 64) > device.limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraGltfSheenLutDirectGpuError('device limits do not support configured sheen pass capacity');
  }

  let lutResources: TerraGltfSheenDirectionalAlbedoGpuResources | undefined;
  let inputBuffer: GPUBuffer | undefined;
  let outputBuffer: GPUBuffer | undefined;
  let countBuffer: GPUBuffer | undefined;
  let disposed = false;
  let lost = false;
  const disposeOwned = (): void => {
    if (disposed) return;
    disposed = true;
    for (const buffer of [inputBuffer, outputBuffer, countBuffer]) {
      try { buffer?.destroy(); } catch { /* device loss cleanup */ }
    }
    try { lutResources?.dispose(); } catch { /* device loss cleanup */ }
  };
  void device.lost.then(() => {
    lost = true;
    disposeOwned();
  });

  try {
    lutResources = await createTerraGltfSheenDirectionalAlbedoGpuResources(device, lut);
    if (lost) throw new TerraGltfSheenLutDirectGpuError('device was lost while uploading sheen LUT resources');

    const module = device.createShaderModule({ label: 'Terra sheen LUT direct WGSL', code: COMPUTE_WGSL });
    const info = await module.getCompilationInfo();
    const compileErrors = info.messages.filter(message => message.type === 'error');
    if (compileErrors.length) {
      throw new TerraGltfSheenLutDirectGpuError('WGSL compilation failed: ' +
        compileErrors.map(error => error.message).join('; '));
    }

    const created = await withGpuScopes(device, () => {
      inputBuffer = device.createBuffer({
        label: 'Terra sheen LUT direct inputs',
        size: inputBytes,
        usage: STORAGE | COPY_DST,
      });
      outputBuffer = device.createBuffer({
        label: 'Terra sheen LUT direct output',
        size: outputBytes,
        usage: STORAGE | COPY_SRC,
      });
      countBuffer = device.createBuffer({
        label: 'Terra sheen LUT direct active count',
        size: 16,
        usage: UNIFORM | COPY_DST,
      });
      const pipeline = device.createComputePipeline({
        label: 'Terra sheen LUT direct pipeline',
        layout: 'auto',
        compute: { module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        label: 'Terra sheen LUT direct bindings',
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: lutResources!.textureView },
          { binding: 1, resource: { buffer: lutResources!.noVAxisBuffer } },
          { binding: 2, resource: { buffer: lutResources!.roughnessAxisBuffer } },
          { binding: 3, resource: { buffer: inputBuffer! } },
          { binding: 4, resource: { buffer: outputBuffer! } },
          { binding: 5, resource: { buffer: countBuffer! } },
        ],
      });
      return { pipeline, bindGroup };
    });
    if (lost) throw new TerraGltfSheenLutDirectGpuError('device was lost while creating sheen pass');

    let inputCount = 0;
    const pass: TerraGltfSheenLutDirectGpuPass = {
      capacity,
      get inputCount(): number { return inputCount; },
      get inputBuffer(): GPUBuffer { return inputBuffer!; },
      get outputBuffer(): GPUBuffer { return outputBuffer!; },
      get lutResources(): TerraGltfSheenDirectionalAlbedoGpuResources { return lutResources!; },
      setInputs(inputs): number {
        if (disposed) throw new TerraGltfSheenLutDirectGpuError('pass has been disposed');
        const packed = packTerraGltfSheenLutDirectInputs(inputs, capacity);
        if (packed.byteLength > 0) device.queue.writeBuffer(inputBuffer!, 0, packed);
        const countData = new Uint32Array(new ArrayBuffer(16));
        countData[0] = inputs.length;
        device.queue.writeBuffer(countBuffer!, 0, countData);
        inputCount = inputs.length;
        return inputCount;
      },
      encode(encoder): void {
        if (disposed) throw new TerraGltfSheenLutDirectGpuError('pass has been disposed');
        if (encoder === null || typeof encoder !== 'object') {
          throw new TerraGltfSheenLutDirectGpuError('encoder must be a GPUCommandEncoder');
        }
        if (inputCount === 0) return;
        const compute = encoder.beginComputePass({ label: 'Terra sheen LUT direct compute' });
        compute.setPipeline(created.pipeline);
        compute.setBindGroup(0, created.bindGroup);
        compute.dispatchWorkgroups(Math.ceil(inputCount / 64));
        compute.end();
      },
      dispose: disposeOwned,
    };
    return pass;
  } catch (error) {
    disposeOwned();
    if (error instanceof TerraGltfSheenLutDirectGpuError) throw error;
    throw new TerraGltfSheenLutDirectGpuError(errorText(error), error);
  }
}

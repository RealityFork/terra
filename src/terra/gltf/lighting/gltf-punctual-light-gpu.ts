/**
 * Bounded scene-data to GPU storage-buffer adapter for parsed KHR_lights_punctual.
 * It consumes caller-precomputed node world matrices; it does not build
 * transforms, attach a shader pipeline, integrate the viewer, or render.
 * Buffer ABI: 16-byte u32 header [count, capacity, version=1, reserved=0],
 * followed by capacity 80-byte records. Each record has position/range,
 * transformed emission direction/inner cone, color/intensity, u32 kind, and
 * outer-cone angle in aligned vec4 slots. Range 0 means omitted/infinite.
 */
import { adaptGltfPunctualLights, type PreparedWorldMatrices } from './gltf-punctual-light-adapter.ts';
import type { PunctualLighting } from '../../lighting/punctual-lighting.ts';

export const TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES = 16;
export const TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES = 80;
export const TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT = 256;
export const TERRA_GLTF_PUNCTUAL_LIGHT_GPU_LAYOUT_VERSION = 1;
const STORAGE = 0x80;
const COPY_DST = 0x08;

function gpuBytes(data: Uint8Array): Uint8Array<ArrayBuffer> {
  const copy = new Uint8Array(new ArrayBuffer(data.byteLength));
  copy.set(data);
  return copy;
}

export type TerraGltfPunctualLightGpuKind = 0 | 1 | 2;
export interface TerraGltfPunctualLightGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxStorageBuffersPerShaderStage: number;
}
export interface TerraGltfPunctualLightGpuCapacity {
  readonly count: number;
  readonly byteLength: number;
}
export interface PreparedGltfPunctualLightGpuData {
  readonly capacity: number;
  readonly lightCount: number;
  readonly byteLength: number;
  readonly data: Uint8Array;
}
export type TerraGltfPunctualLightGpuStatus = 'ready' | 'device-lost' | 'disposed';
export interface TerraGltfPunctualLightGpuBuffer {
  readonly buffer: GPUBuffer;
  readonly capacity: number;
  readonly lightCount: number;
  readonly byteLength: number;
  readonly status: TerraGltfPunctualLightGpuStatus;
  readonly error: unknown;
  update(document: unknown, worldMatrices: PreparedWorldMatrices): number;
  dispose(): Promise<void>;
}
export class TerraGltfPunctualLightGpuError extends Error {
  constructor(message: string) { super(message); this.name = 'TerraGltfPunctualLightGpuError'; }
}
function fail(message: string): never { throw new TerraGltfPunctualLightGpuError(message); }

export function validateTerraGltfPunctualLightGpuCapacity(
  capacity: number,
  limits: TerraGltfPunctualLightGpuLimits,
): TerraGltfPunctualLightGpuCapacity {
  if (!Number.isSafeInteger(capacity) || capacity < 0 || capacity > TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT) {
    fail('light capacity must be an integer in [0, ' + TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT + ']');
  }
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isSafeInteger(value) || value < 1) fail(name + ' must be a positive safe integer');
  }
  if (limits.maxStorageBuffersPerShaderStage < 1) fail('device must allow at least one storage buffer per shader stage');
  const byteLength = TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES + capacity * TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES;
  if (!Number.isSafeInteger(byteLength) || byteLength > limits.maxBufferSize || byteLength > limits.maxStorageBufferBindingSize) {
    fail('punctual-light buffer exceeds device buffer or storage-binding limits');
  }
  return Object.freeze({ count: capacity, byteLength });
}

function f32(value: number, label: string): number {
  const result = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(result)) fail(label + ' must be finite and representable as Float32');
  return result;
}
function vector3(value: readonly number[], label: string): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) fail(label + ' must contain three values');
  return [f32(value[0]!, label + '[0]'), f32(value[1]!, label + '[1]'), f32(value[2]!, label + '[2]')];
}

/** Prepare complete zero-padded data. Excess bindings fail; lights are never silently truncated. */
export function prepareGltfPunctualLightGpuData(
  document: unknown,
  worldMatrices: PreparedWorldMatrices,
  capacity?: number,
): PreparedGltfPunctualLightGpuData {
  const lights = adaptGltfPunctualLights(document, worldMatrices);
  const resolvedCapacity = capacity ?? lights.length;
  if (!Number.isSafeInteger(resolvedCapacity) || resolvedCapacity < 0 ||
      resolvedCapacity > TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT) {
    fail('light capacity must be an integer in [0, ' + TERRA_GLTF_PUNCTUAL_LIGHT_GPU_MAX_COUNT + ']');
  }
  if (lights.length > resolvedCapacity) {
    fail('scene binds ' + lights.length + ' lights but GPU capacity is ' + resolvedCapacity + '; refusing to truncate');
  }
  const byteLength = TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES + resolvedCapacity * TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES;
  const backing = new ArrayBuffer(byteLength);
  const bytes = new Uint8Array(backing);
  const floats = new Float32Array(backing);
  const words = new Uint32Array(backing);
  words[0] = lights.length;
  words[1] = resolvedCapacity;
  words[2] = TERRA_GLTF_PUNCTUAL_LIGHT_GPU_LAYOUT_VERSION;

  for (let index = 0; index < lights.length; index += 1) {
    const light: PunctualLighting = lights[index]!;
    const base = TERRA_GLTF_PUNCTUAL_LIGHT_GPU_HEADER_BYTES / 4 + index * (TERRA_GLTF_PUNCTUAL_LIGHT_GPU_RECORD_BYTES / 4);
    const kind: TerraGltfPunctualLightGpuKind = light.type === 'directional' ? 0 : light.type === 'point' ? 1 : 2;
    const position: [number, number, number] = light.type === 'directional' ? [0, 0, 0] : vector3(light.position, 'light position');
    const direction: [number, number, number] = light.type === 'point' ? [0, 0, 0] : vector3(light.emissionDirection, 'light emission direction');
    const range = light.type === 'directional' ? 0 : light.range ?? 0;
    const floatRange = range === 0 ? 0 : f32(range, 'light range');
    if (floatRange !== 0 && floatRange < 1.1754943508222875e-38) fail('light range must remain positive-normal in Float32');
    let inner = 0;
    let outer = 0;
    if (light.type === 'spot') {
      inner = f32(light.innerConeAngle, 'spot inner cone angle');
      outer = f32(light.outerConeAngle, 'spot outer cone angle');
      if (inner < 0 || outer > Math.fround(Math.PI / 2) || !(outer > inner)) {
        fail('spot cone angles must remain 0 <= inner < outer <= PI/2 in Float32');
      }
    }
    const color = vector3(light.color, 'light color');
    const intensity = f32(light.intensity, 'light intensity');
    const offset = base;
    floats[offset] = position[0]; floats[offset + 1] = position[1]; floats[offset + 2] = position[2]; floats[offset + 3] = floatRange;
    floats[offset + 4] = direction[0]; floats[offset + 5] = direction[1]; floats[offset + 6] = direction[2]; floats[offset + 7] = inner;
    floats[offset + 8] = color[0]; floats[offset + 9] = color[1]; floats[offset + 10] = color[2]; floats[offset + 11] = intensity;
    words[base + 12] = kind;
    floats[offset + 16] = outer;
  }
  return Object.freeze({ capacity: resolvedCapacity, lightCount: lights.length, byteLength, data: bytes });
}

interface LossCell { lost: boolean; disposed: boolean; buffer?: GPUBuffer; }
function observeLoss(lost: Promise<GPUDeviceLostInfo>, cell: LossCell): void {
  void lost.then(() => {
    cell.lost = true;
    try { cell.buffer?.destroy(); } catch { /* device loss or explicit device destruction */ }
    cell.buffer = undefined;
  });
}
class GltfPunctualLightGpuBufferImpl implements TerraGltfPunctualLightGpuBuffer {
  private disposed = false;
  private disposePromise: Promise<void> | undefined;
  private failure: unknown;
  private count: number;
  constructor(
    private readonly device: GPUDevice, private readonly cell: LossCell, readonly buffer: GPUBuffer,
    readonly capacity: number, private readonly size: number, count: number,
  ) { this.count = count; }
  get lightCount(): number { return this.count; }
  get byteLength(): number { return this.size; }
  get status(): TerraGltfPunctualLightGpuStatus {
    if (this.disposed || this.cell.disposed) return 'disposed';
    if (this.cell.lost) return 'device-lost';
    return 'ready';
  }
  get error(): unknown { return this.failure; }
  update(document: unknown, worldMatrices: PreparedWorldMatrices): number {
    if (this.status !== 'ready') fail('cannot update punctual lights while buffer status is ' + this.status);
    try {
      const prepared = prepareGltfPunctualLightGpuData(document, worldMatrices, this.capacity);
      this.device.queue.writeBuffer(this.buffer, 0, gpuBytes(prepared.data));
      this.count = prepared.lightCount;
      this.failure = undefined;
      return this.count;
    } catch (error) {
      // Keep the last buffer bytes intact, but never advertise them as a valid
      // current frame after either CPU preparation or queue upload failed.
      this.failure = error;
      throw error;
    }
  }
  dispose(): Promise<void> {
    if (this.disposePromise) return this.disposePromise;
    if (this.disposed) return Promise.resolve();
    this.disposed = true;
    this.cell.disposed = true;
    this.disposePromise = (async () => {
      try { await this.device.queue.onSubmittedWorkDone(); } catch { /* release after loss */ }
      try { this.buffer.destroy(); } catch { /* already lost/destroyed */ }
      if (this.cell.buffer === this.buffer) this.cell.buffer = undefined;
    })();
    return this.disposePromise;
  }
}

export async function createGltfPunctualLightGpuBuffer(
  device: GPUDevice,
  document: unknown,
  worldMatrices: PreparedWorldMatrices,
  options: { readonly capacity?: number } = {},
): Promise<TerraGltfPunctualLightGpuBuffer> {
  if (!device || !device.limits || !device.queue || !device.lost) fail('a live GPUDevice is required');
  const limits: TerraGltfPunctualLightGpuLimits = {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxStorageBuffersPerShaderStage: device.limits.maxStorageBuffersPerShaderStage,
  };
  const prepared = prepareGltfPunctualLightGpuData(document, worldMatrices, options.capacity);
  const validated = validateTerraGltfPunctualLightGpuCapacity(prepared.capacity, limits);
  if (validated.byteLength !== prepared.byteLength) fail('prepared buffer size does not match capacity');

  const cell: LossCell = { lost: false, disposed: false };
  observeLoss(device.lost, cell);
  let buffer: GPUBuffer | undefined;
  let opened = 0;
  let operationError: unknown;
  try {
    device.pushErrorScope('validation'); opened++;
    device.pushErrorScope('out-of-memory'); opened++;
    buffer = device.createBuffer({ label: 'glTF punctual light storage buffer', size: prepared.byteLength, usage: STORAGE | COPY_DST });
  } catch (error) { operationError = error; }
  const pops: Promise<GPUError | null>[] = [];
  while (opened > 0) {
    opened--;
    try { pops.push(device.popErrorScope()); } catch (error) { pops.push(Promise.reject(error)); }
  }
  const scopeErrors: unknown[] = [];
  for (const settled of await Promise.allSettled(pops)) {
    if (settled.status === 'rejected') scopeErrors.push(settled.reason);
    else if (settled.value) scopeErrors.push(settled.value);
  }
  if (operationError !== undefined || scopeErrors.length > 0 || !buffer || cell.lost) {
    try { buffer?.destroy(); } catch { /* rollback */ }
    const causes = [...(operationError === undefined ? [] : [operationError]), ...scopeErrors];
    if (cell.lost) causes.push(new Error('device lost during punctual-light allocation'));
    throw new TerraGltfPunctualLightGpuError('punctual-light allocation failed: ' +
      causes.map((error) => error instanceof Error ? error.message : String(error)).join('; '));
  }
  try { device.queue.writeBuffer(buffer, 0, gpuBytes(prepared.data)); }
  catch (error) {
    try { buffer.destroy(); } catch { /* rollback */ }
    throw new TerraGltfPunctualLightGpuError('punctual-light initial upload failed: ' +
      (error instanceof Error ? error.message : String(error)));
  }
  cell.buffer = buffer;
  if (cell.lost) {
    try { buffer.destroy(); } catch { /* loss */ }
    cell.buffer = undefined;
    fail('device lost during punctual-light initial upload');
  }
  return new GltfPunctualLightGpuBufferImpl(device, cell, buffer, prepared.capacity, prepared.byteLength, prepared.lightCount);
}

/** Compose after PUNCTUAL_LIGHTING_WGSL; storage layout matches the packer above. */
export const TERRA_GLTF_PUNCTUAL_LIGHT_GPU_WGSL = String.raw`
struct TerraGltfPunctualLightData {
  positionRange: vec4<f32>,
  emissionInner: vec4<f32>,
  colorIntensity: vec4<f32>,
  mode: vec4<u32>,
  cone: vec4<f32>,
};
struct TerraGltfPunctualLightBufferData {
  header: vec4<u32>,
  lights: array<TerraGltfPunctualLightData>,
};
fn terraGltfPunctualLightIncidentFactor(
  light: TerraGltfPunctualLightData,
  point: vec3<f32>
) -> vec4<f32> {
  return punctualIncidentFactor(
    light.mode.x,
    point,
    light.positionRange.xyz,
    light.emissionInner.xyz,
    light.positionRange.w,
    light.emissionInner.w,
    light.cone.x
  );
}
fn terraGltfPunctualLightLambertian(
  light: TerraGltfPunctualLightData,
  point: vec3<f32>,
  normal: vec3<f32>
) -> vec3<f32> {
  let incident = terraGltfPunctualLightIncidentFactor(light, point);
  let cosine = max(dot(normalize(normal), incident.xyz), 0.0);
  return light.colorIntensity.rgb * light.colorIntensity.w * incident.w * cosine;
}
`;

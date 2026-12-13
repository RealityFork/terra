/**
 * Bounded direct directional-light radiance for caller-supplied diffuse patches.
 *
 * This is a standalone direct-light term, not a GI solver. Irradiance is linear
 * RGB at a surface facing the light; the Lambertian outgoing radiance is
 * albedo * irradiance * max(dot(normal, directionToLight), 0) / PI.
 * Explicit triangles are opaque visibility blockers. The ray is bounded to
 * 40,000 world units; with validated patch/triangle coordinates in [-10,000,
 * 10,000], this reaches beyond every possible blocker in this prototype's scene.
 * A 1e-4 origin offset and segment endpoint tolerance avoid self intersections;
 * edge and near-origin cases remain numerically uncertain.
 */
import {
  TERRA_PATCH_GI_MAX_RADIANCE,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_PATCH_STRIDE_FLOATS,
  TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS,
  packTerraPatchGiPatches,
  packTerraPatchGiTriangles,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';

const PI = Math.PI;
const RAY_DISTANCE = 40_000;
const RAY_ORIGIN_EPSILON = 1e-4;
const STORAGE = 0x80;
const COPY_SRC = 0x04;
const COPY_DST = 0x08;
const UNIFORM = 0x40;
const WORKGROUP_SIZE = 64;
const PATCH_BYTES = TERRA_PATCH_GI_PATCH_STRIDE_FLOATS * Float32Array.BYTES_PER_ELEMENT;
const TRIANGLE_BYTES = TERRA_PATCH_GI_TRIANGLE_STRIDE_FLOATS * Float32Array.BYTES_PER_ELEMENT;
const PARAM_BYTES = 48;

export interface TerraDirectionalPatchLight {
  /** Unit direction from a patch toward the light source; normalized by validation. */
  readonly directionToLight: readonly [number, number, number];
  /** Linear RGB irradiance on a surface perpendicular to directionToLight. */
  readonly irradiance: readonly [number, number, number];
}

export class TerraDirectionalPatchLightError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraDirectionalPatchLightError';
  }
}

function vector3(value: unknown, label: string, minimum: number, maximum: number): [number, number, number] {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new TerraDirectionalPatchLightError(label + ' must contain three numbers');
  }
  const values = value.map((component, index) => {
    if (typeof component !== 'number' || !Number.isFinite(component) || component < minimum || component > maximum) {
      throw new TerraDirectionalPatchLightError(label + '[' + index + '] is outside the supported finite range');
    }
    const rounded = Math.fround(component);
    if (!Number.isFinite(rounded)) {
      throw new TerraDirectionalPatchLightError(label + '[' + index + '] is not representable as Float32');
    }
    return rounded;
  });
  return [values[0]!, values[1]!, values[2]!];
}

export function validateTerraDirectionalPatchLight(input: unknown): TerraDirectionalPatchLight {
  if (!input || typeof input !== 'object') {
    throw new TerraDirectionalPatchLightError('light must be an object');
  }
  const light = input as TerraDirectionalPatchLight;
  const direction = vector3(light.directionToLight, 'light.directionToLight', -1e4, 1e4);
  const length = Math.hypot(...direction);
  if (!Number.isFinite(length) || length < 1e-8) {
    throw new TerraDirectionalPatchLightError('light.directionToLight must be nonzero');
  }
  const normalizedDirection = direction.map((component) => Math.fround(component / length)) as [number, number, number];
  const irradiance = vector3(light.irradiance, 'light.irradiance', 0, TERRA_PATCH_GI_MAX_RADIANCE);
  return { directionToLight: normalizedDirection, irradiance };
}

function dot(a: readonly number[], b: readonly number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function subtract(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [a[0]! - b[0]!, a[1]! - b[1]!, a[2]! - b[2]!];
}

function cross(a: readonly number[], b: readonly number[]): [number, number, number] {
  return [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
}

function rayHitsTriangle(origin: readonly number[], direction: readonly number[], triangle: TerraGiTriangle): boolean {
  const edge1 = subtract(triangle.b, triangle.a);
  const edge2 = subtract(triangle.c, triangle.a);
  const p = cross(direction, edge2);
  const determinant = dot(edge1, p);
  if (Math.abs(determinant) < 1e-10) return false;
  const inverse = 1 / determinant;
  const offset = subtract(origin, triangle.a);
  const u = dot(offset, p) * inverse;
  if (u < 0 || u > 1) return false;
  const q = cross(offset, edge1);
  const v = dot(direction, q) * inverse;
  if (v < 0 || u + v > 1) return false;
  const distance = dot(edge2, q) * inverse;
  return distance > RAY_ORIGIN_EPSILON && distance < RAY_DISTANCE - RAY_ORIGIN_EPSILON;
}

export function evaluateTerraDirectionalPatchLightCpu(
  patchesInput: readonly TerraDiffusePatch[],
  trianglesInput: readonly TerraGiTriangle[],
  lightInput: TerraDirectionalPatchLight,
): Float32Array {
  const checked = validateTerraPatchGiInput(patchesInput, trianglesInput);
  const light = validateTerraDirectionalPatchLight(lightInput);
  const output = new Float32Array(checked.patches.length * 3);
  checked.patches.forEach((patch, index) => {
    const cosine = Math.max(dot(patch.normal, light.directionToLight), 0);
    if (cosine === 0) return;
    const origin = [
      patch.center[0] + patch.normal[0] * RAY_ORIGIN_EPSILON,
      patch.center[1] + patch.normal[1] * RAY_ORIGIN_EPSILON,
      patch.center[2] + patch.normal[2] * RAY_ORIGIN_EPSILON,
    ];
    if (checked.triangles.some((triangle) => rayHitsTriangle(origin, light.directionToLight, triangle))) return;
    const scale = cosine / PI;
    for (let channel = 0; channel < 3; channel += 1) {
      const value = Math.fround(patch.albedo[channel]! * light.irradiance[channel]! * scale);
      if (!Number.isFinite(value) || value > TERRA_PATCH_GI_MAX_RADIANCE) {
        throw new TerraDirectionalPatchLightError('direct radiance exceeds supported finite range');
      }
      output[index * 3 + channel] = value;
    }
  });
  return output;
}

export interface TerraDirectionalPatchLightGpuCapacity {
  readonly patchCapacity: number;
  readonly triangleCapacity: number;
  readonly patchBufferBytes: number;
  readonly triangleBufferBytes: number;
  readonly outputBufferBytes: number;
}

export interface TerraDirectionalPatchLightGpuPass {
  readonly capacity: TerraDirectionalPatchLightGpuCapacity;
  /**
   * GPU-resident vec4 direct radiance per patch. Since this output is reused,
   * enqueue any consumer of one result before calling evaluate() again.
   */
  readonly outputBuffer: GPUBuffer;
  /** Queues input writes and dispatch on this device. No readback is performed. */
  evaluate(
    patches: readonly TerraDiffusePatch[],
    triangles: readonly TerraGiTriangle[],
    light: TerraDirectionalPatchLight,
  ): GPUBuffer;
  dispose(): void;
}

const WGSL = `
struct Patch { centerArea: vec4<f32>, normal: vec4<f32>, albedo: vec4<f32>, radiance: vec4<f32> }
struct Triangle { a: vec4<f32>, b: vec4<f32>, c: vec4<f32> }
struct Params { counts: vec4<u32>, directionToLight: vec4<f32>, irradiance: vec4<f32> }
@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read> triangles: array<Triangle>;
@group(0) @binding(2) var<storage, read_write> outputRadiance: array<vec4<f32>>;
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.14159265358979323846;
const RAY_DISTANCE: f32 = 40000.0;
const RAY_ORIGIN_EPSILON: f32 = 1e-4;

fn blocked(origin: vec3<f32>, direction: vec3<f32>, tri: Triangle) -> bool {
  let edge1 = tri.b.xyz - tri.a.xyz;
  let edge2 = tri.c.xyz - tri.a.xyz;
  let p = cross(direction, edge2);
  let determinant = dot(edge1, p);
  if (abs(determinant) < 1e-10) { return false; }
  let inverse = 1.0 / determinant;
  let offset = origin - tri.a.xyz;
  let u = dot(offset, p) * inverse;
  if (u < 0.0 || u > 1.0) { return false; }
  let q = cross(offset, edge1);
  let v = dot(direction, q) * inverse;
  if (v < 0.0 || u + v > 1.0) { return false; }
  let distance = dot(edge2, q) * inverse;
  return distance > RAY_ORIGIN_EPSILON && distance < RAY_DISTANCE - RAY_ORIGIN_EPSILON;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) globalId: vec3<u32>) {
  let index = globalId.x;
  if (index >= params.counts.x) { return; }
  let surfaceRecord = patches[index];
  let cosine = max(dot(surfaceRecord.normal.xyz, params.directionToLight.xyz), 0.0);
  if (cosine <= 0.0) {
    outputRadiance[index] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    return;
  }
  let origin = surfaceRecord.centerArea.xyz + surfaceRecord.normal.xyz * RAY_ORIGIN_EPSILON;
  for (var triIndex = 0u; triIndex < params.counts.y; triIndex += 1u) {
    if (blocked(origin, params.directionToLight.xyz, triangles[triIndex])) {
      outputRadiance[index] = vec4<f32>(0.0, 0.0, 0.0, 1.0);
      return;
    }
  }
  let scale = cosine / PI;
  outputRadiance[index] = vec4<f32>(surfaceRecord.albedo.xyz * params.irradiance.xyz * scale, 1.0);
}
`;

export interface TerraDirectionalPatchLightGpuLimits {
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
}

function checkCapacity(patches: number, triangles: number, limits: TerraDirectionalPatchLightGpuLimits): TerraDirectionalPatchLightGpuCapacity {
  if (!Number.isSafeInteger(patches) || patches < 1 || patches > TERRA_PATCH_GI_MAX_PATCHES) {
    throw new TerraDirectionalPatchLightError('patchCapacity is outside the supported bound');
  }
  if (!Number.isSafeInteger(triangles) || triangles < 0 || triangles > TERRA_PATCH_GI_MAX_TRIANGLES) {
    throw new TerraDirectionalPatchLightError('triangleCapacity is outside the supported bound');
  }
  const patchBufferBytes = patches * PATCH_BYTES;
  const triangleBufferBytes = Math.max(1, triangles) * TRIANGLE_BYTES;
  const outputBufferBytes = patches * 16;
  const workgroups = Math.ceil(patches / WORKGROUP_SIZE);
  if (patchBufferBytes > limits.maxStorageBufferBindingSize || triangleBufferBytes > limits.maxStorageBufferBindingSize ||
      outputBufferBytes > limits.maxStorageBufferBindingSize || PARAM_BYTES > limits.maxUniformBufferBindingSize ||
      patchBufferBytes > limits.maxBufferSize || triangleBufferBytes > limits.maxBufferSize ||
      outputBufferBytes > limits.maxBufferSize || workgroups > limits.maxComputeWorkgroupsPerDimension) {
    throw new TerraDirectionalPatchLightError('requested capacity exceeds WebGPU device limits');
  }
  return { patchCapacity: patches, triangleCapacity: triangles, patchBufferBytes, triangleBufferBytes, outputBufferBytes };
}

async function scoped<T>(device: GPUDevice, action: () => T): Promise<T> {
  device.pushErrorScope('out-of-memory');
  try {
    device.pushErrorScope('validation');
  } catch (error) {
    const outOfMemory = device.popErrorScope();
    await outOfMemory;
    throw error;
  }
  let value!: T;
  let actionError: unknown;
  try { value = action(); } catch (error) { actionError = error; }
  const validation = device.popErrorScope();
  const oom = device.popErrorScope();
  const [validationError, oomError] = await Promise.all([validation, oom]);
  if (actionError !== undefined) throw actionError;
  if (validationError) throw new TerraDirectionalPatchLightError('GPU validation error: ' + validationError.message);
  if (oomError) throw new TerraDirectionalPatchLightError('GPU allocation error: ' + oomError.message);
  return value;
}

function bufferBytes(values: Float32Array): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(new ArrayBuffer(values.byteLength));
  bytes.set(new Uint8Array(values.buffer, values.byteOffset, values.byteLength));
  return bytes;
}

function packedParams(patchCount: number, triangleCount: number, light: TerraDirectionalPatchLight): ArrayBuffer {
  const buffer = new ArrayBuffer(PARAM_BYTES);
  const u32 = new Uint32Array(buffer);
  const f32 = new Float32Array(buffer);
  u32[0] = patchCount;
  u32[1] = triangleCount;
  f32[4] = light.directionToLight[0];
  f32[5] = light.directionToLight[1];
  f32[6] = light.directionToLight[2];
  f32[8] = light.irradiance[0];
  f32[9] = light.irradiance[1];
  f32[10] = light.irradiance[2];
  return buffer;
}

export async function createTerraDirectionalPatchLightGpuPass(
  device: GPUDevice,
  patchCapacity: number,
  triangleCapacity: number,
): Promise<TerraDirectionalPatchLightGpuPass> {
  const capacity = checkCapacity(patchCapacity, triangleCapacity, {
    maxBufferSize: device.limits.maxBufferSize,
    maxStorageBufferBindingSize: device.limits.maxStorageBufferBindingSize,
    maxUniformBufferBindingSize: device.limits.maxUniformBufferBindingSize,
    maxComputeWorkgroupsPerDimension: device.limits.maxComputeWorkgroupsPerDimension,
  });
  let lost = false;
  void device.lost.then(() => { lost = true; }).catch(() => { lost = true; });
  const assertAvailable = (): void => {
    if (lost) throw new TerraDirectionalPatchLightError('GPU device was lost');
  };
  const owned: GPUBuffer[] = [];
  let output: GPUBuffer | undefined;
  try {
    const patchBuffer = await scoped(device, () => {
      const patch = device.createBuffer({ label: 'directional light patch records', size: capacity.patchBufferBytes, usage: STORAGE | COPY_DST });
      owned.push(patch);
      const triangles = device.createBuffer({ label: 'directional light blocker triangles', size: capacity.triangleBufferBytes, usage: STORAGE | COPY_DST });
      owned.push(triangles);
      output = device.createBuffer({ label: 'directional direct patch radiance', size: capacity.outputBufferBytes, usage: STORAGE | COPY_SRC | COPY_DST });
      owned.push(output);
      const params = device.createBuffer({ label: 'directional light uniforms', size: PARAM_BYTES, usage: UNIFORM | COPY_DST });
      owned.push(params);
      const module = device.createShaderModule({ label: 'direct directional patch light WGSL', code: WGSL });
      return { patch, triangles, params, module };
    });
    assertAvailable();
    const info = await patchBuffer.module.getCompilationInfo();
    assertAvailable();
    const errors = info.messages.filter((item) => item.type === 'error');
    if (errors.length) throw new TerraDirectionalPatchLightError('WGSL compilation failed: ' + errors.map((item) => item.message).join('; '));
    const setup = await scoped(device, () => {
      const pipeline = device.createComputePipeline({
        label: 'direct directional patch light',
        layout: 'auto',
        compute: { module: patchBuffer.module, entryPoint: 'main' },
      });
      const bindGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: patchBuffer.patch } },
          { binding: 1, resource: { buffer: patchBuffer.triangles } },
          { binding: 2, resource: { buffer: output! } },
          { binding: 3, resource: { buffer: patchBuffer.params } },
        ],
      });
      return { pipeline, bindGroup, ...patchBuffer };
    });
    assertAvailable();
    const resultBuffer = output!;
    let disposed = false;
    return {
      capacity,
      outputBuffer: resultBuffer,
      evaluate(patchesInput, trianglesInput, lightInput): GPUBuffer {
        if (disposed) throw new TerraDirectionalPatchLightError('GPU pass has been disposed');
        assertAvailable();
        const checked = validateTerraPatchGiInput(patchesInput, trianglesInput);
        const light = validateTerraDirectionalPatchLight(lightInput);
        if (checked.patches.length > capacity.patchCapacity || checked.triangles.length > capacity.triangleCapacity) {
          throw new TerraDirectionalPatchLightError('input exceeds the configured GPU capacity');
        }
        const packedPatches = packTerraPatchGiPatches(checked.patches);
        const packedTriangles = packTerraPatchGiTriangles(checked.triangles);
        const params = packedParams(checked.patches.length, checked.triangles.length, light);
        device.queue.writeBuffer(setup.patch, 0, bufferBytes(packedPatches));
        device.queue.writeBuffer(setup.triangles, 0, bufferBytes(packedTriangles));
        device.queue.writeBuffer(setup.params, 0, params);
        const encoder = device.createCommandEncoder({ label: 'directional direct patch light' });
        const pass = encoder.beginComputePass({ label: 'visible Lambertian directional illumination' });
        pass.setPipeline(setup.pipeline);
        pass.setBindGroup(0, setup.bindGroup);
        pass.dispatchWorkgroups(Math.ceil(checked.patches.length / WORKGROUP_SIZE));
        pass.end();
        device.queue.submit([encoder.finish()]);
        return resultBuffer;
      },
      dispose(): void {
        if (disposed) return;
        disposed = true;
        for (const buffer of owned) buffer.destroy();
      },
    };
  } catch (error) {
    for (const buffer of owned) {
      try { buffer.destroy(); } catch { /* device loss cleanup */ }
    }
    if (error instanceof TerraDirectionalPatchLightError) throw error;
    throw new TerraDirectionalPatchLightError('Could not initialize GPU pass: ' + (error instanceof Error ? error.message : String(error)));
  }
}

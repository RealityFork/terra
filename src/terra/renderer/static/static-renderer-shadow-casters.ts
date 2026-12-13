import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { mat4 } from '../../../math.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { packWorldShadowCasters } from '../../viewer/lighting/viewer-shadow.ts';

/** Each entry is one selected OPAQUE primitive instance; its geometry is borrowed. */
export interface TerraStaticShadowCasterDraw {
  readonly primitive: StaticPrimitive;
  /** Effective matrix used by the color pass, including any instance override. */
  readonly worldMatrix: ArrayLike<number>;
  /** Missing retains the legacy two-sided caster behavior. */
  readonly doubleSided?: boolean;
}

export interface TerraStaticShadowCasterRange {
  readonly firstVertex: number;
  readonly vertexCount: number;
  readonly doubleSided: boolean;
  readonly mirrored: boolean;
}

export interface TerraStaticShadowCasterInput {
  readonly gpuLifetime?: StaticRendererGpuLifetime;
  readonly draws: readonly TerraStaticShadowCasterDraw[];
  /** Includes the aggregate packed array and largest temporary primitive array. */
  readonly maxCpuBytes: number;
  /** Logical size of the single world-space GPU vertex buffer. */
  readonly maxGpuBytes: number;
  readonly isCurrent: () => boolean;
}

export type TerraStaticShadowCasterResult =
  | Readonly<{
      state: 'ready';
      vertexBuffer: GPUBuffer;
      vertexCount: number;
      drawRanges: readonly TerraStaticShadowCasterRange[];
      center: readonly [number, number, number];
      radius: number;
      /** Fence before destroying; borrowed source geometry remains caller-owned. */
      dispose(): Promise<void>;
    }>
  | Readonly<{ state: 'fallback'; reason: string }>;

/**
 * Fit a WebGPU [0,1] depth orthographic map around the complete caster sphere.
 * lightToSource points from the surface toward the directional light source.
 */
export function fitTerraStaticDirectionalShadow(
  center: readonly [number, number, number],
  radius: number,
  lightToSource: ArrayLike<number>,
): Float32Array {
  if (center.length !== 3 || center.some(value => !Number.isFinite(value)) ||
      !Number.isFinite(radius) || radius <= 0 || !lightToSource || lightToSource.length !== 3) {
    throw new RangeError('shadow bounds and light direction must be finite');
  }
  const x = lightToSource[0]!, y = lightToSource[1]!, z = lightToSource[2]!;
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length <= 1e-12) throw new RangeError('shadow light direction must be nonzero');
  const direction = [x / length, y / length, z / length];
  const eye = new Float32Array(center.map((value, axis) => value + direction[axis]! * radius * 2.5));
  const target = new Float32Array(center);
  if (eye.some(value => !Number.isFinite(value)) || target.some(value => !Number.isFinite(value)) ||
      eye.every((value, axis) => value === target[axis])) throw new RangeError('shadow bounds are not representable');
  const view = mat4.create();
  const up: [number, number, number] = Math.abs(direction[1]!) > 0.95 ? [0, 0, 1] : [0, 1, 0];
  mat4.lookAt(view, eye, target, up);
  const projection = mat4.create();
  projection.fill(0);
  const half = radius * 1.35, near = radius * 0.05, far = radius * 5;
  projection[0] = 1 / half;
  projection[5] = 1 / half;
  projection[10] = 1 / (near - far);
  projection[14] = near / (near - far);
  projection[15] = 1;
  const result = mat4.create();
  mat4.multiply(result, projection, view);
  if (result.some(value => !Number.isFinite(value))) throw new RangeError('shadow matrix is not finite');
  // Reject precision loss if the Float32 matrix cannot contain the whole sphere.
  for (let axis = 0; axis < 3; axis += 1) {
    const midpoint = result[axis]! * center[0] + result[4 + axis]! * center[1] +
      result[8 + axis]! * center[2] + result[12 + axis]!;
    const extent = radius * Math.hypot(result[axis]!, result[4 + axis]!, result[8 + axis]!);
    const lower = axis === 2 ? 0 : -1;
    if (!Number.isFinite(midpoint + extent) || midpoint - extent < lower || midpoint + extent > 1) {
      throw new RangeError('shadow matrix cannot conservatively cover caster bounds');
    }
  }
  return result;
}

const MAX_CASTERS = 4096;
function fallback(reason: string): TerraStaticShadowCasterResult {
  return Object.freeze({ state: 'fallback', reason });
}

/**
 * Pack one scene-owned world-space caster stream for the existing directional
 * shadow pass. Caller excludes unsupported material/deformation modes, supplies
 * the same effective matrices as color, and invalidates on every transform change.
 */
export async function createTerraStaticShadowCasters(
  device: GPUDevice,
  input: TerraStaticShadowCasterInput,
): Promise<TerraStaticShadowCasterResult> {
  const gpuLifetime = input.gpuLifetime ?? createStaticRendererGpuLifetime(device);
  if (!input || !Array.isArray(input.draws) || input.draws.length < 1 ||
      input.draws.length > MAX_CASTERS || typeof input.isCurrent !== 'function' ||
      !Number.isSafeInteger(input.maxCpuBytes) || input.maxCpuBytes < 1 ||
      !Number.isSafeInteger(input.maxGpuBytes) || input.maxGpuBytes < 1 ||
      !Number.isSafeInteger(device?.limits?.maxBufferSize) || device.limits.maxBufferSize < 1) {
    return fallback('invalid shadow caster input or limits');
  }
  let buffer: GPUBuffer | undefined;
  let committed = false;
  try {
    const draws = input.draws.map(draw => {
      if (!draw?.primitive || !draw.worldMatrix || draw.worldMatrix.length !== 16) throw new Error('invalid caster draw');
      const matrix = Float32Array.from(draw.worldMatrix);
      if (matrix.some(value => !Number.isFinite(value)) ||
          matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1) {
        throw new Error('caster matrix must be finite and affine');
      }
      if (draw.doubleSided !== undefined && typeof draw.doubleSided !== 'boolean') throw new Error('invalid caster sidedness');
      return { primitive: draw.primitive, worldMatrix: matrix, doubleSided: draw.doubleSided ?? true,
        mirrored: determinant3x3(matrix) < 0 };
    });
    let totalBytes = 0;
    let largestBytes = 0;
    for (const draw of draws) {
      const { positions, indices } = draw.primitive;
      if (!(positions instanceof Float32Array) || !(indices instanceof Uint32Array) ||
          positions.length < 3 || positions.length % 3 || indices.length < 3 || indices.length % 3) {
        throw new Error('caster geometry must contain indexed POSITION triangles');
      }
      const bytes = indices.length * 12;
      if (!Number.isSafeInteger(bytes) || !Number.isSafeInteger(totalBytes + bytes)) throw new Error('caster size overflow');
      totalBytes += bytes;
      largestBytes = Math.max(largestBytes, bytes);
    }
    if (totalBytes > input.maxGpuBytes || totalBytes > device.limits.maxBufferSize ||
        !Number.isSafeInteger(totalBytes + largestBytes) || totalBytes + largestBytes > input.maxCpuBytes) {
      return fallback('shadow caster data exceeds CPU, GPU or device budget');
    }
    if (!input.isCurrent()) return fallback('stale shadow scene');
    const packed = new Float32Array(totalBytes / 4);
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    let offset = 0;
    const drawRanges: TerraStaticShadowCasterRange[] = [];
    for (const draw of draws) {
      const result = packWorldShadowCasters([{
        positions: draw.primitive.positions, indices: draw.primitive.indices, worldMatrix: draw.worldMatrix,
      }])[0];
      if (!result) throw new Error('caster has no triangles');
      for (let i = 0; i < result.positions.length; i += 1) {
        const value = result.positions[i]!;
        if (!Number.isFinite(value)) throw new Error('caster position exceeds finite Float32 range');
        const axis = i % 3;
        min[axis] = Math.min(min[axis]!, value);
        max[axis] = Math.max(max[axis]!, value);
      }
      packed.set(result.positions, offset);
      drawRanges.push(Object.freeze({ firstVertex: offset / 3, vertexCount: result.positions.length / 3,
        doubleSided: draw.doubleSided, mirrored: draw.mirrored }));
      offset += result.positions.length;
    }
    const center = min.map((value, axis) => (value + max[axis]!) / 2) as [number, number, number];
    const radius = Math.hypot(max[0]! - min[0]!, max[1]! - min[1]!, max[2]! - min[2]!) / 2;
    if (!Number.isFinite(radius) || radius <= 0) throw new Error('shadow caster bounds must be finite and nonzero');
    if (!input.isCurrent()) return fallback('stale shadow scene');
    let scopeCount = 0;
    let uploadError: unknown;
    try {
      device.pushErrorScope('validation'); scopeCount += 1;
      device.pushErrorScope('out-of-memory'); scopeCount += 1;
      buffer = device.createBuffer({ label: 'Terra static directional shadow casters', size: totalBytes,
        usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(buffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
    } catch (error) { uploadError = error; }
    const pending: Promise<GPUError | null>[] = [];
    while (scopeCount > 0) {
      scopeCount -= 1;
      try { pending.push(device.popErrorScope()); } catch (error) { uploadError ??= error; }
    }
    const scopes = await Promise.allSettled(pending);
    if (uploadError) throw uploadError;
    for (const scope of scopes) {
      if (scope.status === 'rejected') throw scope.reason;
      if (scope.value) throw new Error(scope.value.message);
    }
    if (!buffer || !input.isCurrent()) return fallback('stale shadow scene');
    const owned = buffer;
    let disposal: Promise<void> | undefined;
    committed = true;
    return Object.freeze({
      state: 'ready', vertexBuffer: owned, vertexCount: packed.length / 3, drawRanges: Object.freeze(drawRanges),
      center: Object.freeze(center), radius,
      dispose() {
        return disposal ??= (async () => {
          await gpuLifetime.waitForSafeGpuRetirement();
          owned.destroy();
        })();
      },
    });
  } catch (error) {
    return fallback(error instanceof Error ? error.message : String(error));
  } finally {
    if (buffer && !committed) {
      await gpuLifetime.waitForSafeGpuRetirement();
      try { buffer.destroy(); } catch { /* Device may already be lost. */ }
    }
  }
}

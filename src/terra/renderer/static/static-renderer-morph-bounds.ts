import type { TerraStaticGlbRendererWorldBounds } from './static-renderer-world-bounds.ts';
import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

export interface TerraMorphBoundsDraw {
  readonly positions: GPUBuffer;
  readonly vertexCount: number;
  readonly modelMatrix: ArrayLike<number>;
  readonly gateBuffer: GPUBuffer;
  readonly indexCount: number;
}

export interface TerraMorphBoundsReadback {
  /** Call once immediately after submitting the encoder containing these copies. */
  finish(): Promise<TerraStaticGlbRendererWorldBounds>;
  /** Only valid if the encoder has not been submitted. */
  cancel(): void;
}

/**
 * Records one bounded readback for a committed morph+skin pose. This camera-fit
 * estimate is not a proven conservative bound for GPU occlusion/culling.
 * The caller must submit the encoder in the same JavaScript turn and hold
 * source buffers through that submission.
 */
export function createTerraMorphBoundsReadback(
  device: GPUDevice, encoder: GPUCommandEncoder, draws: readonly TerraMorphBoundsDraw[],
  options: { readonly maxBytes: number; readonly isCurrent: () => boolean; readonly lifetime?: StaticRendererGpuLifetime },
): TerraMorphBoundsReadback {
  if (!Number.isSafeInteger(options.maxBytes) || options.maxBytes < 1 ||
      !Array.isArray(draws) || draws.length < 1 || draws.length > 16) throw new Error('Invalid morph bounds budget or draw count');
  let total = 0, totalVertices = 0;
  const records = draws.map(draw => {
    if (!Number.isSafeInteger(draw.vertexCount) || draw.vertexCount < 1 ||
        !Number.isSafeInteger(draw.indexCount) || draw.indexCount < 1 || draw.indexCount > 0xffffffff) throw new Error('Invalid morph bounds vertex or index count');
    totalVertices += draw.vertexCount;
    const bytes = draw.vertexCount * 16;
    if (!Number.isSafeInteger(totalVertices) || totalVertices > 4_000_000 ||
        !Number.isSafeInteger(bytes) || draw.positions.size < bytes || draw.gateBuffer.size < 20 ||
        !(draw.positions.usage & GPUBufferUsage.COPY_SRC) || !(draw.gateBuffer.usage & GPUBufferUsage.COPY_SRC)) {
      throw new Error('Morph bounds input exceeds limit or lacks COPY_SRC');
    }
    const model = Array.from(draw.modelMatrix, Math.fround);
    if (model.length !== 16 || model.some(value => !Number.isFinite(value)) ||
        model[3] !== 0 || model[7] !== 0 || model[11] !== 0 || model[15] !== 1) throw new Error('Morph bounds require finite affine Float32 matrices');
    const positionOffset = total, gateOffset = positionOffset + bytes;
    total = gateOffset + 20;
    if (!Number.isSafeInteger(total) || total > options.maxBytes || total > device.limits.maxBufferSize) throw new Error('Morph bounds readback exceeds budget');
    return { positions: draw.positions, gateBuffer: draw.gateBuffer, vertexCount: draw.vertexCount,
      indexCount: draw.indexCount, model, positionOffset, gateOffset };
  });
  if (!options.isCurrent()) throw new Error('Morph bounds pose is stale');
  const gpuLifetime = options.lifetime ?? createStaticRendererGpuLifetime(device);
  let staging: GPUBuffer | undefined;
  let scopeCount = 0;
  const popScopes = () => {
    const pending: Promise<GPUError | null>[] = [];
    while (scopeCount > 0) { scopeCount--; try { pending.push(device.popErrorScope()); } catch (error) { pending.push(Promise.reject(error)); } }
    return Promise.allSettled(pending);
  };
  try {
    device.pushErrorScope('out-of-memory'); scopeCount++;
    device.pushErrorScope('validation'); scopeCount++;
    staging = device.createBuffer({ label: 'Terra morph bounds readback', size: total, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    for (const record of records) {
      encoder.copyBufferToBuffer(record.positions, 0, staging, record.positionOffset, record.vertexCount * 16);
      encoder.copyBufferToBuffer(record.gateBuffer, 0, staging, record.gateOffset, 20);
    }
  } catch (error) {
    void popScopes(); try { staging?.destroy(); } catch { /* preserve error */ } throw error;
  }
  const buffer = staging;
  let used = false;
  return {
    cancel() {
      if (used) throw new Error('Morph bounds readback is already completed');
      used = true; void popScopes(); buffer.destroy();
    },
    async finish() {
      if (used) throw new Error('Morph bounds readback is already completed');
      used = true;
      const scopeResults = popScopes();
      try {
        if (await gpuLifetime.waitForQueue() === 'lost') throw new Error('Morph bounds device lost before readback');
        const scopes = await gpuLifetime.raceDeviceLoss(scopeResults).catch(() => undefined);
        if (!scopes || gpuLifetime.deviceLost) throw new Error('Morph bounds device lost during validation');
        if (scopes.some(result => result.status === 'rejected' || result.value !== null)) throw new Error('Morph bounds GPU allocation or copy validation failed');
        if (!options.isCurrent()) throw new Error('Morph bounds pose is stale');
        try {
          await gpuLifetime.raceDeviceLoss(buffer.mapAsync(GPUMapMode.READ));
        } catch (error) {
          if (!gpuLifetime.deviceLost) throw error;
        }
        if (gpuLifetime.deviceLost) throw new Error('Morph bounds device lost during mapping');
        if (!options.isCurrent()) throw new Error('Morph bounds pose is stale');
        const data = new DataView(buffer.getMappedRange());
        const min: [number, number, number] = [Infinity, Infinity, Infinity];
        const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
        for (const { indexCount, vertexCount, model, positionOffset, gateOffset } of records) {
          if (data.getUint32(gateOffset, true) !== indexCount || data.getUint32(gateOffset + 4, true) !== 1 ||
              data.getUint32(gateOffset + 8, true) !== 0 || data.getUint32(gateOffset + 12, true) !== 0 ||
              data.getUint32(gateOffset + 16, true) !== 0) throw new Error('Morph bounds pose was rejected by the GPU gate');
          for (let index = 0; index < vertexCount; index++) {
            const offset = positionOffset + index * 16;
            const x = data.getFloat32(offset, true), y = data.getFloat32(offset + 4, true), z = data.getFloat32(offset + 8, true);
            if (![x,y,z].every(Number.isFinite)) throw new Error('Morph bounds contain non-finite position');
            for (let axis = 0; axis < 3; axis++) {
              const a = model[axis]! * x, b = model[4 + axis]! * y, c = model[8 + axis]! * z, d = model[12 + axis]!;
              const value = a + b + c + d;
              const margin = Math.max(1, Math.abs(a) + Math.abs(b) + Math.abs(c) + Math.abs(d)) * 1e-6;
              if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value + margin)) || !Number.isFinite(Math.fround(value - margin))) throw new Error('Morph bounds exceed finite Float32 range');
              min[axis] = Math.min(min[axis], value - margin); max[axis] = Math.max(max[axis], value + margin);
            }
          }
        }
        return Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) });
      } finally { try { buffer.unmap(); } catch { /* no mapping */ } buffer.destroy(); }
    },
  };
}

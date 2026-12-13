import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

/**
 * Renderer-owned linear RGBA16F target. The byte cap covers the logical
 * 8-byte-per-pixel payload per color attachment or opaque snapshot, including
 * active, candidate and not-yet-retired textures;
 * it is not a physical VRAM or driver-overhead bound.
 */
export interface TerraStaticHdrTarget {
  readonly texture: GPUTexture;
  readonly view: GPUTextureView;
  readonly opaqueSnapshot?: GPUTexture;
  readonly width: number;
  readonly height: number;
  readonly bytes: number;
}

export interface TerraStaticHdrTargetOwner {
  readonly current: TerraStaticHdrTarget | undefined;
  readonly allocatedBytes: number;
  prepare(width: number, height: number, isCurrent: () => boolean): Promise<TerraStaticHdrTarget>;
  dispose(): Promise<void>;
}

export function createTerraStaticHdrTargetOwner(
  device: GPUDevice, maxBytes: number, withOpaqueSnapshot = false, lifetime?: StaticRendererGpuLifetime,
): TerraStaticHdrTargetOwner {
  if (!Number.isSafeInteger(maxBytes) || maxBytes < 1) throw new RangeError('HDR target budget must be a positive safe integer');
  if (!device || !Number.isSafeInteger(device.limits.maxTextureDimension2D)) throw new TypeError('HDR target requires device texture limits');
  const gpuLifetime = lifetime ?? createStaticRendererGpuLifetime(device);
  let active: TerraStaticHdrTarget | undefined;
  let allocated = 0, closing = false;
  let tail: Promise<void> = Promise.resolve();
  let disposal: Promise<void> | undefined;
  const retired = new Set<Promise<void>>();
  const check = (isCurrent: () => boolean) => {
    if (closing) throw new Error('HDR target owner is disposed');
    if (gpuLifetime.deviceLost) throw new Error('HDR target device is lost');
    if (!isCurrent()) throw new Error('HDR target candidate is stale');
  };
  const release = (target: TerraStaticHdrTarget) => {
    try { target.texture.destroy(); } finally {
      try { target.opaqueSnapshot?.destroy(); } finally { allocated -= target.bytes; }
    }
  };
  const retire = (target: TerraStaticHdrTarget) => {
    const task = gpuLifetime.waitForSafeGpuRetirement()
      .then(() => { try { release(target); } catch { /* Continue independent cleanup. */ } });
    retired.add(task);
    void task.then(() => retired.delete(task), () => retired.delete(task));
  };
  const prepare = async (width: number, height: number, isCurrent: () => boolean): Promise<TerraStaticHdrTarget> => {
    if (typeof isCurrent !== 'function') throw new TypeError('HDR target requires an isCurrent callback');
    check(isCurrent);
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D) {
      throw new RangeError('HDR target dimensions exceed device limits');
    }
    const bytes = width * height * 8 * (withOpaqueSnapshot ? 2 : 1);
    if (!Number.isSafeInteger(bytes)) throw new RangeError('HDR target size overflow');
    if (active?.width === width && active.height === height) return active;
    if (!Number.isSafeInteger(allocated + bytes) || allocated + bytes > maxBytes) {
      throw new RangeError('HDR target overlap exceeds logical byte budget');
    }
    let texture: GPUTexture | undefined;
    let opaqueSnapshot: GPUTexture | undefined;
    let candidate: TerraStaticHdrTarget | undefined;
    let scopes = 0;
    let failure: unknown;
    allocated += bytes;
    try {
      try {
        device.pushErrorScope('validation'); scopes++;
        device.pushErrorScope('out-of-memory'); scopes++;
        texture = device.createTexture({ label: 'Terra static HDR color target', size: [width, height],
          format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING |
            (withOpaqueSnapshot ? GPUTextureUsage.COPY_SRC : 0) });
        if (withOpaqueSnapshot) {
          opaqueSnapshot = device.createTexture({ label: 'Terra static opaque HDR snapshot', size: [width, height],
            format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        }
        candidate = Object.freeze({ texture, view: texture.createView(), width, height, bytes,
          ...(opaqueSnapshot === undefined ? {} : { opaqueSnapshot }) });
      } catch (error) { failure = error; }
      const checks: Promise<GPUError | null>[] = [];
      while (scopes > 0) {
        scopes--;
        try { checks.push(device.popErrorScope()); } catch (error) { failure ??= error; }
      }
      const results = await gpuLifetime.raceDeviceLoss(Promise.allSettled(checks)).catch(error => {
        if (!gpuLifetime.deviceLost) throw error;
        return undefined;
      });
      if (results) for (const result of results) {
        if (result.status === 'rejected') failure ??= result.reason;
        else if (result.value) failure ??= result.value;
      }
      if (failure) throw new Error('HDR target allocation failed', { cause: failure });
      check(isCurrent);
      if (!candidate) throw new Error('HDR target allocation failed');
      const previous = active;
      active = candidate;
      candidate = undefined;
      if (previous) retire(previous);
      return active;
    } finally {
      if (!texture || active?.texture !== texture) {
        try { texture?.destroy(); } finally {
          try { opaqueSnapshot?.destroy(); } finally { allocated -= bytes; }
        }
      }
    }
  };
  return {
    get current() { return active; },
    get allocatedBytes() { return allocated; },
    prepare(width, height, isCurrent) {
      const result = tail.then(() => prepare(width, height, isCurrent));
      tail = result.then(() => undefined, () => undefined);
      return result;
    },
    dispose() {
      if (disposal) return disposal;
      closing = true;
      disposal = (async () => {
        await tail;
        const old = active; active = undefined;
        if (old) retire(old);
        await Promise.allSettled([...retired]);
      })();
      return disposal;
    },
  };
}

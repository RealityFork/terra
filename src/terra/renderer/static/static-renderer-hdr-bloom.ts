import { createTerraTextureBloom, type TerraTextureBloom, type TerraTextureBloomOptions } from '../../postprocess/bloom-texture.ts';
import type { TerraStaticHdrTarget } from './static-renderer-hdr-target.ts';
import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';

export interface TerraStaticHdrBloom {
  readonly source: GPUTexture;
  readonly width: number;
  readonly height: number;
  readonly bytes: number;
  readonly outputView: GPUTextureView;
  encode(encoder: GPUCommandEncoder): void;
}

/** Logical payload includes all active, candidate and fence-retained bloom resources. */
export function createTerraStaticHdrBloomOwner(device: GPUDevice, config: {
  readonly maxBytes: number;
  readonly options: TerraTextureBloomOptions;
  readonly createBloom?: typeof createTerraTextureBloom;
  readonly lifetime?: StaticRendererGpuLifetime;
}) {
  if (!Number.isSafeInteger(config.maxBytes) || config.maxBytes < 1) throw new RangeError('Bloom budget must be a positive safe integer');
  const gpuLifetime = config.lifetime ?? createStaticRendererGpuLifetime(device);
  const options = Object.freeze({ ...config.options }), createBloom = config.createBloom ?? createTerraTextureBloom;
  let active: { snapshot: TerraStaticHdrBloom; bloom: TerraTextureBloom } | undefined;
  let allocated = 0, closing = false;
  let tail: Promise<void> = Promise.resolve(), disposal: Promise<void> | undefined;
  const retired = new Set<Promise<void>>();
  const check = (isCurrent: () => boolean) => {
    if (closing) throw new Error('Bloom owner is disposed');
    if (gpuLifetime.deviceLost) throw new Error('Bloom device is lost');
    if (!isCurrent()) throw new Error('Bloom candidate is stale');
  };
  const release = (bloom: TerraTextureBloom, bytes: number) => {
    try { bloom.dispose(); } finally { allocated -= bytes; }
  };
  const retire = (entry: NonNullable<typeof active>) => {
    const task = gpuLifetime.waitForSafeGpuRetirement()
      .then(() => { try { release(entry.bloom, entry.snapshot.bytes); } catch { /* independent retirement */ } });
    retired.add(task);
    void task.then(() => retired.delete(task), () => retired.delete(task));
  };
  const prepare = async (target: TerraStaticHdrTarget, isCurrent: () => boolean): Promise<TerraStaticHdrBloom> => {
    if (typeof isCurrent !== 'function') throw new TypeError('Bloom requires an isCurrent callback');
    check(isCurrent);
    const { width, height, texture } = target;
    if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width < 1 || height < 1 ||
        width > 8192 || height > 8192 || width > device.limits.maxTextureDimension2D || height > device.limits.maxTextureDimension2D ||
        width * height > 4_194_304 || !texture || texture.width !== width || texture.height !== height ||
        texture.format !== 'rgba16float' || !(texture.usage & GPUTextureUsage.TEXTURE_BINDING)) {
      throw new RangeError('Bloom requires a matching rgba16float source within dimension limits');
    }
    if (active?.snapshot.source === texture && active.snapshot.width === width && active.snapshot.height === height) return active.snapshot;
    const bytes = 8 * (width * height + 3 * Math.ceil(width / 2) * Math.ceil(height / 2)) + 32;
    if (!Number.isSafeInteger(bytes) || !Number.isSafeInteger(allocated + bytes) || allocated + bytes > config.maxBytes) {
      throw new RangeError('Bloom overlap exceeds logical byte budget');
    }
    allocated += bytes;
    let candidate: TerraTextureBloom | undefined, late = false;
    const creating = Promise.resolve().then(() => createBloom(device, width, height, texture, options));
    try {
      try {
        candidate = await gpuLifetime.raceDeviceLoss(creating);
      } catch (error) {
        if (!gpuLifetime.deviceLost) throw error;
        late = true;
        void creating.then(value => { try { release(value, bytes); } catch { /* device already lost */ } },
          () => { allocated -= bytes; });
        throw new Error('Bloom device lost during setup');
      }
      check(isCurrent);
      const outputView = candidate.outputView, bloom = candidate;
      const snapshot: TerraStaticHdrBloom = Object.freeze({ source: texture, width, height, bytes, outputView,
        encode: (encoder: GPUCommandEncoder) => bloom.encode(encoder) });
      const previous = active;
      active = { snapshot, bloom };
      candidate = undefined;
      if (previous) retire(previous);
      return snapshot;
    } finally {
      if (candidate) { try { release(candidate, bytes); } catch { /* preserve failure */ } }
      else if (!late && active?.snapshot.source !== texture) allocated -= bytes;
    }
  };
  return {
    get current() { return active?.snapshot; },
    get allocatedBytes() { return allocated; },
    prepare(target: TerraStaticHdrTarget, isCurrent: () => boolean) {
      const result = tail.then(() => prepare(target, isCurrent));
      tail = result.then(() => undefined, () => undefined);
      return result;
    },
    dispose() {
      if (disposal) return disposal;
      closing = true;
      disposal = (async () => {
        await tail;
        const previous = active; active = undefined;
        if (previous) retire(previous);
        await Promise.allSettled([...retired]);
      })();
      return disposal;
    },
  };
}

const MODEL_COMPONENTS = 16;
const PACKED_COMPONENTS = 36;
export const TERRA_MODEL_UNIFORM_CACHE_MAX_ENTRIES = 4096;
/** 16 float32 values per retained cache key; excludes JS object/WeakMap overhead. */
export const TERRA_MODEL_UNIFORM_CACHE_BYTES_PER_ENTRY = MODEL_COMPONENTS * 4;

export interface TerraModelUniformWriter {
  /** Return whether a GPUQueue write was enqueued or an identical write was avoided. */
  write(buffer: GPUBuffer, model: Float32Array): 'written' | 'unchanged';
  /** Call before any foreign writer can touch this buffer. */
  invalidate(buffer: GPUBuffer): void;
  /** Call on asynchronous GPU write validation error, loss or ownership transition. */
  invalidateAll(): void;
}

/**
 * Bounded cache for renderer-owned, live COPY_DST model buffers on one queue.
 *
 * Every writer to a buffer must use this instance, or invalidate that buffer
 * before writing. The packer is the renderer's deterministic, validated
 * 144-byte model/normal/orientation packer; keep its identity fixed for this
 * writer's lifetime. The renderer must validate model/scene before every call,
 * reserve logical cache bytes, and invalidate on async validation errors/loss.
 * A successful writeBuffer enqueue changes queue state even if a later command
 * encoder is abandoned, so cache publication follows writeBuffer, not submit.
 * An enqueue is not proof of GPU completion or of async validation success.
 *
 * Weak keys do not retain disposed buffers. A conservative count limits the
 * cache: garbage collection can reduce occupancy without reducing the counter,
 * in which case additional buffers simply bypass caching until invalidateAll.
 */
export function createTerraModelUniformWriter(
  queue: Pick<GPUQueue, 'writeBuffer'>,
  pack: (model: Float32Array) => Float32Array,
  maxEntries = TERRA_MODEL_UNIFORM_CACHE_MAX_ENTRIES,
): TerraModelUniformWriter {
  if (!queue || typeof queue.writeBuffer !== 'function' || typeof pack !== 'function' ||
      !Number.isSafeInteger(maxEntries) || maxEntries < 0 || maxEntries > TERRA_MODEL_UNIFORM_CACHE_MAX_ENTRIES) {
    throw new Error('Invalid model uniform writer configuration');
  }
  let entries = new WeakMap<GPUBuffer, Float32Array>();
  let retained = 0;
  function invalidate(buffer: GPUBuffer): void {
    if (entries.delete(buffer)) retained--;
  }
  return {
    write(buffer, model) {
      if (!buffer || typeof buffer !== 'object' || !Number.isSafeInteger(buffer.size) || buffer.size < 144 ||
          !(buffer.usage & GPUBufferUsage.COPY_DST)) throw new Error('Model uniform buffer must be a live renderer-owned COPY_DST buffer of at least 144 bytes');
      if (!(model instanceof Float32Array) || model.length !== MODEL_COMPONENTS ||
          !(model.buffer instanceof ArrayBuffer) || model.some(value => !Number.isFinite(value))) {
        throw new Error('Model uniform matrix must be 16 finite, non-shared Float32 values');
      }
      const previous = entries.get(buffer);
      if (previous && model.every((value, index) => Object.is(value, previous[index]))) return 'unchanged';
      // Treat even a synchronous throw as potentially changing an unknown
      // buffer; a subsequent call must write again.
      invalidate(buffer);
      const snapshot = model.slice();
      const packed = pack(snapshot.slice());
      if (!(packed instanceof Float32Array) || packed.length !== PACKED_COMPONENTS ||
          !(packed.buffer instanceof ArrayBuffer)) throw new Error('Model uniform packer must return 36 non-shared Float32 values');
      queue.writeBuffer(buffer, 0, packed.buffer, packed.byteOffset, packed.byteLength);
      if (retained < maxEntries) {
        entries.set(buffer, snapshot);
        retained++;
      }
      return 'written';
    },
    invalidate,
    invalidateAll() { entries = new WeakMap<GPUBuffer, Float32Array>(); retained = 0; },
  };
}

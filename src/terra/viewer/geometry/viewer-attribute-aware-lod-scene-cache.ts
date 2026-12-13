import type { PreparedAttributeAwareLodLevel } from '../../geometry/attribute-aware-lod-preparation.ts';
import {
  VIEWER_LOD_VERTEX_FLOATS,
  VIEWER_LOD_VERTEX_OFFSETS,
  type RepackedViewerLodLevel,
} from './viewer-attribute-aware-lod-repack.ts';

export const DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_MAX_BYTES_PER_PRIMITIVE = 16 * 1024 * 1024;
export const DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_MAX_TOTAL_BYTES = 64 * 1024 * 1024;

const GPU_BUFFER_COPY_DST = 0x08;
const GPU_BUFFER_INDEX = 0x10;
const GPU_BUFFER_VERTEX = 0x20;

export interface ViewerAttributeAwareLodSceneCacheOptions {
  readonly maxBytesPerPrimitive?: number;
  readonly maxTotalBytes?: number;
}

export interface ViewerAttributeAwareLodGpuLevel {
  /** Index in the validated repacked source level set. */
  readonly sourceLevelIndex: number;
  /** Receiving-side CPU geometry identity validated against the packed payload, when available. */
  readonly geometryIdentity?: PreparedAttributeAwareLodLevel;
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly uv1VertexBuffer?: GPUBuffer;
  readonly uv1VertexCount?: number;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
}

export interface ViewerAttributeAwareLodSceneGeometry {
  readonly levels: readonly ViewerAttributeAwareLodGpuLevel[];
  readonly byteSize: number;
  release(): void;
}

export interface ViewerAttributeAwareLodSceneCacheStats {
  /** Bytes allocated for committed buffers plus bytes reserved by in-flight uploads. */
  readonly usedBytes: number;
  readonly residentBytes: number;
  readonly reservedBytes: number;
  readonly residentPrimitiveCount: number;
  readonly pendingPrimitiveCount: number;
}

export class ViewerAttributeAwareLodSceneCacheError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'ViewerAttributeAwareLodSceneCacheError';
  }
}

interface PreparedUploadLevel {
  readonly sourceLevelIndex: number;
  readonly geometryIdentity?: PreparedAttributeAwareLodLevel;
  readonly vertexBytes: Float32Array<ArrayBuffer>;
  readonly indexBytes: Uint32Array<ArrayBuffer>;
  readonly uv1Bytes?: Float32Array<ArrayBuffer>;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly objectSpaceErrorBound: number;
  readonly byteSize: number;
}

interface Entry {
  readonly sourceLevels: readonly RepackedViewerLodLevel[];
  readonly levels: readonly ViewerAttributeAwareLodGpuLevel[];
  readonly byteSize: number;
  references: number;
  destroyed: boolean;
}

function destroyBuffers(buffers: readonly GPUBuffer[]): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* Continue cleanup after individual failures. */ }
  }
}

function validBudget(value: unknown, name: string): number {
  if (!Number.isSafeInteger(value) || (value as number) < 0) {
    throw new ViewerAttributeAwareLodSceneCacheError(name + ' must be a nonnegative safe integer');
  }
  return value as number;
}

interface MeasuredUploadLevel {
  readonly source: RepackedViewerLodLevel;
  readonly sourceLevelIndex: number;
  readonly geometryIdentity?: PreparedAttributeAwareLodLevel;
  readonly vertexByteLength: number;
  readonly indexByteLength: number;
  readonly uv1ByteLength: number;
  readonly byteSize: number;
}

function measureLevels(
  levels: readonly RepackedViewerLodLevel[],
  maxBufferSize: number,
): { measured: readonly MeasuredUploadLevel[]; byteSize: number } {
  if (!Array.isArray(levels) || levels.length < 1 || levels.length > 8) {
    throw new ViewerAttributeAwareLodSceneCacheError('levels must contain between one and eight entries');
  }
  const measured: MeasuredUploadLevel[] = [];
  let byteSize = 0;
  let previousTriangles = Number.POSITIVE_INFINITY;
  let previousError = -1;
  let previousSourceIndex = -1;
  for (let levelIndex = 0; levelIndex < levels.length; levelIndex += 1) {
    const level = levels[levelIndex] as RepackedViewerLodLevel | null;
    if (level === null || typeof level !== 'object' ||
        !(level.vertices instanceof Float32Array) || level.vertices.length === 0 || level.vertices.length % 16 !== 0 ||
        !(level.indices instanceof Uint32Array) || level.indices.length === 0 || level.indices.length % 3 !== 0 ||
        !Number.isSafeInteger(level.vertexCount) || level.vertexCount !== level.vertices.length / 16 ||
        !Number.isSafeInteger(level.indexCount) || level.indexCount !== level.indices.length ||
        !Number.isSafeInteger(level.triangleCount) || level.triangleCount !== level.indices.length / 3 ||
        !Number.isSafeInteger(level.sourceLevelIndex) || level.sourceLevelIndex < 0 ||
        (previousSourceIndex >= 0 && level.sourceLevelIndex !== previousSourceIndex + 1) ||
        !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0 ||
        level.triangleCount >= previousTriangles || level.objectSpaceErrorBound < previousError) {
      throw new ViewerAttributeAwareLodSceneCacheError('level ' + levelIndex + ' has malformed geometry or unordered metadata');
    }
    const vertexByteLength = level.vertices.byteLength;
    const indexByteLength = level.indices.byteLength;
    if (level.texcoord1Stream !== undefined && (!(level.texcoord1Stream instanceof Float32Array) ||
        level.texcoord1Stream.length !== level.vertexCount * 2)) {
      throw new ViewerAttributeAwareLodSceneCacheError('level ' + levelIndex + ' has malformed UV1 stream');
    }
    const uv1ByteLength = level.texcoord1Stream?.byteLength ?? 0;
    if (vertexByteLength > maxBufferSize || indexByteLength > maxBufferSize || uv1ByteLength > maxBufferSize) {
      throw new ViewerAttributeAwareLodSceneCacheError('level ' + levelIndex + ' exceeds GPUDevice.limits.maxBufferSize');
    }
    const levelBytes = vertexByteLength + indexByteLength + uv1ByteLength;
    if (!Number.isSafeInteger(levelBytes) || byteSize > Number.MAX_SAFE_INTEGER - levelBytes) {
      throw new ViewerAttributeAwareLodSceneCacheError('LOD buffer byte count overflows safe integer range');
    }
    byteSize += levelBytes;
    const geometryIdentity = level.geometryIdentity as PreparedAttributeAwareLodLevel | undefined;
    measured.push({
      source: level,
      sourceLevelIndex: level.sourceLevelIndex,
      ...(geometryIdentity === undefined ? {} : { geometryIdentity }),
      vertexByteLength,
      indexByteLength,
      uv1ByteLength,
      byteSize: levelBytes,
    });
    previousTriangles = level.triangleCount;
    previousError = level.objectSpaceErrorBound;
    previousSourceIndex = level.sourceLevelIndex;
  }
  return { measured, byteSize };
}

function snapshotLevels(measured: readonly MeasuredUploadLevel[]): readonly PreparedUploadLevel[] {
  return measured.map(({ source, sourceLevelIndex, geometryIdentity, vertexByteLength, indexByteLength, uv1ByteLength, byteSize }) => {
    const vertexBytes = new Float32Array(source.vertices);
    const indexBytes = new Uint32Array(source.indices);
    const uv1Bytes = source.texcoord1Stream === undefined ? undefined : new Float32Array(source.texcoord1Stream);
    if (vertexBytes.byteLength !== vertexByteLength || indexBytes.byteLength !== indexByteLength ||
        (uv1Bytes?.byteLength ?? 0) !== uv1ByteLength) {
      throw new ViewerAttributeAwareLodSceneCacheError('level buffer changed size while snapshotting');
    }
    for (const value of vertexBytes) {
      if (!Number.isFinite(value)) throw new ViewerAttributeAwareLodSceneCacheError('LOD vertices contain non-finite values');
    }
    for (const index of indexBytes) {
      if (index >= source.vertexCount) throw new ViewerAttributeAwareLodSceneCacheError('LOD index exceeds vertex count');
    }
    if (uv1Bytes && uv1Bytes.some(value => !Number.isFinite(value))) {
      throw new ViewerAttributeAwareLodSceneCacheError('LOD UV1 contains non-finite values');
    }
    const geometry = geometryIdentity;
    if (geometry !== undefined) {
      if (!geometry || typeof geometry !== 'object' || !(geometry.positions instanceof Float32Array) ||
          !(geometry.indices instanceof Uint32Array) || geometry.kind !== source.kind ||
          geometry.positions.length !== source.vertexCount * 3 ||
          geometry.indices.length !== source.indexCount ||
          geometry.triangleCount !== source.triangleCount ||
          geometry.objectSpaceErrorBound !== source.objectSpaceErrorBound) {
        throw new ViewerAttributeAwareLodSceneCacheError('repacked level does not match its prepared geometry identity');
      }
      const expectedUv1 = geometry.attributes?.TEXCOORD_1;
      if ((expectedUv1 === undefined) !== (uv1Bytes === undefined) ||
          (uv1Bytes && (!(expectedUv1 instanceof Float32Array) || expectedUv1.length !== uv1Bytes.length ||
            uv1Bytes.some((value, i) => value !== expectedUv1[i])))) {
        throw new ViewerAttributeAwareLodSceneCacheError('repacked UV1 differs from its prepared geometry identity');
      }
      for (let vertex = 0; vertex < source.vertexCount; vertex += 1) {
        const packed = vertex * VIEWER_LOD_VERTEX_FLOATS + VIEWER_LOD_VERTEX_OFFSETS.POSITION;
        const position = vertex * 3;
        for (let component = 0; component < 3; component += 1) {
          if (vertexBytes[packed + component] !== geometry.positions[position + component]) {
            throw new ViewerAttributeAwareLodSceneCacheError('repacked POSITION differs from its prepared geometry identity');
          }
        }
      }
      for (let index = 0; index < indexBytes.length; index += 1) {
        if (indexBytes[index] !== geometry.indices[index]) {
          throw new ViewerAttributeAwareLodSceneCacheError('repacked indices differ from their prepared geometry identity');
        }
      }
    }
    return {
      sourceLevelIndex,
      ...(geometryIdentity === undefined ? {} : { geometryIdentity }),
      vertexBytes,
      indexBytes,
      ...(uv1Bytes === undefined ? {} : { uv1Bytes }),
      indexCount: source.indexCount,
      triangleCount: source.triangleCount,
      objectSpaceErrorBound: source.objectSpaceErrorBound,
      byteSize,
    };
  });
}

/**
 * Scene-scoped, identity-keyed upload cache for already repacked 64-byte viewer vertices.
 * Inputs are snapshotted synchronously on first acquire; callers must treat the levels and
 * their typed arrays as immutable for the lifetime of the returned shared cache record.
 * Budgets count logical vertex/index/UV1 buffer bytes, not driver-side allocation overhead.
 */
export class ViewerAttributeAwareLodSceneCache {
  private readonly maxBytesPerPrimitive: number;
  private readonly maxTotalBytes: number;
  private readonly resident = new Map<readonly RepackedViewerLodLevel[], Entry>();
  private readonly pending = new Map<readonly RepackedViewerLodLevel[], Promise<Entry>>();
  private residentBytesValue = 0;
  private reservedBytesValue = 0;
  private disposed = false;
  private lost = false;
  private generation = 0;

  constructor(private readonly device: GPUDevice, options: ViewerAttributeAwareLodSceneCacheOptions = {}) {
    if (device === null || typeof device !== 'object' || device.limits === null ||
        !Number.isSafeInteger(device.limits.maxBufferSize) || device.limits.maxBufferSize < 4) {
      throw new ViewerAttributeAwareLodSceneCacheError('device must expose a valid maxBufferSize limit');
    }
    this.maxBytesPerPrimitive = validBudget(
      options.maxBytesPerPrimitive ?? DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_MAX_BYTES_PER_PRIMITIVE,
      'maxBytesPerPrimitive',
    );
    this.maxTotalBytes = validBudget(
      options.maxTotalBytes ?? DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_MAX_TOTAL_BYTES,
      'maxTotalBytes',
    );
    const weakCache = new WeakRef(this);
    void device.lost.then(() => weakCache.deref()?.handleDeviceLoss());
  }

  get stats(): ViewerAttributeAwareLodSceneCacheStats {
    return Object.freeze({
      usedBytes: this.residentBytesValue + this.reservedBytesValue,
      residentBytes: this.residentBytesValue,
      reservedBytes: this.reservedBytesValue,
      residentPrimitiveCount: this.resident.size,
      pendingPrimitiveCount: this.pending.size,
    });
  }

  get usedBytes(): number {
    return this.residentBytesValue + this.reservedBytesValue;
  }

  async acquire(levels: readonly RepackedViewerLodLevel[]): Promise<ViewerAttributeAwareLodSceneGeometry> {
    this.assertLive();
    const current = this.resident.get(levels);
    if (current && !current.destroyed) {
      current.references += 1;
      return Promise.resolve(this.createHandle(current));
    }
    const existingPending = this.pending.get(levels);
    if (existingPending) {
      return existingPending.then((entry) => {
        this.assertLive();
        entry.references += 1;
        return this.createHandle(entry);
      });
    }

    const { measured, byteSize } = measureLevels(levels, this.device.limits.maxBufferSize);
    if (byteSize > this.maxBytesPerPrimitive) {
      throw new ViewerAttributeAwareLodSceneCacheError(
        'LOD buffers exceed the per-primitive scene cache budget',
      );
    }
    if (byteSize > this.maxTotalBytes ||
        this.residentBytesValue > this.maxTotalBytes - byteSize ||
        this.reservedBytesValue > this.maxTotalBytes - byteSize - this.residentBytesValue) {
      throw new ViewerAttributeAwareLodSceneCacheError(
        'LOD buffers exceed the total scene cache budget',
      );
    }

    // Reserve synchronously before making bounded CPU snapshots or creating GPU buffers.
    this.reservedBytesValue += byteSize;
    let plan: readonly PreparedUploadLevel[];
    try {
      plan = snapshotLevels(measured);
    } catch (error) {
      this.reservedBytesValue -= byteSize;
      throw error;
    }
    const generation = this.generation;
    let reservationCommitted = false;
    let promise!: Promise<Entry>;
    promise = this.upload(levels, plan, byteSize, generation)
      .then((entry) => {
        reservationCommitted = true;
        return entry;
      })
      .finally(() => {
        if (!reservationCommitted) this.reservedBytesValue -= byteSize;
        this.pending.delete(levels);
      });
    this.pending.set(levels, promise);
    return promise.then((entry) => {
      this.assertLive();
      entry.references += 1;
      return this.createHandle(entry);
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.generation += 1;
    for (const entry of this.resident.values()) this.destroyEntry(entry);
    this.resident.clear();
    this.residentBytesValue = 0;
  }

  private async upload(
    sourceLevels: readonly RepackedViewerLodLevel[],
    plan: readonly PreparedUploadLevel[],
    byteSize: number,
    generation: number,
  ): Promise<Entry> {
    const allocated: GPUBuffer[] = [];
    const gpuLevels: ViewerAttributeAwareLodGpuLevel[] = [];
    const operationErrors: unknown[] = [];
    let pushedScopes = 0;
    let operationFailure: unknown;
    try {
      for (const filter of ['internal', 'out-of-memory', 'validation'] as const) {
        this.device.pushErrorScope(filter);
        pushedScopes += 1;
      }
      for (let levelIndex = 0; levelIndex < plan.length; levelIndex += 1) {
        const item = plan[levelIndex]!;
        const vertexBuffer = this.device.createBuffer({
          label: 'Viewer LOD level ' + levelIndex + ' 64-byte vertices',
          size: item.vertexBytes.byteLength,
          usage: GPU_BUFFER_VERTEX | GPU_BUFFER_COPY_DST,
        });
        allocated.push(vertexBuffer);
        const indexBuffer = this.device.createBuffer({
          label: 'Viewer LOD level ' + levelIndex + ' indices',
          size: item.indexBytes.byteLength,
          usage: GPU_BUFFER_INDEX | GPU_BUFFER_COPY_DST,
        });
        allocated.push(indexBuffer);
        const uv1VertexBuffer = item.uv1Bytes ? this.device.createBuffer({
          label: 'Viewer LOD level ' + levelIndex + ' UV1 vertices',
          size: item.uv1Bytes.byteLength,
          usage: GPU_BUFFER_VERTEX | GPU_BUFFER_COPY_DST,
        }) : undefined;
        if (uv1VertexBuffer) allocated.push(uv1VertexBuffer);
        this.device.queue.writeBuffer(vertexBuffer, 0, item.vertexBytes);
        this.device.queue.writeBuffer(indexBuffer, 0, item.indexBytes);
        if (uv1VertexBuffer && item.uv1Bytes) this.device.queue.writeBuffer(uv1VertexBuffer, 0, item.uv1Bytes);
        gpuLevels.push(Object.freeze({
          sourceLevelIndex: item.sourceLevelIndex,
          ...(item.geometryIdentity === undefined ? {} : { geometryIdentity: item.geometryIdentity }),
          vertexBuffer,
          indexBuffer,
          ...(uv1VertexBuffer ? { uv1VertexBuffer, uv1VertexCount: item.uv1Bytes!.length / 2 } : {}),
          indexCount: item.indexCount,
          triangleCount: item.triangleCount,
          objectSpaceErrorBound: item.objectSpaceErrorBound,
        }));
      }
    } catch (error) {
      operationFailure = error;
    }

    const pops: Promise<GPUError | null>[] = [];
    for (let index = 0; index < pushedScopes; index += 1) {
      try { pops.push(this.device.popErrorScope()); }
      catch (error) { operationErrors.push(error); }
    }
    const settled = await Promise.allSettled(pops);
    for (const result of settled) {
      if (result.status === 'rejected') operationErrors.push(result.reason);
      else if (result.value) operationErrors.push(result.value);
    }

    try {
      if (operationFailure || operationErrors.length) {
        throw new ViewerAttributeAwareLodSceneCacheError(
          'GPU upload failed: ' + (operationFailure instanceof Error
            ? operationFailure.message
            : operationErrors.map((error) => error instanceof Error ? error.message : String(error)).join('; ')),
          { cause: operationFailure ?? operationErrors[0] },
        );
      }
      if (this.disposed || this.lost || generation !== this.generation) {
        throw new ViewerAttributeAwareLodSceneCacheError('scene cache became stale during GPU upload');
      }
      const entry: Entry = {
        sourceLevels,
        levels: Object.freeze(gpuLevels),
        byteSize,
        references: 0,
        destroyed: false,
      };
      this.resident.set(sourceLevels, entry);
      this.residentBytesValue += byteSize;
      this.reservedBytesValue -= byteSize;
      return entry;
    } catch (error) {
      destroyBuffers(allocated);
      throw error;
    }
  }

  private createHandle(entry: Entry): ViewerAttributeAwareLodSceneGeometry {
    let released = false;
    return Object.freeze({
      levels: entry.levels,
      byteSize: entry.byteSize,
      release: () => {
        if (released) return;
        released = true;
        if (entry.destroyed) return;
        entry.references -= 1;
        if (entry.references === 0) {
          this.resident.delete(entry.sourceLevels);
          this.destroyEntry(entry);
          this.residentBytesValue -= entry.byteSize;
        }
      },
    });
  }

  private destroyEntry(entry: Entry): void {
    if (entry.destroyed) return;
    entry.destroyed = true;
    destroyBuffers(entry.levels.flatMap((level) => [level.vertexBuffer, level.indexBuffer, ...(level.uv1VertexBuffer ? [level.uv1VertexBuffer] : [])]));
  }

  private handleDeviceLoss(): void {
    if (this.disposed || this.lost) return;
    this.lost = true;
    this.generation += 1;
    for (const entry of this.resident.values()) this.destroyEntry(entry);
    this.resident.clear();
    this.residentBytesValue = 0;
  }

  private assertLive(): void {
    if (this.disposed) throw new ViewerAttributeAwareLodSceneCacheError('scene cache has been disposed');
    if (this.lost) throw new ViewerAttributeAwareLodSceneCacheError('GPUDevice was lost');
  }
}

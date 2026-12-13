import {
  MAX_ATTRIBUTE_AWARE_LOD_LEVELS,
  MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES,
  MAX_ATTRIBUTE_AWARE_LOD_VERTICES,
  type PreparedAttributeAwareLodLevel,
  type PreparedAttributeAwareLodSet,
} from './attribute-aware-lod-preparation.ts';

export const DEFAULT_ATTRIBUTE_AWARE_LOD_GPU_MAX_BYTES_PER_PRIMITIVE = 16 * 1024 * 1024;

const GPU_BUFFER_COPY_SRC = 0x04;
const GPU_BUFFER_COPY_DST = 0x08;
const GPU_BUFFER_INDEX = 0x10;
const GPU_BUFFER_VERTEX = 0x20;

export type AttributeAwareLodVertexFormat = 'float32x2' | 'float32x3' | 'float32x4';

export interface AttributeAwareLodVertexAttributeLayout {
  readonly semantic: 'POSITION' | 'NORMAL' | 'TEXCOORD_0' | 'COLOR_0' | 'TANGENT';
  readonly offset: number;
  readonly format: AttributeAwareLodVertexFormat;
}

export interface AttributeAwareLodGpuLevel {
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly errorBound: number;
  readonly vertexStride: number;
  readonly vertexAttributes: readonly AttributeAwareLodVertexAttributeLayout[];
}

export interface AttributeAwareLodGpuGeometry {
  readonly levelCount: number;
  readonly byteSize: number;
  getLevel(index: number): AttributeAwareLodGpuLevel;
  release(): void;
}

export interface AttributeAwareLodGpuCacheOptions {
  readonly maxBytesPerPrimitive?: number;
  /** Optional total logical GPU buffer byte budget across resident and pending entries. */
  readonly maxTotalBytes?: number;
  /** Adds COPY_SRC to geometry buffers so a dedicated browser fixture can read back exact uploads. */
  readonly readbackForTests?: boolean;
}

interface AttributeLayoutPlan {
  readonly attributes: readonly AttributeAwareLodVertexAttributeLayout[];
  readonly componentCount: number;
  readonly vertexStride: number;
  readonly semantics: readonly string[];
}

interface Entry {
  readonly prepared: PreparedAttributeAwareLodSet;
  readonly levels: readonly AttributeAwareLodGpuLevel[];
  readonly byteSize: number;
  references: number;
  destroyed: boolean;
}

export class AttributeAwareLodGpuCacheError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'AttributeAwareLodGpuCacheError';
  }
}

function cleanup(buffers: readonly GPUBuffer[]): void {
  for (const buffer of buffers) {
    try { buffer.destroy(); } catch { /* Continue releasing siblings after a partial failure. */ }
  }
}

function buildLayout(level: PreparedAttributeAwareLodLevel, levelIndex: number): AttributeLayoutPlan {
  const attributes = level.attributes as unknown as Record<string, unknown>;
  if (attributes === null || typeof attributes !== 'object' || Array.isArray(attributes)) {
    throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' attributes must be an object');
  }
  const allowedSemantics = new Set(['POSITION', 'NORMAL', 'TEXCOORD_0', 'COLOR_0', 'TANGENT']);
  if (Object.keys(attributes).some((semantic) => !allowedSemantics.has(semantic))) {
    throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' has an unsupported vertex attribute');
  }
  const specs: readonly [string, number, AttributeAwareLodVertexFormat][] = [
    ['POSITION', 3, 'float32x3'],
    ['NORMAL', 3, 'float32x3'],
    ['TEXCOORD_0', 2, 'float32x2'],
    ['COLOR_0', 0, 'float32x4'],
    ['TANGENT', 4, 'float32x4'],
  ];
  const layout: AttributeAwareLodVertexAttributeLayout[] = [];
  let componentCount = 0;
  for (const [semantic, requiredComponents, defaultFormat] of specs) {
    if (semantic === 'POSITION') {
      const values = level.positions;
      layout.push({ semantic: 'POSITION', offset: 0, format: defaultFormat });
      componentCount += 3;
      if (!(values instanceof Float32Array) || values.length % 3 !== 0) {
        throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' POSITION buffer is malformed');
      }
      continue;
    }
    const value = attributes[semantic];
    if (value === undefined) continue;
    if (!(value instanceof Float32Array)) {
      throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' ' + semantic + ' must be Float32Array');
    }
    const vertexCount = level.positions.length / 3;
    let components = requiredComponents;
    let format = defaultFormat;
    if (semantic === 'COLOR_0') {
      if (value.length === vertexCount * 3) {
        components = 3;
        format = 'float32x3';
      } else if (value.length === vertexCount * 4) {
        components = 4;
        format = 'float32x4';
      } else {
        throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' COLOR_0 must be VEC3 or VEC4');
      }
    } else if (value.length !== vertexCount * components) {
      throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' ' + semantic + ' has a mismatched vertex count');
    }
    for (const component of value) {
      if (!Number.isFinite(component)) {
        throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' ' + semantic + ' contains non-finite values');
      }
    }
    const byteOffset = componentCount * 4;
    layout.push({ semantic: semantic as AttributeAwareLodVertexAttributeLayout['semantic'], offset: byteOffset, format });
    componentCount += components;
  }
  if (attributes.TANGENT !== undefined && attributes.NORMAL === undefined) {
    throw new AttributeAwareLodGpuCacheError('TANGENT requires NORMAL for GPU upload');
  }
  return {
    attributes: Object.freeze(layout),
    componentCount,
    vertexStride: componentCount * 4,
    semantics: Object.keys(attributes).sort(),
  };
}

function validatePreparedSet(prepared: PreparedAttributeAwareLodSet): {
  layouts: AttributeLayoutPlan[];
  byteSize: number;
} {
  if (prepared === null || typeof prepared !== 'object' || !Array.isArray(prepared.levels) ||
      prepared.levels.length < 1 || prepared.levels.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS ||
      !Number.isSafeInteger(prepared.sourceTriangleCount) || prepared.sourceTriangleCount < 1) {
    throw new AttributeAwareLodGpuCacheError('prepared set has invalid level count or source triangle count');
  }
  if ((prepared.status === 'prepared') !== (prepared.levels.length > 1) ||
      (prepared.status !== 'prepared' && prepared.status !== 'source-only')) {
    throw new AttributeAwareLodGpuCacheError('prepared set status does not match its levels');
  }

  const layouts: AttributeLayoutPlan[] = [];
  let byteSize = 0;
  let previousTriangles = Number.POSITIVE_INFINITY;
  let previousError = -1;
  for (let index = 0; index < prepared.levels.length; index += 1) {
    const level = prepared.levels[index]!;
    if (level === null || typeof level !== 'object' ||
        !(level.positions instanceof Float32Array) || level.positions.length === 0 || level.positions.length % 3 !== 0 ||
        !(level.indices instanceof Uint32Array) || level.indices.length === 0 || level.indices.length % 3 !== 0) {
      throw new AttributeAwareLodGpuCacheError('level ' + index + ' has malformed geometry arrays');
    }
    const vertexCount = level.positions.length / 3;
    const triangleCount = level.indices.length / 3;
    if (vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES || triangleCount > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES) {
      throw new AttributeAwareLodGpuCacheError('level ' + index + ' exceeds the bounded vertex/triangle limits');
    }
    if (!Number.isSafeInteger(level.triangleCount) || level.triangleCount !== triangleCount ||
        (index === 0 && (level.kind !== 'source' || triangleCount !== prepared.sourceTriangleCount)) ||
        (index > 0 && (level.kind !== 'reduced' || triangleCount >= previousTriangles))) {
      throw new AttributeAwareLodGpuCacheError('level ' + index + ' triangle count/order metadata is inconsistent');
    }
    if (!Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < previousError ||
        (index === 0 && level.objectSpaceErrorBound !== 0)) {
      throw new AttributeAwareLodGpuCacheError('level ' + index + ' error bound is invalid or nonmonotonic');
    }
    for (const component of level.positions) {
      if (!Number.isFinite(component)) throw new AttributeAwareLodGpuCacheError('level ' + index + ' position is non-finite');
    }
    for (const vertex of level.indices) {
      if (vertex >= vertexCount) throw new AttributeAwareLodGpuCacheError('level ' + index + ' index exceeds vertex count');
    }
    const layout = buildLayout(level, index);
    if (index > 0 && (layout.vertexStride !== layouts[0]!.vertexStride ||
        layout.semantics.join('|') !== layouts[0]!.semantics.join('|') ||
        layout.attributes.map((attribute) => attribute.format).join('|') !== layouts[0]!.attributes.map((attribute) => attribute.format).join('|'))) {
      throw new AttributeAwareLodGpuCacheError('all levels must share one vertex attribute layout');
    }
    const vertexBytes = vertexCount * layout.vertexStride;
    const indexBytes = level.indices.byteLength;
    if (!Number.isSafeInteger(vertexBytes) || !Number.isSafeInteger(indexBytes) ||
        !Number.isSafeInteger(byteSize + vertexBytes + indexBytes)) {
      throw new AttributeAwareLodGpuCacheError('geometry buffer byte size exceeds the safe numeric range');
    }
    byteSize += vertexBytes + indexBytes;
    layouts.push(layout);
    previousTriangles = triangleCount;
    previousError = level.objectSpaceErrorBound;
  }
  return { layouts, byteSize };
}

function interleave(level: PreparedAttributeAwareLodLevel, layout: AttributeLayoutPlan, levelIndex: number): Float32Array {
  const vertexCount = level.positions.length / 3;
  const output = new Float32Array(vertexCount * layout.componentCount);
  const attributes = level.attributes as unknown as Record<string, Float32Array | undefined>;
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    let componentOffset = vertex * layout.componentCount;
    output.set(level.positions.subarray(vertex * 3, vertex * 3 + 3), componentOffset);
    componentOffset += 3;
    for (const attribute of layout.attributes) {
      if (attribute.semantic === 'POSITION') continue;
      const values = attributes[attribute.semantic];
      if (!values) throw new AttributeAwareLodGpuCacheError('level ' + levelIndex + ' lost ' + attribute.semantic);
      const components = attribute.format === 'float32x2' ? 2 : attribute.format === 'float32x3' ? 3 : 4;
      const sourceOffset = vertex * components;
      output.set(values.subarray(sourceOffset, sourceOffset + components), componentOffset);
      componentOffset += components;
    }
  }
  return output;
}

function errorDetail(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (error !== null && typeof error === 'object' &&
      'message' in error && typeof error.message === 'string') return error.message;
  return String(error);
}

/**
 * Internal eager GPU cache keyed by prepared-set identity.
 *
 * Treat every prepared typed array as immutable from acquire onward. Cache hits
 * reuse the first GPU snapshot and do not fingerprint caller arrays for edits.
 * maxBytesPerPrimitive is a per-entry limit. maxTotalBytes optionally caps
 * the sum of resident buffers and pending uploads; it is opt-in for backwards
 * compatibility. Budget accounting covers logical buffer bytes, not driver overhead.
 */
export class AttributeAwareLodGpuGeometryCache {
  private readonly entries = new WeakMap<PreparedAttributeAwareLodSet, Entry>();
  private readonly pending = new WeakMap<PreparedAttributeAwareLodSet, Promise<Entry>>();
  private readonly activeEntries = new Set<Entry>();
  private readonly maxBytesPerPrimitive: number;
  private readonly maxTotalBytes: number | undefined;
  private readonly readbackForTests: boolean;
  private disposed = false;
  private deviceLost = false;
  private residentBytes = 0;
  private reservedBytes = 0;

  private static deviceLossListener(cache: WeakRef<AttributeAwareLodGpuGeometryCache>): () => void {
    return function onDeviceLost(): void {
      cache.deref()?.handleDeviceLoss();
    };
  }

  constructor(
    private readonly device: GPUDevice,
    options: AttributeAwareLodGpuCacheOptions = {},
  ) {
    const budget = options.maxBytesPerPrimitive ?? DEFAULT_ATTRIBUTE_AWARE_LOD_GPU_MAX_BYTES_PER_PRIMITIVE;
    if (!Number.isSafeInteger(budget) || budget <= 0) {
      throw new AttributeAwareLodGpuCacheError('maxBytesPerPrimitive must be a positive safe integer');
    }
    this.maxBytesPerPrimitive = budget;
    if (options.maxTotalBytes !== undefined &&
        (!Number.isSafeInteger(options.maxTotalBytes) || options.maxTotalBytes <= 0)) {
      throw new AttributeAwareLodGpuCacheError('maxTotalBytes must be a positive safe integer');
    }
    this.maxTotalBytes = options.maxTotalBytes;
    this.readbackForTests = options.readbackForTests === true;
    // A long-lived GPUDevice retains its lost promise and its callback. Keep
    // only a WeakRef here so disposed per-scene caches are collectable without
    // waiting for device loss; live caches still receive normal loss cleanup.
    const onDeviceLost = AttributeAwareLodGpuGeometryCache.deviceLossListener(new WeakRef(this));
    void device.lost.then(onDeviceLost, onDeviceLost);
  }

  get stats(): Readonly<{ residentPrimitiveCount: number; residentBytes: number; reservedBytes: number; maxTotalBytes?: number; disposed: boolean; deviceLost: boolean }> {
    return Object.freeze({
      residentPrimitiveCount: this.activeEntries.size,
      residentBytes: this.residentBytes,
      reservedBytes: this.reservedBytes,
      ...(this.maxTotalBytes === undefined ? {} : { maxTotalBytes: this.maxTotalBytes }),
      disposed: this.disposed,
      deviceLost: this.deviceLost,
    });
  }

  async acquire(prepared: PreparedAttributeAwareLodSet): Promise<AttributeAwareLodGpuGeometry> {
    this.assertAvailable();
    const cached = this.entries.get(prepared);
    if (cached && !cached.destroyed) {
      cached.references += 1;
      return this.makeHandle(cached);
    }

    let pending = this.pending.get(prepared);
    if (!pending) {
      pending = this.upload(prepared);
      this.pending.set(prepared, pending);
      void pending.finally(() => {
        if (this.pending.get(prepared) === pending) this.pending.delete(prepared);
      }).catch(() => undefined);
    }
    const entry = await pending;
    this.assertAvailable();
    if (entry.destroyed) throw new AttributeAwareLodGpuCacheError('geometry buffers were invalidated before acquire completed');
    entry.references += 1;
    return this.makeHandle(entry);
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    for (const entry of this.activeEntries) this.destroyEntry(entry);
    this.activeEntries.clear();
    this.residentBytes = 0;
  }

  private assertAvailable(): void {
    if (this.disposed) throw new AttributeAwareLodGpuCacheError('geometry cache is disposed');
    if (this.deviceLost) throw new AttributeAwareLodGpuCacheError('GPU device is lost');
  }

  private handleDeviceLoss(): void {
    if (this.deviceLost) return;
    this.deviceLost = true;
    for (const entry of this.activeEntries) this.destroyEntry(entry);
    this.activeEntries.clear();
    this.residentBytes = 0;
  }

  private destroyEntry(entry: Entry): void {
    if (entry.destroyed) return;
    entry.destroyed = true;
    cleanup(entry.levels.flatMap((level) => [level.vertexBuffer, level.indexBuffer]));
    this.entries.delete(entry.prepared);
    this.activeEntries.delete(entry);
    this.residentBytes = Math.max(0, this.residentBytes - entry.byteSize);
  }

  private reserveBytes(byteSize: number): void {
    if (this.maxTotalBytes !== undefined &&
        (this.residentBytes > this.maxTotalBytes - this.reservedBytes ||
         byteSize > this.maxTotalBytes - this.residentBytes - this.reservedBytes)) {
      throw new AttributeAwareLodGpuCacheError(
        'aggregate GPU cache budget exceeded: requested ' + byteSize + ' bytes with ' +
        (this.residentBytes + this.reservedBytes) + ' bytes in use; total limit is ' + this.maxTotalBytes,
      );
    }
    this.reservedBytes += byteSize;
  }

  private releaseReservation(byteSize: number): void {
    this.reservedBytes = Math.max(0, this.reservedBytes - byteSize);
  }

  private async upload(prepared: PreparedAttributeAwareLodSet): Promise<Entry> {
    const plan = validatePreparedSet(prepared);
    if (plan.byteSize > this.maxBytesPerPrimitive) {
      throw new AttributeAwareLodGpuCacheError(
        'prepared primitive requires ' + plan.byteSize + ' bytes, above the per-primitive GPU cache limit ' +
        this.maxBytesPerPrimitive,
      );
    }
    const maxBufferSize = this.device.limits.maxBufferSize;
    for (let index = 0; index < prepared.levels.length; index += 1) {
      const level = prepared.levels[index]!;
      const layout = plan.layouts[index]!;
      const vertexBytes = level.positions.length / 3 * layout.vertexStride;
      if (vertexBytes > maxBufferSize || level.indices.byteLength > maxBufferSize ||
          layout.vertexStride > this.device.limits.maxVertexBufferArrayStride) {
        throw new AttributeAwareLodGpuCacheError('level ' + index + ' exceeds GPU device buffer/vertex stride limits');
      }
    }

    this.reserveBytes(plan.byteSize);
    let reservationCommitted = false;
    try {
    const allocated: GPUBuffer[] = [];
    const gpuLevels: AttributeAwareLodGpuLevel[] = [];
    const filters: GPUErrorFilter[] = ['internal', 'out-of-memory', 'validation'];
    let scopesPushed = 0;
    let allocationError: unknown;
    try {
      for (const filter of filters) {
        this.device.pushErrorScope(filter);
        scopesPushed += 1;
      }
      for (let index = 0; index < prepared.levels.length; index += 1) {
        const level = prepared.levels[index]!;
        const layout = plan.layouts[index]!;
        const vertexData = interleave(level, layout, index);
        const readbackUsage = this.readbackForTests ? GPU_BUFFER_COPY_SRC : 0;
        const vertex = this.device.createBuffer({
          label: 'Attribute-aware LOD level ' + index + ' vertices',
          size: vertexData.byteLength,
          usage: GPU_BUFFER_VERTEX | GPU_BUFFER_COPY_DST | readbackUsage,
        });
        allocated.push(vertex);
        const indexBuffer = this.device.createBuffer({
          label: 'Attribute-aware LOD level ' + index + ' indices',
          size: level.indices.byteLength,
          usage: GPU_BUFFER_INDEX | GPU_BUFFER_COPY_DST | readbackUsage,
        });
        allocated.push(indexBuffer);
        // Re-home caller-provided typed arrays into ArrayBuffer-backed upload views.
        this.device.queue.writeBuffer(vertex, 0, new Float32Array(vertexData));
        this.device.queue.writeBuffer(indexBuffer, 0, new Uint32Array(level.indices));
        gpuLevels.push(Object.freeze({
          vertexBuffer: vertex,
          indexBuffer,
          indexCount: level.indices.length,
          triangleCount: level.triangleCount,
          errorBound: level.objectSpaceErrorBound,
          vertexStride: layout.vertexStride,
          vertexAttributes: layout.attributes,
        }));
      }
    } catch (error) {
      allocationError = error;
    }

    const scopeErrors: unknown[] = [];
    const pendingPops: Promise<GPUError | null>[] = [];
    while (scopesPushed > 0) {
      scopesPushed -= 1;
      try {
        // popErrorScope removes the top scope synchronously. Pop the entire
        // stack before awaiting any result so lower scopes cannot capture
        // unrelated same-device work while an upper pop promise is pending.
        pendingPops.push(this.device.popErrorScope());
      } catch (error) {
        scopeErrors.push(error);
      }
    }
    const popped = await Promise.allSettled(pendingPops);
    for (const result of popped) {
      if (result.status === 'rejected') scopeErrors.push(result.reason);
      else if (result.value) scopeErrors.push(result.value);
    }
    if (allocationError !== undefined || scopeErrors.length > 0 || this.disposed || this.deviceLost) {
      cleanup(allocated);
      const detail = allocationError !== undefined
        ? errorDetail(allocationError)
        : scopeErrors.length > 0
          ? scopeErrors.map(errorDetail).join('; ')
          : 'cache or device was invalidated during upload';
      throw new AttributeAwareLodGpuCacheError('GPU geometry upload failed: ' + detail, { cause: allocationError ?? scopeErrors[0] });
    }

    const entry: Entry = {
      prepared,
      levels: Object.freeze(gpuLevels),
      byteSize: plan.byteSize,
      references: 0,
      destroyed: false,
    };
    this.entries.set(prepared, entry);
    this.activeEntries.add(entry);
    this.reservedBytes -= plan.byteSize;
    this.residentBytes += plan.byteSize;
    reservationCommitted = true;
    return entry;
    } finally {
      if (!reservationCommitted) this.releaseReservation(plan.byteSize);
    }
  }

  private makeHandle(entry: Entry): AttributeAwareLodGpuGeometry {
    let released = false;
    return Object.freeze({
      levelCount: entry.levels.length,
      byteSize: entry.byteSize,
      getLevel(index: number): AttributeAwareLodGpuLevel {
        if (released || entry.destroyed) throw new AttributeAwareLodGpuCacheError('geometry handle is released or invalid');
        if (!Number.isSafeInteger(index) || index < 0 || index >= entry.levels.length) {
          throw new AttributeAwareLodGpuCacheError('LOD level index is out of range');
        }
        return entry.levels[index]!;
      },
      release: (): void => {
        if (released) return;
        released = true;
        if (entry.destroyed) return;
        entry.references -= 1;
        if (entry.references === 0) this.destroyEntry(entry);
      },
    });
  }
}

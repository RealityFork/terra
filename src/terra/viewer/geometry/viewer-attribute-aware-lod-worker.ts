import {
  MAX_ATTRIBUTE_AWARE_LOD_LEVELS,
  MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES,
  MAX_ATTRIBUTE_AWARE_LOD_VERTICES,
  prepareAttributeAwareLods,
  registerValidatedWorkerAttributeAwareLodSet,
  type AttributeAwareLodDiagnostic,
  type PreparedAttributeAwareLodSet,
  type PrepareAttributeAwareLodsOptions,
} from '../../geometry/attribute-aware-lod-preparation.ts';
import type { AttributeAwareMeshInput } from '../../geometry/mesh-simplify-attributes.ts';
import {
  repackAttributeAwareLodSetForViewer,
  VIEWER_LOD_VERTEX_FLOATS,
  VIEWER_LOD_VERTEX_OFFSETS,
  type RepackedViewerLodLevel,
} from './viewer-attribute-aware-lod-repack.ts';

export interface ViewerAttributeAwareLodWorkerLike {
  onmessage: ((event: { readonly data: unknown }) => void) | null;
  onerror: ((event: { readonly message?: string }) => void) | null;
  onmessageerror: (() => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  terminate(): void;
}

export type ViewerAttributeAwareLodWorkerFactory = () => ViewerAttributeAwareLodWorkerLike;

export interface PreparedAndRepackedAttributeAwareLods {
  readonly prepared: PreparedAttributeAwareLodSet;
  readonly repacked: readonly RepackedViewerLodLevel[];
  /** Exact retained typed-array bytes; release the lease and drop its arrays when the scene is cleared. */
  readonly byteSize: number;
  /** Idempotently returns the logical CPU result budget. The caller must drop array references too. Client disposal also releases accounting. */
  release(): void;
}

interface WorkerRequest {
  readonly type: 'prepare';
  readonly id: number;
  readonly positions: ArrayBuffer;
  readonly indices: ArrayBuffer;
  readonly attributes: Readonly<Record<string, ArrayBuffer>>;
  readonly targetTriangleCounts: readonly number[];
  readonly retainSourceVertexMapping?: true;
  readonly refineSurfaceError?: true;
}

interface WorkerResponse {
  readonly type: 'result';
  readonly id: number;
  readonly prepared: PreparedAttributeAwareLodSet;
  readonly repacked: readonly RepackedViewerLodLevel[];
}

interface WorkerFailure {
  readonly type: 'error';
  readonly id: number;
  readonly message: string;
  readonly code?: 'unsupported-topology' | 'work-budget-exceeded';
}

interface PendingRequest {
  readonly id: number;
  readonly input: AttributeAwareMeshInput;
  readonly targets: readonly number[];
  readonly retainSourceVertexMapping?: true;
  readonly refineSurfaceError?: true;
  readonly resolve: (value: PreparedAndRepackedAttributeAwareLods) => void;
  readonly reject: (error: Error) => void;
  readonly signal?: AbortSignal;
  abortListener?: () => void;
  reservedBytes: number;
  settled: boolean;
}

export class ViewerAttributeAwareLodWorkerError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = 'ViewerAttributeAwareLodWorkerError';
  }
}

export class ViewerAttributeAwareLodWorkerUnsupportedTopologyError extends ViewerAttributeAwareLodWorkerError {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerAttributeAwareLodWorkerUnsupportedTopologyError';
  }
}

export class ViewerAttributeAwareLodWorkerWorkBudgetExceededError extends ViewerAttributeAwareLodWorkerError {
  constructor(message: string) { super(message); this.name = 'ViewerAttributeAwareLodWorkerWorkBudgetExceededError'; }
}

export class ViewerAttributeAwareLodWorkerCancelledError extends Error {
  constructor(message = 'attribute-aware LOD worker request was cancelled') {
    super(message);
    this.name = 'AbortError';
  }
}

export class ViewerAttributeAwareLodWorkerDisposedError extends Error {
  constructor() {
    super('attribute-aware LOD worker client is disposed');
    this.name = 'ViewerAttributeAwareLodWorkerDisposedError';
  }
}

export class ViewerAttributeAwareLodWorkerQueueError extends Error {
  constructor() {
    super('attribute-aware LOD worker queue is full; keep source geometry active');
    this.name = 'ViewerAttributeAwareLodWorkerQueueError';
  }
}

export const DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_WORKER_SCENE_BUDGET_BYTES = 64 * 1024 * 1024;

export class ViewerAttributeAwareLodWorkerBudgetError extends Error {
  constructor() {
    super('attribute-aware LOD results exceed the scene CPU budget; keep source geometry active');
    this.name = 'ViewerAttributeAwareLodWorkerBudgetError';
  }
}

function defaultWorkerFactory(): ViewerAttributeAwareLodWorkerLike {
  if (typeof Worker === 'undefined') {
    throw new ViewerAttributeAwareLodWorkerError('Web Worker is unavailable; keep the source geometry active');
  }
  return new Worker(new URL('./viewer-attribute-aware-lod-worker-entry.ts', import.meta.url), {
    type: 'module',
  }) as unknown as ViewerAttributeAwareLodWorkerLike;
}

const SUPPORTED_ATTRIBUTE_SEMANTICS = ['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT'] as const;

function boundedAttributeEntries(record: Record<string, unknown>, message: string): [string, unknown][] {
  const entries: [string, unknown][] = [];
  for (const semantic in record) {
    if (!Object.prototype.hasOwnProperty.call(record, semantic)) continue;
    if (!SUPPORTED_ATTRIBUTE_SEMANTICS.includes(semantic as typeof SUPPORTED_ATTRIBUTE_SEMANTICS[number]) || entries.length >= 5) {
      throw new ViewerAttributeAwareLodWorkerError(message);
    }
    const descriptor = Object.getOwnPropertyDescriptor(record, semantic);
    if (!descriptor || !Object.prototype.hasOwnProperty.call(descriptor, 'value')) {
      throw new ViewerAttributeAwareLodWorkerError('worker attribute records must contain plain data properties');
    }
    entries.push([semantic, descriptor.value]);
  }
  return entries;
}

function validateRequest(input: AttributeAwareMeshInput, options: PrepareAttributeAwareLodsOptions): number[] {
  if (input === null || typeof input !== 'object' ||
      !(input.positions instanceof Float32Array) || !(input.indices instanceof Uint32Array) ||
      input.positions.length % 3 !== 0 || input.indices.length === 0 || input.indices.length % 3 !== 0) {
    throw new ViewerAttributeAwareLodWorkerError('worker input must contain Float32 xyz positions and Uint32 triangle indices');
  }
  const vertexCount = input.positions.length / 3;
  const triangleCount = input.indices.length / 3;
  if (vertexCount < 3 || vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES ||
      triangleCount > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES) {
    throw new ViewerAttributeAwareLodWorkerError('worker input exceeds the bounded attribute-aware LOD size');
  }
  if (options === null || typeof options !== 'object' ||
      !Array.isArray(options.targetTriangleCounts) ||
      options.targetTriangleCounts.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS - 1 ||
      options.targetTriangleCounts.some((target) => !Number.isSafeInteger(target) || target < 1 || target > triangleCount)) {
    throw new ViewerAttributeAwareLodWorkerError('worker target levels are malformed or exceed the configured level cap');
  }
  if (input.attributes === null || typeof input.attributes !== 'object' || Array.isArray(input.attributes)) {
    throw new ViewerAttributeAwareLodWorkerError('worker attributes must be an object');
  }
  for (const [semantic, value] of boundedAttributeEntries(input.attributes, 'worker input contains unsupported or excessive attributes')) {
    if (!(value instanceof Float32Array) || value.length > vertexCount * 4) {
      throw new ViewerAttributeAwareLodWorkerError('worker attribute ' + semantic + ' is not a bounded Float32Array');
    }
    if (semantic === 'TEXCOORD_1' && (value.length !== vertexCount * 2 || value.some(component => !Number.isFinite(component)))) {
      throw new ViewerAttributeAwareLodWorkerError('worker TEXCOORD_1 must contain finite Float32 vec2 values for every vertex');
    }
  }
  return [...options.targetTriangleCounts];
}

function sumTypedArrayBytes(input: AttributeAwareMeshInput): number {
  let total = input.positions.byteLength + input.indices.byteLength;
  for (const values of Object.values(input.attributes)) total += values.byteLength;
  if (!Number.isSafeInteger(total)) throw new ViewerAttributeAwareLodWorkerBudgetError();
  return total;
}

/** Conservative peak reservation for the request snapshot, transfer copy, and prepared/repacked outputs. */
export function estimateViewerAttributeAwareLodWorkerReservationBytes(
  input: AttributeAwareMeshInput,
  options: PrepareAttributeAwareLodsOptions,
): number {
  const targets = validateRequest(input, options);
  const vertexCount = input.positions.length / 3;
  const sourceIndexBytes = input.indices.byteLength;
  const sourceVertexBytes = sumTypedArrayBytes(input);
  const outputBytesPerLevel =
    sourceVertexBytes +
    sourceIndexBytes +
    vertexCount * (VIEWER_LOD_VERTEX_FLOATS + (input.attributes.TEXCOORD_1 ? 2 : 0)) * Float32Array.BYTES_PER_ELEMENT +
    sourceIndexBytes +
    (options.retainSourceVertexMapping ? vertexCount * Uint32Array.BYTES_PER_ELEMENT : 0);
  const possibleLevelCount = Math.min(MAX_ATTRIBUTE_AWARE_LOD_LEVELS, new Set(targets).size + 1);
  // Include both face sets, their vertex references, and the incident-face lookup during the worker pass.
  const coverBytes = options.refineSurfaceError ? input.indices.length / 3 * 1024 : 0;
  const total = outputBytesPerLevel * possibleLevelCount + sourceVertexBytes * 2 + coverBytes;
  if (!Number.isSafeInteger(total)) throw new ViewerAttributeAwareLodWorkerBudgetError();
  return total;
}

function actualResultBytes(value: WorkerResponse): number {
  let total = 0;
  for (const level of value.prepared.levels) {
    total += level.positions.byteLength + level.indices.byteLength + (level.sourceVertexToOutputVertex?.byteLength ?? 0);
    for (const attribute of Object.values(level.attributes)) total += attribute.byteLength;
  }
  for (const level of value.repacked) total += level.vertices.byteLength + level.indices.byteLength + (level.texcoord1Stream?.byteLength ?? 0);
  if (!Number.isSafeInteger(total)) throw new ViewerAttributeAwareLodWorkerBudgetError();
  return total;
}

function snapshotInput(input: AttributeAwareMeshInput): AttributeAwareMeshInput {
  const attributes: Record<string, Float32Array> = {};
  for (const [semantic, values] of Object.entries(input.attributes)) attributes[semantic] = values.slice();
  return {
    positions: input.positions.slice(),
    indices: input.indices.slice(),
    attributes,
  };
}

function cloneBuffer<T extends Float32Array | Uint32Array>(source: T): ArrayBuffer {
  return source.slice().buffer as ArrayBuffer;
}

function makeWorkerRequest(id: number, input: AttributeAwareMeshInput, targets: readonly number[], retainSourceVertexMapping?: true, refineSurfaceError?: true): {
  request: WorkerRequest;
  transfer: Transferable[];
} {
  const positions = cloneBuffer(input.positions);
  const indices = cloneBuffer(input.indices);
  const attributes: Record<string, ArrayBuffer> = {};
  for (const [semantic, values] of Object.entries(input.attributes)) {
    attributes[semantic] = cloneBuffer(values);
  }
  const transfer = [positions, indices, ...Object.values(attributes)];
  return {
    request: { type: 'prepare', id, positions, indices, attributes, targetTriangleCounts: targets,
      ...(retainSourceVertexMapping ? { retainSourceVertexMapping } : {}), ...(refineSurfaceError ? { refineSurfaceError } : {}) },
    transfer,
  };
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function assertFullSpanArray(view: ArrayBufferView): void {
  if (view.byteOffset !== 0 || view.byteLength !== view.buffer.byteLength) {
    throw new ViewerAttributeAwareLodWorkerError('worker arrays must own their complete backing buffers');
  }
}

function validateResponse(value: unknown, request: PendingRequest): WorkerResponse | WorkerFailure {
  if (!isRecord(value) || value.id !== request.id || (value.type !== 'result' && value.type !== 'error')) {
    throw new ViewerAttributeAwareLodWorkerError('worker returned a malformed response');
  }
  if (value.type === 'error') {
    if (typeof value.message !== 'string' ||
        (value.code !== undefined && value.code !== 'unsupported-topology' && value.code !== 'work-budget-exceeded')) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned a malformed error');
    }
    return value as unknown as WorkerFailure;
  }
  if (!isRecord(value.prepared) || !Array.isArray(value.prepared.levels) ||
      !Array.isArray(value.prepared.diagnostics) || !Array.isArray(value.repacked) ||
      value.prepared.levels.length === 0 || value.prepared.levels.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS ||
      value.prepared.levels.length !== value.repacked.length ||
      value.prepared.diagnostics.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS - 1 ||
      (value.prepared.status !== 'prepared' && value.prepared.status !== 'source-only') ||
      !Number.isSafeInteger(value.prepared.sourceTriangleCount) ||
      value.prepared.sourceTriangleCount !== request.input.indices.length / 3) {
    throw new ViewerAttributeAwareLodWorkerError('worker returned incomplete prepared LOD data');
  }
  const prepared = value.prepared as unknown as PreparedAttributeAwareLodSet;
  const repacked = value.repacked as unknown as readonly RepackedViewerLodLevel[];
  if ((prepared.status === 'source-only') !== (prepared.levels.length === 1)) {
    throw new ViewerAttributeAwareLodWorkerError('worker returned an inconsistent prepared status');
  }

  let previousTriangleCount = Number.POSITIVE_INFINITY;
  let previousErrorBound = 0;
  for (let index = 0; index < prepared.levels.length; index += 1) {
    const level = prepared.levels[index]!;
    const packed = repacked[index]!;
    if (!isRecord(level) || !(level.positions instanceof Float32Array) || !(level.indices instanceof Uint32Array)) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned malformed level geometry');
    }
    assertFullSpanArray(level.positions);
    assertFullSpanArray(level.indices);
    const vertexCount = level.positions.length / 3;
    const triangleCount = level.indices.length / 3;
    if (level.positions.length % 3 !== 0 || vertexCount < 3 || vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES ||
        triangleCount < 1 || triangleCount > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES ||
        !Number.isSafeInteger(level.triangleCount) || level.triangleCount !== triangleCount ||
        !Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < previousErrorBound ||
        triangleCount >= previousTriangleCount || (index === 0 && level.objectSpaceErrorBound !== 0) ||
        (index === 0 ? level.kind !== 'source' : level.kind !== 'reduced')) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned invalid level size, ordering, or error bounds');
    }
    for (const component of level.positions) {
      if (!Number.isFinite(component)) throw new ViewerAttributeAwareLodWorkerError('worker POSITION contains a non-finite value');
    }
    for (const vertex of level.indices) {
      if (vertex >= vertexCount) throw new ViewerAttributeAwareLodWorkerError('worker index references a missing vertex');
    }
    const mapping = level.sourceVertexToOutputVertex;
    if (index > 0 && request.retainSourceVertexMapping) {
      if (!(mapping instanceof Uint32Array) || mapping.length !== request.input.positions.length / 3) {
        throw new ViewerAttributeAwareLodWorkerError('worker returned malformed LOD vertex mapping');
      }
      assertFullSpanArray(mapping);
      const covered = new Uint8Array(vertexCount);
      for (const output of mapping) {
        if (output === 0xffffffff) continue;
        if (output >= vertexCount) throw new ViewerAttributeAwareLodWorkerError('worker mapped a source vertex outside the reduced level');
        covered[output] = 1;
      }
      if (covered.includes(0)) throw new ViewerAttributeAwareLodWorkerError('worker vertex mapping leaves a reduced vertex without a source');
    } else if (mapping !== undefined) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned unexpected LOD vertex mapping');
    }

    const attrs = level.attributes as unknown as Record<string, unknown>;
    if (!isRecord(attrs)) throw new ViewerAttributeAwareLodWorkerError('worker returned malformed level attributes');
    const attributeEntries = boundedAttributeEntries(attrs, 'worker returned unsupported or excessive level attributes');
    const expectedComponents: Readonly<Record<string, readonly number[]>> = {
      NORMAL: [3], TEXCOORD_0: [2], TEXCOORD_1: [2], COLOR_0: [3, 4], TANGENT: [4],
    };
    if (!(attrs.NORMAL instanceof Float32Array)) {
      throw new ViewerAttributeAwareLodWorkerError('worker level omitted required NORMAL data');
    }
    for (const [semantic, attribute] of attributeEntries) {
      const components = expectedComponents[semantic];
      if (!(attribute instanceof Float32Array) || !components?.some((count) => attribute.length === vertexCount * count)) {
        throw new ViewerAttributeAwareLodWorkerError('worker returned malformed ' + semantic + ' data');
      }
      assertFullSpanArray(attribute);
      for (const component of attribute) {
        if (!Number.isFinite(component)) throw new ViewerAttributeAwareLodWorkerError('worker ' + semantic + ' contains a non-finite value');
      }
    }
    const expectsUv1 = request.input.attributes.TEXCOORD_1 !== undefined;
    if (expectsUv1 !== (attrs.TEXCOORD_1 instanceof Float32Array)) {
      throw new ViewerAttributeAwareLodWorkerError('worker level UV1 presence differs from request');
    }
    if (attrs.COLOR_0 instanceof Float32Array && attrs.COLOR_0.some((component) => component < 0 || component > 1)) {
      throw new ViewerAttributeAwareLodWorkerError('worker COLOR_0 is outside [0, 1]');
    }
    if (attrs.TANGENT instanceof Float32Array) {
      for (let vertex = 0; vertex < vertexCount; vertex += 1) {
        const handedness = attrs.TANGENT[vertex * 4 + 3]!;
        if (handedness !== 1 && handedness !== -1) {
          throw new ViewerAttributeAwareLodWorkerError('worker tangent handedness is invalid');
        }
      }
    }

    if (!isRecord(packed) || !(packed.vertices instanceof Float32Array) ||
        !(packed.indices instanceof Uint32Array) || packed.kind !== level.kind ||
        packed.vertexCount !== vertexCount || packed.indexCount !== level.indices.length ||
        packed.triangleCount !== triangleCount || packed.sourceLevelIndex !== index ||
        packed.vertices.length !== vertexCount * VIEWER_LOD_VERTEX_FLOATS ||
        packed.indices.length !== level.indices.length ||
        packed.objectSpaceErrorBound !== level.objectSpaceErrorBound) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned inconsistent repacked geometry metadata');
    }
    assertFullSpanArray(packed.vertices);
    assertFullSpanArray(packed.indices);
    if (expectsUv1) {
      const uv1 = attrs.TEXCOORD_1 as Float32Array;
      if (!(packed.texcoord1Stream instanceof Float32Array) || packed.texcoord1Stream.length !== vertexCount * 2) {
        throw new ViewerAttributeAwareLodWorkerError('worker returned malformed repacked TEXCOORD_1');
      }
      assertFullSpanArray(packed.texcoord1Stream);
      if (packed.texcoord1Stream.some((value, i) => value !== uv1[i])) {
        throw new ViewerAttributeAwareLodWorkerError('repacked worker TEXCOORD_1 differs from prepared attributes');
      }
    } else if (packed.texcoord1Stream !== undefined) {
      throw new ViewerAttributeAwareLodWorkerError('worker returned unexpected repacked TEXCOORD_1');
    }
    for (const component of packed.vertices) {
      if (!Number.isFinite(component)) throw new ViewerAttributeAwareLodWorkerError('repacked worker vertex data is non-finite');
    }
    for (let i = 0; i < packed.indices.length; i += 1) {
      if (packed.indices[i] !== level.indices[i] || packed.indices[i]! >= vertexCount) {
        throw new ViewerAttributeAwareLodWorkerError('repacked worker indices do not match prepared geometry');
      }
    }
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const packedBase = vertex * VIEWER_LOD_VERTEX_FLOATS;
      const positionBase = vertex * 3;
      const attributeBase = vertex * 3;
      for (let component = 0; component < 3; component += 1) {
        if (packed.vertices[packedBase + VIEWER_LOD_VERTEX_OFFSETS.POSITION + component] !== level.positions[positionBase + component]) {
          throw new ViewerAttributeAwareLodWorkerError('repacked worker POSITION differs from prepared geometry');
        }
        if (packed.vertices[packedBase + VIEWER_LOD_VERTEX_OFFSETS.NORMAL + component] !== attrs.NORMAL[attributeBase + component]) {
          throw new ViewerAttributeAwareLodWorkerError('repacked worker NORMAL differs from prepared attributes');
        }
      }
      const uv = attrs.TEXCOORD_0 instanceof Float32Array ? attrs.TEXCOORD_0 : undefined;
      const uvBase = vertex * 2;
      for (let component = 0; component < 2; component += 1) {
        const expected = uv?.[uvBase + component] ?? 0;
        if (packed.vertices[packedBase + VIEWER_LOD_VERTEX_OFFSETS.TEXCOORD_0 + component] !== expected) {
          throw new ViewerAttributeAwareLodWorkerError('repacked worker TEXCOORD_0 differs from prepared attributes');
        }
      }
      const tangent = attrs.TANGENT instanceof Float32Array ? attrs.TANGENT : undefined;
      const tangentBase = vertex * 4;
      for (let component = 0; component < 4; component += 1) {
        const expected = tangent?.[tangentBase + component] ?? 0;
        if (packed.vertices[packedBase + VIEWER_LOD_VERTEX_OFFSETS.TANGENT + component] !== expected) {
          throw new ViewerAttributeAwareLodWorkerError('repacked worker TANGENT differs from prepared attributes');
        }
      }
      const colors = attrs.COLOR_0 instanceof Float32Array ? attrs.COLOR_0 : undefined;
      const colorComponents = colors ? colors.length / vertexCount : 0;
      const colorBase = vertex * colorComponents;
      for (let component = 0; component < 4; component += 1) {
        const expected = colors
          ? component < colorComponents ? colors[colorBase + component]! : component === 3 ? 1 : 0
          : 1;
        if (packed.vertices[packedBase + VIEWER_LOD_VERTEX_OFFSETS.COLOR_0 + component] !== expected) {
          throw new ViewerAttributeAwareLodWorkerError('repacked worker COLOR_0 differs from prepared attributes');
        }
      }
    }

    if (index === 0) {
      const source = request.input;
      if (Object.keys(attrs).length !== Object.keys(source.attributes).length ||
          Object.keys(attrs).some((semantic) => !(semantic in source.attributes)) ||
          level.positions.length !== source.positions.length || level.indices.length !== source.indices.length ||
          level.positions.some((component, i) => component !== source.positions[i]) ||
          level.indices.some((vertex, i) => vertex !== source.indices[i])) {
        throw new ViewerAttributeAwareLodWorkerError('worker source level does not match the request snapshot');
      }
      for (const [semantic, values] of Object.entries(source.attributes)) {
        const actual = attrs[semantic];
        if (!(actual instanceof Float32Array) || actual.length !== values.length ||
            actual.some((component, i) => component !== values[i])) {
          throw new ViewerAttributeAwareLodWorkerError('worker source ' + semantic + ' differs from the request snapshot');
        }
      }
    }
    previousTriangleCount = triangleCount;
    previousErrorBound = level.objectSpaceErrorBound;
  }
  const registeredPrepared = registerValidatedWorkerAttributeAwareLodSet(prepared);
  const registeredRepacked = Object.freeze(repacked.map((level, sourceLevelIndex) =>
    Object.freeze({
      ...level,
      sourceLevelIndex,
      geometryIdentity: registeredPrepared.levels[sourceLevelIndex]!,
    }),
  ));
  return Object.freeze({
    type: 'result' as const,
    id: request.id,
    prepared: registeredPrepared,
    repacked: registeredRepacked,
  });
}

export interface ViewerAttributeAwareLodWorkerOptions {
  readonly workerFactory?: ViewerAttributeAwareLodWorkerFactory;
  /** Maximum queued requests in addition to the currently running request. */
  readonly maxQueuedRequests?: number;
  /** Scene-wide logical budget for retained CPU output arrays plus in-flight result reservations. */
  readonly maxRetainedBytes?: number;
}

/**
 * Serial, cancellable CPU preparation and viewer-layout repacking in one module
 * worker. Requests are bounded and snapshot source arrays before queueing, then
 * transfer worker-owned copies. Attribute maps must be ordinary own data-property
 * records using only the five supported glTF semantics. Reservations include both
 * source-sized copies and worst-case retained outputs. Worker failure rejects the request; callers
 * should retain source geometry.
 * No synchronous fallback is attempted, since it would put the same expensive
 * work back on the render thread.
 */
export class ViewerAttributeAwareLodWorkerClient {
  private readonly workerFactory: ViewerAttributeAwareLodWorkerFactory;
  private readonly maxQueuedRequests: number;
  readonly maxRetainedBytes: number;
  private retainedBytesValue = 0;
  private reservedBytesValue = 0;
  private readonly leaseReleases = new Set<() => void>();
  private worker: ViewerAttributeAwareLodWorkerLike | undefined;
  private active: PendingRequest | undefined;
  private readonly queue: PendingRequest[] = [];
  private nextId = 1;
  private disposed = false;

  constructor(options: ViewerAttributeAwareLodWorkerOptions = {}) {
    this.workerFactory = options.workerFactory ?? defaultWorkerFactory;
    this.maxQueuedRequests = options.maxQueuedRequests ?? 2;
    this.maxRetainedBytes = options.maxRetainedBytes ?? DEFAULT_VIEWER_ATTRIBUTE_AWARE_LOD_WORKER_SCENE_BUDGET_BYTES;
    if (!Number.isSafeInteger(this.maxQueuedRequests) || this.maxQueuedRequests < 0 || this.maxQueuedRequests > 32) {
      throw new ViewerAttributeAwareLodWorkerError('maxQueuedRequests must be an integer in [0, 32]');
    }
    if (!Number.isSafeInteger(this.maxRetainedBytes) || this.maxRetainedBytes < 0) {
      throw new ViewerAttributeAwareLodWorkerError('maxRetainedBytes must be a nonnegative safe integer');
    }
  }

  get retainedBytes(): number { return this.retainedBytesValue; }
  get reservedBytes(): number { return this.reservedBytesValue; }

  prepare(
    input: AttributeAwareMeshInput,
    options: PrepareAttributeAwareLodsOptions,
    signal?: AbortSignal,
  ): Promise<PreparedAndRepackedAttributeAwareLods> {
    if (this.disposed) return Promise.reject(new ViewerAttributeAwareLodWorkerDisposedError());
    if (signal?.aborted) return Promise.reject(new ViewerAttributeAwareLodWorkerCancelledError());
    let targets: number[];
    let reservationBytes = 0;
    let sourceSnapshot: AttributeAwareMeshInput;
    let reservationHeld = false;
    try {
      targets = validateRequest(input, options);
      if (this.active && this.queue.length >= this.maxQueuedRequests) {
        return Promise.reject(new ViewerAttributeAwareLodWorkerQueueError());
      }
      reservationBytes = estimateViewerAttributeAwareLodWorkerReservationBytes(input, options);
      const available = this.maxRetainedBytes - this.retainedBytesValue;
      if (this.reservedBytesValue > available || reservationBytes > available - this.reservedBytesValue) {
        return Promise.reject(new ViewerAttributeAwareLodWorkerBudgetError());
      }
      this.reservedBytesValue += reservationBytes;
      reservationHeld = true;
      sourceSnapshot = snapshotInput(input);
    } catch (error) {
      if (reservationHeld) this.reservedBytesValue -= reservationBytes;
      return Promise.reject(error instanceof Error ? error : new ViewerAttributeAwareLodWorkerError(String(error)));
    }

    return new Promise((resolve, reject) => {
      const request: PendingRequest = {
        id: this.nextId++,
        input: sourceSnapshot,
        targets,
        ...(options.retainSourceVertexMapping ? { retainSourceVertexMapping: true as const } : {}),
        ...(options.refineSurfaceError ? { refineSurfaceError: true as const } : {}),
        resolve,
        reject,
        ...(signal === undefined ? {} : { signal }),
        reservedBytes: reservationBytes,
        settled: false,
      };
      if (signal) {
        request.abortListener = () => this.cancel(request);
        signal.addEventListener('abort', request.abortListener, { once: true });
      }
      this.queue.push(request);
      this.dispatchNext();
    });
  }

  dispose(): void {
    if (this.disposed) return;
    this.disposed = true;
    this.terminateWorker();
    if (this.active) this.rejectRequest(this.active, new ViewerAttributeAwareLodWorkerDisposedError());
    this.active = undefined;
    for (const request of this.queue.splice(0)) {
      this.rejectRequest(request, new ViewerAttributeAwareLodWorkerDisposedError());
    }
    for (const release of [...this.leaseReleases]) release();
  }

  private cancel(request: PendingRequest): void {
    if (request.settled) return;
    const queuedIndex = this.queue.indexOf(request);
    if (queuedIndex >= 0) {
      this.queue.splice(queuedIndex, 1);
      this.rejectRequest(request, new ViewerAttributeAwareLodWorkerCancelledError());
      return;
    }
    if (this.active !== request) return;
    this.terminateWorker();
    this.active = undefined;
    this.rejectRequest(request, new ViewerAttributeAwareLodWorkerCancelledError());
    this.dispatchNext();
  }

  private dispatchNext(): void {
    if (this.disposed || this.active || this.queue.length === 0) return;
    const request = this.queue.shift()!;
    if (request.signal?.aborted) {
      this.rejectRequest(request, new ViewerAttributeAwareLodWorkerCancelledError());
      this.dispatchNext();
      return;
    }
    this.active = request;
    try {
      if (!this.worker) {
        const worker = this.workerFactory();
        this.worker = worker;
        worker.onmessage = (event) => this.receive(worker, event.data);
        worker.onerror = (event) => this.failWorker(worker, event.message ?? 'worker runtime error');
        worker.onmessageerror = () => this.failWorker(worker, 'worker message could not be decoded');
      }
      const { request: payload, transfer } = makeWorkerRequest(request.id, request.input, request.targets, request.retainSourceVertexMapping, request.refineSurfaceError);
      this.worker!.postMessage(payload, transfer);
    } catch (error) {
      this.terminateWorker();
      this.active = undefined;
      this.rejectRequest(request, error instanceof ViewerAttributeAwareLodWorkerError
        ? error
        : new ViewerAttributeAwareLodWorkerError('failed to start attribute-aware LOD worker; keep source geometry active', { cause: error }));
      this.dispatchNext();
    }
  }

  private receive(worker: ViewerAttributeAwareLodWorkerLike | undefined, data: unknown): void {
    if (!worker || worker !== this.worker || !this.active) return;
    const request = this.active;
    try {
      // A duplicate response from an earlier request may arrive late; an ID
      // that was never dispatched is a protocol error and must not strand the
      // active request or its retained-byte reservation.
      if (isRecord(data) && Number.isSafeInteger(data.id) && (data.id as number) >= 1 &&
          (data.id as number) < request.id) return;
      const response = validateResponse(data, request);
      if (response.type === 'error') {
        this.active = undefined;
        this.rejectRequest(request, response.code === 'unsupported-topology'
          ? new ViewerAttributeAwareLodWorkerUnsupportedTopologyError(response.message)
          : response.code === 'work-budget-exceeded' ? new ViewerAttributeAwareLodWorkerWorkBudgetExceededError(response.message)
          : new ViewerAttributeAwareLodWorkerError(response.message));
      } else {
        const lease = this.commitResult(request, response);
        this.active = undefined;
        this.resolveRequest(request, lease);
      }
      this.dispatchNext();
    } catch (error) {
      this.terminateWorker();
      this.active = undefined;
      this.rejectRequest(request, error instanceof ViewerAttributeAwareLodWorkerError
        ? error
        : new ViewerAttributeAwareLodWorkerError('invalid worker result', { cause: error }));
      this.dispatchNext();
    }
  }

  private failWorker(worker: ViewerAttributeAwareLodWorkerLike | undefined, message: string): void {
    if (!worker || worker !== this.worker) return;
    this.terminateWorker();
    const request = this.active;
    this.active = undefined;
    if (request) this.rejectRequest(request, new ViewerAttributeAwareLodWorkerError(message));
    this.dispatchNext();
  }

  private commitResult(request: PendingRequest, response: WorkerResponse): PreparedAndRepackedAttributeAwareLods {
    const byteSize = actualResultBytes(response);
    if (byteSize > request.reservedBytes) throw new ViewerAttributeAwareLodWorkerBudgetError();
    this.reservedBytesValue -= request.reservedBytes;
    request.reservedBytes = 0;
    this.retainedBytesValue += byteSize;
    let released = false;
    const release = (): void => {
      if (released) return;
      released = true;
      this.retainedBytesValue -= byteSize;
      this.leaseReleases.delete(release);
    };
    this.leaseReleases.add(release);
    return Object.freeze({
      prepared: response.prepared,
      repacked: response.repacked,
      byteSize,
      release,
    });
  }

  private terminateWorker(): void {
    const worker = this.worker;
    this.worker = undefined;
    if (!worker) return;
    worker.onmessage = null;
    worker.onerror = null;
    worker.onmessageerror = null;
    worker.terminate();
  }

  private resolveRequest(request: PendingRequest, value: PreparedAndRepackedAttributeAwareLods): void {
    if (request.settled) return;
    request.settled = true;
    if (request.abortListener) request.signal?.removeEventListener('abort', request.abortListener);
    request.resolve(value);
  }

  private rejectRequest(request: PendingRequest, error: Error): void {
    if (request.settled) return;
    request.settled = true;
    if (request.abortListener) request.signal?.removeEventListener('abort', request.abortListener);
    if (request.reservedBytes > 0) {
      this.reservedBytesValue -= request.reservedBytes;
      request.reservedBytes = 0;
    }
    request.reject(error);
  }
}


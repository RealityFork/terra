import { buildIndexedMeshBvh, type IndexedMeshBvh } from '../../geometry/mesh-bvh.ts';
import { pickBvhSceneAtCursor } from '../../geometry/mesh-bvh-scene-picking.ts';
import type { CursorRayInput } from '../../interaction/cursor-ray.ts';
import { pickStaticScene, type StaticRayPickObject, type StaticSceneRayHit } from '../../interaction/scene-ray-picking.ts';

export interface ViewerBvhPickObject extends StaticRayPickObject {
  /**
   * Shared primitive identity. All instances of a primitive use the same key.
   * Mutating its positions or indices does not invalidate the BVH automatically;
   * call ViewerBvhPicker.invalidateGeometry(key) after such a change.
   */
  readonly geometryKey: object;
}

export interface ViewerBvhPickerLimits {
  /** Per-primitive cap. BVH currently copies its CPU geometry. Defaults to 250,000 vertices. */
  readonly maxVertices?: number;
  /** Per-primitive cap. Defaults to 100,000 triangles. */
  readonly maxTriangles?: number;
}

export interface ViewerBvhPickResult {
  readonly hit: StaticSceneRayHit | undefined;
  readonly mode: 'bvh' | 'brute-force';
  readonly fallbackReason?: string;
}

export type ViewerBvhGeometryResult =
  | { readonly kind: 'bvh'; readonly bvh: IndexedMeshBvh }
  | { readonly kind: 'fallback'; readonly reason: string };

type CacheEntry = ViewerBvhGeometryResult;

/**
 * Lazily caches a CPU BVH per shared primitive identity. If any visible
 * primitive exceeds the configured cap or cannot be built, the whole query
 * uses the established brute-force picker so ordering/culling semantics stay
 * identical. Geometry mutations are not detected: call invalidateGeometry for
 * each changed primitive key after changing positions or indices. This is picking
 * acceleration only; it does not virtualize or reduce rendering work.
 */
export class ViewerBvhPicker {
  private cache = new WeakMap<object, CacheEntry>();
  private builds = 0;
  private readonly maxVertices: number;
  private readonly maxTriangles: number;

  constructor(limits: ViewerBvhPickerLimits = {}) {
    this.maxVertices = limits.maxVertices ?? 250_000;
    this.maxTriangles = limits.maxTriangles ?? 100_000;
    if (!Number.isSafeInteger(this.maxVertices) || this.maxVertices < 0) {
      throw new RangeError('maxVertices must be a non-negative safe integer');
    }
    if (!Number.isSafeInteger(this.maxTriangles) || this.maxTriangles < 0) {
      throw new RangeError('maxTriangles must be a non-negative safe integer');
    }
  }

  /** Diagnostic count for tests/status; cache contents remain private. */
  get buildCount(): number {
    return this.builds;
  }

  /** Drop all cached BVHs when a scene is replaced. */
  clear(): void {
    this.cache = new WeakMap<object, CacheEntry>();
    this.builds = 0;
  }

  /**
   * Drop one cached BVH or fallback entry after its source positions or indices
   * change. This is explicit invalidation; the picker does not watch array data.
   */
  invalidateGeometry(geometryKey: object): void {
    this.cache.delete(geometryKey);
  }

  /** Lazily get the cached BVH or the explicit bounded-build fallback for one primitive. */
  getBvhResultFor(object: ViewerBvhPickObject): ViewerBvhGeometryResult {
    return this.ensureEntry(object);
  }

  getBvhFor(object: ViewerBvhPickObject): IndexedMeshBvh | undefined {
    const entry = this.ensureEntry(object);
    return entry.kind === 'bvh' ? entry.bvh : undefined;
  }

  private ensureEntry(object: ViewerBvhPickObject): CacheEntry {
    const cached = this.cache.get(object.geometryKey);
    if (cached) return cached;

    const vertexCount = object.positions.length / 3;
    const triangleCount = object.indices.length / 3;
    if (!Number.isSafeInteger(vertexCount) || object.positions.length % 3 !== 0) {
      const entry: CacheEntry = {
        kind: 'fallback',
        reason: 'primitive POSITION data is not a complete finite-length XYZ stream',
      };
      this.cache.set(object.geometryKey, entry);
      return entry;
    }
    if (!Number.isSafeInteger(triangleCount) || object.indices.length % 3 !== 0) {
      const entry: CacheEntry = {
        kind: 'fallback',
        reason: 'primitive indices are not a complete triangle stream',
      };
      this.cache.set(object.geometryKey, entry);
      return entry;
    }
    if (vertexCount > this.maxVertices || triangleCount > this.maxTriangles) {
      const entry: CacheEntry = {
        kind: 'fallback',
        reason: `primitive exceeds lazy BVH cap (vertices ${vertexCount}/${this.maxVertices}, triangles ${triangleCount}/${this.maxTriangles})`,
      };
      this.cache.set(object.geometryKey, entry);
      return entry;
    }

    try {
      const bvh = buildIndexedMeshBvh(object.positions, object.indices);
      const entry: CacheEntry = { kind: 'bvh', bvh };
      this.cache.set(object.geometryKey, entry);
      this.builds += 1;
      return entry;
    } catch (error) {
      const entry: CacheEntry = {
        kind: 'fallback',
        reason: 'BVH build failed: ' + (error instanceof Error ? error.message : String(error)),
      };
      this.cache.set(object.geometryKey, entry);
      return entry;
    }
  }

  pick(input: CursorRayInput & { readonly objects: readonly ViewerBvhPickObject[] }): ViewerBvhPickResult {
    let fallbackReason: string | undefined;
    const seen = new Set<object>();
    for (const object of input.objects) {
      if (seen.has(object.geometryKey)) continue;
      seen.add(object.geometryKey);
      const entry = this.ensureEntry(object);
      if (entry.kind === 'fallback') fallbackReason ??= entry.reason;
    }

    if (fallbackReason !== undefined) {
      return {
        hit: pickStaticScene(input),
        mode: 'brute-force',
        fallbackReason,
      };
    }

    const objectsById = new Map(input.objects.map((object) => [object.id, object]));
    const instances = input.objects.map((object) => {
      const entry = this.cache.get(object.geometryKey);
      if (!entry || entry.kind !== 'bvh') {
        throw new Error('BVH cache state changed during a synchronous query.');
      }
      return {
        id: object.id,
        bvh: entry.bvh,
        worldMatrix: object.worldMatrix,
        backfaceCulling: !object.doubleSided,
        frontFace: object.frontFace,
      };
    });
    const bvhHit = pickBvhSceneAtCursor({ ...input, instances });
    if (!bvhHit) return { hit: undefined, mode: 'bvh' };
    if (!objectsById.has(bvhHit.instanceId)) throw new Error('BVH picker returned an unknown instance id.');
    return {
      mode: 'bvh',
      hit: {
        objectId: bvhHit.instanceId,
        distance: bvhHit.distance,
        point: bvhHit.point,
        barycentric: bvhHit.barycentric,
        triangleIndex: bvhHit.triangleIndex,
      },
    };
  }
}

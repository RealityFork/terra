import { createCursorWorldRay, type CursorRayInput, type WorldRay } from '../interaction/cursor-ray.ts';
import { MeshBvhInstanceError, rayPickBvhInstance, type MeshBvhInstanceHit } from './mesh-bvh-instance.ts';
import type { IndexedMeshBvh } from './mesh-bvh.ts';

export class MeshBvhScenePickingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MeshBvhScenePickingError';
  }
}

export interface StaticBvhInstance {
  /** Stable, non-empty identifier, unique in this query. */
  readonly id: string;
  readonly bvh: IndexedMeshBvh;
  /** Current column-major affine object-to-world matrix. */
  readonly worldMatrix: ArrayLike<number>;
  /** Cull world-space back-facing triangles; defaults to false (two-sided). */
  readonly backfaceCulling?: boolean;
  /** World-space front-face convention for culling; defaults to "ccw". */
  readonly frontFace?: 'ccw' | 'cw';
}

export interface BvhScenePickInput extends CursorRayInput {
  readonly instances: readonly StaticBvhInstance[];
}

export interface BvhScenePickHit extends MeshBvhInstanceHit {
  readonly instanceId: string;
}

/**
 * Pick the nearest hit among static, two-sided BVH mesh instances at a cursor.
 *
 * The screen ray is created once and shared by all instance queries. Distances
 * are measured in world units from the unprojected near-plane ray origin.
 * Equal-distance results are resolved by lexicographically smaller instance
 * id. Callers may supply current transforms on each invocation; this helper
 * does not evaluate animation or modify geometry.
 *
 * Alpha/transparency, skinning, morphing, and dynamic BVH updates are outside
 * this helper's contract.
 */
export function pickBvhSceneAtCursor(input: BvhScenePickInput): BvhScenePickHit | undefined {
  if (input === null || typeof input !== 'object') {
    throw new MeshBvhScenePickingError('input must be an object');
  }
  if (!Array.isArray(input.instances)) {
    throw new MeshBvhScenePickingError('instances must be an array');
  }
  const ids = new Set<string>();
  for (let index = 0; index < input.instances.length; index += 1) {
    const instance = input.instances[index];
    if (instance === null || typeof instance !== 'object') {
      throw new MeshBvhScenePickingError(`instance ${index} must be an object`);
    }
    if (typeof instance.id !== 'string' || instance.id.trim().length === 0) {
      throw new MeshBvhScenePickingError(`instance ${index} must have a non-empty string id`);
    }
    if (ids.has(instance.id)) {
      throw new MeshBvhScenePickingError(`duplicate instance id: ${instance.id}`);
    }
    ids.add(instance.id);
  }

  let ray: WorldRay;
  try {
    ray = createCursorWorldRay(input);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    throw new MeshBvhScenePickingError(message);
  }

  let nearest: BvhScenePickHit | undefined;
  for (const instance of input.instances) {
    let hit: MeshBvhInstanceHit | undefined;
    try {
      hit = rayPickBvhInstance(instance.bvh, instance.worldMatrix, ray.origin, ray.direction, {
        backfaceCulling: instance.backfaceCulling,
        frontFace: instance.frontFace,
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      if (error instanceof MeshBvhInstanceError) {
        throw new MeshBvhScenePickingError(`instance ${instance.id}: ${message}`);
      }
      throw error;
    }
    if (hit === undefined) continue;
    if (nearest === undefined ||
        hit.distance < nearest.distance ||
        (hit.distance === nearest.distance && instance.id < nearest.instanceId)) {
      nearest = { instanceId: instance.id, ...hit };
    }
  }
  return nearest;
}

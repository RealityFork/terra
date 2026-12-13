import { createCursorWorldRay, type CursorRayInput } from '../../interaction/cursor-ray.ts';
import { MeshBvhInstanceError, rayPickBvhInstance, type MeshBvhInstanceHit } from '../../geometry/mesh-bvh-instance.ts';
import type { IndexedMeshBvh } from '../../geometry/mesh-bvh.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  evaluateViewerAlphaPickCandidate,
  type ViewerCpuAlphaTexture,
} from './viewer-alpha-aware-picking.ts';

export const VIEWER_ALPHA_BVH_PICK_LIMITS = Object.freeze({
  maxAlphaCandidateTests: 100_000,
});

export interface ViewerAlphaBvhPickInstance {
  readonly id: string;
  readonly bvh: IndexedMeshBvh;
  readonly primitive: StaticPrimitive;
  readonly material: GltfMaterialDescriptor;
  readonly worldMatrix: ArrayLike<number>;
  readonly doubleSided: boolean;
  readonly frontFace?: 'ccw' | 'cw';
}

export interface ViewerAlphaBvhScenePickInput extends CursorRayInput {
  readonly instances: readonly ViewerAlphaBvhPickInstance[];
  /** Decoded CPU pixels keyed by glTF textures[] index. */
  readonly cpuTextures: ReadonlyMap<number, ViewerCpuAlphaTexture>;
  readonly maxAlphaCandidateTests?: number;
}

export interface ViewerAlphaBvhSceneHit extends MeshBvhInstanceHit {
  readonly instanceId: string;
  readonly alpha: number;
  readonly alphaCutoff: number;
}

export type ViewerAlphaBvhScenePickResult =
  | { readonly state: 'hit'; readonly hit: ViewerAlphaBvhSceneHit }
  | { readonly state: 'miss' }
  | {
      readonly state: 'unsupported';
      readonly reason: string;
      readonly instanceId: string;
      readonly triangleIndex: number;
      /** Distance to the encountered candidate; ordering may be incomplete when a cap was exceeded. */
      readonly candidateDistance: number;
    };

export class ViewerAlphaBvhPickingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerAlphaBvhPickingError';
  }
}

interface OrderedCandidate {
  readonly instanceId: string;
  readonly hit: MeshBvhInstanceHit;
}

interface UnknownCandidate extends OrderedCandidate {
  readonly reason: string;
}

function precedes(
  a: OrderedCandidate | ViewerAlphaBvhSceneHit,
  b: OrderedCandidate | ViewerAlphaBvhSceneHit,
): boolean {
  const aHit = 'hit' in a ? a.hit : a;
  const bHit = 'hit' in b ? b.hit : b;
  return aHit.distance < bHit.distance ||
    (aHit.distance === bHit.distance &&
      (a.instanceId < b.instanceId ||
        (a.instanceId === b.instanceId && aHit.triangleIndex < bHit.triangleIndex)));
}

/**
 * Find the nearest alpha-visible BVH hit. Geometric MASK hits below cutoff are
 * rejected inside BVH traversal, so traversal continues to later triangles and
 * instances. If the nearest unresolved candidate is unsupported (for example,
 * CPU image pixels are unavailable), returns an explicit unsupported result
 * whenever it could be in front of the nearest known visible hit.
 *
 * Pixels and samplers must be the decoded data used by the draw. BLEND, animated/
 * skinned/morphed geometry, and GPU-only image data remain unsupported. This
 * standalone bridge does not modify the viewer's current picker.
 */
export function pickViewerAlphaAwareBvhScene(
  input: ViewerAlphaBvhScenePickInput,
): ViewerAlphaBvhScenePickResult {
  if (input === null || typeof input !== 'object' || !Array.isArray(input.instances) ||
      input.cpuTextures === null || typeof input.cpuTextures?.get !== 'function') {
    throw new ViewerAlphaBvhPickingError('input requires instances and a CPU texture map');
  }
  const maxCandidateTests = input.maxAlphaCandidateTests ?? VIEWER_ALPHA_BVH_PICK_LIMITS.maxAlphaCandidateTests;
  if (!Number.isSafeInteger(maxCandidateTests) || maxCandidateTests < 1 ||
      maxCandidateTests > VIEWER_ALPHA_BVH_PICK_LIMITS.maxAlphaCandidateTests) {
    throw new ViewerAlphaBvhPickingError('maxAlphaCandidateTests must be an integer within the configured cap');
  }
  const ids = new Set<string>();
  for (let index = 0; index < input.instances.length; index += 1) {
    const instance = input.instances[index];
    if (!instance || typeof instance !== 'object' ||
        typeof instance.id !== 'string' || instance.id.trim().length === 0) {
      throw new ViewerAlphaBvhPickingError(`instance ${index} must have a non-empty id`);
    }
    if (ids.has(instance.id)) throw new ViewerAlphaBvhPickingError('duplicate instance id: ' + instance.id);
    ids.add(instance.id);
    if (!instance.primitive || !instance.material || !instance.bvh ||
        instance.bvh.triangleCount !== instance.primitive.indices.length / 3) {
      throw new ViewerAlphaBvhPickingError(`instance ${instance.id} BVH does not match its primitive index stream`);
    }
  }

  const ray = createCursorWorldRay(input);
  let candidateTests = 0;
  let nearestHit: ViewerAlphaBvhSceneHit | undefined;
  let nearestUnknown: UnknownCandidate | undefined;

  for (const instance of input.instances) {
    let exceeded: UnknownCandidate | undefined;
    let nearestInstanceUnknown: UnknownCandidate | undefined;

    let hit: MeshBvhInstanceHit | undefined;
    try {
      hit = rayPickBvhInstance(
        instance.bvh,
        instance.worldMatrix,
        ray.origin,
        ray.direction,
        {
          backfaceCulling: !instance.doubleSided,
          frontFace: instance.frontFace,
          acceptHit: candidate => {
            candidateTests += 1;
            if (candidateTests > maxCandidateTests) {
              exceeded = {
                instanceId: instance.id,
                hit: candidate,
                reason: 'alpha-aware BVH pick exceeded its candidate evaluation cap',
              };
              throw exceeded;
            }
            const evaluation = evaluateViewerAlphaPickCandidate({
              primitive: instance.primitive,
              material: instance.material,
              candidate: {
                triangleIndex: candidate.triangleIndex,
                barycentric: candidate.barycentric,
              },
              cpuTextures: input.cpuTextures,
            });
            if (evaluation.state === 'hit') return true;
            if (evaluation.state === 'unsupported') {
              const unknown = { instanceId: instance.id, hit: candidate, reason: evaluation.reason };
              if (nearestInstanceUnknown === undefined || precedes(unknown, nearestInstanceUnknown)) {
                nearestInstanceUnknown = unknown;
              }
            }
            return false;
          },
        },
      );
    } catch (error) {
      if (error === exceeded && exceeded !== undefined) {
        return {
          state: 'unsupported',
          reason: exceeded.reason,
          instanceId: exceeded.instanceId,
          triangleIndex: exceeded.hit.triangleIndex,
          candidateDistance: exceeded.hit.distance,
        };
      }
      if (error instanceof MeshBvhInstanceError) {
        throw new ViewerAlphaBvhPickingError(`instance ${instance.id}: ${error.message}`);
      }
      throw error;
    }

    if (hit !== undefined) {
      const evaluation = evaluateViewerAlphaPickCandidate({
        primitive: instance.primitive,
        material: instance.material,
        candidate: { triangleIndex: hit.triangleIndex, barycentric: hit.barycentric },
        cpuTextures: input.cpuTextures,
      });
      if (evaluation.state !== 'hit') {
        throw new ViewerAlphaBvhPickingError('accepted BVH hit changed alpha evaluation during one synchronous query');
      }
      const result: ViewerAlphaBvhSceneHit = {
        instanceId: instance.id,
        ...hit,
        alpha: evaluation.alpha,
        alphaCutoff: evaluation.alphaCutoff,
      };
      if (nearestHit === undefined || precedes(result, nearestHit)) nearestHit = result;
    }

    if (nearestInstanceUnknown !== undefined &&
        (nearestUnknown === undefined || precedes(nearestInstanceUnknown, nearestUnknown))) {
      nearestUnknown = nearestInstanceUnknown;
    }
  }

  if (nearestUnknown !== undefined && (nearestHit === undefined || precedes(nearestUnknown, nearestHit))) {
    return {
      state: 'unsupported',
      reason: nearestUnknown.reason,
      instanceId: nearestUnknown.instanceId,
      triangleIndex: nearestUnknown.hit.triangleIndex,
      candidateDistance: nearestUnknown.hit.distance,
    };
  }
  return nearestHit ? { state: 'hit', hit: nearestHit } : { state: 'miss' };
}

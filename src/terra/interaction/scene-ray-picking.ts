import { createCursorWorldRay, type CursorRayInput } from './cursor-ray.ts';
import { rayPickIndexedMesh, type RayPickHit } from './ray-picking.ts';

export class SceneRayPickingError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'SceneRayPickingError';
  }
}

export interface StaticRayPickObject {
  /** Stable, non-empty user id unique within this query. */
  readonly id: string;
  /** Object-space packed xyz positions. */
  readonly positions: ArrayLike<number>;
  /** Primitive-local triangle index stream. */
  readonly indices: ArrayLike<number>;
  /** Column-major affine object-to-world transform for this query. */
  readonly worldMatrix: ArrayLike<number>;
  /** Whether this object's triangles are pickable from both sides. */
  readonly doubleSided: boolean;
  /** Match the rasterizer front-face mode, including negative-scale viewer instances. */
  readonly frontFace?: 'ccw' | 'cw';
}

export interface StaticSceneRayPickInput extends CursorRayInput {
  readonly objects: readonly StaticRayPickObject[];
}

export interface StaticSceneRayHit extends RayPickHit {
  readonly objectId: string;
}

/**
 * Pick the nearest hit among a list of statically supplied mesh instances.
 *
 * One CSS cursor coordinate is converted to a world ray, then each object's
 * current world matrix and indexed triangles are checked. Objects may share
 * position/index arrays. The returned distance uses the cursor-ray near point
 * as origin and is directly comparable across all instances. Equal-distance
 * ties are resolved by lexicographically smaller stable id.
 *
 * Geometry is expected to be static; callers can supply an updated matrix on
 * each invocation, but this helper does not evaluate animation. It does not
 * sort/blend transparent surfaces, skin or morph geometry, or use BVH
 * acceleration.
 */
export function pickStaticScene(input: StaticSceneRayPickInput): StaticSceneRayHit | undefined {
  if (input === null || typeof input !== 'object') {
    throw new SceneRayPickingError('input must be an object');
  }
  if (!Array.isArray(input.objects)) {
    throw new SceneRayPickingError('objects must be an array');
  }

  validateObjects(input.objects);

  let ray;
  try {
    ray = createCursorWorldRay(input);
  } catch (error) {
    throw new SceneRayPickingError(error instanceof Error ? error.message : String(error));
  }
  return pickValidatedSceneRay(input.objects, ray.origin, ray.direction);
}

/** Query a validated scene using a caller-supplied world-space ray. */
export function pickStaticSceneRay(objects: readonly StaticRayPickObject[], origin: ArrayLike<number>, direction: ArrayLike<number>): StaticSceneRayHit | undefined {
  validateObjects(objects);
  return pickValidatedSceneRay(objects, origin, direction);
}

function validateObjects(objects: readonly StaticRayPickObject[]): void {
  if (!Array.isArray(objects)) throw new SceneRayPickingError('objects must be an array');
  const ids = new Set<string>();
  for (let index = 0; index < objects.length; index += 1) {
    const object = objects[index];
    if (object === null || typeof object !== 'object') {
      throw new SceneRayPickingError(`object ${index} must be an object`);
    }
    if (typeof object.id !== 'string' || object.id.trim().length === 0) {
      throw new SceneRayPickingError(`object ${index} must have a non-empty string id`);
    }
    if (ids.has(object.id)) {
      throw new SceneRayPickingError(`duplicate object id: ${object.id}`);
    }
    ids.add(object.id);
    if (typeof object.doubleSided !== 'boolean') {
      throw new SceneRayPickingError(`object ${object.id} doubleSided must be a boolean`);
    }
    if (object.frontFace !== undefined && object.frontFace !== 'ccw' && object.frontFace !== 'cw') {
      throw new SceneRayPickingError(`object ${object.id} frontFace must be "ccw" or "cw"`);
    }
  }
}

function pickValidatedSceneRay(objects: readonly StaticRayPickObject[], origin: ArrayLike<number>, direction: ArrayLike<number>): StaticSceneRayHit | undefined {
  let nearest: StaticSceneRayHit | undefined;
  for (const object of objects) {
    let hit: RayPickHit | undefined;
    try {
      hit = rayPickIndexedMesh({
        positions: object.positions,
        indices: object.indices,
        worldMatrix: object.worldMatrix,
        origin,
        direction,
        backfaceCulling: !object.doubleSided,
        frontFace: object.frontFace ?? 'ccw',
      });
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new SceneRayPickingError(`object ${object.id}: ${message}`);
    }
    if (hit === undefined) continue;
    if (nearest === undefined ||
        hit.distance < nearest.distance ||
        (hit.distance === nearest.distance && object.id < nearest.objectId)) {
      nearest = { objectId: object.id, ...hit };
    }
  }
  return nearest;
}

import type { CascadedShadowWorldAabb } from '../../lighting/shadows/cascaded-shadow-caster-expansion.ts';
import type { StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { GltfMeshInstance } from '../../gltf/gltf-scene.ts';

/** Hard bounds for deriving world-space caster AABBs from static imported meshes. */
export const TERRA_CSM_MAX_SCENE_MESH_INSTANCES = 4096;
export const TERRA_CSM_MAX_SOURCE_PRIMITIVES = 4096;
export const TERRA_CSM_MAX_BOUND_SOURCE_VERTICES = 262_144;

export interface ViewerCsmStaticSceneBoundsInput {
  readonly scene: {
    readonly meshInstances: readonly Pick<GltfMeshInstance, 'meshIndex' | 'node'>[];
  };
  readonly primitives: readonly StaticPrimitive[];
  readonly materials: readonly StaticMaterial[];
  /** If present and non-empty, the caller supplied an animated scene; bounds are not static. */
  readonly animations?: readonly unknown[];
}

export interface ViewerCsmWorldCasterBounds extends CascadedShadowWorldAabb {
  readonly instanceIndex: number;
  readonly meshIndex: number;
  /** The glTF primitive ordinal preserved by the static mesh importer. */
  readonly primitiveIndex: number;
  /** Index into input.primitives, for direct pairing with the loaded geometry. */
  readonly sourcePrimitiveIndex: number;
}

export interface ViewerCsmWorldCasterBoundsReady {
  readonly status: 'ready';
  readonly records: readonly ViewerCsmWorldCasterBounds[];
  readonly skippedNonOpaquePrimitiveCount: number;
  readonly scannedSourceVertexCount: number;
}

export interface ViewerCsmWorldCasterBoundsFallback {
  readonly status: 'fallback';
  /** Empty by contract: never consume partial bounds when any candidate is unsupported. */
  readonly records: readonly [];
  readonly skippedNonOpaquePrimitiveCount: number;
  readonly scannedSourceVertexCount: number;
  readonly reason: string;
}

export type ViewerCsmWorldCasterBoundsResult =
  | ViewerCsmWorldCasterBoundsReady
  | ViewerCsmWorldCasterBoundsFallback;

interface LocalBounds {
  readonly min: CascadedShadowWorldAabb['min'];
  readonly max: CascadedShadowWorldAabb['max'];
}

interface PrimitiveRef {
  readonly sourcePrimitiveIndex: number;
  readonly primitive: StaticPrimitive;
}

/**
 * Build conservative world-space AABBs for every selected-scene OPAQUE
 * triangle primitive. Each mesh-local POSITION bound is transformed through
 * all eight corners of the current node world matrix, so shared meshes produce
 * separate bounds for each instance. POSITION is scanned once per unique
 * source primitive and the scratch state is capped.
 *
 * MASK and BLEND are intentionally omitted because this static shadow subset
 * only treats OPAQUE surfaces as casters. An unknown material, invalid mesh
 * reference, unsupported transform, malformed POSITION stream, or any hard
 * cap failure returns status='fallback' with no records. Callers must decline
 * to use a partial expansion on fallback (for example, disable CSM or choose a
 * separate conservative fallback). It is safer than silently dropping a
 * possible off-camera caster.
 *
 * The input must describe a static pose. This adapter does not evaluate
 * animation, skinning, morphing, or EXT_mesh_gpu_instancing.
 */
export function deriveViewerCsmWorldCasterBounds(
  input: ViewerCsmStaticSceneBoundsInput,
): ViewerCsmWorldCasterBoundsResult {
  let skippedNonOpaquePrimitiveCount = 0;
  let scannedSourceVertexCount = 0;
  const fallback = (reason: string): ViewerCsmWorldCasterBoundsFallback => ({
    status: 'fallback',
    records: [],
    skippedNonOpaquePrimitiveCount,
    scannedSourceVertexCount,
    reason,
  });

  try {
    if (!input || !input.scene || !Array.isArray(input.scene.meshInstances) ||
        !Array.isArray(input.primitives) || !Array.isArray(input.materials)) {
      return fallback('input must contain imported scene instances, primitives, and materials arrays');
    }
    if (input.animations !== undefined && (!Array.isArray(input.animations) || input.animations.length > 0)) {
      return fallback('animated scene input is outside the static caster subset');
    }
    if (input.scene.meshInstances.length > TERRA_CSM_MAX_SCENE_MESH_INSTANCES) {
      return fallback('selected scene exceeds the 4096 mesh-instance limit');
    }
    if (input.primitives.length > TERRA_CSM_MAX_SOURCE_PRIMITIVES) {
      return fallback('static mesh data exceeds the 4096 primitive limit');
    }

    const primitivesByMesh = new Map<number, PrimitiveRef[]>();
    for (let sourcePrimitiveIndex = 0; sourcePrimitiveIndex < input.primitives.length; sourcePrimitiveIndex += 1) {
      const primitive = input.primitives[sourcePrimitiveIndex]!;
      if (!Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
          !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0 ||
          primitive.mode !== 4) {
        return fallback('primitive identity or TRIANGLES mode is unsupported');
      }
      const refs = primitivesByMesh.get(primitive.meshIndex) ?? [];
      refs.push({ sourcePrimitiveIndex, primitive });
      primitivesByMesh.set(primitive.meshIndex, refs);
    }

    const localBoundsCache = new Map<StaticPrimitive, LocalBounds>();
    const records: ViewerCsmWorldCasterBounds[] = [];
    for (let instanceIndex = 0; instanceIndex < input.scene.meshInstances.length; instanceIndex += 1) {
      const instance = input.scene.meshInstances[instanceIndex]!;
      if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
          !instance.node || typeof instance.node !== 'object') {
        return fallback('mesh instance has an invalid mesh reference or node');
      }
      const refs = primitivesByMesh.get(instance.meshIndex);
      if (!refs || refs.length === 0) {
        return fallback('selected mesh instance has no supported imported triangle primitives');
      }
      const worldMatrix = instance.node.worldMatrix;
      if (!isAffineMatrix(worldMatrix)) {
        return fallback('mesh instance world transform is not a finite affine Float32 matrix');
      }

      for (const ref of refs) {
        const materialIndex = ref.primitive.materialIndex;
        let alphaMode: StaticMaterial['alphaMode'] = 'OPAQUE';
        if (materialIndex !== undefined) {
          if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= input.materials.length) {
            return fallback('primitive references a missing material; caster alpha mode is unknown');
          }
          const material = input.materials[materialIndex]!;
          if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND')) {
            return fallback('primitive material has an unsupported alpha mode');
          }
          alphaMode = material.alphaMode;
        }
        if (alphaMode !== 'OPAQUE') {
          skippedNonOpaquePrimitiveCount += 1;
          continue;
        }

        let localBounds = localBoundsCache.get(ref.primitive);
        if (!localBounds) {
          const positions = ref.primitive.positions;
          if (!(positions instanceof Float32Array) || positions.length === 0 || positions.length % 3 !== 0) {
            return fallback('OPAQUE primitive POSITION must be a non-empty packed Float32 VEC3 array');
          }
          const vertexCount = positions.length / 3;
          if (vertexCount > TERRA_CSM_MAX_BOUND_SOURCE_VERTICES ||
              scannedSourceVertexCount + vertexCount > TERRA_CSM_MAX_BOUND_SOURCE_VERTICES) {
            return fallback('POSITION scanning exceeds the 262144-unique-vertex bound budget');
          }
          scannedSourceVertexCount += vertexCount;
          const local = calculateLocalBounds(positions);
          if (!local) return fallback('OPAQUE primitive POSITION contains a non-finite value');
          localBounds = local;
          localBoundsCache.set(ref.primitive, localBounds);
        }

        const worldBounds = transformBounds(localBounds, worldMatrix);
        if (!worldBounds) return fallback('world-space AABB transform overflowed Float32 range');
        records.push({
          ...worldBounds,
          instanceIndex,
          meshIndex: instance.meshIndex,
          primitiveIndex: ref.primitive.primitiveIndex,
          sourcePrimitiveIndex: ref.sourcePrimitiveIndex,
        });
        if (records.length > TERRA_CSM_MAX_SOURCE_PRIMITIVES) {
          return fallback('world caster list exceeds the 4096-item expansion limit');
        }
      }
    }

    return {
      status: 'ready',
      records,
      skippedNonOpaquePrimitiveCount,
      scannedSourceVertexCount,
    };
  } catch (error) {
    return fallback('could not read a conservative static caster bound: ' +
      (error instanceof Error ? error.message : String(error)));
  }
}

function isAffineMatrix(matrix: ArrayLike<number>): boolean {
  if (!matrix || matrix.length !== 16) return false;
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) return false;
  }
  return matrix[3] === 0 && matrix[7] === 0 && matrix[11] === 0 && matrix[15] === 1;
}

function calculateLocalBounds(positions: Float32Array): LocalBounds | undefined {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (let offset = 0; offset < positions.length; offset += 3) {
    for (let axis = 0; axis < 3; axis += 1) {
      const value = positions[offset + axis]!;
      if (!Number.isFinite(value)) return undefined;
      min[axis] = Math.min(min[axis]!, value);
      max[axis] = Math.max(max[axis]!, value);
    }
  }
  return { min, max };
}

function transformBounds(
  local: LocalBounds,
  matrix: ArrayLike<number>,
): CascadedShadowWorldAabb | undefined {
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  const f32Epsilon = 1.1920928955078125e-7;
  for (let corner = 0; corner < 8; corner += 1) {
    const x = corner & 1 ? local.max[0] : local.min[0];
    const y = corner & 2 ? local.max[1] : local.min[1];
    const z = corner & 4 ? local.max[2] : local.min[2];
    for (let axis = 0; axis < 3; axis += 1) {
      const a = matrix[axis]!;
      const b = matrix[4 + axis]!;
      const c = matrix[8 + axis]!;
      const d = matrix[12 + axis]!;
      const ax = a * x, by = b * y, cz = c * z;
      const value = ((ax + by) + cz) + d;
      // Pad for f32 multiply/add rounding in the eventual caster transform.
      const pad = 8 * f32Epsilon * (Math.abs(ax) + Math.abs(by) + Math.abs(cz) + Math.abs(d));
      const low = value - pad, high = value + pad;
      if (![value, pad, low, high].every(Number.isFinite) ||
          !Number.isFinite(Math.fround(low)) || !Number.isFinite(Math.fround(high))) return undefined;
      min[axis] = Math.min(min[axis]!, low);
      max[axis] = Math.max(max[axis]!, high);
    }
  }
  return { min, max };
}

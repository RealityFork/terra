import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  prepareViewerPatchGiScene,
  type ViewerPatchGiSceneAdapterResult,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';

export const TERRA_PATCH_GI_GLB_SCENE_CACHE_MAX_SIGNATURE_BYTES = 1024 * 1024;
const MAX_SIGNATURE_VALUES = TERRA_PATCH_GI_GLB_SCENE_CACHE_MAX_SIGNATURE_BYTES / Float64Array.BYTES_PER_ELEMENT;
const MAX_PRIMITIVES = 1024;
const MAX_INSTANCES = 4096;
const MAX_TRIANGLES = 256;

export interface TerraPatchGiGlbSceneCacheStats {
  readonly geometryPreparations: number;
  readonly geometryCacheHits: number;
  readonly uncachedPreparations: number;
  readonly revision: number;
}

export interface TerraPatchGiGlbCachedScene {
  readonly geometry: ViewerPatchGiSceneAdapterResult;
  /** Increases when cacheable scene geometry or transport material data changes. */
  readonly revision: number;
}

class SignatureBuilder {
  private values: number[] = [];
  private exceeded = false;

  push(value: number): boolean {
    if (!Number.isFinite(value)) return false;
    if (this.values.length >= MAX_SIGNATURE_VALUES) {
      this.exceeded = true;
      return false;
    }
    this.values.push(value);
    return true;
  }

  finish(): Float64Array | undefined {
    if (this.exceeded) return undefined;
    return Float64Array.from(this.values);
  }
}

function enumAlphaMode(value: unknown): number {
  return value === 'OPAQUE' ? 1 : value === 'MASK' ? 2 : value === 'BLEND' ? 3 : 0;
}

function number(value: unknown): number | undefined {
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

/**
 * Exact bounded fingerprint for source values consumed by patch extraction:
 * selected instances/world matrices, indexed world-position inputs, and
 * radiometric/eligibility material fields. It keeps only a Float64 snapshot,
 * never a copy of full GLB vertex arrays. Oversized or malformed inputs bypass
 * caching and remain subject to the adapter's existing validation.
 */
export function snapshotTerraPatchGiGlbSceneFingerprint(scene: StaticSceneGLB): Float64Array | undefined {
  try {
    if (!scene || !Array.isArray(scene.primitives) || !Array.isArray(scene.materials) ||
        !scene.scene || !Array.isArray(scene.scene.meshInstances) ||
        scene.primitives.length > MAX_PRIMITIVES || scene.scene.meshInstances.length > MAX_INSTANCES) {
      return undefined;
    }
    const builder = new SignatureBuilder();
    const push = (value: unknown): boolean => {
      const parsed = number(value);
      if (parsed === undefined) return false;
      return builder.push(parsed);
    };
    if (!push(scene.scene.sceneIndex ?? -1) || !push(scene.scene.meshInstances.length)) return undefined;

    const byMesh = new Map<number, StaticPrimitive[]>();
    for (const primitive of scene.primitives) {
      if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0) return undefined;
      const list = byMesh.get(primitive.meshIndex) ?? [];
      list.push(primitive);
      byMesh.set(primitive.meshIndex, list);
    }

    let triangles = 0;
    for (let instanceIndex = 0; instanceIndex < scene.scene.meshInstances.length; instanceIndex += 1) {
      const instance: StaticSceneGLB['scene']['meshInstances'][number] = scene.scene.meshInstances[instanceIndex]!;
      if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0) return undefined;
      if (!push(instance.meshIndex)) return undefined;
      const matrix = instance.node?.worldMatrix;
      if (!matrix || matrix.length !== 16) return undefined;
      for (let component = 0; component < 16; component += 1) {
        if (!push(matrix[component])) return undefined;
      }
      const primitives: StaticPrimitive[] = byMesh.get(instance.meshIndex) ?? [];
      if (!push(primitives.length)) return undefined;
      for (const primitive of primitives) {
        if (!primitive || !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) return undefined;
        if (!push(primitive.primitiveIndex) || !push(primitive.mode) ||
            !push(primitive.positions?.length ?? -1) || !push(primitive.indices?.length ?? -1) ||
            !push(primitive.materialIndex ?? -1)) return undefined;
        const color0 = !!primitive.attributes && Object.prototype.hasOwnProperty.call(primitive.attributes, 'COLOR_0');
        if (!push(color0 ? 1 : 0)) return undefined;
        if (!(primitive.positions instanceof Float32Array) || !(primitive.indices instanceof Uint32Array) ||
            primitive.indices.length % 3 !== 0 || primitive.indices.length / 3 > MAX_TRIANGLES - triangles) {
          return undefined;
        }
        triangles += primitive.indices.length / 3;
        for (let index = 0; index < primitive.indices.length; index += 1) {
          const vertex: number = primitive.indices[index]!;
          if (!push(vertex)) return undefined;
          const offset = vertex * 3;
          if (!Number.isSafeInteger(offset) || offset < 0 || offset + 2 >= primitive.positions.length) return undefined;
          if (!push(primitive.positions[offset]) ||
              !push(primitive.positions[offset + 1]) ||
              !push(primitive.positions[offset + 2])) return undefined;
        }

        const materialIndex = primitive.materialIndex;
        if (materialIndex === undefined) {
          if (!push(0)) return undefined;
          continue;
        }
        if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= scene.materials.length) return undefined;
        const material: StaticMaterial | undefined = scene.materials[materialIndex];
        if (!material) return undefined;
        if (!push(1) || !push(enumAlphaMode(material.alphaMode)) ||
            !push(material.doubleSided ? 1 : 0) ||
            !push(material.alphaCutoff) ||
            !push(material.metallicFactor) ||
            !push(material.roughnessFactor) ||
            !push(material.emissiveStrength ?? 1)) return undefined;
        for (const factor of [material.baseColorFactor, material.emissiveFactor]) {
          if (!(factor instanceof Float32Array) || !push(factor.length)) return undefined;
          for (let channel = 0; channel < factor.length; channel += 1) {
            if (!push(factor[channel])) return undefined;
          }
        }
        const textureInfos = material.textureInfos;
        if (!push(textureInfos ? 1 : 0)) return undefined;
        if (textureInfos) {
          const knownKeys = new Set(['baseColor', 'metallicRoughness', 'normal', 'occlusion', 'emissive']);
          if (Object.keys(textureInfos).some(key => !knownKeys.has(key))) return undefined;
        }
        for (const key of ['baseColor', 'metallicRoughness', 'normal', 'occlusion', 'emissive'] as const) {
          const info = textureInfos?.[key];
          if (!push(info === null || info === undefined ? 0 : 1)) return undefined;
        }
      }
    }
    return builder.finish();
  } catch {
    return undefined;
  }
}

function equalFingerprint(a: Float64Array, b: Float64Array): boolean {
  if (a.length !== b.length) return false;
  for (let index = 0; index < a.length; index += 1) {
    if (!Object.is(a[index], b[index])) return false;
  }
  return true;
}

/**
 * Bounded scene-geometry cache for repeated CPU GI frames. Fingerprinting is
 * exact for the adapter's transport inputs and capped at 1 MiB of retained
 * Float64 data. Geometry preparation itself retains only the adapter's 128
 * patches/256 blockers. Larger input shapes bypass the cache without weakening
 * the adapter's validation.
 */
export class TerraPatchGiGlbSceneGeometryCache {
  private cached: { readonly fingerprint: Float64Array; readonly geometry: ViewerPatchGiSceneAdapterResult } | undefined;
  private previousFingerprint: Float64Array | null | undefined;
  private revisionValue = 0;
  private preparations = 0;
  private hits = 0;
  private bypasses = 0;
  private disposed = false;

  get stats(): TerraPatchGiGlbSceneCacheStats {
    return Object.freeze({
      geometryPreparations: this.preparations,
      geometryCacheHits: this.hits,
      uncachedPreparations: this.bypasses,
      revision: this.revisionValue,
    });
  }

  prepare(scene: StaticSceneGLB): TerraPatchGiGlbCachedScene {
    if (this.disposed) throw new Error('GI scene geometry cache is disposed');
    const fingerprint = snapshotTerraPatchGiGlbSceneFingerprint(scene);
    // An uncacheable snapshot has no identity we can safely compare. Treat
    // every bypass as a new scene revision so downstream radiance caches and
    // temporal history can never reuse values across unknown input changes.
    const sameAsPrevious = fingerprint !== undefined &&
      this.previousFingerprint instanceof Float64Array &&
      equalFingerprint(this.previousFingerprint, fingerprint);
    if (!sameAsPrevious) this.revisionValue += 1;

    if (fingerprint && this.cached && equalFingerprint(this.cached.fingerprint, fingerprint)) {
      this.hits += 1;
      this.previousFingerprint = fingerprint;
      return Object.freeze({ geometry: this.cached.geometry, revision: this.revisionValue });
    }

    this.cached = undefined;
    const geometry = prepareViewerPatchGiScene(scene, {
      maxPatches: 128,
      maxBlockerTriangles: 256,
      maxSourcePrimitives: MAX_PRIMITIVES,
      maxMeshInstances: MAX_INSTANCES,
    });
    this.preparations += 1;
    this.previousFingerprint = fingerprint ?? null;
    if (fingerprint) this.cached = { fingerprint, geometry };
    else this.bypasses += 1;
    return Object.freeze({ geometry, revision: this.revisionValue });
  }

  clear(): void {
    if (this.disposed) return;
    this.cached = undefined;
    this.previousFingerprint = null;
    this.revisionValue += 1;
  }

  dispose(): void {
    if (this.disposed) return;
    this.cached = undefined;
    this.previousFingerprint = null;
    this.disposed = true;
  }
}

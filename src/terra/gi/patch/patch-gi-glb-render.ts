import {
  packTerraPatchGiPatches,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from './patch-diffuse-gi.ts';
import {
  prepareViewerPatchGiScene,
  ViewerPatchGiSceneAdapterError,
  type ViewerPatchGiDirectLight,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';

export type TerraPatchGiGlbDisplayMode = 'base-color' | 'direct-only' | 'one-bounce-only' | 'direct-plus-one-bounce';

/**
 * Pack the adapter's world-space blocker triangles as three vec4<f32> records
 * per receiver patch. The adapter contract is one patch per OPAQUE triangle;
 * rejecting any mismatch prevents colors from being applied to the wrong face.
 */
export function packTerraPatchGiGlbWorldTriangleVertices(
  patches: readonly TerraDiffusePatch[],
  triangles: readonly TerraGiTriangle[],
): Float32Array {
  if (!Array.isArray(patches) || patches.length < 1 || patches.length > 128) {
    throw new Error('patch count must be in [1, 128]');
  }
  if (!Array.isArray(triangles) || triangles.length !== patches.length) {
    throw new Error('world triangles must match the one-patch-per-triangle layout');
  }
  const packed = new Float32Array(triangles.length * 3 * 4);
  for (let triangleIndex = 0; triangleIndex < triangles.length; triangleIndex += 1) {
    const triangle = triangles[triangleIndex]!;
    const vertices = [triangle.a, triangle.b, triangle.c];
    for (let vertexIndex = 0; vertexIndex < 3; vertexIndex += 1) {
      const vertex = vertices[vertexIndex]!;
      if (!Array.isArray(vertex) || vertex.length !== 3 || !vertex.every(Number.isFinite)) {
        throw new Error('triangle ' + triangleIndex + ' has an invalid world-space vertex');
      }
      const offset = (triangleIndex * 3 + vertexIndex) * 4;
      packed[offset] = Math.fround(vertex[0]!);
      packed[offset + 1] = Math.fround(vertex[1]!);
      packed[offset + 2] = Math.fround(vertex[2]!);
      packed[offset + 3] = 1;
    }
  }
  return packed;
}

/** Select exactly the named surface contribution; there is no ambient term. */
export function selectTerraPatchGiGlbDisplayRadiance(
  patch: TerraDiffusePatch,
  oneBounce: readonly [number, number, number],
  mode: TerraPatchGiGlbDisplayMode,
): readonly [number, number, number] {
  if (!patch || !Array.isArray(patch.albedo) || patch.albedo.length !== 3 ||
      !Array.isArray(patch.radiance) || patch.radiance.length !== 3 ||
      !Array.isArray(oneBounce) || oneBounce.length !== 3) {
    throw new Error('patch, direct radiance and one-bounce radiance must be RGB triples');
  }
  const finiteNonnegative = (values: readonly number[]) =>
    values.every(value => Number.isFinite(value) && value >= 0 && value <= 1e4);
  if (!finiteNonnegative(patch.albedo) || patch.albedo.some(value => value > 1) ||
      !finiteNonnegative(patch.radiance) || !finiteNonnegative(oneBounce)) {
    throw new Error('display RGB values must be finite and in their supported ranges');
  }
  switch (mode) {
    case 'base-color': return [patch.albedo[0], patch.albedo[1], patch.albedo[2]];
    case 'direct-only': return [patch.radiance[0], patch.radiance[1], patch.radiance[2]];
    case 'one-bounce-only': return [oneBounce[0], oneBounce[1], oneBounce[2]];
    case 'direct-plus-one-bounce': return [
      patch.radiance[0] + oneBounce[0],
      patch.radiance[1] + oneBounce[1],
      patch.radiance[2] + oneBounce[2],
    ];
    default: throw new Error('unsupported patch GI display mode');
  }
}

export interface TerraPatchGiGlbFrameSnapshot {
  readonly kind: 'gi' | 'base-color-fallback';
  readonly fallbackReason?: string;
  readonly patches: readonly TerraDiffusePatch[];
  readonly blockerTriangles: readonly TerraGiTriangle[];
  readonly packedPatches: Float32Array;
  readonly packedWorldVertices: Float32Array;
}

/**
 * Create one coherent CPU frame snapshot for both GPU compute and rasterization.
 * A caller-specified lower patch/blocker budget fails closed to base-color-only
 * when the geometry still fits the solver's hard cap. Scenes exceeding hard
 * caps remain rejected; no unbounded fallback allocation is attempted.
 */
export function prepareTerraPatchGiGlbFrameSnapshot(
  scene: StaticSceneGLB,
  directLight: ViewerPatchGiDirectLight,
  limits: { readonly maxPatches?: number; readonly maxBlockerTriangles?: number } = {},
): TerraPatchGiGlbFrameSnapshot {
  try {
    const prepared = prepareViewerPatchGiScene(scene, {
      ...limits,
      directLight,
    });
    return Object.freeze({
      kind: 'gi' as const,
      patches: prepared.patches,
      blockerTriangles: prepared.blockerTriangles,
      packedPatches: packTerraPatchGiPatches(prepared.patches),
      packedWorldVertices: packTerraPatchGiGlbWorldTriangleVertices(prepared.patches, prepared.blockerTriangles),
    });
  } catch (error) {
    const isBudgetLimit = error instanceof ViewerPatchGiSceneAdapterError &&
      (error.message.includes('exceeds maxPatches') || error.message.includes('exceeds maxBlockerTriangles'));
    if (!isBudgetLimit) throw error;
    // This second extraction uses only the hard-bounded adapter defaults and stores
    // zero direct radiance. It supports a diagnostic base-color preview, never GI.
    const base = prepareViewerPatchGiScene(scene);
    const fallbackPatches = base.patches.map((patch) => Object.freeze({
      ...patch,
      radiance: [0, 0, 0] as const,
    }));
    return Object.freeze({
      kind: 'base-color-fallback' as const,
      fallbackReason: error.message,
      patches: Object.freeze(fallbackPatches),
      blockerTriangles: base.blockerTriangles,
      packedPatches: packTerraPatchGiPatches(fallbackPatches),
      packedWorldVertices: packTerraPatchGiGlbWorldTriangleVertices(fallbackPatches, base.blockerTriangles),
    });
  }
}

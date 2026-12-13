import type { StaticSceneGLB } from '../gltf/gltf-static-scene.ts';
import type { StaticAttribute, StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { validateGltfColor0, writeGltfColor0 } from './materials/viewer-vertex-color.ts';
import {
  prepareTerraPatchGiPbrRasterScene,
  TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES,
  TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES,
  type TerraPatchGiPbrRasterScene,
} from '../gi/patch/patch-gi-pbr-raster.ts';
import { prepareViewerPatchGiSceneWithColor0 } from './viewer-patch-gi-color0.ts';
import type { ViewerPatchGiSceneAdapterOptions } from './viewer-patch-gi-scene-adapter.ts';

export class ViewerPatchGiColor0BridgeError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'ViewerPatchGiColor0BridgeError';
  }
}

export interface ViewerPatchGiColor0TriangleMapEntry {
  readonly meshInstanceIndex: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  /** Triangle ordinal in the source primitive's original index stream. */
  readonly sourceTriangleIndex: number;
  readonly giPatchIndex: number;
  readonly surfaceSampleIndex: number;
}

export interface ViewerPatchGiColor0BridgePlan {
  /**
   * Original selected scene. A direct PBR renderer must keep this scene for
   * COLOR_0; the GI-averaged scene below is not a substitute for direct shading.
   */
  readonly directScene: StaticSceneGLB;
  /** Bounded scene with linear per-triangle COLOR_0 means baked into GI material albedo only. */
  readonly giScene: StaticSceneGLB;
  /** GI geometry/material extraction result for the same selected scene. */
  readonly gi: ReturnType<typeof prepareViewerPatchGiSceneWithColor0>['giScene'];
  /**
   * Color-stripped copy used only to build the PBR GI triangle/index map.
   * The actual renderer's direct PBR draw must continue using directScene.
   */
  readonly rasterSourceScene: StaticSceneGLB;
  readonly raster: TerraPatchGiPbrRasterScene;
  /** Explicit source-triangle → GI-patch → caller-surface-output mapping. */
  readonly triangleMap: readonly ViewerPatchGiColor0TriangleMapEntry[];
  readonly color0TriangleCount: number;
  readonly selectedOpaqueTriangleCount: number;
  /** Bounded estimate for generated GI per-triangle material data and triangle-map records (not exact JS heap accounting). */
  readonly additionalCpuBytesEstimate: number;
}

/**
 * Prepare one bounded, fail-closed join between direct PBR and the COLOR_0 GI
 * approximation. Direct PBR keeps the original vertex colors exactly once;
 * only the GI patch albedo receives each triangle's linear RGB mean. The
 * returned raster map is built from the original selected-scene geometry with
 * COLOR_0 removed only from this metadata-only raster copy.
 *
 * The raster stream is built from the color-stripped topology copy, then
 * receives the original per-corner COLOR_0 values for direct shading. The GI
 * scene alone has its per-triangle linear RGB mean baked into GI albedo.
 * Selected MASK/BLEND, textured or double-sided OPAQUE materials and any
 * geometry/count/byte combination rejected by either planner fail closed.
 */
export function prepareViewerPatchGiColor0Bridge(
  scene: StaticSceneGLB,
  options: ViewerPatchGiSceneAdapterOptions = {},
): ViewerPatchGiColor0BridgePlan {
  let giPlan: ReturnType<typeof prepareViewerPatchGiSceneWithColor0>;
  try {
    giPlan = prepareViewerPatchGiSceneWithColor0(scene, options);
  } catch (error) {
    throw new ViewerPatchGiColor0BridgeError(
      error instanceof Error ? error.message : String(error),
      { cause: error },
    );
  }
  if (giPlan.color0TriangleCount === 0) {
    throw new ViewerPatchGiColor0BridgeError('selected scene has no supported OPAQUE COLOR_0 triangles');
  }
  if (giPlan.skippedNonOpaquePrimitiveInstanceCount !== 0) {
    throw new ViewerPatchGiColor0BridgeError(
      'COLOR_0 GI bridge requires every selected primitive instance to be OPAQUE; MASK/BLEND are unsupported',
    );
  }
  const selectedMeshes = new Set<number>();
  for (const instance of scene.scene.meshInstances) {
    selectedMeshes.add(instance.meshIndex);
  }

  // Raster planning is scoped to the selected scene. The topology planner
  // validates every primitive it receives before traversing selected instances,
  // so unselected source meshes must not be included in this raster-only copy.
  const rasterPrimitives: StaticPrimitive[] = scene.primitives
    .filter(primitive => selectedMeshes.has(primitive.meshIndex))
    .map(primitive => {
      if (!Object.prototype.hasOwnProperty.call(primitive.attributes, 'COLOR_0')) return primitive;
      const attributes: Record<string, StaticAttribute> = {};
      for (const [semantic, attribute] of Object.entries(primitive.attributes)) {
        if (semantic !== 'COLOR_0') attributes[semantic] = attribute;
      }
      return { ...primitive, attributes };
    });
  const rasterSourceScene: StaticSceneGLB = {
    scene: scene.scene,
    primitives: rasterPrimitives,
    materials: scene.materials,
  };

  let raster: TerraPatchGiPbrRasterScene;
  try {
    const topologyRaster = prepareTerraPatchGiPbrRasterScene(rasterSourceScene, giPlan.giScene.patches.length);
    const sourceByPrimitive = new Map<string, StaticPrimitive>();
    for (const primitive of scene.primitives) {
      sourceByPrimitive.set(primitive.meshIndex + ':' + primitive.primitiveIndex, primitive);
    }
    const directColorDraws = topologyRaster.draws.map(draw => {
      const source = sourceByPrimitive.get(draw.meshIndex + ':' + draw.primitiveIndex);
      if (!source) throw new ViewerPatchGiColor0BridgeError('raster draw has no source primitive for COLOR_0');
      const color0 = source.attributes.COLOR_0;
      if (!color0) return draw;
      validateGltfColor0(color0, source.positions.length / 3, 'mesh ' + draw.meshIndex + ' / primitive ' + draw.primitiveIndex);
      // The raster draw is freshly allocated by the topology planner and is
      // not published yet; fill its color lanes in place to avoid a second
      // expanded-vertex allocation.
      const vertices = draw.vertices;
      for (let triangle = 0; triangle < draw.patchCount; triangle += 1) {
        for (let corner = 0; corner < 3; corner += 1) {
          const sourceVertex = source.indices[triangle * 3 + corner];
          if (sourceVertex === undefined) {
            throw new ViewerPatchGiColor0BridgeError('raster corner does not map to a source vertex');
          }
          writeGltfColor0(color0, sourceVertex, vertices, (triangle * 3 + corner) * 16 + 12);
        }
      }
      return Object.freeze({ ...draw, vertices });
    });
    raster = Object.freeze({
      ...topologyRaster,
      draws: Object.freeze(directColorDraws),
    });
  } catch (error) {
    throw new ViewerPatchGiColor0BridgeError(
      'selected COLOR_0 scene cannot be represented by the bounded PBR GI raster map: ' +
        (error instanceof Error ? error.message : String(error)),
      { cause: error },
    );
  }
  if (raster.patchCount !== giPlan.giScene.patches.length ||
      raster.patchCount > TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES ||
      raster.packedGpuBytes > TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES) {
    throw new ViewerPatchGiColor0BridgeError('COLOR_0 GI/raster count or packed-byte cap mismatch');
  }
  const triangleMap: ViewerPatchGiColor0TriangleMapEntry[] = [];
  let expectedIndex = 0;
  for (const draw of raster.draws) {
    for (let triangle = 0; triangle < draw.patchCount; triangle += 1) {
      const first = draw.patchIndices[triangle * 3];
      if (first === undefined || draw.patchIndices[triangle * 3 + 1] !== first ||
          draw.patchIndices[triangle * 3 + 2] !== first || first !== expectedIndex) {
        throw new ViewerPatchGiColor0BridgeError(
          'raster flat triangle ids do not match the GI one-sample-per-triangle order',
        );
      }
      triangleMap.push(Object.freeze({
        meshInstanceIndex: draw.meshInstanceIndex,
        meshIndex: draw.meshIndex,
        primitiveIndex: draw.primitiveIndex,
        sourceTriangleIndex: triangle,
        giPatchIndex: first,
        surfaceSampleIndex: first,
      }));
      expectedIndex += 1;
    }
  }
  if (expectedIndex !== giPlan.giScene.patches.length) {
    throw new ViewerPatchGiColor0BridgeError('raster triangle map did not cover every GI patch exactly once');
  }

  // Account for copied COLOR_0 GI metadata plus per-triangle mapping records.
  // This is a bounded CPU-memory estimate, not an exact JS heap measurement.
  const additionalCpuBytesEstimate = giPlan.color0TriangleCount * 256 + raster.patchCount * 128;
  if (!Number.isSafeInteger(additionalCpuBytesEstimate)) {
    throw new ViewerPatchGiColor0BridgeError('COLOR_0 GI bridge CPU estimate overflowed');
  }
  return Object.freeze({
    directScene: scene,
    giScene: giPlan.preparedScene,
    gi: giPlan.giScene,
    rasterSourceScene,
    raster,
    triangleMap: Object.freeze(triangleMap),
    color0TriangleCount: giPlan.color0TriangleCount,
    selectedOpaqueTriangleCount: giPlan.giScene.patches.length,
    additionalCpuBytesEstimate,
  });
}

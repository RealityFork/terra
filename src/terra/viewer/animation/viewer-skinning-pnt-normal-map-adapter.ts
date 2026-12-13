import { adaptSkinnedPrimitiveForViewerGeometry } from '../../gltf/animation/gltf-skinned-viewer-geometry.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { GltfSkinnedPrimitive } from '../../gltf/animation/gltf-skinned-scene.ts';
import type { GltfGpuSkinningPntSource } from '../../gltf/animation/gltf-skinning-pnt.ts';
import {
  createViewerSkinnedPntNormalMapVertexBufferLayouts,
  planViewerSkinnedPntNormalMap,
  type ViewerSkinnedPntNormalMapPlan,
} from './viewer-skinning-pnt-normal-map-plan.ts';

export class ViewerSkinnedPntNormalMapAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinnedPntNormalMapAdapterError';
  }
}

export interface ViewerSkinnedPntNormalMapPreparedPrimitive<T = ViewerSkinnedPntNormalMapPlan> {
  readonly plan: T;
  /** Base/interleaved mesh data. Tangents are intentionally omitted from this stream. */
  readonly geometry: StaticPrimitive;
  /** Input for createGltfGpuSkinningPntInstance; its factory owns the retained snapshots. */
  readonly pntSource: GltfGpuSkinningPntSource;
  readonly drawArgs: Readonly<{ indexCount: number }>;
  /** Vertex ABI: deformed P/N, source UV/color, and deformed TANGENT vec4. */
  readonly vertexBufferLayouts: GPUVertexBufferLayout[];
}

/**
 * Prepare the narrow skinned normal-map path without creating GPU resources.
 *
 * The actual TANGENT VEC4 is sent to the PNT deformer. The source viewer
 * interleaved stream retains UV and COLOR_0 but omits source tangents; callers
 * bind the deformed tangent output as slot 3 using vertexBufferLayouts.
 * The normal texture descriptor is preserved by plan, while image resolution,
 * GPU texture creation, material bind groups, and rendering remain caller work.
 *
 * This does not support morph+skin, non-opaque skin pipelines, UV sets other
 * than TEXCOORD_0, KHR_texture_transform, JOINTS_1/WEIGHTS_1, or per-frame
 * readback. The geometry adaptation follows the viewer's existing source
 * geometry copy costs; the PNT factory separately accounts its fixed buffers
 * and retained source snapshots.
 */
export function prepareViewerSkinnedPntNormalMapPrimitive(
  primitive: GltfSkinnedPrimitive, jointCount: number, allowMissingNormalTexture: true,
): ViewerSkinnedPntNormalMapPreparedPrimitive<ReturnType<typeof planViewerSkinnedPntNormalMap>>;
export function prepareViewerSkinnedPntNormalMapPrimitive(
  primitive: GltfSkinnedPrimitive,
  jointCount: number,
): ViewerSkinnedPntNormalMapPreparedPrimitive;
export function prepareViewerSkinnedPntNormalMapPrimitive(
  primitive: GltfSkinnedPrimitive, jointCount: number, allowMissingNormalTexture = false,
): ViewerSkinnedPntNormalMapPreparedPrimitive<ReturnType<typeof planViewerSkinnedPntNormalMap>> {
  if (!Number.isSafeInteger(jointCount) || jointCount < 1) {
    throw new ViewerSkinnedPntNormalMapAdapterError('jointCount must be a positive safe integer');
  }
  const plan = allowMissingNormalTexture ? planViewerSkinnedPntNormalMap(primitive, true) : planViewerSkinnedPntNormalMap(primitive);
  if (primitive.material.parameters.alphaMode !== 'OPAQUE') {
    throw new ViewerSkinnedPntNormalMapAdapterError(
      'the current skinned PNT normal-map pipeline supports OPAQUE materials only',
    );
  }
  const expectedVec4 = plan.vertexCount * 4;
  if (primitive.jointIndices0.length !== expectedVec4 || primitive.weights0.length !== expectedVec4) {
    throw new ViewerSkinnedPntNormalMapAdapterError(
      'JOINTS_0 and WEIGHTS_0 must contain four components per planned vertex',
    );
  }
  if (!primitive.tangents) {
    throw new ViewerSkinnedPntNormalMapAdapterError('normal-map planning did not retain TANGENT VEC4 source data');
  }
  for (let index = 0; index < primitive.tangents.length; index += 1) {
    const value = primitive.tangents[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new ViewerSkinnedPntNormalMapAdapterError('TANGENT must contain finite Float32 values');
    }
    if (index % 4 === 3 && value !== -1 && value !== 1) {
      throw new ViewerSkinnedPntNormalMapAdapterError('TANGENT.w must be exactly -1 or +1');
    }
  }

  let geometry: StaticPrimitive;
  try {
    geometry = adaptSkinnedPrimitiveForViewerGeometry({ ...primitive, tangents: null });
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new ViewerSkinnedPntNormalMapAdapterError(detail);
  }

  const pntSource: GltfGpuSkinningPntSource = Object.freeze({
    positions: primitive.positions,
    normals: primitive.normals,
    tangents: primitive.tangents,
    jointIndices0: primitive.jointIndices0,
    weights0: primitive.weights0,
    jointCount,
  });
  return Object.freeze({
    plan,
    geometry,
    pntSource,
    drawArgs: Object.freeze({ indexCount: plan.indexCount }),
    vertexBufferLayouts: createViewerSkinnedPntNormalMapVertexBufferLayouts(),
  });
}

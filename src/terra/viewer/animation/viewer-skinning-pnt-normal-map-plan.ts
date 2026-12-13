import type { GltfSkinnedPrimitive } from '../../gltf/animation/gltf-skinned-scene.ts';
import type { GltfNormalTextureDescriptor } from '../../gltf/materials/gltf-materials.ts';

export class ViewerSkinnedPntNormalMapPlanError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerSkinnedPntNormalMapPlanError';
  }
}

type NormalTexture = Readonly<Pick<GltfNormalTextureDescriptor, 'index' | 'texCoord' | 'scale' | 'colorSpace'>>;

export interface ViewerSkinnedPntNormalMapPlan<T extends NormalTexture | null = NormalTexture> {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly vertexCount: number;
  readonly indexCount: number;
  readonly materialIndex: number | null;
  /** Normal texture metadata; the caller still resolves/uploads its image. */
  readonly normalTexture: T;
  readonly material: GltfSkinnedPrimitive['material'];
  /** Vertex-buffer slots matching viewer-shader locations and the standalone PNT output. */
  readonly vertexSlots: Readonly<{
    positions: 0;
    normals: 1;
    sourceUvAndColor: 2;
    deformedTangents: 3;
  }>;
}

/**
 * Plan the narrow vertex/material contract needed to use the standalone
 * POSITION/NORMAL/TANGENT skin output with a normal-mapped viewer draw.
 *
 * The plan keeps source UV/color in the source interleaved buffer and routes
 * the GPU-skinned tangent vec4 to its own slot. The normal texture must use
 * TEXCOORD_0 without KHR_texture_transform; image resolution, GPU material
 * upload, pipeline creation and actual drawing remain the caller's job.
 * Other material texture descriptors are preserved for an existing material
 * loader. This does not enable normal maps in glb-viewer.ts.
 */
export function planViewerSkinnedPntNormalMap(
  primitive: GltfSkinnedPrimitive,
): ViewerSkinnedPntNormalMapPlan;
export function planViewerSkinnedPntNormalMap(
  primitive: GltfSkinnedPrimitive, allowMissingNormalTexture: true,
): ViewerSkinnedPntNormalMapPlan<NormalTexture | null>;
export function planViewerSkinnedPntNormalMap(
  primitive: GltfSkinnedPrimitive, allowMissingNormalTexture = false,
): ViewerSkinnedPntNormalMapPlan<NormalTexture | null> {
  if (primitive === null || typeof primitive !== 'object') {
    throw new ViewerSkinnedPntNormalMapPlanError('primitive must be a parsed skinned primitive');
  }
  const vertexCount = primitive.vertexCount;
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1 ||
      primitive.positions.length !== vertexCount * 3 ||
      primitive.normals.length !== vertexCount * 3 ||
      primitive.indices.length === 0 || primitive.indices.length % 3 !== 0) {
    throw new ViewerSkinnedPntNormalMapPlanError('primitive POSITION/NORMAL/index streams have invalid counts');
  }
  if (primitive.tangents === null || primitive.tangents.length !== vertexCount * 4) {
    throw new ViewerSkinnedPntNormalMapPlanError(
      'normal-mapped skinned primitive requires explicit FLOAT TANGENT VEC4 data',
    );
  }
  const normalTexture = primitive.material?.textures?.normal;
  if ((normalTexture || !allowMissingNormalTexture) && primitive.texcoords0?.length !== vertexCount * 2) {
    throw new ViewerSkinnedPntNormalMapPlanError(
      'normal-mapped skinned primitive requires matching TEXCOORD_0 VEC2 data',
    );
  }
  for (const value of primitive.texcoords0 ?? []) {
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new ViewerSkinnedPntNormalMapPlanError('TEXCOORD_0 must contain finite Float32 values');
    }
  }
  if (!normalTexture && !allowMissingNormalTexture) {
    throw new ViewerSkinnedPntNormalMapPlanError('primitive material has no normalTexture');
  }
  if (normalTexture && (!Number.isSafeInteger(normalTexture.index) || normalTexture.index < 0 ||
      normalTexture.texCoord !== 0 || normalTexture.colorSpace !== 'linear' ||
      !Number.isFinite(normalTexture.scale) || !Number.isFinite(Math.fround(normalTexture.scale)))) {
    throw new ViewerSkinnedPntNormalMapPlanError(
      'normalTexture must use a valid linear texture index, TEXCOORD_0 and Float32 scale',
    );
  }
  if (normalTexture?.textureTransform !== undefined) {
    throw new ViewerSkinnedPntNormalMapPlanError(
      'normalTexture KHR_texture_transform is unsupported by the planned viewer UV path',
    );
  }

  return Object.freeze({
    meshIndex: primitive.meshIndex,
    primitiveIndex: primitive.primitiveIndex,
    vertexCount,
    indexCount: primitive.indices.length,
    materialIndex: primitive.materialIndex,
    normalTexture: normalTexture ? Object.freeze({
      index: normalTexture.index,
      texCoord: normalTexture.texCoord,
      scale: normalTexture.scale,
      colorSpace: normalTexture.colorSpace,
    }) : null,
    material: primitive.material,
    vertexSlots: Object.freeze({
      positions: 0,
      normals: 1,
      sourceUvAndColor: 2,
      deformedTangents: 3,
    }),
  });
}

/**
 * Vertex layouts for a PNT normal-mapped draw:
 * slots 0/1 are deformed vec4 position/normal, slot 2 is the existing
 * 64-byte source interleaved UV/color stream (without its source tangent),
 * slot 3 is the deformed vec4 tangent output.
 */
export function createViewerSkinnedPntNormalMapVertexBufferLayouts(): GPUVertexBufferLayout[] {
  return [
    { arrayStride: 16, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x4' }] },
    { arrayStride: 16, attributes: [{ shaderLocation: 1, offset: 0, format: 'float32x4' }] },
    {
      arrayStride: 64,
      attributes: [
        { shaderLocation: 2, offset: 24, format: 'float32x2' },
        { shaderLocation: 4, offset: 48, format: 'float32x4' },
      ],
    },
    { arrayStride: 16, attributes: [{ shaderLocation: 3, offset: 0, format: 'float32x4' }] },
  ];
}

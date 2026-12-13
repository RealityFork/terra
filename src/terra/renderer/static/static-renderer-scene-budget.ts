import { parseGLB } from '../../gltf/glb.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform, prepareGltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';
import { finiteF32, matrixF32, MODEL_BYTES } from './static-renderer-draw-model.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from './static-renderer-emissive-strength.ts';
import { failStaticRenderer as fail } from './static-renderer-error.ts';
import { VIEWER_VERTEX_STRIDE_BYTES as VERTEX_STRIDE } from '../../viewer/geometry/viewer-vertex-layout.ts';
import { MATERIAL_BYTES } from './static-renderer-material-rows.ts';

interface SceneTextureOptions {
  readonly allowTextureTransform?: boolean;
  readonly allowNormalOcclusionTransform?: boolean;
  readonly allowNormalOcclusionUv1?: boolean;
  readonly selectedMeshIndices?: ReadonlySet<number>;
}

interface MaterialCounts {
  readonly iorClearcoatMaterialCount?: number;
  readonly iorSpecularMaterialCount?: number;
  readonly iorSpecularClearcoatMaterialCount?: number;
}

function validateStaticTextureCoordinate(
  info: Readonly<Record<string, unknown>>,
  label: string,
  allowTransform: boolean,
  allowUv1 = false,
  featureCheck = true,
): void {
  if (info.texCoord !== undefined && (!Number.isSafeInteger(info.texCoord) || (info.texCoord as number) < 0)) {
    fail(label + ' texCoord must be a non-negative safe integer');
  }
  const extensions = info.extensions;
  if (extensions === undefined || (extensions !== null && typeof extensions === 'object' &&
      !Array.isArray(extensions) && Object.keys(extensions).length === 0)) {
    if (featureCheck && info.texCoord !== undefined && info.texCoord !== 0 && !(allowUv1 && info.texCoord === 1)) {
      fail(label + ' supports only TEXCOORD_0');
    }
    return;
  }
  if (!allowTransform) fail(label + ' texture extensions are unsupported');
  try {
    const transform = resolveGltfTextureTransform({ extensionsUsed: ['KHR_texture_transform'] }, info);
    if (featureCheck && transform.texCoord !== 0 && !(allowUv1 && transform.texCoord === 1)) fail(label + ' supports only TEXCOORD_0');
    prepareGltfTextureTransformGpuInputs(transform);
  } catch (error) {
    fail(label + ' texture transform is unsupported: ' + (error instanceof Error ? error.message : String(error)));
  }
}

function validateMaterials(scene: StaticSceneGLB, options: SceneTextureOptions): void {
  const { allowTextureTransform, allowNormalOcclusionTransform, allowNormalOcclusionUv1, selectedMeshIndices } = options;
  const selectedMaterials = selectedMeshIndices === undefined ? undefined : new Set<number>();
  if (selectedMaterials && selectedMeshIndices) {
    for (const primitive of scene.primitives) {
      if (primitive && selectedMeshIndices.has(primitive.meshIndex) && primitive.materialIndex !== undefined) {
        selectedMaterials.add(primitive.materialIndex);
      }
    }
  }
  for (let i = 0; i < scene.materials.length; i += 1) {
    const material = scene.materials[i]!;
    if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND')) {
      fail('materials[' + i + '] must use alphaMode OPAQUE, MASK or BLEND');
    }
    if (typeof material.doubleSided !== 'boolean') fail('materials[' + i + '].doubleSided must be boolean');
    const textureInfos = material.textureInfos;
    if (textureInfos) {
      const checkFeatures = selectedMaterials === undefined || selectedMaterials.has(i);
      for (const slot of ['metallicRoughness', 'normal', 'occlusion', 'emissive'] as const) {
        const info = textureInfos[slot];
        if (info !== null && info !== undefined) {
          if (!Number.isSafeInteger(info.index) || (info.index as number) < 0) {
            fail('materials[' + i + '] ' + slot + ' texture index must be a non-negative safe integer');
          }
          const normalOrOcclusion = slot === 'normal' || slot === 'occlusion';
          validateStaticTextureCoordinate(info, 'materials[' + i + '] ' + slot,
            !!allowTextureTransform && (!normalOrOcclusion || !!allowNormalOcclusionTransform),
            !!allowNormalOcclusionUv1 && normalOrOcclusion, checkFeatures);
        }
      }
      const baseColorTexture = textureInfos.baseColor;
      if (baseColorTexture !== null && baseColorTexture !== undefined) {
        const textureIndex = baseColorTexture.index;
        if (!Number.isSafeInteger(textureIndex) || (textureIndex as number) < 0) {
          fail('materials[' + i + '] baseColorTexture index must be a non-negative safe integer');
        }
        validateStaticTextureCoordinate(baseColorTexture, 'materials[' + i + '] baseColorTexture',
          !!allowTextureTransform, allowNormalOcclusionUv1, checkFeatures);
      }
    }
    try {
      prepareTerraStaticRendererEmissiveMaterial(material, 'materials[' + i + ']', true);
    } catch (error) {
      fail(error instanceof Error ? error.message : String(error));
    }
    if (material.baseColorFactor.length !== 4 || material.emissiveFactor.length !== 3) {
      fail('materials[' + i + '] has an invalid factor layout');
    }
    for (const [label, values] of [
      ['baseColorFactor', material.baseColorFactor],
      ['emissiveFactor', material.emissiveFactor],
    ] as const) {
      for (let k = 0; k < values.length; k += 1) finiteF32(values[k]!, 'materials[' + i + '].' + label + '[' + k + ']');
    }
    finiteF32(material.metallicFactor, 'materials[' + i + '].metallicFactor');
    finiteF32(material.roughnessFactor, 'materials[' + i + '].roughnessFactor');
    finiteF32(material.alphaCutoff, 'materials[' + i + '].alphaCutoff');
    if (material.alphaCutoff < 0) {
      fail('materials[' + i + '].alphaCutoff must be non-negative');
    }
  }
}

/**
 * Check every index once, before allocating GPU resources. Mesh selection only narrows
 * the UV feature checks. Unselected primitives still count toward the import budget.
 * Retain totals, never the scene or its buffers, while extension materials are resolved.
 */
export function inspectStaticScene(scene: StaticSceneGLB, options: SceneTextureOptions = {}) {
  if (!scene || !scene.scene || !Array.isArray(scene.primitives) || !Array.isArray(scene.materials)) {
    fail('scene must be returned by parseStaticSceneGLB');
  }
  validateMaterials(scene, options);
  const { allowNormalOcclusionTransform, allowNormalOcclusionUv1, selectedMeshIndices } = options;
  const primitiveCounts = new Map<number, number>();
  let geometryBytes = 0;
  let maxGeometryBufferBytes = 0;
  for (let i = 0; i < scene.primitives.length; i += 1) {
    const primitive = scene.primitives[i]!;
    if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 || primitive.mode !== 4) {
      fail('primitives[' + i + '] must be triangle-list geometry with a valid mesh index');
    }
    if (!(primitive.positions instanceof Float32Array) || primitive.positions.length === 0 || primitive.positions.length % 3 !== 0) {
      fail('primitives[' + i + '] positions must be non-empty Float32 XYZ values');
    }
    if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length === 0 || primitive.indices.length % 3 !== 0) {
      fail('primitives[' + i + '] indices must be a non-empty Uint32 triangle list');
    }
    for (let index = 0; index < primitive.indices.length; index += 1) {
      if (primitive.indices[index]! >= primitive.positions.length / 3) {
        fail('primitives[' + i + '] contains an out-of-range index');
      }
    }
    if (primitive.materialIndex !== undefined &&
        (!Number.isSafeInteger(primitive.materialIndex) || primitive.materialIndex < 0 || primitive.materialIndex >= scene.materials.length)) {
      fail('primitives[' + i + '] references a missing material');
    }
    const material = primitive.materialIndex === undefined ? undefined : scene.materials[primitive.materialIndex];
    if (material?.textureInfos && (selectedMeshIndices === undefined || selectedMeshIndices.has(primitive.meshIndex))) {
      const otherSlots = ['metallicRoughness', 'normal', 'occlusion', 'emissive'] as const;
      const baseColor = material.textureInfos.baseColor;
      const baseUsesUv1 = allowNormalOcclusionUv1 && baseColor != null &&
        resolveGltfTextureTransform({ extensionsUsed: ['KHR_texture_transform'] }, baseColor).texCoord === 1;
      const occlusion = material.textureInfos.occlusion;
      const aoOnlyUsesUv1 = allowNormalOcclusionUv1 && baseColor == null && occlusion != null &&
        material.textureInfos.metallicRoughness == null && material.textureInfos.normal == null && material.textureInfos.emissive == null &&
        resolveGltfTextureTransform({ extensionsUsed: ['KHR_texture_transform'] }, occlusion).texCoord === 1;
      if (!aoOnlyUsesUv1 && ((baseColor != null && !baseUsesUv1) || otherSlots.some((slot) => material.textureInfos?.[slot] != null))) {
        const uv = primitive.attributes.TEXCOORD_0;
        if (!uv || uv.componentsPerElement !== 2 || uv.count !== primitive.positions.length / 3) {
          fail('primitives[' + i + '] material textures require a matching TEXCOORD_0 VEC2 accessor');
        }
      }
    }
    const vertices = primitive.normals === null ? primitive.indices.length : primitive.positions.length / 3;
    const vertexBytes = vertices * VERTEX_STRIDE;
    const indexBytes = primitive.indices.length * Uint32Array.BYTES_PER_ELEMENT;
    const uv1Bytes = allowNormalOcclusionUv1 ? vertices * 8 : 0;
    geometryBytes += vertexBytes + indexBytes + uv1Bytes;
    maxGeometryBufferBytes = Math.max(maxGeometryBufferBytes, vertexBytes, indexBytes, uv1Bytes);
    primitiveCounts.set(primitive.meshIndex, (primitiveCounts.get(primitive.meshIndex) ?? 0) + 1);
  }
  let drawCount = 0;
  for (const instance of scene.scene.meshInstances) {
    if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
        !Number.isSafeInteger(instance.nodeIndex) || instance.nodeIndex < 0) {
      fail('scene contains a mesh instance with no corresponding triangle primitives');
    }
    const count = primitiveCounts.get(instance.meshIndex);
    if (count === undefined) fail('scene contains a mesh instance with no corresponding triangle primitives');
    drawCount += count;
    // Read now to catch malformed/cross-realm scene data before GPU allocation.
    matrixF32(instance.node.worldMatrix, 'mesh instance worldMatrix');
  }
  return {
    geometryBytes, maxGeometryBufferBytes, drawCount,
    materialCount: scene.materials.length,
    baseMaterialBytes: MATERIAL_BYTES + (allowNormalOcclusionTransform ? 64 : 0),
  };
}

export function estimateInspectedSceneBytes(
  inspection: ReturnType<typeof inspectStaticScene>,
  counts: MaterialCounts = {},
): { readonly gpuBytes: number; readonly drawCount: number; readonly maxBufferBytes: number } {
  const { materialCount, baseMaterialBytes, geometryBytes, maxGeometryBufferBytes, drawCount } = inspection;
  const { iorClearcoatMaterialCount = 0, iorSpecularMaterialCount = 0, iorSpecularClearcoatMaterialCount = 0 } = counts;
  const variants = { iorClearcoatMaterialCount, iorSpecularMaterialCount, iorSpecularClearcoatMaterialCount };
  for (const [label, count] of Object.entries(variants)) {
    if (!Number.isSafeInteger(count) || count < 0 || count > materialCount) fail(label + ' must be a valid material count');
  }
  const materialStride = baseMaterialBytes + Math.max(
    iorClearcoatMaterialCount > 0 ? 32 : 0,
    iorSpecularMaterialCount > 0 ? 16 : 0,
    iorSpecularClearcoatMaterialCount > 0 ? 48 : 0,
  );
  const materialBytes = materialCount * baseMaterialBytes + iorClearcoatMaterialCount * 32 +
    iorSpecularMaterialCount * 16 + iorSpecularClearcoatMaterialCount * 48;
  const gpuBytes = geometryBytes + materialBytes + drawCount * MODEL_BYTES;
  const maxBufferBytes = Math.max(materialStride, maxGeometryBufferBytes, MODEL_BYTES);
  if (!Number.isSafeInteger(gpuBytes) || !Number.isSafeInteger(drawCount)) fail('scene GPU estimate exceeds safe integer range');
  return { gpuBytes, drawCount, maxBufferBytes };
}

/** Validate the subset accepted by the built-in public renderer before any GPU allocation. */
export function validateTerraStaticGlbRendererScene(
  scene: StaticSceneGLB, allowTextureTransform = false, allowNormalOcclusionTransform = false,
  allowNormalOcclusionUv1 = false, selectedMeshIndices?: ReadonlySet<number>,
): void {
  inspectStaticScene(scene, { allowTextureTransform, allowNormalOcclusionTransform, allowNormalOcclusionUv1, selectedMeshIndices });
}

export function estimateTerraStaticGlbRendererSceneBytes(
  scene: StaticSceneGLB,
  iorClearcoatMaterialCount = 0,
  iorSpecularMaterialCount = 0,
  iorSpecularClearcoatMaterialCount = 0,
  allowTextureTransform = false,
  allowNormalOcclusionTransform = false,
  allowNormalOcclusionUv1 = false,
  selectedMeshIndices?: ReadonlySet<number>,
): { readonly gpuBytes: number; readonly drawCount: number; readonly maxBufferBytes: number } {
  const inspection = inspectStaticScene(scene, {
    allowTextureTransform, allowNormalOcclusionTransform, allowNormalOcclusionUv1, selectedMeshIndices,
  });
  return estimateInspectedSceneBytes(inspection, {
    iorClearcoatMaterialCount, iorSpecularMaterialCount, iorSpecularClearcoatMaterialCount,
  });
}

export function estimateStaticGlbCpuBytes(glb: Uint8Array): number {
  const document = parseGLB(glb).json as Record<string, unknown>;
  if (!Array.isArray(document.meshes) || !Array.isArray(document.accessors)) return 0;
  const accessors = document.accessors as Array<Record<string, unknown>>;
  const components: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4 };
  let estimate = 0;
  for (const mesh of document.meshes as Array<Record<string, unknown>>) {
    if (!Array.isArray(mesh.primitives)) continue;
    for (const primitive of mesh.primitives as Array<Record<string, unknown>>) {
      const attributes = primitive.attributes && typeof primitive.attributes === 'object'
        ? Object.entries(primitive.attributes as Record<string, unknown>) : [];
      let positionCount = 0;
      let hasNormals = false;
      for (const [semantic, accessorIndex] of attributes) {
        if (!Number.isSafeInteger(accessorIndex) || (accessorIndex as number) < 0) continue;
        const accessor = accessors[accessorIndex as number];
        if (!accessor || !Number.isSafeInteger(accessor.count) || (accessor.count as number) < 0) continue;
        const count = accessor.count as number;
        const componentCount = components[String(accessor.type)] ?? 16;
        estimate += count * componentCount * 8;
        // Account for the Float32 provenance snapshot and bounded Float64 LOD conversion workspace.
        if (semantic === 'TANGENT' && accessor.componentType !== 5126) estimate += count * componentCount * 12;
        if (semantic === 'POSITION') {
          positionCount = count;
          estimate += count * 3 * 4;
        } else if (semantic === 'NORMAL') {
          hasNormals = true;
          estimate += count * 3 * 4;
        }
      }
      let sourceIndexCount = positionCount;
      if (Number.isSafeInteger(primitive.indices) && (primitive.indices as number) >= 0) {
        const accessor = accessors[primitive.indices as number];
        if (accessor && Number.isSafeInteger(accessor.count) && (accessor.count as number) >= 0) {
          sourceIndexCount = accessor.count as number;
          estimate += sourceIndexCount * 8;
        }
      }
      const mode = primitive.mode ?? 4;
      const outputIndexCount = mode === 5 || mode === 6 ? Math.max(sourceIndexCount - 2, 0) * 3 : sourceIndexCount;
      const outputVertexCount = hasNormals ? positionCount : outputIndexCount;
      estimate += outputIndexCount * 4 + outputVertexCount * VERTEX_STRIDE;
    }
  }
  return Number.isSafeInteger(estimate) ? estimate : Number.POSITIVE_INFINITY;
}

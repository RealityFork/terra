import {
  KHR_TEXTURE_TRANSFORM,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from '../../gltf/materials/gltf-texture-transform.ts';
import { prepareGltfTextureTransformBinding } from '../../gltf/materials/gltf-texture-transform-binding.ts';
import { assertViewerTextureInfoUsesTexCoord0 } from './viewer-texture-coordinate-gate.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';

export class ViewerBaseColorTextureTransformError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerBaseColorTextureTransformError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown): JsonObject | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : undefined;
}

function hasTextureTransform(value: unknown): boolean {
  const info = object(value);
  const extensions = object(info?.extensions);
  return extensions?.[KHR_TEXTURE_TRANSFORM] !== undefined;
}

/**
 * Resolves the base-color part of the viewer's narrow opt-in subset. Base color,
 * metallic-roughness, and emissive transforms are prepared by separate ABI rows.
 * The default rejects non-UV0 slots and normal/occlusion transforms. Explicit
 * delegation flags require the caller to run the matching specialized validators.
 */
export function prepareViewerBaseColorTextureTransforms(
  document: GltfTextureTransformDocument,
  primitives: readonly StaticPrimitive[],
  options: {
    readonly enabled: boolean;
    readonly usedMeshIndices?: ReadonlySet<number>;
    /** Caller must validate MR/emissive UV1 through the dedicated PBR UV1 path. */
    readonly allowPbrUv1?: boolean;
    /** Enable base-color UV1 only when the caller supplies the UV1 vertex shader and stream. */
    readonly allowBaseColorUv1?: boolean;
    /** Caller must validate normal/occlusion transforms and UVs through the dedicated 224-byte path. */
    readonly allowNormalOcclusionUv?: boolean;
  },
): ReadonlyMap<number, GltfTextureTransformGpuInputs> {
  const materialValues = object(document)?.materials;
  if (materialValues !== undefined && !Array.isArray(materialValues)) {
    throw new ViewerBaseColorTextureTransformError('glTF materials must be an array');
  }
  const materials = (materialValues ?? []) as unknown[];
  const result = new Map<number, GltfTextureTransformGpuInputs>();
  for (let materialIndex = 0; materialIndex < materials.length; materialIndex += 1) {
    const materialPrimitives = primitives.filter((primitive) =>
      primitive.materialIndex === materialIndex &&
      (options.usedMeshIndices === undefined || options.usedMeshIndices.has(primitive.meshIndex)));
    if (materialPrimitives.length === 0) continue;
    const material = object(materials[materialIndex]);
    if (!material) continue;
    const pbr = object(material.pbrMetallicRoughness);
    const baseColor = pbr?.baseColorTexture;
    const otherSlots: readonly [string, unknown][] = [
      ['normalTexture', material.normalTexture],
      ['occlusionTexture', material.occlusionTexture],
    ];
    for (const [slot, textureInfo] of otherSlots) {
      if (hasTextureTransform(textureInfo) && options.allowNormalOcclusionUv !== true) {
        throw new ViewerBaseColorTextureTransformError(
          `materials[${materialIndex}].${slot} KHR_texture_transform is unsupported by this viewer subset`,
        );
      }
    }
    const allTextureSlots: readonly [string, unknown][] = [
      ['pbrMetallicRoughness.baseColorTexture', baseColor],
      ['pbrMetallicRoughness.metallicRoughnessTexture', pbr?.metallicRoughnessTexture],
      ['emissiveTexture', material.emissiveTexture],
      ['normalTexture', material.normalTexture],
      ['occlusionTexture', material.occlusionTexture],
    ];
    for (const [slot, textureInfo] of allTextureSlots) {
      if (options.allowBaseColorUv1 && slot === 'pbrMetallicRoughness.baseColorTexture') continue;
      if (options.allowPbrUv1 && (slot === 'pbrMetallicRoughness.metallicRoughnessTexture' || slot === 'emissiveTexture')) continue;
      if (options.allowNormalOcclusionUv && (slot === 'normalTexture' || slot === 'occlusionTexture')) continue;
      assertViewerTextureInfoUsesTexCoord0(document, textureInfo,
        'materials[' + materialIndex + '].' + slot);
    }
    const transformed = hasTextureTransform(baseColor);
    if (!transformed && (!options.allowBaseColorUv1 || baseColor == null)) continue;
    if (transformed && !options.enabled) {
      throw new ViewerBaseColorTextureTransformError(
        'KHR_texture_transform on baseColorTexture requires the experimental viewer option',
      );
    }

    let resolved;
    try {
      resolved = resolveGltfTextureTransform(document, baseColor);
    } catch (error) {
      throw new ViewerBaseColorTextureTransformError(error instanceof Error ? error.message : String(error));
    }
    if (resolved.texCoord !== 0 && !(options.allowBaseColorUv1 && resolved.texCoord === 1)) {
      throw new ViewerBaseColorTextureTransformError(
        `materials[${materialIndex}].baseColorTexture resolves to TEXCOORD_${resolved.texCoord}; only enabled UV sets are supported`,
      );
    }
    if (!transformed && resolved.texCoord === 0) continue;

    let transform: GltfTextureTransformGpuInputs | undefined;
    for (const primitive of materialPrimitives) {
      const binding = prepareGltfTextureTransformBinding(document, baseColor, primitive);
      if (!binding || binding.texCoord !== resolved.texCoord) {
        throw new ViewerBaseColorTextureTransformError(
          `materials[${materialIndex}].baseColorTexture must bind TEXCOORD_${resolved.texCoord}`,
        );
      }
      transform = binding.transform;
    }
    if (transform) result.set(materialIndex, transform);
  }
  return result;
}

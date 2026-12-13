import { MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES, MAX_ATTRIBUTE_AWARE_LOD_VERTICES } from '../../geometry/mesh-simplify-attributes.ts';
import type { GltfMaterialDescriptor } from '../../gltf/materials/gltf-materials.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';

export const VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS = Object.freeze({
  maxVertices: MAX_ATTRIBUTE_AWARE_LOD_VERTICES,
  maxTriangles: MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES,
  maxReducedLevels: 7,
  maxInstances: 2_048,
});

export type ViewerAttributeAwareLodSkipReason =
  | 'not-static'
  | 'animated'
  | 'skinned'
  | 'morph-targets'
  | 'invalid-primitive'
  | 'non-triangle-mode'
  | 'malformed-geometry'
  | 'geometry-limit-exceeded'
  | 'unsupported-attribute'
  | 'malformed-attribute'
  | 'missing-normal'
  | 'unstable-source-attributes'
  | 'lod-target-count-invalid'
  | 'instance-count-invalid'
  | 'material-index-mismatch'
  | 'invalid-material'
  | 'non-opaque-material'
  | 'normal-map-requires-tangent'
  | 'textured-material-without-texcoord0'
  | 'textured-material-without-texcoord1';

export interface ViewerAttributeAwareLodCandidate {
  readonly primitive: StaticPrimitive;
  /** null means the glTF default material. */
  readonly material: GltfMaterialDescriptor | null;
  readonly isStatic: boolean;
  readonly hasAnimation: boolean;
  readonly hasSkin: boolean;
  readonly morphTargetCount: number;
  /** The original source geometry/attribute arrays must not be mutated after preparation. */
  readonly sourceAttributesAreStable: boolean;
  readonly requestedTargets: readonly number[];
  readonly instanceCount: number;
  /** Optional bounded public renderer cap; default remains 2048. */
  readonly maxInstances?: number;
  /** Opt in only when a paired UV1 stream and compatible material shader are provided. */
  readonly allowBaseOcclusionUv1?: true;
  /** UV1 normal maps require an authored, validated tangent frame and paired stream. */
  readonly allowNormalUv1?: true;
}

export interface ViewerAttributeAwareLodEligibility {
  readonly eligible: boolean;
  readonly reasons: readonly ViewerAttributeAwareLodSkipReason[];
  readonly warnings: readonly string[];
  readonly limits: typeof VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS;
  readonly integration: Readonly<{
    selection: 'per-instance-current-model-view';
    nearPlane: 'force-source-level';
    picking: 'source-geometry';
    clusteredDraw: 'source-draw-fallback';
    textureErrorBound: 'not-provided';
  }>;
}

interface AttributeSpec {
  readonly components: readonly number[];
  readonly floatOnly: boolean;
}

/**
 * Conservative gate for an experimental attribute-aware LOD path in the GLB viewer.
 *
 * It checks data/material eligibility only. It does not prepare GPU resources,
 * transform geometry, or claim a texture/shading error bound.
 */
export function assessViewerAttributeAwareLodEligibility(
  candidate: ViewerAttributeAwareLodCandidate,
): ViewerAttributeAwareLodEligibility {
  const reasons = new Set<ViewerAttributeAwareLodSkipReason>();
  const warnings = new Set<string>();
  const integration = Object.freeze({
    selection: 'per-instance-current-model-view' as const,
    nearPlane: 'force-source-level' as const,
    picking: 'source-geometry' as const,
    clusteredDraw: 'source-draw-fallback' as const,
    textureErrorBound: 'not-provided' as const,
  });
  const reject = (reason: ViewerAttributeAwareLodSkipReason): void => { reasons.add(reason); };

  if (candidate === null || typeof candidate !== 'object') {
    return Object.freeze({
      eligible: false,
      reasons: Object.freeze(['invalid-primitive' as ViewerAttributeAwareLodSkipReason]),
      warnings: Object.freeze([]),
      limits: VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS,
      integration,
    });
  }
  if (candidate.isStatic !== true) reject('not-static');
  if (candidate.hasAnimation !== false) reject('animated');
  if (candidate.hasSkin !== false) reject('skinned');
  if (!Number.isSafeInteger(candidate.morphTargetCount) || candidate.morphTargetCount !== 0) reject('morph-targets');
  if (candidate.sourceAttributesAreStable !== true) reject('unstable-source-attributes');
  const maxInstances = candidate.maxInstances ?? VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxInstances;
  if (!Number.isSafeInteger(maxInstances) || maxInstances < 1 || maxInstances > 4096 ||
      !Number.isSafeInteger(candidate.instanceCount) || candidate.instanceCount < 1 ||
      candidate.instanceCount > maxInstances) reject('instance-count-invalid');

  const targets = candidate.requestedTargets;
  if (!Array.isArray(targets) || targets.length < 1 ||
      targets.length > VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxReducedLevels ||
      targets.some((target) => !Number.isSafeInteger(target) || target < 1)) {
    reject('lod-target-count-invalid');
  }

  const primitive = candidate.primitive;
  if (primitive === null || typeof primitive !== 'object') {
    reject('invalid-primitive');
  } else {
    if (primitive.mode !== 4) reject('non-triangle-mode');
    const positions = primitive.positions;
    const indices = primitive.indices;
    if (!(positions instanceof Float32Array) || positions.length % 3 !== 0 ||
        !(indices instanceof Uint32Array) || indices.length === 0 || indices.length % 3 !== 0) {
      reject('malformed-geometry');
    } else {
      const vertexCount = positions.length / 3;
      const triangleCount = indices.length / 3;
      if (vertexCount < 3 || indices.some((index) => index >= vertexCount) ||
          positions.some((value) => !Number.isFinite(value))) {
        reject('malformed-geometry');
      }
      if (vertexCount > VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxVertices ||
          triangleCount > VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxTriangles) {
        reject('geometry-limit-exceeded');
      }
      if (Array.isArray(targets) && targets.some((target) => target > triangleCount)) {
        reject('lod-target-count-invalid');
      }

      const attrs = primitive.attributes;
      if (attrs === null || typeof attrs !== 'object' || Array.isArray(attrs)) {
        reject('malformed-attribute');
      } else {
        const spec: Readonly<Record<string, AttributeSpec>> = {
          POSITION: { components: [3], floatOnly: true },
          NORMAL: { components: [3], floatOnly: true },
          TEXCOORD_0: { components: [2], floatOnly: false },
          ...(candidate.allowBaseOcclusionUv1 === true || candidate.allowNormalUv1 === true
            ? { TEXCOORD_1: { components: [2], floatOnly: false } } : {}),
          COLOR_0: { components: [3, 4], floatOnly: false },
          TANGENT: { components: [4], floatOnly: true },
        };
        for (const semantic of Object.keys(attrs)) {
          if (!(semantic in spec)) reject('unsupported-attribute');
        }
        for (const [semantic, attribute] of Object.entries(attrs)) {
          const accepted = spec[semantic];
          if (!accepted) continue;
          if (attribute === null || typeof attribute !== 'object' ||
              !(attribute.values instanceof Float64Array) ||
              !Number.isSafeInteger(attribute.count) || attribute.count !== vertexCount ||
              !Number.isSafeInteger(attribute.componentsPerElement) ||
              !accepted.components.includes(attribute.componentsPerElement) ||
              attribute.values.length !== vertexCount * attribute.componentsPerElement ||
              attribute.values.some((value) => !Number.isFinite(value))) {
            reject('malformed-attribute');
            continue;
          }
          const isFloat = attribute.componentType === 5126 && attribute.normalized === false;
          const isNormalizedUnsigned = (attribute.componentType === 5121 || attribute.componentType === 5123) &&
            attribute.normalized === true;
          if ((accepted.floatOnly && !isFloat) ||
              (!accepted.floatOnly && !isFloat && !isNormalizedUnsigned)) {
            reject('malformed-attribute');
          }
          if (semantic === 'POSITION') {
            for (let component = 0; component < positions.length; component += 1) {
              if (attribute.values[component] !== positions[component]) {
                reject('malformed-attribute');
                break;
              }
            }
          }
        }
        if (!('POSITION' in attrs)) reject('malformed-attribute');
        if (!('NORMAL' in attrs) || primitive.normals === null) reject('missing-normal');
        if ('TANGENT' in attrs && !('NORMAL' in attrs)) reject('malformed-attribute');
        if (primitive.normals === null && 'NORMAL' in attrs) reject('malformed-attribute');
        if (primitive.normals !== null &&
            (!(primitive.normals instanceof Float32Array) || primitive.normals.length !== positions.length || !('NORMAL' in attrs))) {
          reject('malformed-attribute');
        } else if (primitive.normals instanceof Float32Array && attrs.NORMAL?.values instanceof Float64Array) {
          for (let component = 0; component < primitive.normals.length; component += 1) {
            if (primitive.normals[component] !== attrs.NORMAL.values[component]) {
              reject('malformed-attribute');
              break;
            }
          }
        }
        if ('TANGENT' in attrs && attrs.TANGENT?.values instanceof Float64Array &&
            attrs.NORMAL?.values instanceof Float64Array && attrs.TANGENT.componentsPerElement === 4 &&
            attrs.NORMAL.componentsPerElement === 3 && attrs.TANGENT.count === vertexCount &&
            attrs.NORMAL.count === vertexCount) {
          const tangents = attrs.TANGENT.values;
          const normals = attrs.NORMAL.values;
          for (let vertex = 0; vertex < vertexCount; vertex += 1) {
            const tangentOffset = vertex * 4;
            const normalOffset = vertex * 3;
            const tangentLength = Math.hypot(
              tangents[tangentOffset]!, tangents[tangentOffset + 1]!, tangents[tangentOffset + 2]!,
            );
            const normalLength = Math.hypot(
              normals[normalOffset]!, normals[normalOffset + 1]!, normals[normalOffset + 2]!,
            );
            const orthogonality = Math.abs(
              tangents[tangentOffset]! * normals[normalOffset]! +
              tangents[tangentOffset + 1]! * normals[normalOffset + 1]! +
              tangents[tangentOffset + 2]! * normals[normalOffset + 2]!,
            ) / normalLength;
            const handedness = tangents[tangentOffset + 3]!;
            if (!Number.isFinite(tangentLength) || Math.abs(tangentLength - 1) > 1e-4 ||
                !Number.isFinite(normalLength) || Math.abs(normalLength - 1) > 1e-4 ||
                !Number.isFinite(orthogonality) || orthogonality > 0.05 ||
                (handedness !== 1 && handedness !== -1)) {
              reject('malformed-attribute');
              break;
            }
          }
        }
      }
    }
  }

  const material = candidate.material;
  if (material !== null && (typeof material !== 'object' || material.parameters === null ||
      typeof material.parameters !== 'object' || material.textures === null || typeof material.textures !== 'object')) {
    reject('invalid-material');
  } else if (material) {
    const primitiveMaterialIndex = primitive?.materialIndex;
    if ((primitiveMaterialIndex === undefined && material.sourceIndex !== null) ||
        (primitiveMaterialIndex !== undefined && material.sourceIndex !== primitiveMaterialIndex)) {
      reject('material-index-mismatch');
    }
    const alphaMode = material.parameters.alphaMode;
    if (alphaMode !== 'OPAQUE') reject('non-opaque-material');
    const textures = material.textures;
    const expectedSpaces: Readonly<Record<string, 'srgb' | 'linear'>> = {
      baseColor: 'srgb',
      metallicRoughness: 'linear',
      normal: 'linear',
      occlusion: 'linear',
      emissive: 'srgb',
    };
    const expectedSlots = Object.keys(expectedSpaces);
    if (expectedSlots.some((slot) => !(slot in textures)) ||
        Object.keys(textures).some((slot) => !expectedSlots.includes(slot))) {
      reject('invalid-material');
    }
    let hasTexture = false;
    let hasUv1Texture = false;
    for (const [slot, texture] of Object.entries(textures)) {
      if (texture === null) continue;
      hasTexture = true;
      if (typeof texture !== 'object') {
        reject('invalid-material');
        continue;
      }
      const descriptor = texture as unknown as Record<string, unknown>;
      const usesUv1 = descriptor.texCoord === 1 &&
        ((candidate.allowBaseOcclusionUv1 === true && (slot === 'baseColor' || slot === 'occlusion')) ||
         (candidate.allowNormalUv1 === true && slot === 'normal'));
      if (usesUv1) hasUv1Texture = true;
      if (!Number.isSafeInteger(descriptor.index) || (descriptor.index as number) < 0 ||
          (descriptor.texCoord !== 0 && !usesUv1) || descriptor.colorSpace !== expectedSpaces[slot]) {
        reject('invalid-material');
        continue;
      }
      if (slot === 'normal' &&
          (typeof descriptor.scale !== 'number' || !Number.isFinite(descriptor.scale))) reject('invalid-material');
      if (slot === 'occlusion' &&
          (typeof descriptor.strength !== 'number' || !Number.isFinite(descriptor.strength) ||
            descriptor.strength < 0 || descriptor.strength > 1)) reject('invalid-material');
    }
    if (hasUv1Texture && (!primitive || !primitive.attributes || !primitive.attributes.TEXCOORD_1)) {
      reject('textured-material-without-texcoord1');
    }
    if (textures.normal !== null) {
      const hasTangent = primitive !== null && typeof primitive === 'object' &&
        primitive.attributes !== null && typeof primitive.attributes === 'object' &&
        'TANGENT' in primitive.attributes;
      if (!hasTangent) reject('normal-map-requires-tangent');
      warnings.add('Normal-map LOD requires validated TANGENT/NORMAL and the selected UV set; normal-map appearance has no error bound.');
    }
    if (hasTexture) {
      const hasTexcoord = primitive !== null && typeof primitive === 'object' &&
        primitive.attributes !== null && typeof primitive.attributes === 'object' &&
        'TEXCOORD_0' in primitive.attributes;
      const aoOnlyUv1 = candidate.allowBaseOcclusionUv1 === true &&
        textures.baseColor === null && textures.metallicRoughness === null && textures.normal === null &&
        textures.emissive === null && textures.occlusion?.texCoord === 1;
      const baseOnlyUv1 = candidate.allowBaseOcclusionUv1 === true &&
        textures.baseColor?.texCoord === 1 && textures.metallicRoughness === null && textures.normal === null &&
        textures.emissive === null && textures.occlusion === null;
      if (!hasTexcoord && !aoOnlyUv1 && !baseOnlyUv1) reject('textured-material-without-texcoord0');
      warnings.add('LOD texture sampling changes have no error bound.');
    }
  } else if (primitive?.materialIndex !== undefined) {
    reject('material-index-mismatch');
  }

  warnings.add('Only the geometric object-space error bound is available; no texture, color, normal, or screen-space bound is claimed.');
  return Object.freeze({
    eligible: reasons.size === 0,
    reasons: Object.freeze([...reasons]),
    warnings: Object.freeze([...warnings]),
    limits: VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS,
    integration,
  });
}

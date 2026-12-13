import {
  prepareGltfClearcoatGpuMaterialInputs,
  type GltfClearcoatGpuMaterialInputs,
} from '../../gltf/materials/gltf-clearcoat-gpu-input.ts';
import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDocument,
  type GltfClearcoatMaterialDescriptor,
} from '../../gltf/materials/gltf-clearcoat-materials.ts';
import { composeTerraGltfClearcoatShader } from '../../gltf/materials/gltf-clearcoat.ts';
import { terraViewerShader } from './viewer-shader.ts';

export const TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID = 'terra.viewer.pbr.clearcoat.direct.v1' as const;
export const TERRA_VIEWER_CLEARCOAT_BASE_ABI_BYTES = 160;
export const TERRA_VIEWER_CLEARCOAT_ABI_BYTES = 176;
const CLEARCOAT_VEC4_ANCHOR = '  emissiveUvRow1: vec4<f32>,\n}';

export class TerraViewerClearcoatPbrError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerClearcoatPbrError';
  }
}

export interface TerraViewerClearcoatPbrContext {
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly baseMaterialAbi: 'viewer-pbr-160' | 'viewer-normal-occlusion-224';
  readonly renderPath: 'direct' | 'cluster' | 'compact' | 'hiz';
  readonly lightingPath: 'single-punctual' | 'punctual' | 'ibl' | 'mixed';
  readonly punctualLightCount: number;
  readonly shadowPath: 'none' | 'directional' | 'csm';
  readonly deformed: boolean;
  readonly lodEnabled: boolean;
  readonly uv1Material: boolean;
  readonly hasUnlitMaterial: boolean;
}

export function assertTerraViewerClearcoatPbrContext(context: TerraViewerClearcoatPbrContext): void {
  if (context === null || typeof context !== 'object') {
    throw new TerraViewerClearcoatPbrError('clearcoat render context is required');
  }
  if (context.alphaMode !== 'OPAQUE') throw new TerraViewerClearcoatPbrError('clearcoat requires OPAQUE alpha mode');
  if (context.baseMaterialAbi !== 'viewer-pbr-160') throw new TerraViewerClearcoatPbrError('clearcoat requires the 160-byte base material ABI');
  if (context.hasUnlitMaterial) throw new TerraViewerClearcoatPbrError('clearcoat cannot be combined with unlit materials');
  if (context.uv1Material) throw new TerraViewerClearcoatPbrError('clearcoat variant does not support the UV1 material ABI');
  if (context.lodEnabled) throw new TerraViewerClearcoatPbrError('clearcoat LOD pipeline composition is unsupported');
  if (!Number.isSafeInteger(context.punctualLightCount) || context.punctualLightCount !== 1) {
    throw new TerraViewerClearcoatPbrError('clearcoat supports exactly one punctual light');
  }
  if (context.renderPath !== 'direct') throw new TerraViewerClearcoatPbrError('clearcoat requires the direct render path');
  if (context.lightingPath !== 'single-punctual') throw new TerraViewerClearcoatPbrError('clearcoat supports one punctual light without IBL');
  if (context.shadowPath !== 'none') throw new TerraViewerClearcoatPbrError('clearcoat shadow composition is unsupported');
  if (context.deformed !== false) throw new TerraViewerClearcoatPbrError('clearcoat deformation composition is unsupported');
}

export interface TerraViewerClearcoatPbrMaterial {
  readonly abi: typeof TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID;
  readonly byteLength: typeof TERRA_VIEWER_CLEARCOAT_ABI_BYTES;
  /** The first 40 floats are the existing 160-byte viewer material ABI; the final vec4 is clearcoat. */
  readonly values: Float32Array;
  readonly clearcoat: GltfClearcoatGpuMaterialInputs;
}

/**
 * The standalone path supports opaque metallic-roughness materials with one direct punctual light.
 * Clearcoat textures/normal maps, other material extensions, IBL and shadow composition are excluded.
 */
export function prepareTerraViewerClearcoatPbrMaterial(
  document: GltfClearcoatMaterialDocument,
  materialIndex: number,
  baseMaterial160: Float32Array,
): TerraViewerClearcoatPbrMaterial {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== TERRA_VIEWER_CLEARCOAT_BASE_ABI_BYTES / 4) {
    throw new TerraViewerClearcoatPbrError('base material must match the 160-byte viewer material ABI');
  }
  for (const value of baseMaterial160) {
    if (!Number.isFinite(value)) throw new TerraViewerClearcoatPbrError('base material ABI contains non-finite values');
  }
  const rawMaterials = Array.isArray(document.materials) ? document.materials : [];
  if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= rawMaterials.length) {
    throw new TerraViewerClearcoatPbrError('materialIndex must select an existing material');
  }
  const rawMaterial = rawMaterials[materialIndex] as Record<string, unknown>;
  if (rawMaterial.alphaMode !== undefined && rawMaterial.alphaMode !== 'OPAQUE') {
    throw new TerraViewerClearcoatPbrError('clearcoat standalone path supports OPAQUE materials only');
  }
  const extensions = rawMaterial.extensions;
  if (extensions !== undefined && (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions))) {
    throw new TerraViewerClearcoatPbrError('material.extensions must be an object');
  }
  const names = Object.keys((extensions ?? {}) as Record<string, unknown>);
  if (names.some((name) => name !== KHR_MATERIALS_CLEARCOAT)) {
    throw new TerraViewerClearcoatPbrError('clearcoat cannot be combined with other material extensions in this path');
  }
  const descriptors = resolveGltfClearcoatMaterialDescriptors(document);
  const descriptor = descriptors.materials[materialIndex];
  if (!descriptor) throw new TerraViewerClearcoatPbrError('clearcoat descriptor is missing');
  const textureCount = Array.isArray(document.textures) ? document.textures.length : 0;
  const clearcoat = prepareGltfClearcoatGpuMaterialInputs(descriptor, textureCount);
  if (clearcoat.textures.clearcoat || clearcoat.textures.roughness || clearcoat.textures.normal) {
    throw new TerraViewerClearcoatPbrError('clearcoat textures are not supported by the factor-only path');
  }

  const values = new Float32Array(TERRA_VIEWER_CLEARCOAT_ABI_BYTES / 4);
  values.set(baseMaterial160);
  values[40] = clearcoat.uniforms.clearcoatFactor;
  values[41] = clearcoat.uniforms.clearcoatRoughnessFactor;
  values[42] = 0;
  values[43] = 0;
  return Object.freeze({
    abi: TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID,
    byteLength: TERRA_VIEWER_CLEARCOAT_ABI_BYTES,
    values,
    clearcoat,
  });
}

/** Rejects accidental use of the 160B baseline or the separate 224B normal/occlusion layout. */
export function assertTerraViewerClearcoatPbrAbi(
  abi: string,
  byteLength: number,
): asserts abi is typeof TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID {
  if (abi !== TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID || byteLength !== TERRA_VIEWER_CLEARCOAT_ABI_BYTES) {
    throw new TerraViewerClearcoatPbrError(
      'clearcoat shader requires ' + TERRA_VIEWER_CLEARCOAT_PBR_ABI_ID + ' (' +
      TERRA_VIEWER_CLEARCOAT_ABI_BYTES + ' bytes)',
    );
  }
}

function removeOptionalBlock(source: string, marker: string): string {
  const start = source.indexOf(marker);
  if (start < 0 || source.indexOf(marker, start + marker.length) >= 0) {
    throw new TerraViewerClearcoatPbrError('production shader marker is missing or ambiguous: ' + marker.trim());
  }
  const open = source.indexOf('{', start);
  if (open < 0) throw new TerraViewerClearcoatPbrError('production shader block has no opening brace');
  let depth = 0;
  for (let index = open; index < source.length; index += 1) {
    if (source[index] === '{') depth += 1;
    if (source[index] === '}') {
      depth -= 1;
      if (depth === 0) {
        let end = index + 1;
        if (source[end] === '\n') end += 1;
        return source.slice(0, start) + source.slice(end);
      }
    }
  }
  throw new TerraViewerClearcoatPbrError('production shader block is unterminated');
}

/**
 * Builds a separate clearcoat WGSL variant from the production direct PBR shader.
 * The variant deliberately removes diffuse IBL and shadow composition so it cannot
 * imply support for clearcoat environment lighting or the viewer's other pipelines.
 */
export function composeTerraViewerClearcoatPbrShader(baseShader = terraViewerShader): string {
  const structEndCount = baseShader.split(CLEARCOAT_VEC4_ANCHOR).length - 1;
  const finalColorAnchor = '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';
  if (structEndCount !== 1 || baseShader.split(finalColorAnchor).length !== 2) {
    throw new TerraViewerClearcoatPbrError('production PBR shader ABI/final-color markers changed');
  }
  let shader = baseShader.replace(
    CLEARCOAT_VEC4_ANCHOR,
    '  emissiveUvRow1: vec4<f32>,\n  clearcoatFactors: vec4<f32>,\n}',
  );
  shader = removeOptionalBlock(shader, '  if (diffuseSh.controls.x > 0.5) {');
  const normalAnchor = '  let normalTexel = textureSample(normalTexture, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);';
  if (shader.split(normalAnchor).length !== 2) {
    throw new TerraViewerClearcoatPbrError('production PBR normal-map marker changed');
  }
  shader = shader.replace(normalAnchor, '  let clearcoatNormal = normal;\n' + normalAnchor);
  const clearcoat = `
  var clearcoatIncident = vec3<f32>(0.0);
  let coatRange = scene.lightPositionRange.w;
  if (coatRange > 0.0 && distanceToLight >= 0.0 && distanceToLight < coatRange) {
    let coatDistanceRatio = distanceToLight / coatRange;
    let coatRangeFadeBase = max(1.0 - coatDistanceRatio * coatDistanceRatio * coatDistanceRatio * coatDistanceRatio, 0.0);
    let coatRangeFade = coatRangeFadeBase * coatRangeFadeBase;
    let coatInverseSquare = 1.0 / max(distanceToLight * distanceToLight, 1.0e-4);
    clearcoatIncident = max(scene.lightRadiance.rgb, vec3<f32>(0.0)) * (coatRangeFade * coatInverseSquare);
  }
  let coatedRadiance = terraGltfClearcoatDirect(
    linearRadiance,
    emissiveLinear,
    clearcoatIncident,
    material.clearcoatFactors.x,
    1.0,
    material.clearcoatFactors.y,
    1.0,
    clearcoatNormal,
    normalizedView,
    toLight
  );
  let linearColor = clamp(coatedRadiance, vec3<f32>(0.0), vec3<f32>(65504.0));`;
  shader = shader.replace(finalColorAnchor, clearcoat);
  return composeTerraGltfClearcoatShader(shader);
}

export type { GltfClearcoatMaterialDescriptor };

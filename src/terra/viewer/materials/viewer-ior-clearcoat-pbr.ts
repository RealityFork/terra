import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDocument,
  type GltfClearcoatMaterialDescriptor,
} from '../../gltf/materials/gltf-clearcoat-materials.ts';
import { KHR_MATERIALS_IOR, resolveGltfIorMaterialDescriptors, type GltfIorMaterialDescriptor } from '../../gltf/materials/gltf-ior-materials.ts';
import { KHR_MATERIALS_EMISSIVE_STRENGTH, resolveGltfEmissiveStrengthDescriptors } from '../../gltf/materials/gltf-emissive-strength.ts';
import { composeTerraGltfClearcoatShader } from '../../gltf/materials/gltf-clearcoat.ts';
import {
  TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES,
  TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL,
} from '../../gltf/materials/gltf-clearcoat-texture-pbr.ts';
import {
  composeTerraViewerIorPbrShader,
  type TerraViewerIorPbrContext,
} from './viewer-ior-pbr.ts';

export const TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID = 'terra.viewer.pbr.ior-clearcoat.direct.v1' as const;
export const TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES = 192;
export const TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_ABI_BYTES = 176 + TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES;
export const TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS = {
  clearcoat: { texture: 11, sampler: 12 },
  roughness: { texture: 13, sampler: 14 },
  normal: { texture: 15, sampler: 16 },
} as const;
const IOR_STRUCT_END = '  iorF0: vec4<f32>,\n}';
const NORMAL_MAP_START = '  let normalTexel = textureSample(normalTexture, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);';
const FINAL_COLOR = '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';

export class TerraViewerIorClearcoatError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerIorClearcoatError';
  }
}

export interface TerraViewerIorClearcoatContext extends TerraViewerIorPbrContext {
  readonly baseMaterialAbi: 'viewer-pbr-160';
  readonly hasOtherMaterialExtension: boolean;
  readonly texturePath: 'none';
}

export interface TerraViewerIorClearcoatMaterial {
  readonly abi: typeof TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID;
  readonly byteLength: typeof TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES;
  /** 160-byte base prefix, IOR vec4 at float 40, clearcoat vec4 at float 44. */
  readonly values: Float32Array;
  readonly ior: GltfIorMaterialDescriptor;
  readonly clearcoat: GltfClearcoatMaterialDescriptor;
}

function replaceExactlyOnce(source: string, needle: string, replacement: string, label: string): string {
  if (source.split(needle).length !== 2) {
    throw new TerraViewerIorClearcoatError('production combined material shader ' + label + ' marker changed');
  }
  return source.replace(needle, replacement);
}

export function assertTerraViewerIorClearcoatContext(context: TerraViewerIorClearcoatContext): void {
  if (!context || typeof context !== 'object') throw new TerraViewerIorClearcoatError('render context is required');
  if (context.alphaMode !== 'OPAQUE') throw new TerraViewerIorClearcoatError('IOR+clearcoat supports OPAQUE materials only');
  if (context.baseMaterialAbi !== 'viewer-pbr-160') throw new TerraViewerIorClearcoatError('IOR+clearcoat requires the 160-byte base material ABI');
  if (context.hasOtherMaterialExtension) throw new TerraViewerIorClearcoatError('IOR+clearcoat rejects other material extensions');
  if (context.renderPath !== 'direct') throw new TerraViewerIorClearcoatError('IOR+clearcoat requires direct rendering');
  if (context.lightingPath !== 'single-punctual' || context.punctualLightCount !== 1) {
    throw new TerraViewerIorClearcoatError('IOR+clearcoat supports exactly one punctual light and no IBL');
  }
  if (context.shadowPath !== 'none') throw new TerraViewerIorClearcoatError('IOR+clearcoat shadow composition is unsupported');
  if (context.deformed) throw new TerraViewerIorClearcoatError('IOR+clearcoat deformation composition is unsupported');
  if (context.texturePath !== 'none') throw new TerraViewerIorClearcoatError('IOR+clearcoat texture composition is unsupported');
}

/** Prepare the factor-only 192-byte ABI. Clearcoat maps and all other extensions fail closed. */
export function prepareTerraViewerIorClearcoatMaterial(
  document: GltfClearcoatMaterialDocument,
  materialIndex: number,
  baseMaterial160: Float32Array,
): TerraViewerIorClearcoatMaterial {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== 40) {
    throw new TerraViewerIorClearcoatError('base material must match the 160-byte viewer material ABI');
  }
  if (!baseMaterial160.every(Number.isFinite)) throw new TerraViewerIorClearcoatError('base material ABI contains non-finite values');
  const materials = Array.isArray(document.materials) ? document.materials : [];
  if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= materials.length) {
    throw new TerraViewerIorClearcoatError('materialIndex must select an existing material');
  }
  const material = materials[materialIndex] as Record<string, unknown>;
  if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
    throw new TerraViewerIorClearcoatError('factor-only IOR+clearcoat path supports OPAQUE materials only');
  }
  const extensions = material.extensions;
  if (extensions !== undefined && (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions))) {
    throw new TerraViewerIorClearcoatError('material.extensions must be an object');
  }
  const extensionNames = Object.keys((extensions ?? {}) as Record<string, unknown>);
  const supported = new Set<string>([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT, KHR_MATERIALS_EMISSIVE_STRENGTH]);
  const unsupported = extensionNames.filter((name) => !supported.has(name));
  if (unsupported.length) throw new TerraViewerIorClearcoatError('unsupported material extensions: ' + unsupported.join(', '));

  const extensionView = (keepNames: ReadonlySet<string>) => {
    const view: Record<string, unknown> = { ...document };
    view.materials = materials.map((entry) => {
      const source = entry as Record<string, unknown>;
      const rawExtensions = source.extensions;
      if (rawExtensions === undefined) return source;
      if (rawExtensions === null || typeof rawExtensions !== 'object' || Array.isArray(rawExtensions)) return source;
      const filtered = Object.fromEntries(
        Object.entries(rawExtensions as Record<string, unknown>).filter(([name]) => keepNames.has(name)),
      );
      if (Object.keys(filtered).length === 0) {
        const materialCopy = { ...source };
        delete materialCopy.extensions;
        return materialCopy;
      }
      return { ...source, extensions: filtered };
    });
    for (const key of ['extensionsUsed', 'extensionsRequired'] as const) {
      const value = document[key];
      if (Array.isArray(value)) {
        const filtered = value.filter((name) => typeof name === 'string' && keepNames.has(name));
        if (filtered.length > 0) view[key] = filtered;
        else delete view[key];
      }
    }
    return view;
  };
  if (extensionNames.includes(KHR_MATERIALS_EMISSIVE_STRENGTH)) {
    const emissiveView = extensionView(new Set([KHR_MATERIALS_EMISSIVE_STRENGTH]));
    resolveGltfEmissiveStrengthDescriptors(emissiveView);
  }
  const descriptorDocument = extensionView(new Set([KHR_MATERIALS_IOR, KHR_MATERIALS_CLEARCOAT]));
  const ior = resolveGltfIorMaterialDescriptors(descriptorDocument).materials[materialIndex];
  const clearcoat = resolveGltfClearcoatMaterialDescriptors(descriptorDocument).materials[materialIndex];
  if (!ior || !clearcoat) throw new TerraViewerIorClearcoatError('combined material descriptors are missing');
  if (clearcoat.clearcoatTexture || clearcoat.clearcoatRoughnessTexture || clearcoat.clearcoatNormalTexture) {
    throw new TerraViewerIorClearcoatError('clearcoat textures are unsupported by the factor-only combined shader');
  }

  const values = new Float32Array(TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES / 4);
  values.set(baseMaterial160, 0);
  values[40] = ior.dielectricF0;
  values[41] = ior.specularGlossinessCompatibility ? 1 : 0;
  values[42] = 0;
  values[43] = 0;
  values[44] = Math.fround(clearcoat.clearcoatFactor);
  values[45] = Math.fround(clearcoat.clearcoatRoughnessFactor);
  values[46] = 0;
  values[47] = 0;
  return Object.freeze({
    abi: TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID,
    byteLength: TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES,
    values,
    ior,
    clearcoat,
  });
}

/**
 * Composes the production Terra direct metallic-roughness shader with distinct
 * IOR base Fresnel and clearcoat's independent dielectric F0=0.04 layer.
 * The clearcoat layer attenuates base direct radiance and emission using its
 * own Schlick Fresnel before adding its GGX direct lobe.
 */
export function composeTerraViewerIorClearcoatShader(): string {
  let shader = composeTerraViewerIorPbrShader();
  shader = replaceExactlyOnce(
    shader,
    IOR_STRUCT_END,
    '  iorF0: vec4<f32>,\n  clearcoatFactors: vec4<f32>,\n}',
    '192-byte material ABI',
  );
  shader = replaceExactlyOnce(
    shader,
    NORMAL_MAP_START,
    '  let clearcoatNormal = normal;\n' + NORMAL_MAP_START,
    'independent clearcoat normal',
  );
  shader = replaceExactlyOnce(
    shader,
    FINAL_COLOR,
    `  let clearcoatDistanceRatio = distanceToLight / scene.lightPositionRange.w;
  let clearcoatFadeBase = max(1.0 - clearcoatDistanceRatio * clearcoatDistanceRatio *
    clearcoatDistanceRatio * clearcoatDistanceRatio, 0.0);
  let clearcoatAttenuation = clearcoatFadeBase * clearcoatFadeBase /
    max(distanceToLight * distanceToLight, 1.0e-4);
  let clearcoatIncident = max(scene.lightRadiance.rgb, vec3<f32>(0.0)) * clearcoatAttenuation;
  let layeredRadiance = terraGltfClearcoatDirect(
    linearRadiance,
    emissiveLinear,
    clearcoatIncident,
    material.clearcoatFactors.x,
    1.0,
    material.clearcoatFactors.y,
    1.0,
    clearcoatNormal,
    normalizedView,
    toLight,
  );
  let linearColor = clamp(layeredRadiance, vec3<f32>(0.0), vec3<f32>(65504.0));`,
    'clearcoat energy layering',
  );
  return composeTerraGltfClearcoatShader(shader);
}

export const TERRA_VIEWER_TEXTURED_CLEARCOAT_FIELDS = `  clearcoatFactors: vec4<f32>,
  clearcoatUvRow0: vec4<f32>,
  clearcoatUvRow1: vec4<f32>,
  clearcoatRoughnessUvRow0: vec4<f32>,
  clearcoatRoughnessUvRow1: vec4<f32>,
  clearcoatNormalUvRow0: vec4<f32>,
  clearcoatNormalUvRow1: vec4<f32>,`;

type ClearcoatBindingPair = { readonly texture: number; readonly sampler: number };

export function terraViewerTexturedClearcoatBindingsWgsl(bindings: {
  readonly clearcoat: ClearcoatBindingPair;
  readonly roughness: ClearcoatBindingPair;
  readonly normal: ClearcoatBindingPair;
}): string {
  return `@group(1) @binding(${bindings.clearcoat.texture}) var clearcoatTexture: texture_2d<f32>;
@group(1) @binding(${bindings.clearcoat.sampler}) var clearcoatSampler: sampler;
@group(1) @binding(${bindings.roughness.texture}) var clearcoatRoughnessTexture: texture_2d<f32>;
@group(1) @binding(${bindings.roughness.sampler}) var clearcoatRoughnessSampler: sampler;
@group(1) @binding(${bindings.normal.texture}) var clearcoatNormalTexture: texture_2d<f32>;
@group(1) @binding(${bindings.normal.sampler}) var clearcoatNormalSampler: sampler;`;
}

export const TERRA_VIEWER_TEXTURED_CLEARCOAT_SAMPLES = `
  let coatMapFlags = u32(material.clearcoatFactors.w);
  let coatUv = terraGltfClearcoatTextureUv(input.uv, material.clearcoatUvRow0, material.clearcoatUvRow1);
  let coatRoughnessUv = terraGltfClearcoatTextureUv(input.uv,
    material.clearcoatRoughnessUvRow0, material.clearcoatRoughnessUvRow1);
  let coatNormalUv = terraGltfClearcoatTextureUv(input.uv,
    material.clearcoatNormalUvRow0, material.clearcoatNormalUvRow1);
  let coatFactorR = textureSample(clearcoatTexture, clearcoatSampler, coatUv).r;
  let coatRoughnessG = textureSample(clearcoatRoughnessTexture, clearcoatRoughnessSampler, coatRoughnessUv).g;
  let coatNormalRgb = textureSample(clearcoatNormalTexture, clearcoatNormalSampler, coatNormalUv).rgb;
  let clearcoatTextureSamples = vec2<f32>(
    select(1.0, coatFactorR, (coatMapFlags & 1u) != 0u),
    select(1.0, coatRoughnessG, (coatMapFlags & 2u) != 0u),
  );
  // Recover the untransformed UV frame when the primitive omits TANGENT.
  let positionDx = dpdx(input.worldPosition);
  let positionDy = dpdy(input.worldPosition);
  let uvDx = dpdx(input.uv);
  let uvDy = dpdy(input.uv);
  let uvOrientation = sign(uvDx.x * uvDy.y - uvDx.y * uvDy.x);
  let derivativeTangent = uvOrientation * (positionDx * uvDy.y - positionDy * uvDx.y);
  let derivativeBitangent = uvOrientation * (positionDy * uvDx.x - positionDx * uvDy.x);
  let hasTangent = abs(input.tangentSign) > 0.5 && dot(projectedTangent, projectedTangent) > 1.0e-20;
  let coatTangent = select(derivativeTangent, tangent, hasTangent);
  let coatBitangent = select(derivativeBitangent, bitangent, hasTangent);
  var clearcoatNormal = clearcoatGeometricNormal;
  if ((coatMapFlags & 4u) != 0u) {
    let normalScale = material.clearcoatFactors.z;
    let texel = vec3<f32>(select(coatNormalRgb.xy, vec2<f32>(1.0) - coatNormalRgb.xy, normalScale < 0.0), coatNormalRgb.z);
    let mapped = terraGltfClearcoatNormalFromTexture(
      texel, abs(normalScale), coatTangent, coatBitangent, clearcoatGeometricNormal,
      material.clearcoatNormalUvRow0, material.clearcoatNormalUvRow1);
    clearcoatNormal = select(clearcoatGeometricNormal, mapped, dot(mapped, mapped) >= 0.5);
  }`;

/** Extends the factor-only shader with the 112-byte textured clearcoat tail after IOR. */
export function composeTerraViewerTexturedIorClearcoatShader(): string {
  let shader = composeTerraViewerIorClearcoatShader();
  shader = replaceExactlyOnce(
    shader,
    '  clearcoatFactors: vec4<f32>,\n}',
    TERRA_VIEWER_TEXTURED_CLEARCOAT_FIELDS + '\n}',
    '288-byte material ABI',
  );
  const modelBinding = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
  shader = replaceExactlyOnce(
    shader,
    modelBinding,
    terraViewerTexturedClearcoatBindingsWgsl(TERRA_VIEWER_TEXTURED_IOR_CLEARCOAT_BINDINGS) + '\n' + modelBinding,
    'clearcoat texture bindings',
  );
  shader = replaceExactlyOnce(
    shader,
    '  let clearcoatNormal = normal;',
    '  let clearcoatGeometricNormal = normal;',
    'clearcoat geometric normal',
  );
  const bitangent = '  let bitangent = input.tangentSign * cross(normal, tangent);';
  shader = replaceExactlyOnce(
    shader,
    bitangent,
    bitangent + TERRA_VIEWER_TEXTURED_CLEARCOAT_SAMPLES,
    'clearcoat texture evaluation',
  );
  shader = replaceExactlyOnce(
    shader,
    '    material.clearcoatFactors.x,\n    1.0,\n    material.clearcoatFactors.y,\n    1.0,',
    '    material.clearcoatFactors.x,\n    clearcoatTextureSamples.x,\n    material.clearcoatFactors.y,\n    clearcoatTextureSamples.y,',
    'clearcoat texture layering',
  );
  return TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL + '\n' + shader;
}

export function assertTerraViewerIorClearcoatAbi(
  abi: string,
  byteLength: number,
): asserts abi is typeof TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID {
  if (abi !== TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID || byteLength !== TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES) {
    throw new TerraViewerIorClearcoatError(
      'combined material requires ' + TERRA_VIEWER_IOR_CLEARCOAT_ABI_ID + ' (' + TERRA_VIEWER_IOR_CLEARCOAT_ABI_BYTES + ' bytes)',
    );
  }
}

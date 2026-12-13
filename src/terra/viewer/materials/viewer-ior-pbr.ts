import {
  KHR_MATERIALS_IOR,
  resolveGltfIorMaterialDescriptors,
  type GltfIorMaterialDocument,
  type GltfIorMaterialDescriptor,
} from '../../gltf/materials/gltf-ior-materials.ts';
import { terraViewerShader } from './viewer-shader.ts';

export const TERRA_VIEWER_IOR_PBR_ABI_ID = 'terra.viewer.pbr.ior.direct.v1' as const;
export const TERRA_VIEWER_IOR_BASE_ABI_BYTES = 160;
export const TERRA_VIEWER_IOR_ABI_BYTES = 176;
const MATERIAL_STRUCT_ANCHOR = '  emissiveUvRow1: vec4<f32>,\n}';
const PBR_F0_ANCHOR = '  let f0 = mix(vec3<f32>(0.04), albedo, metalness);';
const DIRECT_SIGNATURE_ANCHOR = '  roughness: f32,\n  normal: vec3<f32>,';
const DIRECT_CALL_ANCHOR = '    roughness,\n    normal,';

export class TerraViewerIorPbrError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraViewerIorPbrError';
  }
}

export interface TerraViewerIorPbrContext {
  readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly renderPath: 'direct' | 'cluster' | 'compact' | 'hiz';
  readonly lightingPath: 'single-punctual' | 'punctual' | 'ibl' | 'mixed';
  readonly punctualLightCount: number;
  readonly shadowPath: 'none' | 'directional' | 'csm';
  readonly deformed: boolean;
  readonly baseMaterialAbi: 'viewer-pbr-160' | 'viewer-normal-occlusion-224';
  readonly hasOtherMaterialExtension: boolean;
}

export function assertTerraViewerIorPbrContext(context: TerraViewerIorPbrContext): void {
  if (context === null || typeof context !== 'object') throw new TerraViewerIorPbrError('IOR render context is required');
  if (context.alphaMode !== 'OPAQUE') throw new TerraViewerIorPbrError('IOR path supports OPAQUE alpha mode only');
  if (context.baseMaterialAbi !== 'viewer-pbr-160') throw new TerraViewerIorPbrError('IOR path requires the 160-byte base material ABI');
  if (context.hasOtherMaterialExtension) throw new TerraViewerIorPbrError('IOR cannot be combined with other material extensions in this path');
  if (context.renderPath !== 'direct') throw new TerraViewerIorPbrError('IOR path requires direct rendering');
  if (context.lightingPath !== 'single-punctual' || context.punctualLightCount !== 1) {
    throw new TerraViewerIorPbrError('IOR path supports exactly one punctual light and no IBL');
  }
  if (context.shadowPath !== 'none') throw new TerraViewerIorPbrError('IOR shadow composition is unsupported');
  if (context.deformed) throw new TerraViewerIorPbrError('IOR deformation composition is unsupported');
}

export interface TerraViewerIorPbrMaterial {
  readonly abi: typeof TERRA_VIEWER_IOR_PBR_ABI_ID;
  readonly byteLength: typeof TERRA_VIEWER_IOR_ABI_BYTES;
  /** Existing viewer 160-byte material prefix plus a vec4: x=dielectric F0, y=IOR=0 compatibility flag, zw=0. */
  readonly values: Float32Array;
  readonly ior: GltfIorMaterialDescriptor;
}

export function prepareTerraViewerIorPbrMaterial(
  document: GltfIorMaterialDocument,
  materialIndex: number,
  baseMaterial160: Float32Array,
): TerraViewerIorPbrMaterial {
  if (!(baseMaterial160 instanceof Float32Array) || baseMaterial160.length !== 40) {
    throw new TerraViewerIorPbrError('base material must match the 160-byte viewer material ABI');
  }
  for (const value of baseMaterial160) {
    if (!Number.isFinite(value)) throw new TerraViewerIorPbrError('base material ABI contains non-finite values');
  }
  const materials = Array.isArray(document.materials) ? document.materials : [];
  if (!Number.isSafeInteger(materialIndex) || materialIndex < 0 || materialIndex >= materials.length) {
    throw new TerraViewerIorPbrError('materialIndex must select an existing material');
  }
  const material = materials[materialIndex] as Record<string, unknown>;
  if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
    throw new TerraViewerIorPbrError('IOR direct subset supports OPAQUE materials only');
  }
  const extensions = material.extensions;
  if (extensions !== undefined && (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions))) {
    throw new TerraViewerIorPbrError('material.extensions must be an object');
  }
  const unsupported = Object.keys((extensions ?? {}) as Record<string, unknown>)
    .filter((name) => name !== KHR_MATERIALS_IOR);
  if (unsupported.length > 0) {
    throw new TerraViewerIorPbrError('IOR direct subset rejects other material extensions: ' + unsupported.join(', '));
  }
  const descriptors = resolveGltfIorMaterialDescriptors(document);
  const ior = descriptors.materials[materialIndex];
  if (!ior) throw new TerraViewerIorPbrError('IOR descriptor is missing');
  const values = new Float32Array(TERRA_VIEWER_IOR_ABI_BYTES / 4);
  values.set(baseMaterial160);
  values[40] = ior.dielectricF0;
  values[41] = ior.specularGlossinessCompatibility ? 1 : 0;
  values[42] = 0;
  values[43] = 0;
  return Object.freeze({
    abi: TERRA_VIEWER_IOR_PBR_ABI_ID,
    byteLength: TERRA_VIEWER_IOR_ABI_BYTES,
    values,
    ior,
  });
}

export function assertTerraViewerIorPbrAbi(abi: string, byteLength: number): asserts abi is typeof TERRA_VIEWER_IOR_PBR_ABI_ID {
  if (abi !== TERRA_VIEWER_IOR_PBR_ABI_ID || byteLength !== TERRA_VIEWER_IOR_ABI_BYTES) {
    throw new TerraViewerIorPbrError(
      'IOR shader requires ' + TERRA_VIEWER_IOR_PBR_ABI_ID + ' (' + TERRA_VIEWER_IOR_ABI_BYTES + ' bytes)',
    );
  }
}

function removeSingleBlock(source: string, marker: string): string {
  const start = source.indexOf(marker);
  if (start < 0 || source.indexOf(marker, start + marker.length) >= 0) {
    throw new TerraViewerIorPbrError('production IOR shader marker is missing or ambiguous: ' + marker.trim());
  }
  const open = source.indexOf('{', start);
  if (open < 0) throw new TerraViewerIorPbrError('production IOR block has no opening brace');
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
  throw new TerraViewerIorPbrError('production IOR block is unterminated');
}

function replaceExactlyOnce(source: string, needle: string, replacement: string, label: string): string {
  if (source.split(needle).length !== 2) throw new TerraViewerIorPbrError('production PBR ' + label + ' marker changed');
  return source.replace(needle, replacement);
}

/**
 * Production direct PBR variant with a per-material dielectric F0 input. The
 * metallic Fresnel interpolation remains mix(iorF0, baseColor, metallic).
 * Diffuse IBL and shadow variants are intentionally absent in this subset.
 */
export function composeTerraViewerIorPbrShader(baseShader = terraViewerShader): string {
  let shader = replaceExactlyOnce(
    baseShader,
    MATERIAL_STRUCT_ANCHOR,
    '  emissiveUvRow1: vec4<f32>,\n  iorF0: vec4<f32>,\n}',
    'material ABI',
  );
  shader = replaceExactlyOnce(
    shader,
    DIRECT_SIGNATURE_ANCHOR,
    '  roughness: f32,\n  dielectricF0: f32,\n  normal: vec3<f32>,',
    'direct-light signature',
  );
  shader = replaceExactlyOnce(
    shader,
    PBR_F0_ANCHOR,
    '  let f0 = mix(vec3<f32>(dielectricF0), albedo, metalness);',
    'dielectric Fresnel',
  );
  shader = replaceExactlyOnce(
    shader,
    DIRECT_CALL_ANCHOR,
    '    roughness,\n    material.iorF0.x,\n    normal,',
    'direct-light call',
  );
  shader = removeSingleBlock(shader, '  if (diffuseSh.controls.x > 0.5) {');
  return shader;
}

export type { GltfIorMaterialDescriptor };

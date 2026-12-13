import {
  KHR_TEXTURE_TRANSFORM,
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from '../../gltf/materials/gltf-texture-transform.ts';
import { prepareGltfTextureTransformBinding } from '../../gltf/materials/gltf-texture-transform-binding.ts';
import { assertViewerTextureInfoUsesTexCoord0 } from './viewer-texture-coordinate-gate.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';

/** New append-only material ABI: two vec4 rows for MR plus two for emissive. */
export const TERRA_VIEWER_PBR_TEXTURE_UV_UNIFORM_BYTES = 64;

/** WGSL row application shared by the browser probe and the future viewer shader. */
export const TERRA_VIEWER_PBR_TEXTURE_UV_WGSL = [
  'fn terraViewerTransformTextureUvRows(uv: vec2<f32>, row0: vec4<f32>, row1: vec4<f32>) -> vec2<f32> {',
  '  let uvh = vec3<f32>(uv, 1.0);',
  '  return vec2<f32>(dot(row0.xyz, uvh), dot(row1.xyz, uvh));',
  '}',
].join('\n');

export interface ViewerPbrTextureUvTransforms {
  readonly metallicRoughness?: GltfTextureTransformGpuInputs;
  readonly emissive?: GltfTextureTransformGpuInputs;
}

export class ViewerPbrTextureUvError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerPbrTextureUvError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ViewerPbrTextureUvError(label + ' must be an object');
  }
  return value as JsonObject;
}

function objectOrUndefined(value: unknown): JsonObject | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : undefined;
}

function textureTransformPresent(value: unknown): boolean {
  const extensions = objectOrUndefined(objectOrUndefined(value)?.extensions);
  return extensions?.[KHR_TEXTURE_TRANSFORM] !== undefined;
}

function packRows(transform: GltfTextureTransformGpuInputs | undefined, label: string): Float32Array {
  const offset = transform?.offset ?? [0, 0];
  const scale = transform?.scale ?? [1, 1];
  const rotation = transform?.rotation ?? 0;
  const texCoord = transform?.texCoord ?? 0;
  if (texCoord !== 0) throw new ViewerPbrTextureUvError(label + ' transform supports TEXCOORD_0 only');
  if (![offset[0], offset[1], scale[0], scale[1], rotation].every(Number.isFinite)) {
    throw new ViewerPbrTextureUvError(label + ' transform values must be finite');
  }
  const cosine = Math.cos(rotation);
  const sine = Math.sin(rotation);
  const values = new Float32Array([
    cosine * scale[0], -sine * scale[1], offset[0], 0,
    sine * scale[0], cosine * scale[1], offset[1], 0,
  ]);
  for (let i = 0; i < values.length; i += 1) {
    if (values[i] === 0) values[i] = 0;
  }
  for (let i = 0; i < values.length; i += 1) {
    if (!Number.isFinite(values[i]!)) {
      throw new ViewerPbrTextureUvError(label + ' transform must fit finite Float32 uniform rows');
    }
  }
  return values;
}

/**
 * Appends two independent row transforms in this order: metallicRoughness,
 * emissive. Missing entries produce identity rows. Existing baseColor rows
 * remain the caller's separate ABI field.
 */
export function packViewerPbrTextureUvTransforms(
  transforms: ViewerPbrTextureUvTransforms = {},
): Float32Array {
  const metallicRoughness = packRows(transforms.metallicRoughness, 'metallicRoughnessTexture');
  const emissive = packRows(transforms.emissive, 'emissiveTexture');
  const packed = new Float32Array(16);
  packed.set(metallicRoughness, 0);
  packed.set(emissive, 8);
  return packed;
}

/**
 * Validate independent TEXCOORD_0 transforms for the two supported slots.
 * Normal/occlusion transforms and UV1 remain rejected by default; opt-in
 * delegation requires the matching 224-byte validator. BaseColor is handled by the
 * separate viewer base-color transform adapter. This prepares CPU uniform
 * inputs only and does not bind or upload textures.
 */
export function prepareViewerPbrTextureUvTransforms(
  documentValue: GltfTextureTransformDocument,
  primitives: readonly StaticPrimitive[],
  options: {
    readonly enabled: boolean;
    readonly usedMeshIndices?: ReadonlySet<number>;
    readonly allowNormalOcclusionTransforms?: boolean;
    /** Caller must validate normal/occlusion UVs through the dedicated 224-byte path. */
    readonly allowNormalOcclusionUv1?: boolean;
    /** Caller validates base-color UV1 through its dedicated adapter. */
    readonly allowBaseColorUv1?: boolean;
  },
): ReadonlyMap<number, ViewerPbrTextureUvTransforms> {
  const document = object(documentValue, 'glTF document');
  const rawMaterials = document.materials;
  if (rawMaterials !== undefined && !Array.isArray(rawMaterials)) {
    throw new ViewerPbrTextureUvError('glTF materials must be an array');
  }
  const materials = (rawMaterials ?? []) as unknown[];
  const result = new Map<number, ViewerPbrTextureUvTransforms>();

  for (let materialIndex = 0; materialIndex < materials.length; materialIndex += 1) {
    const usedPrimitives = primitives.filter((primitive) =>
      primitive.materialIndex === materialIndex &&
      (options.usedMeshIndices === undefined || options.usedMeshIndices.has(primitive.meshIndex)));
    if (usedPrimitives.length === 0) continue;
    const material = object(materials[materialIndex], 'materials[' + materialIndex + ']');
    const pbr = objectOrUndefined(material.pbrMetallicRoughness);
    const unsupportedSlots: readonly [string, unknown][] = [
      ['normalTexture', material.normalTexture],
      ['occlusionTexture', material.occlusionTexture],
    ];
    for (const [slot, info] of unsupportedSlots) {
      if (textureTransformPresent(info) && options.allowNormalOcclusionTransforms !== true) {
        throw new ViewerPbrTextureUvError('materials[' + materialIndex + '].' + slot +
          ' KHR_texture_transform is unsupported by this subset');
      }
    }
    const allTextureSlots: readonly [string, unknown][] = [
      ['pbrMetallicRoughness.baseColorTexture', pbr?.baseColorTexture],
      ['pbrMetallicRoughness.metallicRoughnessTexture', pbr?.metallicRoughnessTexture],
      ['emissiveTexture', material.emissiveTexture],
      ['normalTexture', material.normalTexture],
      ['occlusionTexture', material.occlusionTexture],
    ];
    for (const [slot, info] of allTextureSlots) {
      if (options.allowBaseColorUv1 && slot === 'pbrMetallicRoughness.baseColorTexture') continue;
      if (options.allowNormalOcclusionUv1 && (slot === 'normalTexture' || slot === 'occlusionTexture')) continue;
      assertViewerTextureInfoUsesTexCoord0(documentValue, info,
        'materials[' + materialIndex + '].' + slot);
    }

    const supportedSlots = [
      ['metallicRoughness', 'pbrMetallicRoughness.metallicRoughnessTexture', pbr?.metallicRoughnessTexture],
      ['emissive', 'emissiveTexture', material.emissiveTexture],
    ] as const;
    const prepared: { metallicRoughness?: GltfTextureTransformGpuInputs; emissive?: GltfTextureTransformGpuInputs } = {};
    let found = false;
    for (const [slot, path, info] of supportedSlots) {
      if (!textureTransformPresent(info)) continue;
      found = true;
      const label = 'materials[' + materialIndex + '].' + path;
      if (!options.enabled) {
        throw new ViewerPbrTextureUvError(label + ' KHR_texture_transform requires the explicit viewer option');
      }
      let descriptor;
      try {
        descriptor = resolveGltfTextureTransform(document, info);
      } catch (error) {
        throw new ViewerPbrTextureUvError(error instanceof Error ? error.message : String(error));
      }
      if (descriptor.texCoord !== 0) {
        throw new ViewerPbrTextureUvError(label + ' resolves to TEXCOORD_' + descriptor.texCoord +
          '; only TEXCOORD_0 is supported');
      }
      for (const primitive of usedPrimitives) {
        try {
          const binding = prepareGltfTextureTransformBinding(document, info, primitive);
          if (!binding || binding.texCoord !== 0) {
            throw new ViewerPbrTextureUvError(label + ' must bind TEXCOORD_0');
          }
        } catch (error) {
          throw new ViewerPbrTextureUvError(error instanceof Error ? error.message : String(error));
        }
      }
      try {
        prepared[slot] = prepareGltfTextureTransformGpuInputs(descriptor);
      } catch (error) {
        throw new ViewerPbrTextureUvError(error instanceof Error ? error.message : String(error));
      }
    }
    if (found) result.set(materialIndex, Object.freeze(prepared));
  }
  return result;
}

/**
 * Opt-in, standalone texture/UV adapter for KHR_materials_clearcoat.
 *
 * Supports the three clearcoat data slots (R, G, RGB) as linear textures with
 * independent KHR_texture_transform matrices on TEXCOORD_0. It does not upload
 * textures or imply support in any renderer. The core clearcoat parser remains
 * fail-closed by default.
 */
import {
  KHR_MATERIALS_CLEARCOAT,
  resolveGltfClearcoatMaterialDescriptors,
  type GltfClearcoatMaterialDescriptor,
  type GltfClearcoatNormalTextureDescriptor,
  type GltfClearcoatTextureDescriptor,
} from './gltf-clearcoat-materials.ts';
import {
  KHR_TEXTURE_TRANSFORM,
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from './gltf-texture-transform.ts';

export const TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES = 112;
export const TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_FLOATS = 28;
export const TERRA_GLTF_CLEARCOAT_TEXTURE_WGSL = `
fn terraGltfClearcoatTextureUv(uv: vec2<f32>, row0: vec4<f32>, row1: vec4<f32>) -> vec2<f32> {
  let uvh = vec3<f32>(uv, 1.0);
  return vec2<f32>(dot(row0.xyz, uvh), dot(row1.xyz, uvh));
}

fn terraGltfClearcoatNormalizeOrZero(value: vec3<f32>) -> vec3<f32> {
  if (!all(value == value) || any(abs(value) > vec3<f32>(3.0e38))) { return vec3<f32>(0.0); }
  let magnitude = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (magnitude < 1.0e-20 || magnitude > 1.0e20) { return vec3<f32>(0.0); }
  let scaled = value / magnitude;
  let lengthValue = sqrt(dot(scaled, scaled));
  if (lengthValue < 1.0e-20 || lengthValue > 1.0e20) { return vec3<f32>(0.0); }
  return scaled / lengthValue;
}

// row0/row1 are the linear 2x2 part of KHR_texture_transform. The sampled
// normal is decoded/scaled in linear space and mapped through the transformed
// tangent basis. tangentInput/bitangentInput are the untransformed TEXCOORD_0
// basis; bitangentInput must already include glTF tangent handedness
// cross(N,T.xyz)*T.w. Singular transforms return zero so callers can fail closed.
fn terraGltfClearcoatNormalFromTexture(
  texel: vec3<f32>,
  normalScale: f32,
  tangentInput: vec3<f32>,
  bitangentInput: vec3<f32>,
  geometricNormalInput: vec3<f32>,
  row0: vec4<f32>,
  row1: vec4<f32>
) -> vec3<f32> {
  let n = terraGltfClearcoatNormalizeOrZero(geometricNormalInput);
  if (dot(n, n) < 0.5 || normalScale < 0.0 || normalScale > 65504.0 ||
      normalScale != normalScale || abs(normalScale) > 65504.0 ||
      any(texel < vec3<f32>(0.0)) || any(texel > vec3<f32>(1.0)) ||
      !all(texel == texel)) { return vec3<f32>(0.0); }
  let a = row0.x;
  let b = row0.y;
  let c = row1.x;
  let d = row1.y;
  let determinant = a * d - b * c;
  if (determinant != determinant || abs(determinant) < 1.0e-12 || abs(determinant) > 1.0e20) {
    return vec3<f32>(0.0);
  }
  let inv00 = d / determinant;
  let inv01 = -b / determinant;
  let inv10 = -c / determinant;
  let inv11 = a / determinant;

  let t = terraGltfClearcoatNormalizeOrZero(tangentInput - n * dot(n, tangentInput));
  if (dot(t, t) < 0.5) { return vec3<f32>(0.0); }
  let b0 = bitangentInput - n * dot(n, bitangentInput);
  let baseB = terraGltfClearcoatNormalizeOrZero(b0 - t * dot(t, b0));
  if (dot(baseB, baseB) < 0.5) { return vec3<f32>(0.0); }

  let uvTangent = terraGltfClearcoatNormalizeOrZero(t * inv00 + baseB * inv10);
  let uvBitangentRaw = t * inv01 + baseB * inv11;
  let uvBitangent = terraGltfClearcoatNormalizeOrZero(
    uvBitangentRaw - uvTangent * dot(uvTangent, uvBitangentRaw)
  );
  if (dot(uvTangent, uvTangent) < 0.5 || dot(uvBitangent, uvBitangent) < 0.5) {
    return vec3<f32>(0.0);
  }

  let sampled = vec3<f32>((texel.r * 2.0 - 1.0) * normalScale,
                          (texel.g * 2.0 - 1.0) * normalScale,
                           texel.b * 2.0 - 1.0);
  let mapNormal = terraGltfClearcoatNormalizeOrZero(sampled);
  if (dot(mapNormal, mapNormal) < 0.5) { return vec3<f32>(0.0); }
  return terraGltfClearcoatNormalizeOrZero(
    uvTangent * mapNormal.x + uvBitangent * mapNormal.y + n * mapNormal.z
  );
}
`;

export class GltfClearcoatTextureError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfClearcoatTextureError';
  }
}

type JsonObject = Record<string, unknown>;
type SlotName = 'clearcoat' | 'roughness' | 'normal';

export interface GltfClearcoatTextureTransformInput extends GltfTextureTransformGpuInputs {}

export interface GltfClearcoatTextureSlotInput {
  readonly textureIndex: number;
  readonly texCoord: 0;
  readonly colorSpace: 'linear';
  readonly channel: 'r' | 'g' | 'rgb';
  readonly transform: GltfClearcoatTextureTransformInput;
}

export interface GltfClearcoatTextureMaterialInput {
  readonly sourceIndex: number | null;
  readonly clearcoatFactor: number;
  readonly clearcoatRoughnessFactor: number;
  readonly clearcoatNormalScale: number;
  readonly textures: Readonly<{
    clearcoat: GltfClearcoatTextureSlotInput | null;
    roughness: GltfClearcoatTextureSlotInput | null;
    normal: GltfClearcoatTextureSlotInput | null;
  }>;
  readonly abiBytes: 112;
}

export interface GltfClearcoatTexturePreparation {
  readonly materials: readonly GltfClearcoatTextureMaterialInput[];
  readonly textureReferenceCount: number;
}

function asObject(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfClearcoatTextureError(label + ' must be an object');
  }
  return value as JsonObject;
}

function asArray(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfClearcoatTextureError(label + ' must be an array');
  return value;
}

function f32(value: number, label: string, bound = 65504): number {
  if (!Number.isFinite(value) || Math.abs(value) > bound) {
    throw new GltfClearcoatTextureError(label + ' must fit the finite bounded Float32 upload range');
  }
  const rounded = Math.fround(value);
  if (!Number.isFinite(rounded) || Math.abs(rounded) > bound) {
    throw new GltfClearcoatTextureError(label + ' is outside the supported Float32 range');
  }
  return rounded === 0 ? 0 : rounded;
}

function isTransform(infoValue: unknown): boolean {
  if (infoValue === undefined) return false;
  const info = asObject(infoValue, 'clearcoat texture info');
  if (info.extensions === undefined) return false;
  const extensions = asObject(info.extensions, 'clearcoat texture info.extensions');
  return Object.prototype.hasOwnProperty.call(extensions, KHR_TEXTURE_TRANSFORM);
}

function identityTransform(): GltfTextureTransformGpuInputs {
  return Object.freeze({
    offset: Object.freeze([0, 0] as const),
    rotation: 0,
    scale: Object.freeze([1, 1] as const),
    texCoord: 0,
  });
}

function copyWithoutTransformInfos(document: JsonObject): JsonObject {
  const textures = document.textures === undefined ? [] : asArray(document.textures, 'textures');
  const materials = document.materials === undefined ? [] : asArray(document.materials, 'materials');
  const strippedMaterials = materials.map((materialValue, materialIndex) => {
    const material = asObject(materialValue, 'materials[' + materialIndex + ']');
    const extensions = material.extensions === undefined
      ? undefined
      : asObject(material.extensions, 'materials[' + materialIndex + '].extensions');
    if (!extensions || !Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_CLEARCOAT)) return materialValue;
    const clearcoat = asObject(extensions[KHR_MATERIALS_CLEARCOAT], 'materials[' + materialIndex + '].extensions.' + KHR_MATERIALS_CLEARCOAT);
    const clearcoatCopy: JsonObject = { ...clearcoat };
    for (const key of ['clearcoatTexture', 'clearcoatRoughnessTexture', 'clearcoatNormalTexture']) {
      const value = clearcoat[key];
      if (value === undefined) continue;
      const info = asObject(value, 'materials[' + materialIndex + '].' + key);
      if (info.extensions === undefined) continue;
      const infoExtensions = asObject(info.extensions, 'materials[' + materialIndex + '].' + key + '.extensions');
      const extensionCopy = { ...infoExtensions };
      delete extensionCopy[KHR_TEXTURE_TRANSFORM];
      clearcoatCopy[key] = Object.keys(extensionCopy).length === 0
        ? (() => { const { extensions: _extensions, ...rest } = info; return rest; })()
        : { ...info, extensions: extensionCopy };
    }
    return {
      ...material,
      extensions: { ...extensions, [KHR_MATERIALS_CLEARCOAT]: clearcoatCopy },
    };
  });
  const required = Array.isArray(document.extensionsRequired)
    ? document.extensionsRequired.filter((name) => name !== KHR_TEXTURE_TRANSFORM)
    : document.extensionsRequired;
  return { ...document, materials: strippedMaterials, textures, extensionsRequired: required };
}

function textureInput(
  descriptor: GltfClearcoatTextureDescriptor | GltfClearcoatNormalTextureDescriptor | null,
  rawInfo: unknown,
  slot: SlotName,
  doc: GltfTextureTransformDocument,
  options: { enabled: boolean; maxTransformMagnitude: number },
): GltfClearcoatTextureSlotInput | null {
  if (!descriptor) return null;
  const label = 'KHR_materials_clearcoat.' + (slot === 'clearcoat' ? 'clearcoatTexture' :
    slot === 'roughness' ? 'clearcoatRoughnessTexture' : 'clearcoatNormalTexture');
  let transform = identityTransform();
  if (isTransform(rawInfo)) {
    if (!options.enabled) {
      throw new GltfClearcoatTextureError(label + ' KHR_texture_transform requires explicit opt-in');
    }
    // Each resolver validates required extensions it knows. This view keeps
    // only the transform declaration; the clearcoat parser validates its own.
    const required = doc.extensionsRequired;
    const transformDoc = {
      ...doc,
      extensionsRequired: Array.isArray(required) ? required.filter((name) => name === KHR_TEXTURE_TRANSFORM) : required,
    };
    try {
      const parsed = resolveGltfTextureTransform(transformDoc, rawInfo);
      if (parsed.texCoord !== 0) {
        throw new GltfClearcoatTextureError(label + ' resolves to TEXCOORD_' + parsed.texCoord + '; only TEXCOORD_0 is supported');
      }
      for (const component of [...parsed.offset, ...parsed.scale, parsed.rotation]) {
        if (Math.abs(component) > options.maxTransformMagnitude) {
          throw new GltfClearcoatTextureError(label + ' transform exceeds the configured magnitude limit');
        }
      }
      if (slot === 'normal' && Math.abs(parsed.scale[0] * parsed.scale[1]) < 1e-12) {
        throw new GltfClearcoatTextureError(label + ' transform is singular; tangent-space normal orientation is undefined');
      }
      transform = prepareGltfTextureTransformGpuInputs(parsed);
    } catch (error) {
      if (error instanceof GltfClearcoatTextureError) throw error;
      throw new GltfClearcoatTextureError(error instanceof Error ? error.message : String(error));
    }
  }
  if (descriptor.texCoord !== 0) {
    throw new GltfClearcoatTextureError(label + ' must use TEXCOORD_0');
  }
  return Object.freeze({
    textureIndex: descriptor.index,
    texCoord: 0 as const,
    colorSpace: 'linear' as const,
    channel: slot === 'clearcoat' ? 'r' as const : slot === 'roughness' ? 'g' as const : 'rgb' as const,
    transform,
  });
}

/**
 * Parse clearcoat texture descriptors with an explicit transform opt-in.
 * Defaults: transform use is rejected, max 512 materials, 1536 texture
 * references, transform components bounded to 65504. This is a CPU preflight;
 * callers still resolve/upload images through the bounded glTF image pipeline,
 * which owns decoded-dimension and aggregate-pixel limits.
 */
export function prepareGltfClearcoatTextureMaterials(
  documentValue: GltfTextureTransformDocument & Record<string, unknown>,
  options: {
    readonly enabled: boolean;
    readonly maxMaterials?: number;
    readonly maxTextureReferences?: number;
    readonly maxTransformMagnitude?: number;
  },
): GltfClearcoatTexturePreparation {
  const document = asObject(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : asArray(document.materials, 'materials');
  if (Array.isArray(document.extensionsRequired) &&
      document.extensionsRequired.includes(KHR_TEXTURE_TRANSFORM) &&
      (!Array.isArray(document.extensionsUsed) || !document.extensionsUsed.includes(KHR_TEXTURE_TRANSFORM))) {
    throw new GltfClearcoatTextureError('extensionsRequired KHR_texture_transform must also be listed in extensionsUsed');
  }
  const maxMaterials = options.maxMaterials ?? 512;
  const maxTextureReferences = options.maxTextureReferences ?? 1536;
  const maxTransformMagnitude = options.maxTransformMagnitude ?? 65504;
  if (!Number.isSafeInteger(maxMaterials) || maxMaterials < 0 || materials.length > maxMaterials) {
    throw new GltfClearcoatTextureError('materials count exceeds configured clearcoat preparation cap');
  }
  if (!Number.isSafeInteger(maxTextureReferences) || maxTextureReferences < 0) {
    throw new GltfClearcoatTextureError('maxTextureReferences must be a non-negative safe integer');
  }
  if (!Number.isFinite(maxTransformMagnitude) || maxTransformMagnitude <= 0 || maxTransformMagnitude > 65504) {
    throw new GltfClearcoatTextureError('maxTransformMagnitude must be finite and in (0, 65504]');
  }

  const stripped = copyWithoutTransformInfos(document);
  let parsed;
  try {
    parsed = resolveGltfClearcoatMaterialDescriptors(stripped);
  } catch (error) {
    throw new GltfClearcoatTextureError(error instanceof Error ? error.message : String(error));
  }
  const rawMaterials = materials.map((value, index) => asObject(value, 'materials[' + index + ']'));
  const textureCount = document.textures === undefined ? 0 : asArray(document.textures, 'textures').length;
  const result: GltfClearcoatTextureMaterialInput[] = [];
  let textureReferenceCount = 0;
  for (let index = 0; index < parsed.materials.length; index += 1) {
    const descriptor: GltfClearcoatMaterialDescriptor = parsed.materials[index]!;
    const material = rawMaterials[index]!;
    const extensions = material.extensions === undefined ? {} : asObject(material.extensions, 'materials[' + index + '].extensions');
    const clearcoat = extensions[KHR_MATERIALS_CLEARCOAT] === undefined
      ? {}
      : asObject(extensions[KHR_MATERIALS_CLEARCOAT], 'materials[' + index + '].extensions.' + KHR_MATERIALS_CLEARCOAT);
    const cc = textureInput(descriptor.clearcoatTexture, clearcoat.clearcoatTexture, 'clearcoat', document, {
      enabled: options.enabled,
      maxTransformMagnitude,
    });
    const rough = textureInput(descriptor.clearcoatRoughnessTexture, clearcoat.clearcoatRoughnessTexture, 'roughness', document, {
      enabled: options.enabled,
      maxTransformMagnitude,
    });
    const normal = textureInput(descriptor.clearcoatNormalTexture, clearcoat.clearcoatNormalTexture, 'normal', document, {
      enabled: options.enabled,
      maxTransformMagnitude,
    });
    textureReferenceCount += Number(cc !== null) + Number(rough !== null) + Number(normal !== null);
    if (textureReferenceCount > maxTextureReferences) {
      throw new GltfClearcoatTextureError('clearcoat texture references exceed configured cap');
    }
    const normalScale = descriptor.clearcoatNormalTexture === null
      ? 1
      : f32(descriptor.clearcoatNormalTexture.scale, 'clearcoatNormalTexture.scale');
    result.push(Object.freeze({
      sourceIndex: descriptor.sourceIndex,
      clearcoatFactor: f32(descriptor.clearcoatFactor, 'clearcoatFactor', 1),
      clearcoatRoughnessFactor: f32(descriptor.clearcoatRoughnessFactor, 'clearcoatRoughnessFactor', 1),
      clearcoatNormalScale: normalScale,
      textures: Object.freeze({ clearcoat: cc, roughness: rough, normal }),
      abiBytes: TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_BYTES as 112,
    }));
  }
  if (textureCount > 65536) throw new GltfClearcoatTextureError('textures count exceeds bounded lookup cap');
  return Object.freeze({ materials: Object.freeze(result), textureReferenceCount });
}

export type GltfClearcoatNormalFrameVector = readonly [number, number, number];

function normalizeFrameVector(value: GltfClearcoatNormalFrameVector): GltfClearcoatNormalFrameVector | null {
  if (!value.every(Number.isFinite)) return null;
  const magnitude = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  if (magnitude < 1e-20 || magnitude > 1e20) return null;
  const x = value[0] / magnitude;
  const y = value[1] / magnitude;
  const z = value[2] / magnitude;
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length < 1e-20) return null;
  return [x / length, y / length, z / length];
}

/**
 * CPU oracle matching terraGltfClearcoatNormalFromTexture(). It adjusts the
 * tangent frame by the inverse linear UV transform, orthogonalizes it, applies
 * glTF's normal scale to X/Y, then returns a normalized shading-space normal.
 * Inputs must be the untransformed TEXCOORD_0 frame; bitangentInput must already
 * include glTF tangent handedness (cross(N,T.xyz) * T.w). Returns null for
 * singular/invalid frames so callers can reject the draw.
 */
export function transformTerraGltfClearcoatNormalFromTexture(
  texel: GltfClearcoatNormalFrameVector,
  normalScale: number,
  tangentInput: GltfClearcoatNormalFrameVector,
  bitangentInput: GltfClearcoatNormalFrameVector,
  geometricNormalInput: GltfClearcoatNormalFrameVector,
  transform: GltfClearcoatTextureTransformInput,
): GltfClearcoatNormalFrameVector | null {
  if (!texel.every(Number.isFinite) || texel.some((channel) => channel < 0 || channel > 1) ||
      !Number.isFinite(normalScale) || normalScale < 0 || normalScale > 65504) return null;
  const n = normalizeFrameVector(geometricNormalInput);
  if (!n) return null;
  const [sx, sy] = transform.scale;
  const cosine = Math.cos(transform.rotation);
  const sine = Math.sin(transform.rotation);
  const a = cosine * sx;
  const b = -sine * sy;
  const c = sine * sx;
  const d = cosine * sy;
  const determinant = a * d - b * c;
  if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-12 || Math.abs(determinant) > 1e20) return null;
  const inv00 = d / determinant;
  const inv01 = -b / determinant;
  const inv10 = -c / determinant;
  const inv11 = a / determinant;
  const dot = (lhs: GltfClearcoatNormalFrameVector, rhs: GltfClearcoatNormalFrameVector) =>
    lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2];
  const subtract = (lhs: GltfClearcoatNormalFrameVector, rhs: GltfClearcoatNormalFrameVector, scalar: number): GltfClearcoatNormalFrameVector =>
    [lhs[0] - rhs[0] * scalar, lhs[1] - rhs[1] * scalar, lhs[2] - rhs[2] * scalar];
  const t = normalizeFrameVector(subtract(tangentInput, n, dot(n, tangentInput)));
  if (!t) return null;
  const b0 = subtract(bitangentInput, n, dot(n, bitangentInput));
  const baseB = normalizeFrameVector(subtract(b0, t, dot(t, b0)));
  if (!baseB) return null;
  const uvTangent = normalizeFrameVector([
    t[0] * inv00 + baseB[0] * inv10,
    t[1] * inv00 + baseB[1] * inv10,
    t[2] * inv00 + baseB[2] * inv10,
  ]);
  if (!uvTangent) return null;
  const uvBitangentRaw: GltfClearcoatNormalFrameVector = [
    t[0] * inv01 + baseB[0] * inv11,
    t[1] * inv01 + baseB[1] * inv11,
    t[2] * inv01 + baseB[2] * inv11,
  ];
  const uvBitangent = normalizeFrameVector(subtract(uvBitangentRaw, uvTangent, dot(uvTangent, uvBitangentRaw)));
  if (!uvBitangent) return null;
  const sampled = normalizeFrameVector([
    (texel[0] * 2 - 1) * normalScale,
    (texel[1] * 2 - 1) * normalScale,
    texel[2] * 2 - 1,
  ]);
  if (!sampled) return null;
  return normalizeFrameVector([
    uvTangent[0] * sampled[0] + uvBitangent[0] * sampled[1] + n[0] * sampled[2],
    uvTangent[1] * sampled[0] + uvBitangent[1] * sampled[1] + n[1] * sampled[2],
    uvTangent[2] * sampled[0] + uvBitangent[2] * sampled[1] + n[2] * sampled[2],
  ]);
}

/** Returns the stable 112-byte standalone clearcoat tail. Slot order: clearcoat, roughness, normal. */
export function packTerraGltfClearcoatTextureUniformTail(
  material: GltfClearcoatTextureMaterialInput,
): Float32Array {
  const packed = new Float32Array(TERRA_GLTF_CLEARCOAT_TEXTURE_UNIFORM_FLOATS);
  packed.set([
    material.clearcoatFactor,
    material.clearcoatRoughnessFactor,
    material.clearcoatNormalScale,
    (material.textures.clearcoat ? 1 : 0) |
      (material.textures.roughness ? 2 : 0) |
      (material.textures.normal ? 4 : 0),
  ], 0);
  const slots: readonly (GltfClearcoatTextureSlotInput | null)[] = [
    material.textures.clearcoat,
    material.textures.roughness,
    material.textures.normal,
  ];
  for (let slot = 0; slot < slots.length; slot += 1) {
    const transform = slots[slot]?.transform;
    const offset = transform?.offset ?? [0, 0];
    const scale = transform?.scale ?? [1, 1];
    const rotation = transform?.rotation ?? 0;
    if (transform?.texCoord !== undefined && transform.texCoord !== 0) {
      throw new GltfClearcoatTextureError('transform ABI only accepts TEXCOORD_0');
    }
    const cosine = Math.cos(rotation);
    const sine = Math.sin(rotation);
    const base = 4 + slot * 8;
    packed.set([
      cosine * scale[0], -sine * scale[1], offset[0], 0,
      sine * scale[0], cosine * scale[1], offset[1], 0,
    ], base);
  }
  for (let index = 0; index < packed.length; index += 1) {
    if (!Number.isFinite(packed[index]!) || Math.abs(packed[index]!) > 65504) {
      throw new GltfClearcoatTextureError('packed clearcoat material ABI contains an out-of-range value');
    }
    if (packed[index] === 0) packed[index] = 0;
  }
  return packed;
}

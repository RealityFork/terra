/**
 * CPU-side descriptor parsing and finite-f32 emissive evaluation for
 * KHR_materials_emissive_strength.
 *
 * The extension multiplies glTF's linear emissiveFactor and decoded-linear
 * emissiveTexture RGB by an unbounded non-negative strength. This helper does
 * not tone-map, clamp HDR, add indirect lighting, or integrate into a viewer.
 *
 * Khronos sources:
 * https://github.com/KhronosGroup/glTF/tree/main/extensions/2.0/Khronos/KHR_materials_emissive_strength
 * https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html
 */
export const KHR_MATERIALS_EMISSIVE_STRENGTH = 'KHR_materials_emissive_strength' as const;

export interface GltfEmissiveStrengthDescriptor {
  /** Index into materials[], or null for the implicit glTF default. */
  readonly sourceIndex: number | null;
  /** glTF emissiveStrength value; finite, non-negative, with no spec upper bound. */
  readonly emissiveStrength: number;
}

export interface GltfEmissiveStrengthDocument {
  materials?: unknown;
  extensionsUsed?: unknown;
  extensionsRequired?: unknown;
}

export interface GltfEmissiveStrengthDescriptors {
  readonly materials: readonly GltfEmissiveStrengthDescriptor[];
  readonly defaultMaterial: GltfEmissiveStrengthDescriptor;
}

export class GltfEmissiveStrengthError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfEmissiveStrengthError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfEmissiveStrengthError(label + ' must be an object');
  }
  return value as JsonObject;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) {
    throw new GltfEmissiveStrengthError(label + ' must be an array');
  }
  return value;
}

function extensionNames(value: unknown, label: string): string[] {
  if (value === undefined) return [];
  const entries = array(value, label);
  if (entries.length === 0) {
    throw new GltfEmissiveStrengthError(label + ' must not be empty when present');
  }
  const names: string[] = [];
  const seen = new Set<string>();
  for (let index = 0; index < entries.length; index += 1) {
    const name = entries[index];
    if (typeof name !== 'string' || name.length === 0) {
      throw new GltfEmissiveStrengthError(label + '[' + index + '] must be a non-empty string');
    }
    if (seen.has(name)) {
      throw new GltfEmissiveStrengthError(label + ' entries must be unique');
    }
    seen.add(name);
    names.push(name);
  }
  return names;
}

function descriptor(value: unknown, sourceIndex: number): GltfEmissiveStrengthDescriptor {
  const label = 'materials[' + sourceIndex + ']';
  const material = object(value, label);
  const extensions = material.extensions === undefined
    ? {}
    : object(material.extensions, label + '.extensions');
  const usesStrength = Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_EMISSIVE_STRENGTH);

  if (usesStrength && Object.prototype.hasOwnProperty.call(extensions, 'KHR_materials_unlit')) {
    throw new GltfEmissiveStrengthError(
      label + ' combines KHR_materials_emissive_strength with incompatible KHR_materials_unlit',
    );
  }

  let emissiveStrength = 1;
  if (usesStrength) {
    const extensionLabel = label + '.extensions.' + KHR_MATERIALS_EMISSIVE_STRENGTH;
    const extension = object(extensions[KHR_MATERIALS_EMISSIVE_STRENGTH], extensionLabel);
    for (const name of Object.keys(extension)) {
      if (name !== 'emissiveStrength' && name !== 'extensions' && name !== 'extras') {
        throw new GltfEmissiveStrengthError(extensionLabel + ' has unsupported property "' + name + '"');
      }
    }
    if (extension.extensions !== undefined) {
      const nested = object(extension.extensions, extensionLabel + '.extensions');
      if (Object.keys(nested).length > 0) {
        throw new GltfEmissiveStrengthError(
          extensionLabel + '.extensions are unsupported: ' + Object.keys(nested).join(', '),
        );
      }
    }
    const rawStrength = extension.emissiveStrength;
    if (rawStrength !== undefined) {
      if (typeof rawStrength !== 'number' || !Number.isFinite(rawStrength) || rawStrength < 0) {
        throw new GltfEmissiveStrengthError(
          extensionLabel + '.emissiveStrength must be a finite non-negative number',
        );
      }
      emissiveStrength = rawStrength;
    }
  }

  return Object.freeze({ sourceIndex, emissiveStrength });
}

/** Parse emissiveStrength for all materials; unknown required extensions fail closed. */
export function resolveGltfEmissiveStrengthDescriptors(
  documentValue: GltfEmissiveStrengthDocument,
): GltfEmissiveStrengthDescriptors {
  const document = object(documentValue, 'glTF document');
  const materials = document.materials === undefined ? [] : array(document.materials, 'materials');
  const used = extensionNames(document.extensionsUsed, 'extensionsUsed');
  const required = extensionNames(document.extensionsRequired, 'extensionsRequired');
  for (const name of required) {
    if (!used.includes(name)) {
      throw new GltfEmissiveStrengthError(
        'extensionsRequired extension "' + name + '" must also be listed in extensionsUsed',
      );
    }
    if (name !== KHR_MATERIALS_EMISSIVE_STRENGTH) {
      throw new GltfEmissiveStrengthError('Unsupported required glTF extension "' + name + '"');
    }
  }

  const descriptors = materials.map((material, index) => descriptor(material, index));
  const usesStrength = descriptors.some((entry) => {
    const material = object(materials[entry.sourceIndex!], 'materials[' + entry.sourceIndex + ']');
    const extensions = material.extensions === undefined
      ? {}
      : object(material.extensions, 'materials[' + entry.sourceIndex + '].extensions');
    return Object.prototype.hasOwnProperty.call(extensions, KHR_MATERIALS_EMISSIVE_STRENGTH);
  });
  if (usesStrength && !used.includes(KHR_MATERIALS_EMISSIVE_STRENGTH)) {
    throw new GltfEmissiveStrengthError(
      'materials using KHR_materials_emissive_strength must declare it in extensionsUsed',
    );
  }

  return Object.freeze({
    materials: Object.freeze(descriptors),
    defaultMaterial: Object.freeze({ sourceIndex: null, emissiveStrength: 1 }),
  });
}

function finiteF32(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) {
    throw new GltfEmissiveStrengthError(label + ' must be finite and non-negative');
  }
  const result = Math.fround(value);
  if (!Number.isFinite(result)) {
    throw new GltfEmissiveStrengthError(label + ' exceeds finite Float32 range');
  }
  if (value !== 0 && result === 0) {
    throw new GltfEmissiveStrengthError(label + ' underflows to zero in Float32');
  }
  return result;
}

/** Convert an otherwise-valid glTF number to a usable f32 shader uniform. */
export function gltfEmissiveStrengthToF32(value: unknown): number {
  return finiteF32(value, 'emissiveStrength');
}

function vec3(value: ArrayLike<number>, label: string): readonly [number, number, number] {
  if (value === null || typeof value !== 'object' || value.length !== 3) {
    throw new GltfEmissiveStrengthError(label + ' must contain exactly three components');
  }
  const result: [number, number, number] = [0, 0, 0];
  for (let index = 0; index < 3; index += 1) {
    const component = value[index];
    if (typeof component !== 'number' || !Number.isFinite(component) || component < 0 || component > 1) {
      throw new GltfEmissiveStrengthError(label + '[' + index + '] must be finite and in [0, 1]');
    }
    result[index] = Math.fround(component);
  }
  return result;
}

/**
 * Decode one sRGB RGB sample to linear Float32 values. Emissive textures use
 * sRGB for RGB; alpha, if present, is ignored by this API and glTF emissive use.
 */
export function gltfEmissiveSrgbToLinearRgb(value: ArrayLike<number>): Float32Array {
  const srgb = vec3(value, 'emissiveTextureSrgb');
  const linear = new Float32Array(3);
  for (let index = 0; index < 3; index += 1) {
    const channel = srgb[index]!;
    const converted = channel <= 0.04045
      ? channel / 12.92
      : ((channel + 0.055) / 1.055) ** 2.4;
    linear[index] = Math.fround(converted);
  }
  return linear;
}

/**
 * Evaluate emissive contribution in linear HDR space.
 * emissiveTextureLinear must already be decoded from its sRGB view.
 * Factors and sampled RGB are each constrained to [0,1], so a finite f32
 * strength bounds every output channel and avoids intermediate overflow.
 */
export function evaluateGltfEmissiveRadiance(
  emissiveFactor: ArrayLike<number>,
  emissiveTextureLinear: ArrayLike<number>,
  emissiveStrength: unknown,
): Float32Array {
  const factor = vec3(emissiveFactor, 'emissiveFactor');
  const texture = vec3(emissiveTextureLinear, 'emissiveTextureLinear');
  const strength = gltfEmissiveStrengthToF32(emissiveStrength);
  const output = new Float32Array(3);
  for (let index = 0; index < 3; index += 1) {
    const factorTimesTexture = Math.fround(factor[index]! * texture[index]!);
    const radiance = Math.fround(factorTimesTexture * strength);
    if (!Number.isFinite(radiance)) {
      throw new GltfEmissiveStrengthError('emissive radiance exceeds finite Float32 range');
    }
    output[index] = radiance;
  }
  return output;
}

/**
 * WGSL multiply helper. emissiveTextureLinear is the result of sampling the
 * emissive texture through an sRGB view (thus already linearized by the API).
 * Inputs must satisfy the host-validated ranges documented above. Output stays
 * in linear HDR space and is not tone-mapped or clamped.
 */
export const TERRA_GLTF_EMISSIVE_STRENGTH_WGSL = [
  'fn terraGltfEmissiveRadiance(emissiveFactor: vec3<f32>, emissiveTextureLinear: vec3<f32>, emissiveStrength: f32) -> vec3<f32> {',
  '  return (emissiveFactor * emissiveTextureLinear) * emissiveStrength;',
  '}',
].join('\n');

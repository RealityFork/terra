export type GltfAlphaMode = 'OPAQUE' | 'MASK' | 'BLEND';

export interface GltfPbrMetallicRoughnessInput {
  baseColorFactor?: readonly number[];
  metallicFactor?: number;
  roughnessFactor?: number;
}

export interface GltfMaterialParametersInput {
  pbrMetallicRoughness?: GltfPbrMetallicRoughnessInput;
  emissiveFactor?: readonly number[];
  alphaMode?: GltfAlphaMode;
  alphaCutoff?: number;
  doubleSided?: boolean;
}

export interface GltfPbrMetallicRoughness {
  readonly baseColorFactor: readonly [number, number, number, number];
  readonly metallicFactor: number;
  readonly roughnessFactor: number;
}

export interface GltfMaterialParameters {
  readonly pbrMetallicRoughness: GltfPbrMetallicRoughness;
  readonly emissiveFactor: readonly [number, number, number];
  readonly alphaMode: GltfAlphaMode;
  readonly alphaCutoff: number;
  readonly doubleSided: boolean;
}

const DEFAULT_BASE_COLOR_FACTOR = [1, 1, 1, 1] as const;
const DEFAULT_EMISSIVE_FACTOR = [0, 0, 0] as const;
const DEFAULT_ALPHA_MODE: GltfAlphaMode = 'OPAQUE';
const DEFAULT_ALPHA_CUTOFF = 0.5;

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function readFactorArray(
  value: unknown,
  field: string,
  length: number,
): number[] {
  if (!Array.isArray(value) || value.length !== length) {
    throw new TypeError(`${field} must be an array of exactly ${length} numbers`);
  }

  return value.map((component, index) => {
    if (typeof component !== 'number' || !Number.isFinite(component)) {
      throw new TypeError(`${field}[${index}] must be a finite number`);
    }
    if (component < 0 || component > 1) {
      throw new RangeError(`${field}[${index}] must be between 0 and 1`);
    }
    return component;
  });
}

function readUnitFactor(value: unknown, field: string): number {
  if (typeof value !== 'number' || !Number.isFinite(value)) {
    throw new TypeError(`${field} must be a finite number`);
  }
  if (value < 0 || value > 1) {
    throw new RangeError(`${field} must be between 0 and 1`);
  }
  return value;
}

/**
 * Validates and fills the core glTF 2.0 metallic-roughness material parameters.
 *
 * This returns CPU-side material data only; it does not implement or select a
 * rendering shader.
 */
export function normalizeGltfMaterialParameters(
  value: unknown = {},
): GltfMaterialParameters {
  if (!isRecord(value)) {
    throw new TypeError('material parameters must be an object');
  }

  const pbrValue = value.pbrMetallicRoughness === undefined
    ? {}
    : value.pbrMetallicRoughness;
  if (!isRecord(pbrValue)) {
    throw new TypeError('pbrMetallicRoughness must be an object when provided');
  }

  const baseColorFactor =
    pbrValue.baseColorFactor === undefined
      ? [...DEFAULT_BASE_COLOR_FACTOR] as [number, number, number, number]
      : readFactorArray(
          pbrValue.baseColorFactor,
          'pbrMetallicRoughness.baseColorFactor',
          4,
        ) as [number, number, number, number];

  const metallicFactor =
    pbrValue.metallicFactor === undefined
      ? 1
      : readUnitFactor(
          pbrValue.metallicFactor,
          'pbrMetallicRoughness.metallicFactor',
        );

  const roughnessFactor =
    pbrValue.roughnessFactor === undefined
      ? 1
      : readUnitFactor(
          pbrValue.roughnessFactor,
          'pbrMetallicRoughness.roughnessFactor',
        );

  const emissiveFactor =
    value.emissiveFactor === undefined
      ? [...DEFAULT_EMISSIVE_FACTOR] as [number, number, number]
      : readFactorArray(value.emissiveFactor, 'emissiveFactor', 3) as [
          number,
          number,
          number,
        ];

  let alphaMode = DEFAULT_ALPHA_MODE;
  if (value.alphaMode !== undefined) {
    if (value.alphaMode !== 'OPAQUE' && value.alphaMode !== 'MASK' && value.alphaMode !== 'BLEND') {
      throw new TypeError('alphaMode must be OPAQUE, MASK, or BLEND');
    }
    alphaMode = value.alphaMode;
  } else if (value.alphaCutoff !== undefined) {
    throw new TypeError('alphaCutoff must not be provided when alphaMode is omitted');
  }

  let alphaCutoff = DEFAULT_ALPHA_CUTOFF;
  if (value.alphaCutoff !== undefined) {
    if (typeof value.alphaCutoff !== 'number' || !Number.isFinite(value.alphaCutoff)) {
      throw new TypeError('alphaCutoff must be a finite number');
    }
    if (value.alphaCutoff < 0) {
      throw new RangeError('alphaCutoff must be greater than or equal to 0');
    }
    alphaCutoff = value.alphaCutoff;
  }

  let doubleSided = false;
  if (value.doubleSided !== undefined) {
    if (typeof value.doubleSided !== 'boolean') {
      throw new TypeError('doubleSided must be a boolean');
    }
    doubleSided = value.doubleSided;
  }

  return {
    pbrMetallicRoughness: {
      baseColorFactor,
      metallicFactor,
      roughnessFactor,
    },
    emissiveFactor,
    alphaMode,
    alphaCutoff,
    doubleSided,
  };
}

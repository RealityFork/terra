import {
  estimateTerraGltfSheenDirectionalAlbedo,
  TERRA_GLTF_SHEEN_NUMERIC_POLICY,
} from './gltf-sheen.ts';
import { TERRA_GLTF_SHEEN_DEFAULT_DIRECTIONAL_ALBEDO_BASE64 } from './gltf-sheen-default-directional-albedo-data.ts';

export const TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY = Object.freeze({
  defaultNoVSampleCount: 65,
  defaultRoughnessSampleCount: 33,
  minimumAxisSampleCount: 2,
  maximumNoVSampleCount: 129,
  maximumRoughnessSampleCount: 65,
  maximumSampleCount: 8192,
  scalarFormat: 'float32',
  gpuTextureFormat: 'r32float',
  dataLayout: 'row-major; roughness is the outer row, NdotV is the inner column',
  axisMapping: 'fixed grazing/roughness anchors with cosine-spaced refinement between anchors when the axis can hold all anchors; smaller custom axes use cosine-spaced knots; exact 0 and 1 endpoints',
  interpolation: 'bilinear between adjacent non-uniform axis knots',
  grazingReferenceCaveat: 'the fixed CPU quadrature has localized aliasing at ultra-grazing NdotV; no global interpolation error bound is claimed',
  quadratureMuSteps: TERRA_GLTF_SHEEN_NUMERIC_POLICY.albedoMuSteps,
  quadraturePhiSteps: TERRA_GLTF_SHEEN_NUMERIC_POLICY.albedoPhiSteps,
});

export interface TerraGltfSheenDirectionalAlbedoLutOptions {
  readonly noVSampleCount?: number;
  readonly roughnessSampleCount?: number;
}

const PRECOMPUTED_DEFAULT_OPTIONS: TerraGltfSheenDirectionalAlbedoLutOptions = Object.freeze({});
let precomputedDefaultLut: TerraGltfSheenDirectionalAlbedoLut | undefined;

function decodeDefaultDirectionalAlbedo(values: Float32Array): void {
  const encoded = atob(TERRA_GLTF_SHEEN_DEFAULT_DIRECTIONAL_ALBEDO_BASE64);
  if (encoded.length !== values.byteLength) {
    throw new Error('Precomputed sheen directional albedo does not match the default LUT dimensions');
  }
  const bytes = Uint8Array.from(encoded, byte => byte.charCodeAt(0));
  const view = new DataView(bytes.buffer);
  for (let index = 0; index < values.length; index += 1) {
    values[index] = view.getFloat32(index * Float32Array.BYTES_PER_ELEMENT, true);
  }
}

interface AxisBracket {
  readonly lower: number;
  readonly upper: number;
  readonly amount: number;
}

function validateAxisCount(value: number, label: string, maximum: number): number {
  if (!Number.isSafeInteger(value) ||
      value < TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.minimumAxisSampleCount ||
      value > maximum) {
    throw new RangeError(
      label + ' must be a safe integer in [' +
      TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.minimumAxisSampleCount +
      ', ' + maximum + ']',
    );
  }
  return value;
}

function makeCosineSpacedAxis(count: number): Float32Array {
  const axis = new Float32Array(count);
  axis[0] = 0;
  axis[count - 1] = 1;
  for (let index = 1; index < count - 1; index += 1) {
    axis[index] = Math.fround(0.5 * (1 - Math.cos(Math.PI * index / (count - 1))));
  }
  return axis;
}

const NO_V_ANCHORS = Object.freeze([
  0, 2e-6, 3e-6, 4e-6, 5e-6, 7e-6, 1e-5, 2e-5, 5e-5,
  1e-4, 2e-4, 5e-4, 1e-3, 0.003, 0.01, 0.025, 0.05,
  0.075, 0.1, 0.15, 1,
]);
const ROUGHNESS_ANCHORS = Object.freeze([0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.67, 0.85, 1]);

function makeAnchoredAxis(count: number, anchors: readonly number[]): Float32Array {
  if (count < anchors.length) return makeCosineSpacedAxis(count);

  const intervalWeights = anchors.slice(1).map((value, index) => value - anchors[index]!);
  const weightTotal = intervalWeights.reduce((sum, value) => sum + value, 0);
  const extraCount = count - anchors.length;
  const allocations = intervalWeights.map(weight => Math.floor(extraCount * weight / weightTotal));
  const remaining = extraCount - allocations.reduce((sum, value) => sum + value, 0);
  const remainders = intervalWeights.map((weight, index) => ({
    index,
    value: extraCount * weight / weightTotal - allocations[index]!,
  }));
  remainders.sort((left, right) => right.value - left.value || left.index - right.index);
  for (let index = 0; index < remaining; index += 1) {
    allocations[remainders[index]!.index]! += 1;
  }

  const axis = new Float32Array(count);
  let outputIndex = 0;
  for (let interval = 0; interval < anchors.length - 1; interval += 1) {
    const start = anchors[interval]!;
    const end = anchors[interval + 1]!;
    const interiorCount = allocations[interval]!;
    axis[outputIndex++] = Math.fround(start);
    for (let knot = 1; knot <= interiorCount; knot += 1) {
      const t = 0.5 * (1 - Math.cos(Math.PI * knot / (interiorCount + 1)));
      axis[outputIndex++] = Math.fround(start + (end - start) * t);
    }
  }
  axis[outputIndex++] = Math.fround(anchors[anchors.length - 1]!);
  if (outputIndex !== count) throw new Error('Internal LUT axis allocation mismatch');
  for (let index = 1; index < axis.length; index += 1) {
    if (!(axis[index]! > axis[index - 1]!)) {
      throw new RangeError('LUT axis anchors collapse at Float32 precision');
    }
  }
  return axis;
}

function coordinateBracket(axis: Float32Array, value: number): AxisBracket {
  if (value <= axis[0]!) return { lower: 0, upper: 0, amount: 0 };
  const last = axis.length - 1;
  if (value >= axis[last]!) return { lower: last, upper: last, amount: 0 };

  let low = 0;
  let high = last;
  while (high - low > 1) {
    const middle = (low + high) >>> 1;
    if (value < axis[middle]!) high = middle;
    else low = middle;
  }
  const span = axis[high]! - axis[low]!;
  const amount = span > 0 ? (value - axis[low]!) / span : 0;
  return { lower: low, upper: high, amount };
}

function validateCoordinate(value: number, label: string): void {
  if (!Number.isFinite(value) || value < 0 || value > 1) {
    throw new RangeError(label + ' must be finite and in [0, 1]');
  }
}

/**
 * Bounded Float32 lookup for glTF sheen directional albedo E(N·V, effectiveRoughness).
 *
 * CPU values are precomputed from the standalone sheen reference using its
 * 48x96 hemisphere quadrature. Data is R32Float-compatible, row-major with
 * roughness rows and NdotV columns. Axes use fixed anchors plus cosine-spaced refinement, so
 * consumers must use the coordinate arrays or sample() rather than assume uniform UVs.
 */
export class TerraGltfSheenDirectionalAlbedoLut {
  readonly noVSampleCount: number;
  readonly roughnessSampleCount: number;
  readonly sampleCount: number;
  readonly byteLength: number;
  readonly scalarFormat = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.scalarFormat;
  readonly gpuTextureFormat = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.gpuTextureFormat;
  readonly dataLayout = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.dataLayout;
  readonly axisMapping = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.axisMapping;
  readonly interpolation = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.interpolation;
  readonly grazingReferenceCaveat = TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.grazingReferenceCaveat;

  readonly #noVCoordinates: Float32Array;
  readonly #roughnessCoordinates: Float32Array;
  readonly #values: Float32Array;

  constructor(options: TerraGltfSheenDirectionalAlbedoLutOptions = {}) {
    if (options === null || typeof options !== 'object') {
      throw new TypeError('LUT options must be an object');
    }
    const noVSampleCount = validateAxisCount(
      options.noVSampleCount ?? TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.defaultNoVSampleCount,
      'noVSampleCount',
      TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumNoVSampleCount,
    );
    const roughnessSampleCount = validateAxisCount(
      options.roughnessSampleCount ?? TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.defaultRoughnessSampleCount,
      'roughnessSampleCount',
      TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumRoughnessSampleCount,
    );
    const sampleCount = noVSampleCount * roughnessSampleCount;
    if (!Number.isSafeInteger(sampleCount) ||
        sampleCount > TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumSampleCount) {
      throw new RangeError(
        'LUT sample count must not exceed ' +
        TERRA_GLTF_SHEEN_DIRECTIONAL_ALBEDO_LUT_POLICY.maximumSampleCount,
      );
    }

    this.noVSampleCount = noVSampleCount;
    this.roughnessSampleCount = roughnessSampleCount;
    this.sampleCount = sampleCount;
    this.byteLength = sampleCount * Float32Array.BYTES_PER_ELEMENT;
    this.#noVCoordinates = makeAnchoredAxis(noVSampleCount, NO_V_ANCHORS);
    this.#roughnessCoordinates = makeAnchoredAxis(roughnessSampleCount, ROUGHNESS_ANCHORS);
    this.#values = new Float32Array(sampleCount);
    if (options === PRECOMPUTED_DEFAULT_OPTIONS) {
      decodeDefaultDirectionalAlbedo(this.#values);
      return;
    }

    for (let roughnessIndex = 0; roughnessIndex < roughnessSampleCount; roughnessIndex += 1) {
      const roughness = this.#roughnessCoordinates[roughnessIndex]!;
      const rowOffset = roughnessIndex * noVSampleCount;
      for (let noVIndex = 0; noVIndex < noVSampleCount; noVIndex += 1) {
        const noV = this.#noVCoordinates[noVIndex]!;
        const value = estimateTerraGltfSheenDirectionalAlbedo(noV, roughness);
        if (!Number.isFinite(value) || value < 0 || value > 1) {
          throw new Error('Sheen CPU reference returned an invalid directional albedo');
        }
        this.#values[rowOffset + noVIndex] = value;
      }
    }
  }

  /** Return E(N·V, roughness) with bilinear interpolation in the actual axis coordinates. */
  sample(noV: number, effectiveRoughness: number): number {
    validateCoordinate(noV, 'NdotV');
    validateCoordinate(effectiveRoughness, 'effective sheen roughness');
    const x = coordinateBracket(this.#noVCoordinates, noV);
    const y = coordinateBracket(this.#roughnessCoordinates, effectiveRoughness);
    const row0 = y.lower * this.noVSampleCount;
    const row1 = y.upper * this.noVSampleCount;
    const q00 = this.#values[row0 + x.lower]!;
    const q10 = this.#values[row0 + x.upper]!;
    const q01 = this.#values[row1 + x.lower]!;
    const q11 = this.#values[row1 + x.upper]!;
    const top = q00 + (q10 - q00) * x.amount;
    const bottom = q01 + (q11 - q01) * x.amount;
    return Math.min(Math.max(top + (bottom - top) * y.amount, 0), 1);
  }

  /** Return a single stored node; row-major offset is roughnessIndex * noVSampleCount + noVIndex. */
  getNodeValue(noVIndex: number, roughnessIndex: number): number {
    if (!Number.isSafeInteger(noVIndex) || noVIndex < 0 || noVIndex >= this.noVSampleCount) {
      throw new RangeError('noVIndex is outside the LUT');
    }
    if (!Number.isSafeInteger(roughnessIndex) ||
        roughnessIndex < 0 || roughnessIndex >= this.roughnessSampleCount) {
      throw new RangeError('roughnessIndex is outside the LUT');
    }
    return this.#values[roughnessIndex * this.noVSampleCount + noVIndex]!;
  }

  /** Copy the non-uniform NdotV coordinates (one per LUT column). */
  copyNoVCoordinates(): Float32Array {
    return this.#noVCoordinates.slice();
  }

  /** Copy the non-uniform effective-roughness coordinates (one per LUT row). */
  copyRoughnessCoordinates(): Float32Array {
    return this.#roughnessCoordinates.slice();
  }

  /** Copy row-major IEEE-754 Float32 values; suitable for R32Float texture or storage upload. */
  copyR32FloatData(): Float32Array {
    return this.#values.slice();
  }
}

/** Precompute a bounded Float32 sheen directional-albedo LUT from the CPU reference. */
export function createTerraGltfSheenDirectionalAlbedoLut(
  options: TerraGltfSheenDirectionalAlbedoLutOptions = {},
): TerraGltfSheenDirectionalAlbedoLut {
  return new TerraGltfSheenDirectionalAlbedoLut(options);
}

/** Return the precomputed default quadrature table without running integration at startup. */
export function getTerraGltfSheenDefaultDirectionalAlbedoLut(): TerraGltfSheenDirectionalAlbedoLut {
  return precomputedDefaultLut ??= new TerraGltfSheenDirectionalAlbedoLut(PRECOMPUTED_DEFAULT_OPTIONS);
}

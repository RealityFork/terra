export type TerraGltfNormalMapVec3 = readonly [number, number, number];

export interface TerraGltfNormalMapInput {
  /** Linear normal texture sample RGB in [0,1]; alpha is not used. */
  readonly encodedNormalSample: TerraGltfNormalMapVec3;
  /** glTF normalTextureInfo.scale; scales decoded X/Y before normalization. */
  readonly normalScale: number;
  /** World-space geometric normal, normally transformed by the inverse-transpose matrix. */
  readonly worldNormal: TerraGltfNormalMapVec3;
  /** World-space tangent, normally transformed by the model linear matrix. */
  readonly worldTangent: TerraGltfNormalMapVec3;
  /** glTF tangent.w, normally +1 or -1. */
  readonly tangentHandedness: number;
  /** Orientation sign of the model linear transform; -1 for a mirrored transform. */
  readonly modelOrientationSign: number;
}

export const TERRA_GLTF_NORMAL_MAP_NUMERIC_POLICY = Object.freeze({
  f32Contract: 'inputs are rounded to Float32 before CPU evaluation to match GPU storage/uniform values',
  minimumNormalMagnitude: 1e-20,
  maximumVectorComponent: 8.5070586659632215e37,
  degenerateNormalFallback: 'world +Z',
  degenerateTangentFallback: 'deterministic perpendicular axis chosen from the world normal',
  invalidNormalTexelFallback: 'tangent-space +Z, preserving the geometric normal',
  handedness: 'bitangent = cross(worldNormal, worldTangent) * sign(tangentHandedness) * sign(modelOrientationSign)',
});

const MIN_MAGNITUDE = 1e-20;
const MAX_COMPONENT = 8.5070586659632215e37;
const WORLD_Z: TerraGltfNormalMapVec3 = [0, 0, 1];
const WORLD_X: TerraGltfNormalMapVec3 = [1, 0, 0];

function f32(value: number): number { return Math.fround(value); }

function finiteF32(value: number): boolean {
  return Number.isFinite(Math.fround(value)) && Math.abs(Math.fround(value)) <= MAX_COMPONENT;
}

function finiteVec3(value: TerraGltfNormalMapVec3): boolean {
  return value.length === 3 && finiteF32(value[0]) && finiteF32(value[1]) && finiteF32(value[2]);
}

function dot3(a: TerraGltfNormalMapVec3, b: TerraGltfNormalMapVec3): number {
  const x = f32(a[0] * b[0]);
  const y = f32(a[1] * b[1]);
  const z = f32(a[2] * b[2]);
  return f32(f32(x + y) + z);
}

function cross3(a: TerraGltfNormalMapVec3, b: TerraGltfNormalMapVec3): TerraGltfNormalMapVec3 {
  return [
    f32(f32(a[1] * b[2]) - f32(a[2] * b[1])),
    f32(f32(a[2] * b[0]) - f32(a[0] * b[2])),
    f32(f32(a[0] * b[1]) - f32(a[1] * b[0])),
  ];
}

function safeNormalize(
  value: TerraGltfNormalMapVec3,
  fallback: TerraGltfNormalMapVec3,
): TerraGltfNormalMapVec3 {
  if (!finiteVec3(value)) return fallback;
  const scale = Math.max(Math.abs(value[0]), Math.abs(value[1]), Math.abs(value[2]));
  if (!(scale >= MIN_MAGNITUDE)) return fallback;
  const scaled: TerraGltfNormalMapVec3 = [
    f32(value[0] / scale),
    f32(value[1] / scale),
    f32(value[2] / scale),
  ];
  const squaredLength = dot3(scaled, scaled);
  if (!(squaredLength > 0) || !Number.isFinite(squaredLength)) return fallback;
  const inverseLength = f32(1 / Math.sqrt(squaredLength));
  const result: TerraGltfNormalMapVec3 = [
    f32(scaled[0] * inverseLength),
    f32(scaled[1] * inverseLength),
    f32(scaled[2] * inverseLength),
  ];
  return finiteVec3(result) ? result : fallback;
}

function signOrPositive(value: number): number {
  return finiteF32(value) && Math.fround(value) < 0 ? -1 : 1;
}

function perpendicularTangent(normal: TerraGltfNormalMapVec3): TerraGltfNormalMapVec3 {
  const reference: TerraGltfNormalMapVec3 = Math.abs(normal[2]) < 0.9
    ? [0, 0, 1]
    : [0, 1, 0];
  return safeNormalize(cross3(reference, normal), WORLD_X);
}

/**
 * Decode a sampled glTF normal map value into world space.
 *
 * This function expects linear texture samples (normal maps are data textures),
 * worldNormal transformed with inverse transpose, and worldTangent transformed
 * with the model linear matrix. modelOrientationSign accounts for a negative
 * determinant/mirrored model transform. The function orthogonalizes the tangent
 * against the normal before building the TBN basis.
 */
export function evaluateTerraGltfNormalMap(input: TerraGltfNormalMapInput): TerraGltfNormalMapVec3 {
  if (input === null || typeof input !== 'object') {
    throw new TypeError('normal-map input must be an object');
  }
  const normal = safeNormalize(input.worldNormal, WORLD_Z);
  if (!finiteF32(input.normalScale)) return normal;

  const rawTexel = input.encodedNormalSample;
  const tangentSample: TerraGltfNormalMapVec3 = finiteVec3(rawTexel)
    ? [
      f32(f32(Math.min(Math.max(f32(rawTexel[0]), 0), 1) * 2) - 1),
      f32(f32(Math.min(Math.max(f32(rawTexel[1]), 0), 1) * 2) - 1),
      f32(f32(Math.min(Math.max(f32(rawTexel[2]), 0), 1) * 2) - 1),
    ]
    : [0, 0, 1];
  const scale = f32(input.normalScale);
  const tangentNormal = safeNormalize([
    f32(tangentSample[0] * scale),
    f32(tangentSample[1] * scale),
    tangentSample[2],
  ], [0, 0, 1]);

  const tangentInput = input.worldTangent;
  let tangent = WORLD_X;
  if (finiteVec3(tangentInput)) {
    const normalizedInput = safeNormalize(tangentInput, perpendicularTangent(normal));
    const projected: TerraGltfNormalMapVec3 = [
      f32(normalizedInput[0] - f32(normal[0] * dot3(normal, normalizedInput))),
      f32(normalizedInput[1] - f32(normal[1] * dot3(normal, normalizedInput))),
      f32(normalizedInput[2] - f32(normal[2] * dot3(normal, normalizedInput))),
    ];
    tangent = safeNormalize(projected, perpendicularTangent(normal));
  } else {
    tangent = perpendicularTangent(normal);
  }

  const handedness = signOrPositive(input.tangentHandedness) * signOrPositive(input.modelOrientationSign);
  const bitangentBase = cross3(normal, tangent);
  const bitangent: TerraGltfNormalMapVec3 = [
    f32(bitangentBase[0] * handedness),
    f32(bitangentBase[1] * handedness),
    f32(bitangentBase[2] * handedness),
  ];
  const mapped: TerraGltfNormalMapVec3 = [
    f32(f32(tangent[0] * tangentNormal[0]) + f32(bitangent[0] * tangentNormal[1]) + f32(normal[0] * tangentNormal[2])),
    f32(f32(tangent[1] * tangentNormal[0]) + f32(bitangent[1] * tangentNormal[1]) + f32(normal[1] * tangentNormal[2])),
    f32(f32(tangent[2] * tangentNormal[0]) + f32(bitangent[2] * tangentNormal[1]) + f32(normal[2] * tangentNormal[2])),
  ];
  return safeNormalize(mapped, normal);
}

export const TERRA_GLTF_NORMAL_MAP_WGSL = `
const TERRA_NORMAL_MIN_MAGNITUDE: f32 = 1.0e-20;
const TERRA_NORMAL_MAX_COMPONENT: f32 = 8.5070586659632215e37;

fn terraNormalFiniteScalar(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u &&
    abs(value) <= TERRA_NORMAL_MAX_COMPONENT;
}

fn terraNormalFinite3(value: vec3<f32>) -> bool {
  return terraNormalFiniteScalar(value.x) &&
    terraNormalFiniteScalar(value.y) &&
    terraNormalFiniteScalar(value.z);
}

fn terraNormalSafeNormalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  if (!terraNormalFinite3(value)) { return fallback; }
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale >= TERRA_NORMAL_MIN_MAGNITUDE)) { return fallback; }
  let scaled = value / scale;
  let squaredLength = dot(scaled, scaled);
  if (!(squaredLength > 0.0) || !terraNormalFiniteScalar(squaredLength)) { return fallback; }
  let result = scaled * inverseSqrt(squaredLength);
  if (!terraNormalFinite3(result)) { return fallback; }
  return result;
}

fn terraNormalPerpendicularTangent(normal: vec3<f32>) -> vec3<f32> {
  var reference = vec3<f32>(0.0, 1.0, 0.0);
  if (abs(normal.z) < 0.9) { reference = vec3<f32>(0.0, 0.0, 1.0); }
  return terraNormalSafeNormalize(cross(reference, normal), vec3<f32>(1.0, 0.0, 0.0));
}

fn terraNormalSignOrPositive(value: f32) -> f32 {
  if (terraNormalFiniteScalar(value) && value < 0.0) { return -1.0; }
  return 1.0;
}

// encodedSample is linear sampled RGB, worldNormal is inverse-transpose transformed,
// worldTangent is model-linear transformed, and modelOrientationSign reflects a mirrored transform.
fn terraDecodeNormalMap(
  encodedSample: vec3<f32>,
  normalScale: f32,
  worldNormal: vec3<f32>,
  worldTangent: vec3<f32>,
  tangentHandedness: f32,
  modelOrientationSign: f32,
) -> vec3<f32> {
  let normal = terraNormalSafeNormalize(worldNormal, vec3<f32>(0.0, 0.0, 1.0));
  if (!terraNormalFiniteScalar(normalScale)) { return normal; }

  var tangentSample = vec3<f32>(0.0, 0.0, 1.0);
  if (terraNormalFinite3(encodedSample)) {
    tangentSample = clamp(encodedSample, vec3<f32>(0.0), vec3<f32>(1.0)) * 2.0 - vec3<f32>(1.0);
  }
  let tangentNormal = terraNormalSafeNormalize(
    vec3<f32>(tangentSample.xy * normalScale, tangentSample.z),
    vec3<f32>(0.0, 0.0, 1.0),
  );

  var tangent = terraNormalPerpendicularTangent(normal);
  if (terraNormalFinite3(worldTangent)) {
    let normalizedTangent = terraNormalSafeNormalize(worldTangent, tangent);
    let projected = normalizedTangent - normal * dot(normal, normalizedTangent);
    tangent = terraNormalSafeNormalize(projected, tangent);
  }
  let handedness = terraNormalSignOrPositive(tangentHandedness) *
    terraNormalSignOrPositive(modelOrientationSign);
  let bitangent = cross(normal, tangent) * handedness;
  let mapped = tangent * tangentNormal.x + bitangent * tangentNormal.y + normal * tangentNormal.z;
  return terraNormalSafeNormalize(mapped, normal);
}
`;

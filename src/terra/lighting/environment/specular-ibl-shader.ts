import {
  MAX_SPECULAR_FACE_SIZE,
  MAX_SPECULAR_SAMPLES,
} from './specular-ibl.ts';

/**
 * Binding contract for opt-in specular IBL variants. Group 0 already holds
 * scene/SH at bindings 0–1 and optional directional shadow data at binding 2.
 * Reuse group 0 so the combined viewer pipeline stays within four groups.
 */
export const TERRA_SPECULAR_IBL_BINDINGS = Object.freeze({
  group: 0,
  environmentCube: 3,
  environmentSampler: 4,
  brdfLut: 5,
  brdfSampler: 6,
  controls: 7,
  requiredBindGroupCount: 4,
});

export const TERRA_SPECULAR_IBL_ROUGHNESS_ALPHA_FLOORS = Object.freeze({
  prototype: 1e-4,
  viewerDirectPbr: 2.5e-3,
  /** The direct and prototype GGX alpha floors agree at and above this perceptual roughness. */
  agreementFromPerceptualRoughness: 0.05,
});

export const TERRA_SPECULAR_IBL_ROUGHNESS_NOTE =
  'The prototype LUT/prefilter alpha floor is 1e-4, while viewer direct GGX uses 2.5e-3; their roughness models differ below perceptual roughness 0.05.';

export const TERRA_SPECULAR_IBL_OCCLUSION_POLICY =
  'Specular IBL is not multiplied by material occlusion or screen-space AO; those remain diffuse-only until a specular-occlusion model is added.';

export const TERRA_SPECULAR_IBL_COLOR_TRANSFORM_ID =
  'radiance-standard-rgb-to-linear-srgb-preserve-xyz-no-adaptation-v1';

/** Rotate a reflection lookup by the inverse of the diffuse environment's +Y content rotation. */
export function rotateTerraSpecularReflectionForEnvironmentYaw(
  direction: readonly [number, number, number],
  environmentYawRadians: number,
): [number, number, number] {
  if (direction.length !== 3 || !direction.every(Number.isFinite) || !Number.isFinite(environmentYawRadians)) {
    throw new TerraSpecularIblShaderError('Reflection direction and environment yaw must be finite.');
  }
  const cosine = Math.cos(environmentYawRadians);
  const sine = Math.sin(environmentYawRadians);
  return [
    cosine * direction[0] - sine * direction[2],
    direction[1],
    sine * direction[0] + cosine * direction[2],
  ];
}

/** Return null for a back-facing view, while preserving the valid grazing endpoint at exactly N·V = 0. */
export function resolveTerraSpecularIblNoV(
  normalInput: readonly [number, number, number],
  viewInput: readonly [number, number, number],
): number | null {
  if (normalInput.length !== 3 || viewInput.length !== 3 ||
      !normalInput.every(Number.isFinite) || !viewInput.every(Number.isFinite)) {
    throw new TerraSpecularIblShaderError('Normal and view vectors must be finite vec3 values.');
  }
  const normalScale = Math.max(Math.abs(normalInput[0]), Math.abs(normalInput[1]), Math.abs(normalInput[2]));
  const viewScale = Math.max(Math.abs(viewInput[0]), Math.abs(viewInput[1]), Math.abs(viewInput[2]));
  if (normalScale === 0 || viewScale === 0) {
    throw new TerraSpecularIblShaderError('Normal and view vectors must be nonzero.');
  }
  const normal = normalInput.map((value) => value / normalScale);
  const view = viewInput.map((value) => value / viewScale);
  const normalLength = Math.hypot(normal[0]!, normal[1]!, normal[2]!);
  const viewLength = Math.hypot(view[0]!, view[1]!, view[2]!);
  const rawNoV = (
    normal[0]! * view[0]! + normal[1]! * view[1]! + normal[2]! * view[2]!
  ) / (normalLength * viewLength);
  if (rawNoV < 0) return null;
  return Math.min(rawNoV, 1);
}

export interface TerraSpecularIblDeviceLimits {
  readonly maxBindGroups: number;
  readonly maxTextureDimension2D: number;
  readonly maxTextureArrayLayers: number;
}

export interface TerraSpecularIblTextureRequest {
  readonly faceSize: number;
  readonly mipCount: number;
  readonly brdfWidth: number;
  readonly brdfHeight: number;
}

/** GPU-resident rgba16float payload and total bytes submitted through padded writeTexture rows. */
export interface TerraSpecularIblTextureFootprint {
  readonly cubeTextureBytes: number;
  readonly brdfTextureBytes: number;
  readonly totalTextureBytes: number;
  readonly cubeUploadBytes: number;
  readonly brdfUploadBytes: number;
  readonly totalUploadBytes: number;
}

export class TerraSpecularIblShaderError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraSpecularIblShaderError';
  }
}

function assertSafeIntegerInRange(value: unknown, label: string, minimum: number, maximum: number): asserts value is number {
  if (!Number.isSafeInteger(value) || (value as number) < minimum || (value as number) > maximum) {
    throw new TerraSpecularIblShaderError(label + ' must be a safe integer in [' + minimum + ', ' + maximum + '].');
  }
}

/** Validate all texture dimensions/layers and the four-group combined viewer pipeline contract before allocation. */
export function validateTerraSpecularIblDeviceLimits(
  limits: TerraSpecularIblDeviceLimits,
  request: TerraSpecularIblTextureRequest,
): void {
  if (!limits || !request) throw new TerraSpecularIblShaderError('Device limits and texture request are required.');
  assertSafeIntegerInRange(limits.maxBindGroups, 'maxBindGroups', 1, Number.MAX_SAFE_INTEGER);
  assertSafeIntegerInRange(limits.maxTextureDimension2D, 'maxTextureDimension2D', 1, Number.MAX_SAFE_INTEGER);
  assertSafeIntegerInRange(limits.maxTextureArrayLayers, 'maxTextureArrayLayers', 1, Number.MAX_SAFE_INTEGER);
  assertSafeIntegerInRange(request.faceSize, 'cube face size', 1, MAX_SPECULAR_FACE_SIZE);
  assertSafeIntegerInRange(request.mipCount, 'cube mip count', 1, Math.floor(Math.log2(request.faceSize)) + 1);
  assertSafeIntegerInRange(request.brdfWidth, 'BRDF LUT width', 2, 512);
  assertSafeIntegerInRange(request.brdfHeight, 'BRDF LUT height', 2, 512);
  if (limits.maxBindGroups < TERRA_SPECULAR_IBL_BINDINGS.requiredBindGroupCount) {
    throw new TerraSpecularIblShaderError(
      'Specular IBL requires the existing four-group viewer pipeline; keep the baseline path when maxBindGroups is lower.',
    );
  }
  if (limits.maxTextureArrayLayers < 6) {
    throw new TerraSpecularIblShaderError('Specular IBL requires six cubemap array layers.');
  }
  if (request.faceSize > limits.maxTextureDimension2D ||
      request.brdfWidth > limits.maxTextureDimension2D ||
      request.brdfHeight > limits.maxTextureDimension2D) {
    throw new TerraSpecularIblShaderError('Specular IBL texture dimensions exceed maxTextureDimension2D.');
  }
}

/** Alias emphasizing that capability failure should keep the baseline viewer path active. */
export function assertTerraSpecularIblDeviceLimits(
  limits: TerraSpecularIblDeviceLimits,
  request: TerraSpecularIblTextureRequest,
): void {
  validateTerraSpecularIblDeviceLimits(limits, request);
}

function alignedRowBytes(width: number): number {
  return Math.ceil(width * 8 / 256) * 256;
}

/**
 * Calculate exact rgba16float texture storage plus padded writeTexture traffic.
 * This excludes CPU prefilter arrays, decoded source pixels, temporary row
 * buffers, old+candidate overlap, and driver allocation overhead.
 */
export function estimateTerraSpecularIblTextureFootprint(
  request: TerraSpecularIblTextureRequest,
): TerraSpecularIblTextureFootprint {
  if (!request) throw new TerraSpecularIblShaderError('Texture request is required.');
  assertSafeIntegerInRange(request.faceSize, 'cube face size', 1, MAX_SPECULAR_FACE_SIZE);
  assertSafeIntegerInRange(request.mipCount, 'cube mip count', 1, Math.floor(Math.log2(request.faceSize)) + 1);
  assertSafeIntegerInRange(request.brdfWidth, 'BRDF LUT width', 2, 512);
  assertSafeIntegerInRange(request.brdfHeight, 'BRDF LUT height', 2, 512);
  let cubeTexels = 0;
  let cubeUploadBytes = 0;
  for (let mip = 0; mip < request.mipCount; mip += 1) {
    const size = Math.max(1, request.faceSize >> mip);
    cubeTexels += 6 * size * size;
    cubeUploadBytes += 6 * alignedRowBytes(size) * size;
  }
  const cubeTextureBytes = cubeTexels * 8;
  const brdfTextureBytes = request.brdfWidth * request.brdfHeight * 8;
  const brdfUploadBytes = alignedRowBytes(request.brdfWidth) * request.brdfHeight;
  const values = [cubeTextureBytes, brdfTextureBytes, cubeUploadBytes, brdfUploadBytes];
  if (values.some((value) => !Number.isSafeInteger(value) || value < 0)) {
    throw new TerraSpecularIblShaderError('Specular IBL texture footprint exceeds safe integer range.');
  }
  return Object.freeze({
    cubeTextureBytes,
    brdfTextureBytes,
    totalTextureBytes: cubeTextureBytes + brdfTextureBytes,
    cubeUploadBytes,
    brdfUploadBytes,
    totalUploadBytes: cubeUploadBytes + brdfUploadBytes,
  });
}

const MODEL_BINDING_MARKER = '@group(2) @binding(0) var<uniform> model: ModelUniforms;';
const LINEAR_COLOR_MARKER =
  '  let linearColor = clamp(linearRadiance + emissiveLinear, vec3<f32>(0.0), vec3<f32>(65504.0));';

const SPECULAR_DECLARATIONS = String.raw`
struct TerraSpecularIblControls { values: vec4<f32>, }
@group(0) @binding(3) var terraSpecularEnvironment: texture_cube<f32>;
@group(0) @binding(4) var terraSpecularEnvironmentSampler: sampler;
@group(0) @binding(5) var terraSpecularBrdfLut: texture_2d<f32>;
@group(0) @binding(6) var terraSpecularBrdfSampler: sampler;
@group(0) @binding(7) var<uniform> terraSpecularIblControls: TerraSpecularIblControls;

fn terraSpecularIblNormalize(value: vec3<f32>, fallback: vec3<f32>) -> vec3<f32> {
  let lengthSquared = dot(value, value);
  if (lengthSquared <= 1e-20) { return fallback; }
  return value * inverseSqrt(lengthSquared);
}

fn terraRadianceStandardRgbToLinearSrgb(radiance: vec3<f32>) -> vec3<f32> {
  // Preserve XYZ without chromatic adaptation; do not clamp out-of-gamut channels here.
  return vec3<f32>(
    dot(vec3<f32>(1.24674125, -0.0417652466, 0.0), radiance),
    0.948278923 * radiance.y,
    dot(vec3<f32>(0.0, 0.0111834121, 0.897441223), radiance),
  );
}

fn terraSpecularIblRotateY(direction: vec3<f32>, environmentYaw: f32) -> vec3<f32> {
  // Diffuse SH rotates environment content by +yaw, so cube lookup uses the inverse rotation.
  let inverseYaw = -environmentYaw;
  let cosine = cos(inverseYaw);
  let sine = sin(inverseYaw);
  return vec3<f32>(
    cosine * direction.x + sine * direction.z,
    direction.y,
    -sine * direction.x + cosine * direction.z,
  );
}

fn terraEvaluateSpecularIbl(
  normalInput: vec3<f32>,
  viewInput: vec3<f32>,
  roughnessInput: f32,
  f0: vec3<f32>,
) -> vec3<f32> {
  let normal = terraSpecularIblNormalize(normalInput, vec3<f32>(0.0, 0.0, 1.0));
  let viewDirection = terraSpecularIblNormalize(viewInput, vec3<f32>(0.0, 0.0, 1.0));
  let rawNoV = dot(normal, viewDirection);
  if (rawNoV < 0.0) { return vec3<f32>(0.0); }
  let noV = clamp(rawNoV, 0.0, 1.0);
  let roughness = clamp(roughnessInput, 0.0, 1.0);
  let reflection = terraSpecularIblRotateY(
    2.0 * dot(normal, viewDirection) * normal - viewDirection,
    terraSpecularIblControls.values.y,
  );
  let maxMip = max(terraSpecularIblControls.values.z, 0.0);
  let environmentRadiance = textureSampleLevel(
    terraSpecularEnvironment,
    terraSpecularEnvironmentSampler,
    reflection,
    roughness * maxMip,
  ).rgb;
  let environment = terraRadianceStandardRgbToLinearSrgb(environmentRadiance);
  let lutDimensions = vec2<f32>(textureDimensions(terraSpecularBrdfLut, 0));
  let lutUv = vec2<f32>(
    clamp(noV, 0.5 / lutDimensions.x, 1.0 - 0.5 / lutDimensions.x),
    (roughness * (lutDimensions.y - 1.0) + 0.5) / lutDimensions.y,
  );
  let dfg = textureSampleLevel(terraSpecularBrdfLut, terraSpecularBrdfSampler, lutUv, 0.0).rg;
  return environment * (f0 * dfg.x + vec3<f32>(dfg.y));
}
`;

const SPECULAR_FRAGMENT_ADDITION = `  if (terraSpecularIblControls.values.x > 0.5) {
    let specularF0 = mix(vec3<f32>(0.04), max(baseColorLinear, vec3<f32>(0.0)), metallic);
    // Deliberately unoccluded: material AO and SSAO remain diffuse-only.
    linearRadiance += terraEvaluateSpecularIbl(normal, normalizedView, roughness, specularF0);
  }
`;

/**
 * Compose an opt-in viewer-like WGSL variant. It does not alter the input
 * source; callers provide their own matching group-0 layout and bind group.
 * The expected local names and insertion points are validated so a stale base
 * shader fails at setup rather than silently omitting specular IBL.
 */
function countOccurrences(source: string, marker: string): number {
  return source.split(marker).length - 1;
}

function hasGroupZeroBinding(source: string, binding: number): boolean {
  return new RegExp('@group\\s*\\(\\s*0\\s*\\)\\s*@binding\\s*\\(\\s*' + binding + '\\s*\\)').test(source);
}

export function withTerraSpecularIbl(shader: string): string {
  if (typeof shader !== 'string' || shader.length === 0) {
    throw new TerraSpecularIblShaderError('Base shader must be a non-empty WGSL string.');
  }
  if (!shader.includes(MODEL_BINDING_MARKER) || !shader.includes(LINEAR_COLOR_MARKER)) {
    throw new TerraSpecularIblShaderError('Base shader is missing specular IBL composition markers.');
  }
  if (countOccurrences(shader, MODEL_BINDING_MARKER) !== 1 ||
      countOccurrences(shader, LINEAR_COLOR_MARKER) !== 1) {
    throw new TerraSpecularIblShaderError('Base shader must contain each specular IBL insertion marker exactly once.');
  }
  if ([3, 4, 5, 6, 7].some((binding) => hasGroupZeroBinding(shader, binding))) {
    throw new TerraSpecularIblShaderError('Base shader already uses a reserved specular IBL group-zero binding.');
  }
  if (!shader.includes('  var linearRadiance = direct;') ||
      !shader.includes('  let baseColorLinear =') ||
      !shader.includes('  let normalizedView =') ||
      !shader.includes('  let roughness =') ||
      !shader.includes('  let metallic =')) {
    throw new TerraSpecularIblShaderError('Base shader is missing the metallic-roughness fragment inputs needed by specular IBL.');
  }
  const withDeclarations = shader.replace(
    MODEL_BINDING_MARKER,
    MODEL_BINDING_MARKER + '\n' + SPECULAR_DECLARATIONS,
  );
  return withDeclarations.replace(
    LINEAR_COLOR_MARKER,
    SPECULAR_FRAGMENT_ADDITION + LINEAR_COLOR_MARKER,
  );
}

/** Maximum sample work accepted by the recommended viewer profile, not a universal device capability. */
export const TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE = Object.freeze({
  faceSize: 32,
  prefilterSamples: 64,
  brdfWidth: 64,
  brdfHeight: 64,
  brdfSamples: 128,
});

export function estimateTerraSpecularIblRecommendedSampleWork(): number {
  const { faceSize, prefilterSamples, brdfWidth, brdfHeight, brdfSamples } =
    TERRA_SPECULAR_IBL_RECOMMENDED_PROFILE;
  return estimateTerraSpecularIblSampleWork({
    faceSize,
    mipCount: Math.floor(Math.log2(faceSize)) + 1,
    prefilterSamples,
    brdfWidth,
    brdfHeight,
    brdfSamples,
  });
}

export const MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK = 4_000_000;

export interface TerraSpecularIblSampleWorkRequest {
  readonly faceSize: number;
  readonly mipCount: number;
  readonly prefilterSamples: number;
  readonly brdfWidth: number;
  readonly brdfHeight: number;
  readonly brdfSamples: number;
}

/** Conservative count of base-level lookups plus GGX and DFG integration iterations. */
export function estimateTerraSpecularIblSampleWork(request: TerraSpecularIblSampleWorkRequest): number {
  if (!request) throw new TerraSpecularIblShaderError('Sample-work request is required.');
  assertSafeIntegerInRange(request.faceSize, 'cube face size', 1, MAX_SPECULAR_FACE_SIZE);
  assertSafeIntegerInRange(
    request.mipCount,
    'cube mip count',
    1,
    Math.floor(Math.log2(request.faceSize)) + 1,
  );
  assertSafeIntegerInRange(request.prefilterSamples, 'prefilter samples', 1, MAX_SPECULAR_SAMPLES);
  assertSafeIntegerInRange(request.brdfWidth, 'BRDF LUT width', 2, 512);
  assertSafeIntegerInRange(request.brdfHeight, 'BRDF LUT height', 2, 512);
  assertSafeIntegerInRange(request.brdfSamples, 'BRDF samples', 1, MAX_SPECULAR_SAMPLES);

  let baseTexels = 0;
  let filteredTexels = 0;
  for (let mip = 0; mip < request.mipCount; mip += 1) {
    const size = Math.max(1, request.faceSize >> mip);
    if (mip === 0) baseTexels = 6 * size * size;
    else filteredTexels += 6 * size * size;
  }
  const work = baseTexels +
    filteredTexels * request.prefilterSamples +
    request.brdfWidth * request.brdfHeight * request.brdfSamples;
  if (!Number.isSafeInteger(work)) {
    throw new TerraSpecularIblShaderError('Requested split-sum sample work exceeds safe integer range.');
  }
  return work;
}

export function assertTerraSpecularIblSampleWork(request: TerraSpecularIblSampleWorkRequest): void {
  const work = estimateTerraSpecularIblSampleWork(request);
  if (work > MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK) {
    throw new TerraSpecularIblShaderError(
      'Requested split-sum precompute requires ' + work +
      ' sample-work units; limit is ' + MAX_TERRA_SPECULAR_IBL_REQUIRED_SAMPLE_WORK + '.',
    );
  }
}

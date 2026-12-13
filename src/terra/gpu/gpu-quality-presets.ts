/**
 * Pure CPU planning of render quality options against caller-provided WebGPU limits.
 * This module never requests a GPU device, predicts frame rate, or silently truncates
 * scene patch geometry. Candidate scales are 50%, 75%, and 100% of requested size.
 */
export interface TerraGpuQualityLimits {
  readonly maxTextureDimension2D: number;
  readonly maxBufferSize: number;
  readonly maxStorageBufferBindingSize: number;
  readonly maxUniformBufferBindingSize: number;
  readonly maxComputeWorkgroupsPerDimension: number;
  readonly maxStorageBuffersPerShaderStage: number;
  readonly maxSampledTexturesPerShaderStage: number;
  readonly maxStorageTexturesPerShaderStage: number;
}

export interface TerraGpuQualityRequest {
  readonly width: number;
  readonly height: number;
  /** Actual patch count supplied by the caller, before any capacity selection. */
  readonly patchCount: number;
  /** Total patch and blocker triangle count supplied by the caller. */
  readonly triangleCount: number;
}

export interface TerraGpuFeatureSupport {
  readonly supported: boolean;
  readonly reasons: readonly string[];
}

export interface TerraGpuQualityPreset {
  readonly id: 'low' | 'medium' | 'high';
  readonly renderScale: number;
  readonly width: number;
  readonly height: number;
  readonly patchCapacity: number;
  readonly triangleCapacity: number;
  readonly supported: boolean;
  readonly reasons: readonly string[];
  readonly features: {
    readonly textureBloom: TerraGpuFeatureSupport;
    /** Legacy buffer-backed SSAO pass using three storage buffers. */
    readonly bufferSsao: TerraGpuFeatureSupport;
    /** Texture-backed SSAO pass using two sampled textures and one storage texture. */
    readonly textureSsao: TerraGpuFeatureSupport;
    readonly patchGi: TerraGpuFeatureSupport;
  };
}

const BLOOM_MAX_PIXELS = 4_194_304;
const BLOOM_MAX_DIMENSION = 8_192;
const BUFFER_SSAO_MAX_PIXELS = 4_194_304;
const BUFFER_SSAO_UNIFORM_BYTES = 144;
const TEXTURE_SSAO_MAX_PIXELS = 4_194_304;
const TEXTURE_SSAO_UNIFORM_BYTES = 160;
const TEXTURE_SSAO_WORKGROUP = 8;
const PATCH_GI_MAX_PATCHES = 128;
const PATCH_GI_MAX_TRIANGLES = 256;
const PATCH_BYTES = 64;
const TRIANGLE_BYTES = 48;
const OUTPUT_BYTES = 16;
const PARAMS_BYTES = 16;
const SSAO_WORKGROUP = 8;
const PATCH_GI_WORKGROUP = 64;

const PRESET_SPECS = [
  { id: 'low', scale: 0.5, patchCapacity: 32, triangleCapacity: 64 },
  { id: 'medium', scale: 0.75, patchCapacity: 64, triangleCapacity: 128 },
  { id: 'high', scale: 1, patchCapacity: 128, triangleCapacity: 256 },
] as const;

function invalid(message: string): never {
  throw new RangeError('Terra GPU quality plan: ' + message);
}

function requirePositiveInteger(value: number, label: string): void {
  if (!Number.isSafeInteger(value) || value < 1) invalid(label + ' must be a positive safe integer');
}

function validateRequest(request: TerraGpuQualityRequest): void {
  if (!request || typeof request !== 'object') invalid('request must be an object');
  requirePositiveInteger(request.width, 'width');
  requirePositiveInteger(request.height, 'height');
  if (!Number.isSafeInteger(request.patchCount) || request.patchCount < 0) {
    invalid('patchCount must be a non-negative safe integer');
  }
  if (!Number.isSafeInteger(request.triangleCount) || request.triangleCount < 0) {
    invalid('triangleCount must be a non-negative safe integer');
  }
  if (request.patchCount > 0 && request.triangleCount < request.patchCount) {
    invalid('triangleCount cannot be smaller than patchCount');
  }
}

function validateLimits(limits: TerraGpuQualityLimits): void {
  if (!limits || typeof limits !== 'object') invalid('limits must be an object');
  for (const [name, value] of Object.entries(limits)) {
    if (!Number.isSafeInteger(value) || value < 1) invalid(name + ' must be a positive safe integer');
  }
}

function support(reasons: string[]): TerraGpuFeatureSupport {
  return { supported: reasons.length === 0, reasons };
}

function bloomSupport(width: number, height: number, limits: TerraGpuQualityLimits): TerraGpuFeatureSupport {
  const reasons: string[] = [];
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels)) reasons.push('pixel count is not a safe integer');
  if (width > BLOOM_MAX_DIMENSION || height > BLOOM_MAX_DIMENSION) {
    reasons.push('texture-backed bloom supports at most 8192 pixels per dimension');
  }
  if (width > limits.maxTextureDimension2D || height > limits.maxTextureDimension2D) {
    reasons.push('dimensions exceed device maxTextureDimension2D');
  }
  if (pixels > BLOOM_MAX_PIXELS) reasons.push('texture-backed bloom exceeds its 4,194,304-pixel cap');
  return support(reasons);
}

function bufferSsaoSupport(width: number, height: number, limits: TerraGpuQualityLimits): TerraGpuFeatureSupport {
  const reasons: string[] = [];
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels)) {
    reasons.push('pixel count is not a safe integer');
    return support(reasons);
  }
  if (pixels > BUFFER_SSAO_MAX_PIXELS) reasons.push('buffer SSAO exceeds its 4,194,304-pixel cap');
  const depthBytes = pixels * 4;
  const normalBytes = pixels * 16;
  const outputBytes = pixels * 4;
  const largest = Math.max(depthBytes, normalBytes, outputBytes);
  if (largest > limits.maxBufferSize) reasons.push('buffer SSAO buffers exceed device maxBufferSize');
  if (largest > limits.maxStorageBufferBindingSize) reasons.push('buffer SSAO exceeds maxStorageBufferBindingSize');
  if (BUFFER_SSAO_UNIFORM_BYTES > limits.maxUniformBufferBindingSize) {
    reasons.push('buffer SSAO uniforms exceed maxUniformBufferBindingSize');
  }
  if (Math.max(Math.ceil(width / SSAO_WORKGROUP), Math.ceil(height / SSAO_WORKGROUP)) >
      limits.maxComputeWorkgroupsPerDimension) {
    reasons.push('buffer SSAO dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (limits.maxStorageBuffersPerShaderStage < 3) {
    reasons.push('buffer SSAO requires three storage buffers per compute stage');
  }
  return support(reasons);
}

function textureSsaoSupport(width: number, height: number, limits: TerraGpuQualityLimits): TerraGpuFeatureSupport {
  const reasons: string[] = [];
  const pixels = width * height;
  if (!Number.isSafeInteger(pixels)) {
    reasons.push('pixel count is not a safe integer');
    return support(reasons);
  }
  if (width > limits.maxTextureDimension2D || height > limits.maxTextureDimension2D) {
    reasons.push('texture SSAO dimensions exceed maxTextureDimension2D');
  }
  if (pixels > TEXTURE_SSAO_MAX_PIXELS) {
    reasons.push('texture SSAO exceeds its 4,194,304-pixel cap');
  }
  if (TEXTURE_SSAO_UNIFORM_BYTES > limits.maxBufferSize) {
    reasons.push('texture SSAO uniforms exceed device maxBufferSize');
  }
  if (TEXTURE_SSAO_UNIFORM_BYTES > limits.maxUniformBufferBindingSize) {
    reasons.push('texture SSAO uniforms exceed maxUniformBufferBindingSize');
  }
  if (Math.max(Math.ceil(width / TEXTURE_SSAO_WORKGROUP), Math.ceil(height / TEXTURE_SSAO_WORKGROUP)) >
      limits.maxComputeWorkgroupsPerDimension) {
    reasons.push('texture SSAO dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (limits.maxSampledTexturesPerShaderStage < 2) {
    reasons.push('texture SSAO requires two sampled textures per compute stage');
  }
  if (limits.maxStorageTexturesPerShaderStage < 1) {
    reasons.push('texture SSAO requires one storage texture per compute stage');
  }
  return support(reasons);
}

function patchGiSupport(
  requestedPatches: number,
  requestedTriangles: number,
  patchCapacity: number,
  triangleCapacity: number,
  limits: TerraGpuQualityLimits,
): TerraGpuFeatureSupport {
  const reasons: string[] = [];
  if (requestedPatches < 1) reasons.push('patch GI requires at least one patch');
  if (requestedPatches > PATCH_GI_MAX_PATCHES) reasons.push('patch count exceeds hard limit 128');
  if (requestedTriangles > PATCH_GI_MAX_TRIANGLES) reasons.push('triangle count exceeds hard limit 256');
  if (requestedPatches > patchCapacity) reasons.push('patch count exceeds this preset capacity');
  if (requestedTriangles > triangleCapacity) reasons.push('triangle count exceeds this preset capacity');
  const patchBytes = patchCapacity * PATCH_BYTES;
  const triangleBytes = Math.max(1, triangleCapacity) * TRIANGLE_BYTES;
  const outputBytes = patchCapacity * OUTPUT_BYTES;
  const largest = Math.max(patchBytes, triangleBytes, outputBytes);
  if (largest > limits.maxBufferSize) reasons.push('patch GI buffers exceed device maxBufferSize');
  if (largest > limits.maxStorageBufferBindingSize) {
    reasons.push('patch GI buffers exceed maxStorageBufferBindingSize');
  }
  if (PARAMS_BYTES > limits.maxUniformBufferBindingSize) {
    reasons.push('patch GI counts exceed maxUniformBufferBindingSize');
  }
  if (Math.ceil(patchCapacity / PATCH_GI_WORKGROUP) > limits.maxComputeWorkgroupsPerDimension) {
    reasons.push('patch GI dispatch exceeds maxComputeWorkgroupsPerDimension');
  }
  if (limits.maxStorageBuffersPerShaderStage < 3) {
    reasons.push('patch GI requires three storage buffers per compute stage');
  }
  return support(reasons);
}

/**
 * Return every fixed preset with per-feature support and explicit rejection reasons.
 * The preset-level supported flag covers textureBloom, textureSsao, and patchGi;
 * bufferSsao is a separately reported legacy alternative. This planner makes no
 * FPS or runtime claim. Patch geometry is never dropped to make a preset fit.
 */
export function planTerraGpuQualityPresets(
  request: TerraGpuQualityRequest,
  limits: TerraGpuQualityLimits,
): readonly TerraGpuQualityPreset[] {
  validateRequest(request);
  validateLimits(limits);
  return PRESET_SPECS.map((spec) => {
    const width = Math.max(1, Math.ceil(request.width * spec.scale));
    const height = Math.max(1, Math.ceil(request.height * spec.scale));
    const bloom = bloomSupport(width, height, limits);
    const bufferSsao = bufferSsaoSupport(width, height, limits);
    const textureSsao = textureSsaoSupport(width, height, limits);
    const patchGi = patchGiSupport(
      request.patchCount,
      request.triangleCount,
      spec.patchCapacity,
      spec.triangleCapacity,
      limits,
    );
    const reasons = [
      ...bloom.reasons.map((reason) => 'textureBloom: ' + reason),
      ...textureSsao.reasons.map((reason) => 'textureSsao: ' + reason),
      ...patchGi.reasons.map((reason) => 'patchGi: ' + reason),
    ];
    return {
      id: spec.id,
      renderScale: spec.scale,
      width,
      height,
      patchCapacity: spec.patchCapacity,
      triangleCapacity: spec.triangleCapacity,
      supported: reasons.length === 0,
      reasons,
      features: { textureBloom: bloom, bufferSsao, textureSsao, patchGi },
    };
  });
}

/**
 * Experimental diffuse image-based lighting from a linear-HDR equirectangular map.
 *
 * The projection uses nine orthonormal real SH basis functions (bands l <= 2)
 * in the documented Terra Y-up order. Coefficients represent incoming radiance;
 * evaluateDiffuseIrradianceSH applies the clamped-cosine convolution factors.
 * This is a low-frequency approximation, not a visibility or GI solution.
 */
export const TERRA_DIFFUSE_SH_COEFFICIENTS = 9;
export const TERRA_DIFFUSE_SH_RGB_FLOATS = TERRA_DIFFUSE_SH_COEFFICIENTS * 3;
export const MAX_DIFFUSE_ENVIRONMENT_PIXELS = 4_194_304;

const TWO_PI = Math.PI * 2;
const SH_C0 = 0.28209479177387814;
const SH_C1 = 0.4886025119029199;
const SH_C2_CROSS = 1.0925484305920792;
const SH_C2_ZONAL = 0.31539156525252005;
const SH_C2_DIFF = 0.5462742152960396;
const COSINE_BAND_FACTORS = [Math.PI, (2 * Math.PI) / 3, Math.PI / 4] as const;

export interface DiffuseEnvironmentSH {
  /** Nine interleaved RGB radiance coefficients, in Terra Y-up real SH order. */
  readonly coefficients: Float64Array;
  readonly sourceWidth: number;
  readonly sourceHeight: number;
  readonly yawRadians: number;
}

export type Vec3 = readonly [number, number, number];

function validateDimensions(width: number, height: number): void {
  if (!Number.isSafeInteger(width) || width < 1 || !Number.isSafeInteger(height) || height < 1) {
    throw new RangeError('Diffuse IBL dimensions must be positive safe integers.');
  }
  if (width * height > MAX_DIFFUSE_ENVIRONMENT_PIXELS) {
    throw new RangeError(
      `Diffuse IBL map exceeds the ${MAX_DIFFUSE_ENVIRONMENT_PIXELS}-pixel safety limit.`,
    );
  }
}

function basisForDirection(x: number, y: number, z: number): readonly number[] {
  return [
    SH_C0,
    SH_C1 * z,
    SH_C1 * y,
    SH_C1 * x,
    SH_C2_CROSS * x * z,
    SH_C2_CROSS * z * y,
    SH_C2_ZONAL * (3 * y * y - 1),
    SH_C2_CROSS * x * y,
    SH_C2_DIFF * (x * x - z * z),
  ];
}

function normalizeDirection(direction: Vec3): Vec3 {
  if (!direction.every(Number.isFinite)) throw new RangeError('Diffuse IBL direction must be finite.');
  const length = Math.hypot(direction[0], direction[1], direction[2]);
  if (length <= 1e-12) throw new RangeError('Diffuse IBL direction must be non-zero.');
  return [direction[0] / length, direction[1] / length, direction[2] / length];
}

function validateEnvironment(
  linearRgb: Float32Array,
  width: number,
  height: number,
  yawRadians: number,
): void {
  validateDimensions(width, height);
  if (!(linearRgb instanceof Float32Array)) {
    throw new TypeError('Diffuse IBL input must be Float32Array linear RGB radiance.');
  }
  const expectedLength = width * height * 3;
  if (linearRgb.length !== expectedLength) {
    throw new RangeError(`Diffuse IBL expected ${expectedLength} RGB floats, got ${linearRgb.length}.`);
  }
  if (!Number.isFinite(yawRadians)) throw new RangeError('Diffuse IBL yaw must be finite.');
  for (let index = 0; index < linearRgb.length; index += 1) {
    const value = linearRgb[index]!;
    if (!Number.isFinite(value) || value < 0) {
      throw new RangeError(`Diffuse IBL radiance at float ${index} must be finite and non-negative.`);
    }
  }
}

/**
 * Return the direction at an equirectangular texel center.
 * The image top is +Y; its center column (phi=0) points +X. A positive yaw
 * rotates environment content about +Y using the right-handed Y rotation.
 */
export function equirectangularPixelDirection(
  column: number,
  row: number,
  width: number,
  height: number,
  yawRadians = 0,
): Vec3 {
  validateDimensions(width, height);
  if (!Number.isSafeInteger(column) || column < 0 || column >= width ||
      !Number.isSafeInteger(row) || row < 0 || row >= height) {
    throw new RangeError('Equirectangular texel coordinates are outside the image.');
  }
  if (!Number.isFinite(yawRadians)) throw new RangeError('Diffuse IBL yaw must be finite.');
  const theta = Math.PI * (row + 0.5) / height;
  const phi = TWO_PI * (column + 0.5) / width - Math.PI;
  const sinTheta = Math.sin(theta);
  const localX = sinTheta * Math.cos(phi);
  const localY = Math.cos(theta);
  const localZ = sinTheta * Math.sin(phi);
  const cosine = Math.cos(yawRadians);
  const sine = Math.sin(yawRadians);
  return [
    cosine * localX + sine * localZ,
    localY,
    -sine * localX + cosine * localZ,
  ];
}

/**
 * Build Terra's deterministic linear-HDR procedural studio environment.
 * Values are radiance (not display encoded): a soft sky gradient plus one
 * broad high-intensity source and a low-frequency colored fill. This is a
 * test/viewer source, not a measured real-world environment.
 */
export function createTerraProceduralDiffuseEnvironment(
  width = 128,
  height = 64,
): { readonly width: number; readonly height: number; readonly linearRgb: Float32Array } {
  validateDimensions(width, height);
  const sun = normalizeDirection([0.25, 0.88, -0.4]);
  const linearRgb = new Float32Array(width * height * 3);
  for (let row = 0; row < height; row += 1) {
    for (let column = 0; column < width; column += 1) {
      const [x, y, z] = equirectangularPixelDirection(column, row, width, height);
      const source = Math.max(x * sun[0] + y * sun[1] + z * sun[2], 0);
      const sky = Math.max(y, 0);
      const index = (row * width + column) * 3;
      linearRgb[index] = 0.12 + 24 * Math.pow(source, 32) + 0.2 * sky;
      linearRgb[index + 1] = 0.15 + 17 * Math.pow(source, 32) + 0.35 * sky;
      linearRgb[index + 2] = 0.2 + 10 * Math.pow(source, 32) + 0.65 * sky;
    }
  }
  return { width, height, linearRgb };
}

/** Exact solid angle of one texel in an equirectangular image row. */
export function equirectangularTexelSolidAngle(row: number, width: number, height: number): number {
  validateDimensions(width, height);
  if (!Number.isSafeInteger(row) || row < 0 || row >= height) {
    throw new RangeError('Equirectangular row is outside the image.');
  }
  const theta0 = Math.PI * row / height;
  const theta1 = Math.PI * (row + 1) / height;
  return (TWO_PI / width) * (Math.cos(theta0) - Math.cos(theta1));
}

/**
 * Project linear radiance samples into nine real spherical harmonics.
 * Texel values are sampled at their centers and weighted by exact texel area;
 * this still is finite-resolution midpoint quadrature and converges with map
 * resolution rather than being exact for every non-constant basis function.
 */
export function projectDiffuseEnvironmentSH(
  linearRgb: Float32Array,
  width: number,
  height: number,
  options: { yawRadians?: number } = {},
): DiffuseEnvironmentSH {
  const yawRadians = options.yawRadians ?? 0;
  validateEnvironment(linearRgb, width, height, yawRadians);
  const coefficients = new Float64Array(TERRA_DIFFUSE_SH_RGB_FLOATS);
  const cosine = Math.cos(yawRadians);
  const sine = Math.sin(yawRadians);

  for (let row = 0; row < height; row += 1) {
    const theta0 = Math.PI * row / height;
    const theta1 = Math.PI * (row + 1) / height;
    const solidAngle = (TWO_PI / width) * (Math.cos(theta0) - Math.cos(theta1));
    const theta = Math.PI * (row + 0.5) / height;
    const sinTheta = Math.sin(theta);
    const y = Math.cos(theta);
    for (let column = 0; column < width; column += 1) {
      const phi = TWO_PI * (column + 0.5) / width - Math.PI;
      const localX = sinTheta * Math.cos(phi);
      const localZ = sinTheta * Math.sin(phi);
      const x = cosine * localX + sine * localZ;
      const z = -sine * localX + cosine * localZ;
      const basis = basisForDirection(x, y, z);
      const source = (row * width + column) * 3;
      for (let sh = 0; sh < TERRA_DIFFUSE_SH_COEFFICIENTS; sh += 1) {
        const weight = basis[sh]! * solidAngle;
        const destination = sh * 3;
        coefficients[destination] += linearRgb[source]! * weight;
        coefficients[destination + 1] += linearRgb[source + 1]! * weight;
        coefficients[destination + 2] += linearRgb[source + 2]! * weight;
      }
    }
  }

  for (let index = 0; index < coefficients.length; index += 1) {
    if (!Number.isFinite(coefficients[index]!)) {
      throw new RangeError(`Diffuse IBL coefficient ${index} overflowed.`);
    }
  }
  return { coefficients, sourceWidth: width, sourceHeight: height, yawRadians };
}

/**
 * Evaluate signed cosine-convolved irradiance. A finite SH truncation can ring
 * below zero even for non-negative input; callers must clamp at the shading edge.
 */
export function evaluateDiffuseIrradianceSH(
  environment: DiffuseEnvironmentSH,
  normal: Vec3,
): Float64Array {
  if (!(environment.coefficients instanceof Float64Array) ||
      environment.coefficients.length !== TERRA_DIFFUSE_SH_RGB_FLOATS) {
    throw new TypeError('Diffuse IBL requires exactly nine interleaved RGB SH coefficients.');
  }
  const [x, y, z] = normalizeDirection(normal);
  const basis = basisForDirection(x, y, z);
  const irradiance = new Float64Array(3);
  for (let sh = 0; sh < TERRA_DIFFUSE_SH_COEFFICIENTS; sh += 1) {
    const band = sh === 0 ? 0 : sh <= 3 ? 1 : 2;
    const weight = basis[sh]! * COSINE_BAND_FACTORS[band]!;
    const source = sh * 3;
    irradiance[0] += environment.coefficients[source]! * weight;
    irradiance[1] += environment.coefficients[source + 1]! * weight;
    irradiance[2] += environment.coefficients[source + 2]! * weight;
  }
  return irradiance;
}

/**
 * Lambertian outgoing diffuse radiance, with explicit non-negative irradiance
 * clamping at the shading boundary. Albedo must be linear and in [0, 1].
 */
export function evaluateLambertianEnvironmentRadiance(
  environment: DiffuseEnvironmentSH,
  normal: Vec3,
  linearAlbedo: Vec3,
): Float64Array {
  if (!linearAlbedo.every((value) => Number.isFinite(value) && value >= 0 && value <= 1)) {
    throw new RangeError('Lambertian diffuse albedo must contain finite values in [0, 1].');
  }
  const irradiance = evaluateDiffuseIrradianceSH(environment, normal);
  return Float64Array.from(linearAlbedo, (albedo, channel) => Math.max(irradiance[channel]!, 0) * albedo / Math.PI);
}

/** Pack raw radiance coefficients into nine vec4<f32> elements for a WGSL uniform. */
export function packDiffuseEnvironmentSHForGpu(environment: DiffuseEnvironmentSH): Float32Array {
  if (!(environment.coefficients instanceof Float64Array) ||
      environment.coefficients.length !== TERRA_DIFFUSE_SH_RGB_FLOATS) {
    throw new TypeError('Diffuse IBL requires exactly nine interleaved RGB SH coefficients.');
  }
  const packed = new Float32Array(TERRA_DIFFUSE_SH_COEFFICIENTS * 4);
  for (let index = 0; index < TERRA_DIFFUSE_SH_COEFFICIENTS; index += 1) {
    for (let channel = 0; channel < 3; channel += 1) {
      const value = environment.coefficients[index * 3 + channel]!;
      const floatValue = Math.fround(value);
      if (!Number.isFinite(floatValue)) throw new RangeError('Diffuse IBL coefficient does not fit GPU f32.');
      packed[index * 4 + channel] = floatValue;
    }
  }
  return packed;
}

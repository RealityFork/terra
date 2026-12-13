/**
 * Small screen-space ambient occlusion prototype (SSAO), not global illumination.
 *
 * Input depth uses forward WebGPU normalized-device Z in [0, 1], for a camera
 * looking down view-space -Z. The intended projection is a conventional finite-far
 * perspective or orthographic matrix. Reverse-Z and infinite-far projections are
 * outside the supported contract. Normals are view-space xyz. Projection matrices
 * are column-major and must be inverses within tolerance.
 * The fixed 8-tap hemisphere tests whether sampled scene depth lies in front of
 * a radius-offset sample point. Background and off-screen taps are ignored; a
 * pixel with no valid taps returns AO=1. This is a compact depth heuristic:
 * no temporal accumulation, denoising, thickness reconstruction, or GI.
 */
export const TERRA_SSAO_SAMPLE_COUNT = 8;
export const TERRA_SSAO_MAX_PIXELS = 4_194_304;
const MATRIX_EPSILON = 2e-3;
const HOMOGENEOUS_W_EPSILON = 1e-6;
const DEPTH_BACKGROUND = 1 - 1e-6;

export type Matrix4 = ArrayLike<number>;
export interface SsaoInput {
  readonly width: number;
  readonly height: number;
  /** One WebGPU normalized-device depth value per pixel. 1 is treated as background. */
  readonly depth: Float32Array;
  /** View-space normal xyz, tightly packed (3 floats per pixel). */
  readonly normals: Float32Array;
  /** Column-major view-to-clip transform. */
  readonly projection: Matrix4;
  /** Column-major clip-to-view transform. */
  readonly inverseProjection: Matrix4;
}
export interface SsaoOptions {
  /** Hemisphere sampling radius in view-space units. */
  readonly radius: number;
  /** View-space depth comparison bias, in view-space units. */
  readonly bias: number;
}

function validateMatrix(matrix: Matrix4, name: string): void {
  if (!Array.isArray(matrix) && !(matrix instanceof Float32Array) && !(matrix instanceof Float64Array)) {
    throw new TypeError(`SSAO ${name} must be a 16-value array-like matrix.`);
  }
  if (matrix.length !== 16) throw new RangeError(`SSAO ${name} must contain 16 values.`);
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i])) throw new RangeError(`SSAO ${name}[${i}] must be finite.`);
  }
}

function validateMatrixPair(projection: Matrix4, inverseProjection: Matrix4): void {
  validateMatrix(projection, 'projection');
  validateMatrix(inverseProjection, 'inverseProjection');
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let value = 0;
      for (let k = 0; k < 4; k += 1) value += projection[k * 4 + row]! * inverseProjection[column * 4 + k]!;
      const expected = row === column ? 1 : 0;
      if (!Number.isFinite(value) || Math.abs(value - expected) > MATRIX_EPSILON) {
        throw new RangeError('SSAO projection and inverseProjection must be inverse column-major matrices.');
      }
    }
  }
  const depthAt = (viewZ: number): number => {
    const clipZ = projection[10]! * viewZ + projection[14]!;
    const clipW = projection[11]! * viewZ + projection[15]!;
    if (!Number.isFinite(clipZ) || !Number.isFinite(clipW) || clipW <= 1e-12) {
      throw new RangeError('SSAO requires a forward-Z projection for a camera looking down view-space -Z.');
    }
    return clipZ / clipW;
  };
  if (!(depthAt(-2) > depthAt(-1))) {
    throw new RangeError('SSAO supports forward-Z WebGPU depth only; reverse-Z projections are unsupported.');
  }

  // Accept conventional finite-far perspective (clip.w = -view.z) or orthographic
  // (clip.w = 1) matrices. This also rejects infinite-far perspective, whose
  // depth asymptote is exactly 1 instead of reaching 1 at a finite distance.
  const perspective = Math.abs(projection[11]! + 1) <= MATRIX_EPSILON &&
    Math.abs(projection[15]!) <= MATRIX_EPSILON &&
    projection[10]! < -1 && projection[14]! < 0;
  const orthographic = Math.abs(projection[11]!) <= MATRIX_EPSILON &&
    Math.abs(projection[15]! - 1) <= MATRIX_EPSILON &&
    projection[10]! < 0;
  if (!perspective && !orthographic) {
    throw new RangeError('SSAO requires a finite-far forward-Z WebGPU perspective or orthographic projection; reverse-Z and infinite-far projections are unsupported.');
  }
  const near = projection[14]! / projection[10]!;
  const far = perspective
    ? projection[14]! / (projection[10]! + 1)
    : (projection[14]! - 1) / projection[10]!;
  if (!Number.isFinite(near) || !Number.isFinite(far) || near <= 0 || far <= near ||
      Math.abs(depthAt(-near)) > MATRIX_EPSILON ||
      Math.abs(depthAt(-far) - 1) > MATRIX_EPSILON) {
    throw new RangeError('SSAO projection must map a positive finite near/far range to forward WebGPU depth [0, 1].');
  }
}

function validateInput(input: SsaoInput, options: SsaoOptions): void {
  if (!Number.isSafeInteger(input.width) || input.width < 1 ||
      !Number.isSafeInteger(input.height) || input.height < 1) {
    throw new RangeError('SSAO width and height must be positive safe integers.');
  }
  const pixelCount = input.width * input.height;
  if (!Number.isSafeInteger(pixelCount) || pixelCount > TERRA_SSAO_MAX_PIXELS) {
    throw new RangeError(`SSAO pixel count exceeds limit ${TERRA_SSAO_MAX_PIXELS}.`);
  }
  if (!(input.depth instanceof Float32Array) || input.depth.length !== pixelCount) {
    throw new RangeError('SSAO depth must be a Float32Array with one value per pixel.');
  }
  if (!(input.normals instanceof Float32Array) || input.normals.length !== pixelCount * 3) {
    throw new RangeError('SSAO normals must be a Float32Array with three values per pixel.');
  }
  for (let i = 0; i < input.depth.length; i += 1) {
    if (!Number.isFinite(input.depth[i]!) || input.depth[i]! < 0 || input.depth[i]! > 1) {
      throw new RangeError(`SSAO depth[${i}] must be finite and in [0, 1].`);
    }
  }
  for (let pixel = 0; pixel < pixelCount; pixel += 1) {
    const i = pixel * 3;
    const x = input.normals[i]!, y = input.normals[i + 1]!, z = input.normals[i + 2]!;
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
      throw new RangeError(`SSAO normal at pixel ${pixel} must be finite.`);
    }
    if (input.depth[pixel]! < DEPTH_BACKGROUND && Math.hypot(x, y, z) <= 1e-12) {
      throw new RangeError(`SSAO geometry normal at pixel ${pixel} must be non-zero.`);
    }
  }
  validateMatrixPair(input.projection, input.inverseProjection);
  if (!Number.isFinite(options.radius) || options.radius <= 0) {
    throw new RangeError('SSAO radius must be finite and positive.');
  }
  if (!Number.isFinite(options.bias) || options.bias < 0 || options.bias >= options.radius) {
    throw new RangeError('SSAO bias must be finite, non-negative, and smaller than radius.');
  }
}

function multiplyPoint(matrix: Matrix4, x: number, y: number, z: number): readonly [number, number, number] | undefined {
  const ox = matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!;
  const oy = matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!;
  const oz = matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!;
  const ow = matrix[3]! * x + matrix[7]! * y + matrix[11]! * z + matrix[15]!;
  if (!Number.isFinite(ow) || Math.abs(ow) <= HOMOGENEOUS_W_EPSILON) return undefined;
  const result: readonly [number, number, number] = [ox / ow, oy / ow, oz / ow];
  return result.every(Number.isFinite) ? result : undefined;
}

function reconstructView(input: SsaoInput, x: number, y: number, depth: number): readonly [number, number, number] | undefined {
  const ndcX = ((x + 0.5) / input.width) * 2 - 1;
  const ndcY = 1 - ((y + 0.5) / input.height) * 2;
  return multiplyPoint(input.inverseProjection, ndcX, ndcY, depth);
}

const KERNEL: readonly (readonly [number, number, number])[] = [
  [0, 0, 1],
  [0.5, 0, 0.8660254037844386],
  [-0.5, 0, 0.8660254037844386],
  [0, 0.5, 0.8660254037844386],
  [0, -0.5, 0.8660254037844386],
  [0.5773502691896258, 0.5773502691896258, 0.5773502691896258],
  [-0.5773502691896258, 0.5773502691896258, 0.5773502691896258],
  [0.5773502691896258, -0.5773502691896258, 0.5773502691896258],
];

/**
 * Deterministic CPU reference for the matching WGSL kernel. Returned values are
 * grayscale visibility in [0,1]; brighter means less occluded.
 */
export function computeSsaoReference(input: SsaoInput, options: SsaoOptions): Float32Array {
  validateInput(input, options);
  const { width, height } = input;
  const ao = new Float32Array(width * height);
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const pixel = y * width + x;
      const centerDepth = input.depth[pixel]!;
      if (centerDepth >= DEPTH_BACKGROUND) { ao[pixel] = 1; continue; }
      const p = reconstructView(input, x, y, centerDepth);
      if (!p) throw new RangeError(`SSAO center pixel ${pixel} cannot be reconstructed from inverse projection.`);
      const ni = pixel * 3;
      let nx = input.normals[ni]!, ny = input.normals[ni + 1]!, nz = input.normals[ni + 2]!;
      const normalLength = Math.hypot(nx, ny, nz);
      nx /= normalLength; ny /= normalLength; nz /= normalLength;
      const axisX = Math.abs(nz) < 0.999 ? 0 : 0;
      const axisY = Math.abs(nz) < 0.999 ? 0 : 1;
      const axisZ = Math.abs(nz) < 0.999 ? 1 : 0;
      let tx = axisY * nz - axisZ * ny;
      let ty = axisZ * nx - axisX * nz;
      let tz = axisX * ny - axisY * nx;
      const tangentLength = Math.hypot(tx, ty, tz);
      tx /= tangentLength; ty /= tangentLength; tz /= tangentLength;
      const bx = ny * tz - nz * ty;
      const by = nz * tx - nx * tz;
      const bz = nx * ty - ny * tx;
      let valid = 0;
      let occluded = 0;
      for (const kernel of KERNEL) {
        const sx = tx * kernel[0] + bx * kernel[1] + nx * kernel[2];
        const sy = ty * kernel[0] + by * kernel[1] + ny * kernel[2];
        const sz = tz * kernel[0] + bz * kernel[1] + nz * kernel[2];
        const samplePoint: readonly [number, number, number] = [
          p[0] + sx * options.radius,
          p[1] + sy * options.radius,
          p[2] + sz * options.radius,
        ];
        const clip = multiplyPoint(input.projection, ...samplePoint);
        if (!clip || clip[2] < 0 || clip[2] > 1) continue;
        const u = clip[0] * 0.5 + 0.5;
        const v = 0.5 - clip[1] * 0.5;
        if (u < 0 || u >= 1 || v < 0 || v >= 1) continue;
        const sampleX = Math.floor(u * width);
        const sampleY = Math.floor(v * height);
        const sampleIndex = sampleY * width + sampleX;
        const sceneDepth = input.depth[sampleIndex]!;
        if (sceneDepth >= DEPTH_BACKGROUND) continue;
        const q = reconstructView(input, sampleX, sampleY, sceneDepth);
        if (!q || Math.abs(q[2] - p[2]) > options.radius) continue;
        valid += 1;
        if (q[2] > samplePoint[2] + options.bias) occluded += 1;
      }
      ao[pixel] = valid === 0 ? 1 : 1 - occluded / valid;
    }
  }
  return ao;
}

export function validateSsaoInput(input: SsaoInput, options: SsaoOptions): void {
  validateInput(input, options);
}

export const TERRA_SSAO_KERNEL: readonly (readonly [number, number, number])[] = KERNEL;

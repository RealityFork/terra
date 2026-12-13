/**
 * Standalone per-vertex P/N/T frame math for a two-influence linear blend.
 *
 * A mirrored result flips tangent handedness by sign(det(blended A)). This
 * helper does not select raster front-face/culling state. A renderer must
 * aggregate parity across the entire primitive and either flip front-face for
 * a uniformly mirrored primitive or fail the whole draw closed. Mixed signs
 * across vertices, singular blends, and out-of-envelope matrices are rejected
 * by the caller's primitive-level policy; this helper only reports one vertex.
 * It is not wired into the production skinning or viewer path.
 */
export class TerraMirroredPntFrameError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'TerraMirroredPntFrameError';
  }
}

export interface TerraMirroredPntFrameInput {
  /** Two column-major affine joint matrices; only their upper-left 3×3 is used. */
  readonly jointMatrices: ArrayLike<number>;
  /** Two finite nonnegative influence weights; they are normalized by their sum. */
  readonly weights: ArrayLike<number>;
  readonly normal: ArrayLike<number>;
  /** xyz direction plus glTF tangent handedness w ∈ {-1,+1}. */
  readonly tangent: ArrayLike<number>;
}

export interface TerraMirroredPntFrameResult {
  readonly normal: Float32Array;
  readonly tangent: Float32Array;
  /** Sign of the determinant of the blended 3×3 linear transform. */
  readonly parity: -1 | 1;
}

function normalize3(x: number, y: number, z: number, label: string): [number, number, number] {
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length <= 1e-20) {
    throw new TerraMirroredPntFrameError(label + ' is degenerate');
  }
  const result: [number, number, number] = [x / length, y / length, z / length];
  if (result.some((value) => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
    throw new TerraMirroredPntFrameError(label + ' is outside the Float32 envelope');
  }
  return result;
}

/**
 * Transform one tangent frame by the normalized weighted blend of two joint
 * linear transforms. Negative determinant is supported here and changes w to
 * -w. Singular/ill-conditioned blends reject. Primitive-level winding policy
 * and consistency across vertices remain the caller's responsibility.
 */
export function transformTerraMirroredPntFrameCpu(
  input: TerraMirroredPntFrameInput,
): TerraMirroredPntFrameResult {
  if (!input || input.jointMatrices.length !== 32 || input.weights.length !== 2 ||
      input.normal.length !== 3 || input.tangent.length !== 4) {
    throw new TerraMirroredPntFrameError('expected two MAT4 joints, two weights, VEC3 normal and VEC4 tangent');
  }
  const weights = [Number(input.weights[0]), Number(input.weights[1])];
  if (weights.some((weight) => !Number.isFinite(weight) || weight < 0 || !Number.isFinite(Math.fround(weight)))) {
    throw new TerraMirroredPntFrameError('influence weights must be finite nonnegative Float32 values');
  }
  const weightSum = weights[0]! + weights[1]!;
  if (!(weightSum > 0) || !Number.isFinite(weightSum)) {
    throw new TerraMirroredPntFrameError('influence weights must have a positive finite sum');
  }
  const normalizedWeights = [weights[0]! / weightSum, weights[1]! / weightSum];
  const matrices = new Float32Array(32);
  for (let index = 0; index < matrices.length; index += 1) {
    const value = Number(input.jointMatrices[index]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new TerraMirroredPntFrameError('joint matrices must contain finite Float32 values');
    }
    matrices[index] = rounded;
  }
  const normal = new Float32Array(3);
  const tangent = new Float32Array(4);
  for (let index = 0; index < 3; index += 1) {
    normal[index] = Math.fround(Number(input.normal[index]));
    tangent[index] = Math.fround(Number(input.tangent[index]));
    if (!Number.isFinite(Number(input.normal[index])) || !Number.isFinite(normal[index]) ||
        !Number.isFinite(Number(input.tangent[index])) || !Number.isFinite(tangent[index])) {
      throw new TerraMirroredPntFrameError('normal and tangent xyz must be finite Float32 values');
    }
  }
  const handedness = Number(input.tangent[3]);
  if (handedness !== -1 && handedness !== 1) {
    throw new TerraMirroredPntFrameError('tangent handedness must be exactly -1 or +1');
  }
  const columns = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let joint = 0; joint < 2; joint += 1) {
    const offset = joint * 16;
    const weight = normalizedWeights[joint]!;
    for (let column = 0; column < 3; column += 1) {
      for (let row = 0; row < 3; row += 1) {
        columns[column]![row] += matrices[offset + column * 4 + row]! * weight;
      }
    }
  }
  const scale = Math.max(...columns.flat().map(Math.abs));
  if (!Number.isFinite(scale) || scale < 1e-12 || scale > 1e12) {
    throw new TerraMirroredPntFrameError('blended transform is outside the supported scale envelope');
  }
  const a = columns.map((column) => column.map((value) => value / scale));
  const [c0, c1, c2] = a as [[number, number, number], [number, number, number], [number, number, number]];
  const co0 = [c1[1] * c2[2] - c1[2] * c2[1], c1[2] * c2[0] - c1[0] * c2[2], c1[0] * c2[1] - c1[1] * c2[0]];
  const co1 = [c2[1] * c0[2] - c2[2] * c0[1], c2[2] * c0[0] - c2[0] * c0[2], c2[0] * c0[1] - c2[1] * c0[0]];
  const co2 = [c0[1] * c1[2] - c0[2] * c1[1], c0[2] * c1[0] - c0[0] * c1[2], c0[0] * c1[1] - c0[1] * c1[0]];
  const determinant = c0[0] * co0[0] + c0[1] * co0[1] + c0[2] * co0[2];
  if (!Number.isFinite(determinant) || Math.abs(determinant) <= 1e-3) {
    throw new TerraMirroredPntFrameError('blended transform is singular or ill-conditioned');
  }
  const n = normalize3(
    (co0[0] * normal[0]! + co1[0] * normal[1]! + co2[0] * normal[2]!) / determinant,
    (co0[1] * normal[0]! + co1[1] * normal[1]! + co2[1] * normal[2]!) / determinant,
    (co0[2] * normal[0]! + co1[2] * normal[1]! + co2[2] * normal[2]!) / determinant,
    'transformed normal',
  );
  const rawTangent = [
    c0[0] * tangent[0]! + c1[0] * tangent[1]! + c2[0] * tangent[2]!,
    c0[1] * tangent[0]! + c1[1] * tangent[1]! + c2[1] * tangent[2]!,
    c0[2] * tangent[0]! + c1[2] * tangent[1]! + c2[2] * tangent[2]!,
  ];
  const projection = rawTangent[0]! * n[0] + rawTangent[1]! * n[1] + rawTangent[2]! * n[2];
  const t = normalize3(
    rawTangent[0]! - n[0] * projection,
    rawTangent[1]! - n[1] * projection,
    rawTangent[2]! - n[2] * projection,
    'transformed tangent',
  );
  const parity = determinant < 0 ? -1 : 1;
  return {
    normal: new Float32Array(n),
    tangent: new Float32Array([t[0], t[1], t[2], handedness * parity]),
    parity,
  };
}

/**
 * Minimal WGSL equivalent for GPU parity/handedness verification. One invocation
 * consumes two matrices and one frame; status=1 means reject. The scale range
 * and relative determinant floor match the CPU helper. This kernel is a test
 * seam, not a production skinning shader or a primitive-level culling policy.
 */
export const TERRA_MIRRORED_PNT_FRAME_WGSL = `
struct FrameInput {
  joint0: mat4x4<f32>,
  joint1: mat4x4<f32>,
  weights: vec4<f32>,
  normal: vec4<f32>,
  tangent: vec4<f32>,
};
struct FrameOutput {
  normal: vec4<f32>,
  tangent: vec4<f32>,
  resultData: vec4<u32>,
};
@group(0) @binding(0) var<storage, read> input: FrameInput;
@group(0) @binding(1) var<storage, read_write> output: FrameOutput;
fn safeNormalize(value: vec3<f32>) -> vec4<f32> {
  let scale = max(max(abs(value.x), abs(value.y)), abs(value.z));
  if (!(scale >= 1e-30 && scale <= 1e30)) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
  let scaled = value / scale;
  let length = length(scaled);
  if (!(length > 1e-20)) { return vec4<f32>(0.0, 0.0, 0.0, 0.0); }
  return vec4<f32>(scaled / length, 1.0);
}
@compute @workgroup_size(1)
fn main() {
  let weights = input.weights.xy;
  let total = weights.x + weights.y;
  if (!(total > 0.0) || any(weights < vec2<f32>(0.0))) {
    output.resultData = vec4<u32>(0u, 0u, 0u, 1u);
    return;
  }
  let blended = (input.joint0 * (weights.x / total)) + (input.joint1 * (weights.y / total));
  var a = vec3<f32>(blended[0].x, blended[0].y, blended[0].z);
  var b = vec3<f32>(blended[1].x, blended[1].y, blended[1].z);
  var c = vec3<f32>(blended[2].x, blended[2].y, blended[2].z);
  let scale = max(max(max(abs(a.x), abs(a.y)), max(abs(a.z), max(abs(b.x), abs(b.y)))), max(max(abs(b.z), abs(c.x)), max(abs(c.y), abs(c.z))));
  if (!(scale >= 1e-12 && scale <= 1e12)) {
    output.resultData = vec4<u32>(0u, 0u, 0u, 1u);
    return;
  }
  a /= scale; b /= scale; c /= scale;
  let co0 = cross(b, c);
  let co1 = cross(c, a);
  let co2 = cross(a, b);
  let determinant = dot(a, co0);
  if (!(abs(determinant) > 1e-3)) {
    output.resultData = vec4<u32>(0u, 0u, 0u, 1u);
    return;
  }
  let inputNormal = input.normal.xyz;
  let rawNormal = (co0 * inputNormal.x + co1 * inputNormal.y + co2 * inputNormal.z) / determinant;
  let normalizedNormal = safeNormalize(rawNormal);
  let rawTangent = a * input.tangent.x + b * input.tangent.y + c * input.tangent.z;
  let projected = rawTangent - normalizedNormal.xyz * dot(rawTangent, normalizedNormal.xyz);
  let normalizedTangent = safeNormalize(projected);
  if (normalizedNormal.w == 0.0 || normalizedTangent.w == 0.0 ||
      !(abs(input.tangent.w) == 1.0)) {
    output.resultData = vec4<u32>(0u, 0u, 0u, 1u);
    return;
  }
  let parity = select(-1, 1, determinant > 0.0);
  output.normal = vec4<f32>(normalizedNormal.xyz, 0.0);
  output.tangent = vec4<f32>(normalizedTangent.xyz, input.tangent.w * f32(parity));
  output.resultData = vec4<u32>(select(0u, 1u, determinant < 0.0), 0u, 0u, 0u);
}
`;

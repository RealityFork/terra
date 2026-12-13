import { mat4 } from '../../../math.ts';

export interface ShadowMeshInput {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  readonly worldMatrix: ArrayLike<number>;
}

export interface ShadowCasterData {
  readonly positions: Float32Array;
  readonly vertexCount: number;
}

export type ViewerShadowEligibility = 'eligible' | 'animated' | 'no-opaque-casters';

export function getViewerShadowEligibility(animated: boolean, opaqueCasterCount: number): ViewerShadowEligibility {
  if (animated) return 'animated';
  if (!Number.isSafeInteger(opaqueCasterCount) || opaqueCasterCount < 0) {
    throw new RangeError('OPAQUE caster count must be a nonnegative safe integer.');
  }
  return opaqueCasterCount > 0 ? 'eligible' : 'no-opaque-casters';
}

/** Expands indexed local-space triangles into the shadow helper's world-space float32x3 input. */
export function packWorldShadowCasters(meshes: readonly ShadowMeshInput[]): ShadowCasterData[] {
  const result: ShadowCasterData[] = [];
  for (const mesh of meshes) {
    if (mesh.positions.length % 3 !== 0 || mesh.indices.length % 3 !== 0 || mesh.worldMatrix.length !== 16) {
      throw new RangeError('Shadow caster geometry must contain indexed triangles and a 4x4 world matrix.');
    }
    const output = new Float32Array(mesh.indices.length * 3);
    for (let i = 0; i < mesh.indices.length; i += 1) {
      const sourceIndex = mesh.indices[i]!;
      const sourceOffset = sourceIndex * 3;
      if (sourceOffset + 2 >= mesh.positions.length) throw new RangeError('Shadow caster index exceeds POSITION data.');
      const x = mesh.positions[sourceOffset]!;
      const y = mesh.positions[sourceOffset + 1]!;
      const z = mesh.positions[sourceOffset + 2]!;
      const m = mesh.worldMatrix;
      const w = m[3]! * x + m[7]! * y + m[11]! * z + m[15]!;
      if (!Number.isFinite(w) || Math.abs(w) < 1e-12) throw new RangeError('Shadow caster transform has an invalid homogeneous coordinate.');
      const worldX = (m[0]! * x + m[4]! * y + m[8]! * z + m[12]!) / w;
      const worldY = (m[1]! * x + m[5]! * y + m[9]! * z + m[13]!) / w;
      const worldZ = (m[2]! * x + m[6]! * y + m[10]! * z + m[14]!) / w;
      if (![worldX, worldY, worldZ].every(Number.isFinite)) throw new RangeError('Shadow caster transformed position is not finite.');
      output[i * 3] = worldX;
      output[i * 3 + 1] = worldY;
      output[i * 3 + 2] = worldZ;
    }
    if (output.length > 0) result.push({ positions: output, vertexCount: output.length / 3 });
  }
  return result;
}

/** Fixed-direction orthographic light frustum around the viewer's initial bounds. */
export function makeViewerDirectionalShadowMatrix(
  center: readonly [number, number, number],
  radius: number,
): Float32Array {
  if (![...center, radius].every(Number.isFinite) || radius <= 0) throw new RangeError('Shadow bounds must be finite with positive radius.');
  const directionLength = Math.sqrt(3);
  const direction = [1 / directionLength, 1 / directionLength, 1 / directionLength];
  const eye = new Float32Array([
    center[0] + direction[0]! * radius * 2.5,
    center[1] + direction[1]! * radius * 2.5,
    center[2] + direction[2]! * radius * 2.5,
  ]);
  const target = new Float32Array(center);
  const view = mat4.create();
  mat4.lookAt(view, eye, target, [0, 1, 0]);
  const half = radius * 1.35;
  const near = radius * 0.05;
  const far = radius * 5;
  const projection = mat4.create();
  projection.fill(0);
  projection[0] = 1 / half;
  projection[5] = 1 / half;
  projection[10] = 1 / (near - far);
  projection[14] = near / (near - far);
  projection[15] = 1;
  const result = mat4.create();
  mat4.multiply(result, projection, view);
  if (![...result].every(Number.isFinite)) throw new RangeError('Shadow view-projection matrix is not finite.');
  return result;
}

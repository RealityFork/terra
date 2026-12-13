export class PunctualLightTransformError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'PunctualLightTransformError';
  }
}

export interface PunctualLightWorldTransform {
  /** World-space node origin, in the matrix's coordinate units. */
  readonly position: readonly [number, number, number];
  /** Normalized world-space forward axis from the local -Z axis and node scale/orientation. */
  readonly direction: readonly [number, number, number];
}

/**
 * Transform a glTF punctual light's local origin and forward axis by its
 * current node-to-world matrix. For non-sheared transforms, the matrix's linear
 * part applies the node scale to local -Z and the result is normalized;
 * negative Z scale reverses the forward axis, while X/Y scale does not change
 * that axis. Sheared world matrices are rejected because KHR_lights_punctual
 * does not define a direction for a shear produced by composing parent/child
 * transforms. This helper does not inspect or transform light range/cones.
 */
export function transformPunctualLightNode(
  worldMatrix: ArrayLike<number>,
): PunctualLightWorldTransform {
  if (worldMatrix === null || typeof worldMatrix !== 'object' ||
      !Number.isSafeInteger(worldMatrix.length) || worldMatrix.length !== 16) {
    throw new PunctualLightTransformError('worldMatrix must be an array-like value with exactly 16 components');
  }
  for (let index = 0; index < 16; index += 1) {
    if (!Number.isFinite(worldMatrix[index])) {
      throw new PunctualLightTransformError(`worldMatrix component ${index} must be finite`);
    }
  }
  if (worldMatrix[3] !== 0 || worldMatrix[7] !== 0 || worldMatrix[11] !== 0 || worldMatrix[15] !== 1) {
    throw new PunctualLightTransformError('worldMatrix must be affine');
  }

  const columns = [
    [worldMatrix[0]!, worldMatrix[1]!, worldMatrix[2]!],
    [worldMatrix[4]!, worldMatrix[5]!, worldMatrix[6]!],
    [worldMatrix[8]!, worldMatrix[9]!, worldMatrix[10]!],
  ] as const;
  const columnLengths = columns.map((column) => Math.hypot(column[0], column[1], column[2]));
  for (let first = 0; first < 3; first += 1) {
    for (let second = first + 1; second < 3; second += 1) {
      const firstLength = columnLengths[first]!;
      const secondLength = columnLengths[second]!;
      if (firstLength === 0 || secondLength === 0) continue;
      const a = columns[first]!;
      const b = columns[second]!;
      const normalizedDot =
        (a[0] / firstLength) * (b[0] / secondLength) +
        (a[1] / firstLength) * (b[1] / secondLength) +
        (a[2] / firstLength) * (b[2] / secondLength);
      if (!Number.isFinite(normalizedDot) || Math.abs(normalizedDot) > 1e-5) {
        throw new PunctualLightTransformError('worldMatrix contains shear; punctual light direction is unsupported');
      }
    }
  }

  const position: [number, number, number] = [
    worldMatrix[12]!,
    worldMatrix[13]!,
    worldMatrix[14]!,
  ];
  const dx = -worldMatrix[8]!;
  const dy = -worldMatrix[9]!;
  const dz = -worldMatrix[10]!;
  const scale = Math.max(Math.abs(dx), Math.abs(dy), Math.abs(dz));
  if (!(scale > 0) || !Number.isFinite(scale)) {
    throw new PunctualLightTransformError('worldMatrix collapses the punctual light direction');
  }
  const sx = dx / scale;
  const sy = dy / scale;
  const sz = dz / scale;
  const length = Math.hypot(sx, sy, sz);
  if (!(length > 0) || !Number.isFinite(length)) {
    throw new PunctualLightTransformError('worldMatrix produces a non-finite punctual light direction');
  }

  const direction = [sx / length, sy / length, sz / length].map((component) => component === 0 ? 0 : component);
  return {
    position,
    direction: direction as [number, number, number],
  };
}

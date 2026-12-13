export type Point3 = readonly [number, number, number];

export interface TransparentSortEntry {
  readonly localCenter: Point3;
  readonly modelMatrix: ArrayLike<number>;
  readonly stableKey: string;
}

function transformedCenter(entry: TransparentSortEntry): Point3 {
  const matrix = entry.modelMatrix;
  if (matrix.length < 16) throw new RangeError('Transparent sort requires a 4x4 model matrix.');
  const [x, y, z] = entry.localCenter;
  const world: Point3 = [
    matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
    matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
    matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
  ];
  if (!world.every(Number.isFinite)) throw new RangeError('Transparent primitive center is outside the finite world range.');
  return world;
}

/**
 * Sort centers far-to-near along the camera forward axis. This deterministic
 * primitive-center heuristic is suitable for simple transparent meshes; it
 * does not solve intersecting geometry or order-independent transparency.
 */
export function sortTransparentBackToFront<T extends TransparentSortEntry>(
  entries: readonly T[],
  cameraPosition: Point3,
  cameraForward: Point3,
): T[] {
  if (![...cameraPosition, ...cameraForward].every(Number.isFinite)) {
    throw new RangeError('Transparent sorting requires finite camera values.');
  }
  const forwardLength = Math.hypot(...cameraForward);
  if (forwardLength <= 1e-12) throw new RangeError('Transparent sorting requires a non-zero camera forward vector.');
  const normalizedForward: Point3 = [
    cameraForward[0] / forwardLength,
    cameraForward[1] / forwardLength,
    cameraForward[2] / forwardLength,
  ];
  return entries.map((entry, originalIndex) => {
    const center = transformedCenter(entry);
    const depth =
      (center[0] - cameraPosition[0]) * normalizedForward[0] +
      (center[1] - cameraPosition[1]) * normalizedForward[1] +
      (center[2] - cameraPosition[2]) * normalizedForward[2];
    return { entry, depth, originalIndex };
  }).sort((a, b) => {
    if (a.depth !== b.depth) return b.depth - a.depth;
    const stableOrder = a.entry.stableKey.localeCompare(b.entry.stableKey);
    return stableOrder || a.originalIndex - b.originalIndex;
  }).map(({ entry }) => entry);
}

/** Test-only ideal receiver-plane oracle. Float64 math; not GPU precision proof. */
export type Vec2 = readonly [number, number];
export type Vec3 = readonly [number, number, number];

/** Convert WebGPU clip coordinates to texture UV and depth; undefined for invalid inputs. */
export function shadowCoordinates(clip: readonly [number, number, number, number]): Vec3 | undefined {
  if (!clip.every(Number.isFinite) || clip[3] <= 0) return undefined;
  const [x, y, z, w] = clip;
  const out: Vec3 = [0.5 * (x / w) + 0.5, 0.5 - 0.5 * (y / w), z / w];
  return out.every(Number.isFinite) ? out : undefined;
}

/** Each derivative is (du,dv,dz) along one screen axis. Threshold is explicit policy, not calibrated. */
export function receiverPlaneGradient(dx: Vec3, dy: Vec3, minimumRelativeDeterminant: number,
  minimumScale = 0, maxGradient = Number.MAX_VALUE): Vec2 | undefined {
  if (![...dx, ...dy, minimumRelativeDeterminant, minimumScale, maxGradient].every(Number.isFinite) ||
      minimumRelativeDeterminant < 0 || minimumScale < 0 || maxGradient <= 0) return undefined;
  const [ux, vx, zx] = dx, [uy, vy, zy] = dy;
  const determinant = ux * vy - uy * vx;
  const scale = Math.hypot(ux, vx) * Math.hypot(uy, vy);
  if (!Number.isFinite(scale) || scale === 0 || !Number.isFinite(determinant) ||
      Math.abs(determinant) <= minimumRelativeDeterminant * Math.max(scale, minimumScale)) return undefined;
  const result: Vec2 = [(zx * vy - zy * vx) / determinant, (ux * zy - uy * zx) / determinant];
  return result.every(value => Number.isFinite(value) && Math.abs(value) <= maxGradient) ? result : undefined;
}

/** Explicit integer texel addressing; clamps after offset, unlike a claim about sampler precision. */
export function clampedTapCenter(uv: Vec2, size: Vec2, tap: Vec2): Vec2 | undefined {
  if (![...uv, ...size, ...tap].every(Number.isFinite) ||
      !size.every(value => Number.isSafeInteger(value) && value > 0) ||
      !tap.every(Number.isSafeInteger)) return undefined;
  const center = [0, 1].map(axis => {
    const index = Math.max(0, Math.min(size[axis]! - 1, Math.floor(uv[axis]! * size[axis]!) + tap[axis]!));
    return (index + 0.5) / size[axis]!;
  });
  return center.every(Number.isFinite) ? center as unknown as Vec2 : undefined;
}

export function receiverPlaneReference(uv: Vec2, depth: number, gradient: Vec2, center: Vec2, bias: number): number | undefined {
  if (![...uv, depth, ...gradient, ...center, bias].every(Number.isFinite) || bias < 0) return undefined;
  const reference = depth + gradient[0] * (center[0] - uv[0]) + gradient[1] * (center[1] - uv[1]) - bias;
  return Number.isFinite(reference) ? reference : undefined;
}

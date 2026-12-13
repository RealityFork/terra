import { primitiveBounds, type TerraStaticRendererPickScene } from './static-renderer-picking.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';

export interface TerraStaticGlbRendererWorldBounds {
  readonly min: readonly [number, number, number];
  readonly max: readonly [number, number, number];
}

const MAX_DRAWS = 100_000;
const MAX_SOURCE_VERTICES = 4_000_000;

export function expandTerraAffineBounds(min: number[], max: number[], bounds: readonly number[], matrix: ArrayLike<number>): void {
  for (let axis = 0; axis < 3; axis += 1) {
    const a = matrix[axis]!, b = matrix[4 + axis]!, c = matrix[8 + axis]!, d = matrix[12 + axis]!;
    const x0 = a * bounds[0]!, x1 = a * bounds[3]!;
    const y0 = b * bounds[1]!, y1 = b * bounds[4]!;
    const z0 = c * bounds[2]!, z1 = c * bounds[5]!;
    const scale = Math.max(1, Math.abs(d) + Math.max(Math.abs(x0), Math.abs(x1)) +
      Math.max(Math.abs(y0), Math.abs(y1)) + Math.max(Math.abs(z0), Math.abs(z1)));
    const margin = scale * 1e-6;
    const lower = d + Math.min(x0, x1) + Math.min(y0, y1) + Math.min(z0, z1) - margin;
    const upper = d + Math.max(x0, x1) + Math.max(y0, y1) + Math.max(z0, z1) + margin;
    if (!Number.isFinite(Math.fround(lower)) || !Number.isFinite(Math.fround(upper))) {
      throw new TerraStaticGlbRendererError('World bounds exceed the finite Float32 range');
    }
    min[axis] = Math.min(min[axis]!, lower);
    max[axis] = Math.max(max[axis]!, upper);
  }
}

/** Conservative source-geometry bounds at the current effective instance transforms. */
export function getTerraStaticRendererWorldBounds(scene: TerraStaticRendererPickScene | undefined): TerraStaticGlbRendererWorldBounds | null {
  if (!scene) return null;
  if (scene.morphSkin) throw new TerraStaticGlbRendererError('World bounds do not support morph+skin geometry');
  return getTerraSourceDrawBounds(scene.draws, draw => scene.worldOverrides.get(draw.instance) ?? draw.instance.node.worldMatrix);
}

export function getTerraSourceDrawBounds<T extends Pick<TerraStaticRendererPickScene['draws'][number], 'primitive'>>(
  draws: readonly T[], matrixFor: (draw: T, index: number) => ArrayLike<number>,
): TerraStaticGlbRendererWorldBounds | null {
  if (draws.length === 0) return null;
  if (draws.length > MAX_DRAWS) throw new TerraStaticGlbRendererError('World bounds exceed draw limit');
  const unique = new Set(draws.map(draw => draw.primitive));
  let vertices = 0;
  for (const primitive of unique) {
    vertices += primitive.positions.length / 3;
    if (!Number.isSafeInteger(vertices) || vertices > MAX_SOURCE_VERTICES) {
      throw new TerraStaticGlbRendererError('World bounds exceed source vertex limit');
    }
  }
  const min: [number, number, number] = [Infinity, Infinity, Infinity];
  const max: [number, number, number] = [-Infinity, -Infinity, -Infinity];
  for (const [index, draw] of draws.entries()) {
    const bounds = primitiveBounds(draw.primitive);
    if (!bounds) throw new TerraStaticGlbRendererError('World bounds require finite source positions');
    const matrix = matrixFor(draw, index);
    if (matrix.length !== 16 || matrix[3] !== 0 || matrix[7] !== 0 || matrix[11] !== 0 || matrix[15] !== 1 ||
        Array.from(matrix).some(value => !Number.isFinite(value) || !Number.isFinite(Math.fround(value)))) {
      throw new TerraStaticGlbRendererError('World bounds require a finite affine transform');
    }
    expandTerraAffineBounds(min, max, bounds, matrix);
  }
  return Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) });
}

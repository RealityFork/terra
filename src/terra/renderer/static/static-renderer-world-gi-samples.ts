import type { TerraPatchGiSurfaceSample } from '../../gi/patch/patch-diffuse-gi-interpolation.ts';

/** One bounded cosine-hemisphere sample per receiver. Output is 5 vec4s per
 * triangle: position, unit normal, diffuse albedo, unit direction, result.
 * This is a coarse one-sample approximation, not a convergence guarantee. */
export function prepareWorldGiBounceSamples(
  samples: readonly TerraPatchGiSurfaceSample[], albedo: readonly number[],
): Float32Array {
  if (!Array.isArray(samples) || samples.length < 1 || samples.length > 128 ||
      albedo.length !== 3 || albedo.some(x => !Number.isFinite(x) || x < 0 || x > 1)) {
    throw new RangeError('Invalid bounded world GI samples or diffuse albedo');
  }
  const result = new Float32Array(samples.length * 20);
  samples.forEach((sample, index) => {
    if (!sample || sample.position.length !== 3 || sample.normal.length !== 3 ||
        [...sample.position, ...sample.normal].some(x => !Number.isFinite(x) || Math.abs(x) > 1e4)) {
      throw new RangeError('Invalid world GI sample position or normal');
    }
    const [x, y, z] = sample.normal;
    const length = Math.hypot(x, y, z);
    if (!(length > 1e-8)) throw new RangeError('World GI sample normal is degenerate');
    const nx = x / length, ny = y / length, nz = z / length;
    // Use a stable non-parallel axis and cosine-weighted hemisphere coordinates.
    const ax = Math.abs(nz) < 0.9 ? 0 : 1, az = Math.abs(nz) < 0.9 ? 1 : 0;
    const tx0 = -az * ny, ty0 = az * nx - ax * nz, tz0 = ax * ny;
    const tl = Math.hypot(tx0, ty0, tz0);
    const tx = tx0 / tl, ty = ty0 / tl, tz = tz0 / tl;
    const bx = ny * tz - nz * ty, by = nz * tx - nx * tz, bz = nx * ty - ny * tx;
    const u = (index + 0.5) / samples.length;
    const radius = Math.sqrt(u), angle = index * 2.399963229728653;
    const a = radius * Math.cos(angle), b = radius * Math.sin(angle), c = Math.sqrt(1 - u);
    const offset = index * 20;
    // Patch raster samples are stored at center + 0.05 * normal. Recover the
    // center so the world traversal applies its configured bias exactly once.
    result.set([sample.position[0] - nx * 0.05, sample.position[1] - ny * 0.05, sample.position[2] - nz * 0.05], offset);
    result.set([nx, ny, nz], offset + 4);
    result.set(albedo, offset + 8);
    result.set([tx * a + bx * b + nx * c, ty * a + by * b + ny * c, tz * a + bz * b + nz * c], offset + 12);
    if (![...result.subarray(offset, offset + 16)].every(Number.isFinite)) throw new RangeError('World GI sample exceeds float32');
  });
  return result;
}

const HEIGHT_MAGIC = 0x54474854; // THGT
const HEIGHT_VERSION = 1;
const HEADER_BYTES = 12;
const MAX_CELLS = 256;

export function terraHeightTileCells(cells: number): boolean {
  return Number.isSafeInteger(cells) && cells >= 2 && cells <= MAX_CELLS && (cells & (cells - 1)) === 0;
}

export function terraHeightTileSize(cells: number) {
  if (!terraHeightTileCells(cells)) throw new RangeError('Height tile cells must be a power of two from 2 to 256');
  const heightBytes = (cells + 1) ** 2 * 4;
  const byteLength = HEADER_BYTES + heightBytes;
  return { byteLength, cpuBytes: byteLength + heightBytes };
}

/** Encode a north-to-south, row-major height grid. Heights are relative to the resource origin Y. */
export function encodeTerraHeightTile(cells: number, heights: Float32Array) {
  const { byteLength, cpuBytes } = terraHeightTileSize(cells);
  if (!(heights instanceof Float32Array) || heights.length !== (cells + 1) ** 2) {
    throw new RangeError('Height tile requires (cells + 1) squared Float32 samples');
  }
  const bytes = new ArrayBuffer(byteLength);
  const view = new DataView(bytes);
  view.setUint32(0, HEIGHT_MAGIC, true);
  view.setUint32(4, HEIGHT_VERSION, true);
  view.setUint32(8, cells, true);
  for (let i = 0; i < heights.length; i++) {
    const height = heights[i]!;
    if (!Number.isFinite(height)) throw new RangeError('Height tile sample must be finite');
    view.setFloat32(HEADER_BYTES + i * 4, height, true);
  }
  return { bytes, cpuBytes };
}

export function decodeTerraHeightTile(cells: number, bytes: ArrayBuffer) {
  const size = terraHeightTileSize(cells);
  if (bytes.byteLength !== size.byteLength) throw new RangeError('Invalid height tile byte length');
  const view = new DataView(bytes);
  if (view.getUint32(0, true) !== HEIGHT_MAGIC || view.getUint32(4, true) !== HEIGHT_VERSION ||
      view.getUint32(8, true) !== cells) throw new RangeError('Invalid height tile header');
  const heights = new Float32Array((cells + 1) ** 2);
  let min = Infinity, max = -Infinity;
  for (let i = 0; i < heights.length; i++) {
    const value = view.getFloat32(HEADER_BYTES + i * 4, true);
    if (!Number.isFinite(value)) throw new RangeError('Height tile sample must be finite');
    heights[i] = value;
    min = Math.min(min, value);
    max = Math.max(max, value);
  }
  return { heights, min, max };
}

/** Use the same diagonal and interpolation as the rendered and collision triangles. */
export function interpolateTerrainQuad(a: number, b: number, c: number, d: number, x: number, z: number): number {
  return z >= x ? a + z * (b - a) + x * (c - b) : a + x * (d - a) + z * (c - d);
}

export function sampleTerrainHeight(heights: Float32Array, cells: number, x: number, z: number): number {
  const ix = Math.floor(Math.max(0, Math.min(cells - 1, x)));
  const iz = Math.floor(Math.max(0, Math.min(cells - 1, z)));
  const row = cells + 1;
  const a = iz * row + ix;
  return interpolateTerrainQuad(heights[a]!, heights[a + row]!, heights[a + row + 1]!, heights[a + 1]!,
    Math.min(1, Math.max(0, x - ix)), Math.min(1, Math.max(0, z - iz)));
}

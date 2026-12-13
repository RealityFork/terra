import { interpolateTerrainQuad } from './terrain-height.ts';
import type { TerraWorldPoint } from '../world-streaming-hierarchy.ts';

export interface TerraTerrainGridRect {
  readonly minX: number;
  readonly minZ: number;
  readonly maxX: number;
  readonly maxZ: number;
}

export interface TerraTerrainClipmapOptions {
  /** Base sample [0, 0] in world coordinates. Heights are relative to its Y value. */
  readonly gridOrigin: TerraWorldPoint;
  readonly spacing: number;
  /** Terrain footprint in integer base sample coordinates. */
  readonly domain: TerraTerrainGridRect;
  readonly cells?: number;
  readonly levels?: number;
}

export interface TerraTerrainClipmapWindow extends TerraTerrainGridRect {
  readonly level: number;
  readonly step: number;
}

export interface TerraTerrainMesh {
  /** Six floats per vertex, local position followed by unit normal. */
  readonly vertices: Float32Array<ArrayBuffer>;
  readonly indices: Uint32Array<ArrayBuffer>;
  readonly origin: TerraWorldPoint;
}

export interface TerraTerrainMeshCapacity {
  readonly vertices: number;
  readonly indices: number;
}

type HeightReader = (level: number, x: number, z: number) => number | undefined;
const overlap = (a: TerraTerrainGridRect, minX: number, minZ: number, maxX: number, maxZ: number) =>
  minX >= a.minX && minZ >= a.minZ && maxX <= a.maxX && maxZ <= a.maxZ;
const mix = (a: number, b: number, t: number) => a + (b - a) * t;

/** Nested, snapped indexed grids with a collapsed perimeter shared with the coarser ring. */
export function createTerraTerrainClipmap(options: TerraTerrainClipmapOptions) {
  const { spacing, gridOrigin, cells = 32, levels = 5 } = options;
  const domain = { ...options.domain };
  const origin: TerraWorldPoint = [gridOrigin[0], gridOrigin[1], gridOrigin[2]];
  if (gridOrigin.length !== 3 || !origin.every(Number.isFinite) || !Number.isFinite(spacing) || spacing <= 0 ||
      !Number.isInteger(cells) || cells < 16 || cells > 128 || cells % 4 !== 0 ||
      !Number.isInteger(levels) || levels < 1 || levels > 16) throw new RangeError('Invalid terrain clipmap settings');
  const coarseStep = 2 ** (levels - 1);
  if (Math.fround(spacing) === 0 || !Number.isFinite(Math.fround(spacing * cells * coarseStep))) {
    throw new RangeError('Terrain window spacing exceeds Float32 rendering range');
  }
  if (!Object.values(domain).every(value => Number.isSafeInteger(value) && value % coarseStep === 0) ||
      domain.minX >= domain.maxX || domain.minZ >= domain.maxZ) throw new RangeError('Terrain domain must align with the coarsest grid');
  const row = cells + 1, levelVertices = row * row;
  const capacity: TerraTerrainMeshCapacity = Object.freeze({ vertices: levels * levelVertices, indices: levels * cells * cells * 6 });
  let lastKey: string | undefined;
  let lastRevision: number | undefined;
  let mesh: TerraTerrainMesh | undefined;
  let heightCache = new Map<string, number>();

  function windows(camera: TerraWorldPoint): readonly TerraTerrainClipmapWindow[] {
    const gx = (camera[0] - origin[0]) / spacing, gz = (camera[2] - origin[2]) / spacing;
    const windowMargin = (cells / 2 + 2) * coarseStep;
    if (![gx, gz].every(value => Math.abs(value) <= Number.MAX_SAFE_INTEGER - windowMargin)) {
      throw new RangeError('Terrain clipmap camera is outside the integer grid range');
    }
    return Array.from({ length: levels }, (_, level) => {
      const step = 2 ** level;
      // Both ends of the finer rectangle fall on vertices of this level's parent.
      const x = Math.floor(gx / (2 * step)) * 2 * step, z = Math.floor(gz / (2 * step)) * 2 * step;
      const extent = cells * step / 2;
      return { level, step, minX: x - extent, minZ: z - extent, maxX: x + extent, maxZ: z + extent };
    });
  }

  /** Increment revision when the height reader may return different data. */
  function update(camera: TerraWorldPoint, revision: number, readHeight: HeightReader): TerraTerrainMesh | undefined {
    const rings = windows(camera);
    const key = rings.map(ring => ring.minX + '/' + ring.minZ).join(':');
    if (lastKey === key && lastRevision === revision) return mesh;
    const previousHeights = lastRevision === revision ? heightCache : new Map<string, number>();
    const nextHeights = new Map<string, number>();
    const ax = rings[0]!.minX + cells / 2, az = rings[0]!.minZ + cells / 2;
    const meshOrigin: TerraWorldPoint = [origin[0] + ax * spacing, origin[1], origin[2] + az * spacing];
    const vertices = new Float32Array(capacity.vertices * 6);
    const indices = new Uint32Array(capacity.indices);
    let cursor = 0;
    let available = true;

    function sample(level: number, x: number, z: number): number {
      x = Math.max(domain.minX, Math.min(domain.maxX, x));
      z = Math.max(domain.minZ, Math.min(domain.maxZ, z));
      const key = level + '/' + x + '/' + z;
      const height = nextHeights.get(key) ?? previousHeights.get(key) ?? readHeight(level, x, z);
      if (height === undefined || !Number.isFinite(Math.fround(height))) { available = false; return 0; }
      nextHeights.set(key, height);
      return height;
    }

    function coarseHeight(level: number, x: number, z: number): number {
      const step = 2 ** level;
      const x0 = Math.floor(x / step) * step, z0 = Math.floor(z / step) * step;
      if (x === x0 && z === z0) return sample(level, x, z);
      return interpolateTerrainQuad(sample(level, x0, z0), sample(level, x0, z0 + step),
        sample(level, x0 + step, z0 + step), sample(level, x0 + step, z0), (x - x0) / step, (z - z0) / step);
    }

    for (const ring of rings) {
      const { level, step, minX, minZ } = ring;
      const hole = rings[level - 1];
      const outer = level + 1 < levels;
      const offset = level * levelVertices;
      const active = new Uint8Array(levelVertices);
      function index(x: number, z: number): number {
        if (outer) {
          if ((z === 0 || z === cells) && (x & 1)) x--;
          if ((x === 0 || x === cells) && (z & 1)) z--;
        }
        return x + z * row;
      }
      function triangle(a: number, b: number, c: number) {
        if (a === b || b === c || c === a) return;
        active[a] = active[b] = active[c] = 1;
        indices[cursor++] = offset + a;
        indices[cursor++] = offset + b;
        indices[cursor++] = offset + c;
      }
      for (let z = 0; z < cells; z++) for (let x = 0; x < cells; x++) {
        const gx = minX + x * step, gz = minZ + z * step;
        if (!overlap(domain, gx, gz, gx + step, gz + step) ||
            (hole && overlap(hole, gx, gz, gx + step, gz + step))) continue;
        const a = index(x, z), b = index(x, z + 1), c = index(x + 1, z + 1), d = index(x + 1, z);
        triangle(a, b, c);
        triangle(a, c, d);
      }
      for (let i = 0; i < levelVertices; i++) {
        if (!active[i]) continue;
        const x = i % row, z = Math.floor(i / row);
        const gx = minX + x * step, gz = minZ + z * step;
        const edge = Math.min(x, z, cells - x, cells - z);
        const blend = outer ? Math.min(1, edge / 2) : 1;
        const height = blend === 1 ? sample(level, gx, gz) : blend === 0 ? coarseHeight(level + 1, gx, gz)
          : mix(coarseHeight(level + 1, gx, gz), sample(level, gx, gz), blend);
        const gradient = (l: number, coarse: boolean) => {
          const d = 2 ** l;
          const get = coarse ? coarseHeight : sample;
          const dx = get(l, gx + d, gz) - get(l, gx - d, gz);
          const dz = get(l, gx, gz + d) - get(l, gx, gz - d);
          return [dx / (2 * d * spacing), dz / (2 * d * spacing)] as const;
        };
        const [fx, fz] = blend ? gradient(level, false) : [0, 0];
        const [cx, cz] = blend < 1 ? gradient(level + 1, true) : [0, 0];
        const nx = -mix(cx, fx, blend), nz = -mix(cz, fz, blend);
        const length = Math.hypot(nx, 1, nz);
        vertices.set([(gx - ax) * spacing, height, (gz - az) * spacing, nx / length, 1 / length, nz / length], (offset + i) * 6);
      }
    }
    lastKey = key;
    lastRevision = revision;
    heightCache = nextHeights;
    mesh = available && cursor ? { origin: meshOrigin, vertices, indices: indices.subarray(0, cursor) } : undefined;
    return mesh;
  }
  return { capacity, windows, update };
}

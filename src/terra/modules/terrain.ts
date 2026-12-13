import { createTerraTerrainClipmap, type TerraTerrainMesh, type TerraTerrainGridRect } from '../world/terrain/terrain-clipmap.ts';
import { decodeTerraHeightTile, sampleTerrainHeight, terraHeightTileSize } from '../world/terrain/terrain-height.ts';
import type { TerraWorldPackResource } from '../world/world-pack.ts';
import { terraWorldCellKey, type TerraWorldBounds, type TerraWorldCellAddress,
  type TerraWorldNode, type TerraWorldPoint } from '../world/world-streaming-hierarchy.ts';
import { createCapsuleTriangleSweep, validateCapsuleSweep, type TerraCapsuleCollision,
  type TerraCapsuleSweep, type TerraCapsuleSweepResult } from './capsule-collision.ts';
import type { StreamingSource, WorldRegionAdapter, WorldTileProvider } from './world.ts';
import type { FrameContext, Module, ModuleHandle } from '../runtime/types.ts';

export interface TerraTerrainOptions {
  readonly provider: WorldTileProvider;
  readonly gridOrigin: TerraWorldPoint;
  readonly spacing: number;
  /** Power-of-two cells per height tile at each level. */
  readonly tileCells: number;
  readonly clipmapCells?: number;
  readonly clipmapLevels?: number;
}

interface HeightRecord {
  readonly node: TerraWorldNode;
  readonly block: TerraWorldPackResource;
  readonly rect: TerraTerrainGridRect;
}

interface HeightTile {
  readonly record: HeightRecord;
  readonly heights: Float32Array;
}

const TERRAIN_DOMAIN = Object.freeze(['terrain'] as const);
const QUADRANTS = [[0, 0], [1, 0], [0, 1], [1, 1]] as const;

function tileRect(address: TerraWorldCellAddress, cells: number): TerraTerrainGridRect {
  const size = cells * 2 ** address.level;
  const minX = address.x * size, minZ = address.z * size;
  const maxX = minX + size, maxZ = minZ + size;
  if (![minX, minZ, maxX, maxZ].every(Number.isSafeInteger) || minX >= maxX || minZ >= maxZ) {
    throw new RangeError('Terrain tile exceeds the integer grid range');
  }
  return { minX, minZ, maxX, maxZ };
}

function around(rect: TerraTerrainGridRect, padding: number): TerraTerrainGridRect {
  return { minX: rect.minX - padding, minZ: rect.minZ - padding, maxX: rect.maxX + padding, maxZ: rect.maxZ + padding };
}

function overlaps(a: TerraTerrainGridRect, b: TerraTerrainGridRect): boolean {
  return a.minX <= b.maxX && a.maxX >= b.minX && a.minZ <= b.maxZ && a.maxZ >= b.minZ;
}

/** Stream height samples through the world module and keep physics at base resolution. */
export function createTerraTerrain({ provider, gridOrigin, spacing, tileCells,
  clipmapCells, clipmapLevels }: TerraTerrainOptions) {
  const tileSize = terraHeightTileSize(tileCells);
  const root = provider.catalog.nodes.find(node => terraWorldCellKey(node.address) === provider.catalog.root);
  if (!root?.height) throw new RangeError('Terrain requires a height block on the world root');
  const rootAddress = root.address, rootLevel = rootAddress.level;
  const domain = tileRect(rootAddress, tileCells);
  const levels = clipmapLevels ?? Math.min(6, rootLevel + 1);
  const origin: TerraWorldPoint = Object.freeze([...gridOrigin]) as TerraWorldPoint;
  const clipmap = createTerraTerrainClipmap({ gridOrigin: origin, spacing, domain, cells: clipmapCells, levels });
  const blocks = new Map(provider.catalog.resources.filter(block => block.kind === 'height').map(block => [block.id, block]));
  const byResource = new Map<string, HeightRecord>(), byCell = new Map<string, HeightRecord>();
  const active = new Map<string, HeightTile>();
  const row = tileCells + 1;
  let revision = 0;

  const minY = root.bounds.min[1], maxY = root.bounds.max[1];
  const boundsOf = (rect: TerraTerrainGridRect, y0 = minY, y1 = maxY): TerraWorldBounds => ({
    min: [origin[0] + rect.minX * spacing, y0, origin[2] + rect.minZ * spacing],
    max: [origin[0] + rect.maxX * spacing, y1, origin[2] + rect.maxZ * spacing],
  });

  for (const node of provider.catalog.nodes) {
    if (!node.height) continue;
    const block = blocks.get(node.height);
    if (!block || byResource.has(block.id) || block.byteLength !== tileSize.byteLength ||
        block.cpuBytes < tileSize.cpuBytes || block.gpuBytes !== 0 || block.uploadBytes !== 0) {
      throw new RangeError('Invalid or shared terrain height block ' + node.height);
    }
    const rect = tileRect(node.address, tileCells);
    const bounds = boundsOf(rect);
    if (![...bounds.min, ...bounds.max].every(Number.isFinite) || bounds.min[0] >= bounds.max[0] || bounds.min[2] >= bounds.max[2] ||
        block.origin[0] !== bounds.min[0] || block.origin[1] !== origin[1] || block.origin[2] !== bounds.min[2] ||
        bounds.min[0] < node.bounds.min[0] || bounds.max[0] > node.bounds.max[0] ||
        bounds.min[2] < node.bounds.min[2] || bounds.max[2] > node.bounds.max[2]) {
      throw new RangeError('Terrain tile origin or footprint disagrees with ' + block.id);
    }
    const record = { node, block, rect };
    byResource.set(block.id, record);
    byCell.set(terraWorldCellKey(node.address), record);
  }
  for (const { node } of byCell.values()) {
    const { x, z, level } = node.address;
    if (level < rootLevel &&
        !byCell.has(terraWorldCellKey({ x: Math.floor(x / 2), z: Math.floor(z / 2), level: level + 1 }))) {
      throw new RangeError('Terrain height blocks need a continuous chain to the root');
    }
  }

  const height = (tile: HeightTile, x: number, z: number) => tile.heights[x + z * row]!;
  const key = (x: number, z: number, level: number) => terraWorldCellKey({ x, z, level });
  function checkSharedSamples(tile: HeightTile): void {
    const { x, z, level } = tile.record.node.address;
    function assertEqual(a: number, b: number): void {
      if (a !== b) throw new RangeError('Terrain height samples disagree at the seam of ' + tile.record.block.id);
    }
    for (const direction of [-1, 1] as const) {
      const east = active.get(key(x + direction, z, level));
      const north = active.get(key(x, z + direction, level));
      const far = direction === 1 ? tileCells : 0, near = tileCells - far;
      for (let i = 0; i <= tileCells; i++) {
        if (east) assertEqual(height(tile, far, i), height(east, near, i));
        if (north) assertEqual(height(tile, i, far), height(north, i, near));
      }
    }
    function checkParent(parent: HeightTile, child: HeightTile) {
      const childAddress = child.record.node.address, parentAddress = parent.record.node.address;
      const half = tileCells / 2;
      const qx = (childAddress.x - 2 * parentAddress.x) * half;
      const qz = (childAddress.z - 2 * parentAddress.z) * half;
      for (let j = 0; j <= half; j++) for (let i = 0; i <= half; i++) {
        assertEqual(height(parent, i + qx, j + qz), height(child, 2 * i, 2 * j));
      }
    }
    if (level < rootLevel) {
      const parent = active.get(key(Math.floor(x / 2), Math.floor(z / 2), level + 1));
      if (parent) checkParent(parent, tile);
    }
    if (level > 0) for (const [dx, dz] of QUADRANTS) {
      const child = active.get(key(2 * x + dx, 2 * z + dz, level - 1));
      if (child) checkParent(tile, child);
    }
  }

  const adapter: WorldRegionAdapter<HeightTile, 'terrain'> = {
    resources: Object.freeze([...byResource.values()].map(record => record.block)),
    resource(node) { return node.height && byResource.has(node.height) ? node.height : undefined; },
    async load(id, signal) {
      const record = byResource.get(id);
      if (!record) throw new RangeError('Unknown terrain height block ' + id);
      const bytes = await provider.load(id, signal);
      signal.throwIfAborted();
      const data = decodeTerraHeightTile(tileCells, bytes);
      const y = record.block.origin[1], bounds = record.node.bounds;
      if (y + data.min < bounds.min[1] || y + data.max > bounds.max[1]) {
        throw new RangeError('Terrain samples exceed the node height bounds');
      }
      return { record, heights: data.heights };
    },
    attach(id, tile, scope) {
      const address = terraWorldCellKey(tile.record.node.address);
      if (tile.record !== byResource.get(id) || active.has(address)) throw new Error('Invalid terrain tile publication');
      checkSharedSamples(tile);
      scope.own(tile, value => {
        if (active.get(address) === value) { active.delete(address); revision++; }
      });
      active.set(address, tile);
      revision++;
      return undefined;
    },
  };

  function sample(level: number, gx: number, gz: number, fallback: boolean): number | undefined {
    for (let mip = Math.min(level, rootLevel); mip <= rootLevel; mip++) {
      const step = 2 ** mip, size = tileCells * step;
      const x = Math.min(Math.floor(gx / size), domain.maxX / size - 1);
      const z = Math.min(Math.floor(gz / size), domain.maxZ / size - 1);
      const tile = active.get(key(x, z, mip));
      if (tile) return sampleTerrainHeight(tile.heights, tileCells, (gx - x * size) / step, (gz - z * size) / step);
      if (!fallback) break;
    }
    return undefined;
  }

  function heightAt(x: number, z: number): { readonly height?: number; readonly complete: boolean } {
    const gx = (x - origin[0]) / spacing, gz = (z - origin[2]) / spacing;
    if (!Number.isFinite(gx) || !Number.isFinite(gz)) throw new RangeError('Invalid terrain query coordinates');
    if (gx < domain.minX || gx > domain.maxX || gz < domain.minZ || gz > domain.maxZ) return { complete: true };
    const h = sample(0, gx, gz, false);
    return h === undefined ? { complete: false } : { height: h + origin[1], complete: true };
  }

  function sweepCapsule(sweep: TerraCapsuleSweep): TerraCapsuleSweepResult {
    const bounds = validateCapsuleSweep(sweep);
    const queryRect = {
      minX: (bounds.min[0] - origin[0]) / spacing, minZ: (bounds.min[2] - origin[2]) / spacing,
      maxX: (bounds.max[0] - origin[0]) / spacing, maxZ: (bounds.max[2] - origin[2]) / spacing,
    };
    const missingRegions: string[] = [];
    let hit: TerraCapsuleSweepResult['hit'];

    function visit(address: TerraWorldCellAddress, rect: TerraTerrainGridRect, parent: HeightRecord | undefined) {
      if (!overlaps(queryRect, rect)) return;
      const id = terraWorldCellKey(address);
      const record = byCell.get(id);
      const verticalBounds = (record ?? parent)?.node.bounds;
      if (verticalBounds && (verticalBounds.min[1] > bounds.max[1] || verticalBounds.max[1] < bounds.min[1])) return;
      if (address.level > 0 && record?.node.children?.length) {
        for (const [dx, dz] of QUADRANTS) {
          const child = { x: 2 * address.x + dx, z: 2 * address.z + dz, level: address.level - 1 };
          visit(child, tileRect(child, tileCells), record);
        }
        return;
      }
      const tile = address.level === 0 ? active.get(id) : undefined;
      if (!tile) { missingRegions.push(id); return; }
      const base = tile.record.block.origin, feet = sweep.feet;
      const query = createCapsuleTriangleSweep({ ...sweep, feet: [feet[0] - base[0], feet[1] - base[1], feet[2] - base[2]] });
      const x0 = Math.max(0, Math.floor(queryRect.minX - rect.minX));
      const z0 = Math.max(0, Math.floor(queryRect.minZ - rect.minZ));
      const x1 = Math.min(tileCells - 1, Math.floor(queryRect.maxX - rect.minX));
      const z1 = Math.min(tileCells - 1, Math.floor(queryRect.maxZ - rect.minZ));
      const v = (x: number, z: number): TerraWorldPoint => [x * spacing, height(tile, x, z), z * spacing];
      for (let j = z0; j <= z1; j++) for (let i = x0; i <= x1; i++) {
        const a = v(i, j), b = v(i, j + 1), c = v(i + 1, j + 1), d = v(i + 1, j);
        if (Math.min(a[1], b[1], c[1], d[1]) + base[1] > bounds.max[1] ||
            Math.max(a[1], b[1], c[1], d[1]) + base[1] < bounds.min[1]) continue;
        const index = 2 * (j * tileCells + i);
        query.visit(index, a, b, c);
        query.visit(index + 1, a, c, d);
      }
      const contact = query.hit;
      if (contact && (!hit || contact.fraction < hit.fraction)) hit = {
        ...contact, point: [contact.point[0] + base[0], contact.point[1] + base[1], contact.point[2] + base[2]],
      };
    }

    visit(rootAddress, domain, undefined);
    return { hit, complete: missingRegions.length === 0, missingRegions };
  }

  function streamingSources(camera: TerraWorldPoint, id = 'terrain', priority = 0): readonly StreamingSource[] {
    if (!id || !Number.isFinite(priority)) throw new RangeError('Invalid terrain streaming source');
    const windows = clipmap.windows(camera);
    const far = windows.at(-1)!;
    const sources: StreamingSource[] = [];
    const localLevels = Math.min(windows.length, rootLevel + 1);
    const selectedLevels = Array.from({ length: localLevels }, (_, level) => level);
    if (rootLevel >= localLevels) selectedLevels.push(rootLevel);
    for (const level of selectedLevels) {
      const window = windows[level] ?? far;
      const rect = around(window, 2 * window.step);
      if (!overlaps(domain, rect)) continue;
      sources.push({
        id: id + '/' + level, bounds: boundsOf(rect), domains: TERRAIN_DOMAIN,
        level, priority: priority + level / (rootLevel + 1),
      });
    }
    return sources;
  }

  const collision: TerraCapsuleCollision = { sweepCapsule };
  return {
    adapter, collision, heightAt, streamingSources, capacity: clipmap.capacity,
    update(camera: TerraWorldPoint) { return clipmap.update(camera, revision, (level, x, z) => sample(level, x, z, true)); },
    get residentTiles() { return active.size; },
    get residentHeightBytes() { return active.size * row * row * 4; },
  };
}

/** Publish changed clipmap meshes in extract, before a render module records the frame. */
export function createTerraTerrainModule(options: {
  readonly terrain: Pick<ReturnType<typeof createTerraTerrain>, 'update'>;
  readonly camera: (frame: FrameContext) => TerraWorldPoint;
  readonly target: { setMesh(mesh: TerraTerrainMesh | undefined): void };
  readonly id?: string;
  readonly requires?: readonly ModuleHandle[];
}): Module {
  return {
    id: options.id ?? 'terrain', requires: options.requires,
    install({ scope, system }) {
      scope.own(() => options.target.setMesh(undefined), release => release());
      system({ id: 'extract', phase: 'extract', run(frame) {
        options.target.setMesh(options.terrain.update(options.camera(frame)));
        return undefined;
      } });
      return undefined;
    },
  };
}

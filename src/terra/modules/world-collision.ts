import { buildIndexedMeshBvh, indexedMeshBvhTriangleNormal, intersectIndexedMeshBvh, type IndexedMeshBvh } from '../geometry/mesh-bvh.ts';
import { terraWorldCellKey, type TerraWorldBounds, type TerraWorldNode, type TerraWorldPoint } from '../world/world-streaming-hierarchy.ts';
import type { WorldQueryResult, WorldRegionAdapter, WorldTileProvider } from './world.ts';
import { sweepMeshCapsule, validateCapsuleSweep, type TerraCapsuleContact,
  type TerraCapsuleSweep, type TerraCapsuleSweepResult } from './capsule-collision.ts';

const MAGIC = 0x4c4f4354; // TCOL
const VERSION = 1;
const HEADER_BYTES = 16;
const MAX_VERTICES = 131_072;
const MAX_TRIANGLES = 65_536;
const MAX_BYTES = HEADER_BYTES + 12 * (MAX_VERTICES + MAX_TRIANGLES);
const AXES = [0, 1, 2] as const;

function meshSize(vertices: number, triangles: number) {
  if (!Number.isSafeInteger(vertices) || vertices < 0 || vertices > MAX_VERTICES ||
      !Number.isSafeInteger(triangles) || triangles < 0 || triangles > MAX_TRIANGLES ||
      (triangles === 0 ? vertices !== 0 : vertices < 3)) {
    throw new RangeError('Invalid world collision mesh size');
  }
  const byteLength = HEADER_BYTES + 12 * (vertices + triangles);
  // Include the encoded block, decoded streams and the peak of constructing the CPU BVH.
  return { byteLength, cpuBytes: byteLength + 48 * vertices + 512 * triangles };
}

/** Encode a tile-local, indexed collision mesh for a world pack. */
export function encodeTerraWorldCollisionMesh(positions: Float32Array, indices: Uint32Array):
  { readonly bytes: ArrayBuffer; readonly cpuBytes: number } {
  if (!(positions instanceof Float32Array) || !(indices instanceof Uint32Array)) throw new TypeError('World collision mesh requires Float32 positions and Uint32 indices');
  const vertexCount = positions.length / 3, triangleCount = indices.length / 3;
  const { byteLength, cpuBytes } = meshSize(vertexCount, triangleCount);
  const bytes = new ArrayBuffer(byteLength);
  const view = new DataView(bytes);
  view.setUint32(0, MAGIC, true);
  view.setUint32(4, VERSION, true);
  view.setUint32(8, vertexCount, true);
  view.setUint32(12, triangleCount, true);
  for (const [i, position] of positions.entries()) {
    if (!Number.isFinite(position)) throw new RangeError('World collision position is not finite');
    view.setFloat32(HEADER_BYTES + i * 4, position, true);
  }
  const indicesOffset = HEADER_BYTES + positions.byteLength;
  for (const [i, index] of indices.entries()) {
    if (index >= vertexCount) throw new RangeError('World collision index is outside the vertex array');
    view.setUint32(indicesOffset + i * 4, index, true);
  }
  return { bytes, cpuBytes };
}

interface CollisionRegion {
  readonly id: string;
  readonly origin: TerraWorldPoint;
  readonly bvh: IndexedMeshBvh;
}

export interface TerraWorldCollisionRay {
  readonly origin: TerraWorldPoint;
  readonly direction: TerraWorldPoint;
  /** Finite segment length in world units. */
  readonly maxDistance: number;
}

export interface TerraWorldCollisionHit {
  readonly regionId: string;
  readonly resourceId: string;
  readonly distance: number;
  readonly point: TerraWorldPoint;
  /** Unit geometric normal facing the ray origin. */
  readonly normal: TerraWorldPoint;
  readonly triangleIndex: number;
}

export interface TerraWorldCollisionRayResult {
  /** Nearest hit among the available regions. Check complete before relying on a miss or hit. */
  readonly hit?: TerraWorldCollisionHit;
  readonly complete: boolean;
  readonly missingRegions: readonly string[];
}

export interface TerraWorldCapsuleSweepResult extends TerraCapsuleSweepResult {
  readonly hit?: TerraCapsuleContact & { readonly regionId: string; readonly resourceId: string };
}

interface CollisionQuerySource {
  query(
    bounds: TerraWorldBounds, domain: 'collision', level: number, intersects: (node: TerraWorldNode) => boolean,
  ): WorldQueryResult<TerraWorldNode>;
}

function rayEntry(ray: TerraWorldCollisionRay, bounds: TerraWorldBounds): number | undefined {
  let enter = 0, exit = ray.maxDistance;
  for (const axis of AXES) {
    const start = ray.origin[axis], delta = ray.direction[axis];
    const lo = bounds.min[axis], hi = bounds.max[axis];
    if (delta === 0) {
      if (start < lo || start > hi) return undefined;
      continue;
    }
    const a = (lo - start) / delta, b = (hi - start) / delta;
    enter = Math.max(enter, Math.min(a, b));
    exit = Math.min(exit, Math.max(a, b));
    if (enter > exit) return undefined;
  }
  return enter;
}

/** Owns one world's active collision regions. Publication and retirement use the streaming module's scopes. */
export function createTerraWorldCollision(provider: WorldTileProvider) {
  const resources = provider.catalog.resources.filter(resource => resource.kind === 'collision');
  const blocks = new Map(resources.map(resource => [resource.id, resource]));
  const boundsByBlock = new Map<string, TerraWorldBounds[]>();
  const active = new Map<string, CollisionRegion>();
  for (const node of provider.catalog.nodes) if (node.collision) {
    const bounds = boundsByBlock.get(node.collision) ?? [];
    bounds.push(node.bounds);
    boundsByBlock.set(node.collision, bounds);
  }
  const adapter: WorldRegionAdapter<CollisionRegion> = {
    resources: Object.freeze(resources),
    resource(node, domain) { return domain === 'collision' && node.collision && blocks.has(node.collision) ? node.collision : undefined; },
    async load(id, signal) {
      const block = blocks.get(id);
      if (!block) throw new RangeError('Unknown world collision block ' + id);
      signal.throwIfAborted();
      if (block.byteLength < HEADER_BYTES || block.byteLength > MAX_BYTES) throw new RangeError('Invalid world collision block length');
      const data = await provider.load(id, signal);
      signal.throwIfAborted();
      if (data.byteLength !== block.byteLength) throw new RangeError('Invalid world collision block length');
      const view = new DataView(data);
      if (view.getUint32(0, true) !== MAGIC || view.getUint32(4, true) !== VERSION) throw new RangeError('Invalid world collision block header');
      const vertices = view.getUint32(8, true), triangles = view.getUint32(12, true);
      const { byteLength, cpuBytes } = meshSize(vertices, triangles);
      if (data.byteLength !== byteLength || block.cpuBytes < cpuBytes) throw new RangeError('World collision mesh exceeds its declared size or CPU charge');
      const positions = new Float32Array(vertices * 3), indices = new Uint32Array(triangles * 3);
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (let vertex = 0; vertex < vertices; vertex++) for (const axis of AXES) {
        const i = vertex * 3 + axis;
        const value = view.getFloat32(HEADER_BYTES + i * 4, true);
        const global = block.origin[axis] + value;
        if (!Number.isFinite(global)) throw new RangeError('World collision position is not finite');
        positions[i] = value;
        min[axis] = Math.min(min[axis]!, global);
        max[axis] = Math.max(max[axis]!, global);
      }
      if (vertices && !boundsByBlock.get(id)?.some(bounds =>
        AXES.every(axis => min[axis]! >= bounds.min[axis] && max[axis]! <= bounds.max[axis]))) {
        throw new RangeError('World collision geometry is outside its catalog region bounds');
      }
      const offset = HEADER_BYTES + positions.byteLength;
      for (let i = 0; i < indices.length; i++) indices[i] = view.getUint32(offset + i * 4, true);
      return { id, origin: block.origin, bvh: buildIndexedMeshBvh(positions, indices) };
    },
    attach(id, region, scope) {
      if (region.id !== id || active.has(id)) throw new Error('Invalid or already attached world collision region ' + id);
      scope.own(region, value => { if (active.get(id) === value) active.delete(id); });
      active.set(id, region);
      return undefined;
    },
  };

  return {
    adapter,
    raycast(world: CollisionQuerySource, ray: TerraWorldCollisionRay): TerraWorldCollisionRayResult {
      const { origin, maxDistance } = ray;
      const length = Math.hypot(...ray.direction);
      if (origin.length !== 3 || ray.direction.length !== 3 || !origin.every(Number.isFinite) ||
          !(length > 0) || !Number.isFinite(length) || !Number.isFinite(maxDistance) || maxDistance < 0) {
        throw new RangeError('Invalid world collision ray');
      }
      const direction: TerraWorldPoint = AXES.map(axis => ray.direction[axis] / length) as [number, number, number];
      const end = AXES.map(axis => origin[axis] + direction[axis] * maxDistance);
      if (end.some(value => !Number.isFinite(value))) throw new RangeError('World collision segment exceeds coordinate range');
      const bounds: TerraWorldBounds = {
        min: AXES.map(axis => Math.min(origin[axis], end[axis]!)) as [number, number, number],
        max: AXES.map(axis => Math.max(origin[axis], end[axis]!)) as [number, number, number],
      };
      const normalizedRay = { origin, direction, maxDistance };
      const entries = new Map<TerraWorldNode, number>();
      const coverage = world.query(bounds, 'collision', 0, node => {
        const entry = rayEntry(normalizedRay, node.bounds);
        if (entry === undefined) return false;
        entries.set(node, entry);
        return true;
      });
      const missingRegions = [...coverage.missingRegions];
      const visited = new Set<string>();
      let hit: TerraWorldCollisionHit | undefined;
      for (const node of [...coverage.items].sort((a, b) => entries.get(a)! - entries.get(b)!)) {
        const id = node.collision;
        const regionId = terraWorldCellKey(node.address);
        const region = id === undefined ? undefined : active.get(id);
        if (!region) { missingRegions.push(regionId); continue; }
        if (visited.has(region.id) || (hit && entries.get(node)! > hit.distance)) continue;
        visited.add(region.id);
        const localOrigin = AXES.map(axis => origin[axis] - region.origin[axis]);
        const result = intersectIndexedMeshBvh(region.bvh, localOrigin, direction, { maxDistance: hit?.distance ?? maxDistance });
        if (!result || (hit && result.distance === hit.distance && region.id >= hit.resourceId)) continue;
        const normal = indexedMeshBvhTriangleNormal(region.bvh, result.triangleIndex);
        const facing = normal[0] * direction[0] + normal[1] * direction[1] + normal[2] * direction[2] > 0 ? -1 : 1;
        hit = {
          regionId, resourceId: region.id, triangleIndex: result.triangleIndex, distance: result.distance,
          point: AXES.map(axis => region.origin[axis] + result.point[axis]) as [number, number, number],
          normal: AXES.map(axis => normal[axis] * facing || 0) as [number, number, number],
        };
      }
      return { hit, complete: coverage.complete && missingRegions.length === 0, missingRegions };
    },
    sweepCapsule(world: CollisionQuerySource, sweep: TerraCapsuleSweep): TerraWorldCapsuleSweepResult {
      const coverage = world.query(validateCapsuleSweep(sweep), 'collision', 0, () => true);
      const missingRegions = [...coverage.missingRegions];
      const visited = new Set<string>();
      let hit: TerraWorldCapsuleSweepResult['hit'];
      for (const node of coverage.items) {
        const regionId = terraWorldCellKey(node.address);
        const region = node.collision === undefined ? undefined : active.get(node.collision);
        if (!region) { missingRegions.push(regionId); continue; }
        if (visited.has(region.id)) continue;
        visited.add(region.id);
        const { feet } = sweep;
        const origin = region.origin;
        const contact = sweepMeshCapsule(region.bvh, {
          ...sweep, feet: [feet[0] - origin[0], feet[1] - origin[1], feet[2] - origin[2]],
        });
        if (!contact || (hit && (contact.fraction > hit.fraction ||
          (contact.fraction === hit.fraction && region.id >= hit.resourceId)))) continue;
        hit = {
          ...contact, regionId, resourceId: region.id,
          point: [contact.point[0] + origin[0], contact.point[1] + origin[1], contact.point[2] + origin[2]],
        };
      }
      return { hit, complete: coverage.complete && missingRegions.length === 0, missingRegions };
    },
  };
}

import { buildIndexedMeshBvh, visitIndexedMeshBvhTriangles, type IndexedMeshBvh } from '../geometry/mesh-bvh.ts';
import type { TerraWorldBounds, TerraWorldPoint } from '../world/world-streaming-hierarchy.ts';

/** A vertical capsule translated along delta in world units. Feet is the bottom of the capsule. */
export interface TerraCapsuleSweep {
  readonly feet: TerraWorldPoint;
  readonly radius: number;
  readonly height: number;
  readonly delta: TerraWorldPoint;
}

export interface TerraCapsuleContact {
  /** Portion of delta travelled before contact, in [0, 1]. */
  readonly fraction: number;
  readonly point: TerraWorldPoint;
  /** Separating normal, including curved contacts at edges and vertices. */
  readonly normal: TerraWorldPoint;
  /** Geometric triangle normal oriented toward the capsule. */
  readonly surfaceNormal: TerraWorldPoint;
  readonly triangleIndex: number;
}

export interface TerraCapsuleSweepResult {
  readonly hit?: TerraCapsuleContact;
  readonly complete: boolean;
  readonly missingRegions: readonly string[];
}

export interface TerraCapsuleCollision {
  /** Sweep from a non-intersecting pose. A hit with incomplete coverage is provisional. */
  sweepCapsule(sweep: TerraCapsuleSweep): TerraCapsuleSweepResult;
}

const EMPTY_REGIONS: readonly string[] = Object.freeze([]);

const dot = (a: TerraWorldPoint, b: TerraWorldPoint): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const difference = (a: TerraWorldPoint, b: TerraWorldPoint): TerraWorldPoint => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const addScaled = (a: TerraWorldPoint, b: TerraWorldPoint, scale: number): TerraWorldPoint =>
  [a[0] + b[0] * scale, a[1] + b[1] * scale, a[2] + b[2] * scale];
const scaled = (a: TerraWorldPoint, scale: number): TerraWorldPoint => [a[0] * scale, a[1] * scale, a[2] * scale];
const cross = (a: TerraWorldPoint, b: TerraWorldPoint): TerraWorldPoint =>
  [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const clamp01 = (n: number): number => Math.min(1, Math.max(0, n));

export function capsuleSweepBounds({ feet, delta, radius, height }: TerraCapsuleSweep): TerraWorldBounds {
  const end = addScaled(feet, delta, 1);
  return {
    min: [Math.min(feet[0], end[0]) - radius, Math.min(feet[1], end[1]), Math.min(feet[2], end[2]) - radius],
    max: [Math.max(feet[0], end[0]) + radius, Math.max(feet[1], end[1]) + height, Math.max(feet[2], end[2]) + radius],
  };
}

export function validateCapsuleSweep(sweep: TerraCapsuleSweep): TerraWorldBounds {
  const { feet, delta, radius, height } = sweep;
  if (!Number.isFinite(radius) || radius <= 0 || !Number.isFinite(height) || height < 2 * radius ||
      feet.length !== 3 || delta.length !== 3 || !feet.every(Number.isFinite) || !delta.every(Number.isFinite)) {
    throw new RangeError('Invalid capsule sweep');
  }
  const bounds = capsuleSweepBounds(sweep);
  if (!bounds.min.every(Number.isFinite) || !bounds.max.every(Number.isFinite)) {
    throw new RangeError('Capsule sweep exceeds coordinate range');
  }
  return bounds;
}

interface Triangle {
  readonly vertices: readonly [TerraWorldPoint, TerraWorldPoint, TerraWorldPoint];
  readonly edges: readonly [TerraWorldPoint, TerraWorldPoint, TerraWorldPoint];
  readonly normal: TerraWorldPoint;
  readonly edgeTolerance: number;
}

function prepareTriangle(a: TerraWorldPoint, b: TerraWorldPoint, c: TerraWorldPoint): Triangle | undefined {
  const ab = difference(b, a), bc = difference(c, b), ca = difference(a, c);
  const area = cross(ab, bc);
  const length = Math.hypot(...area);
  const edgeTolerance = 32 * Number.EPSILON * Math.max(dot(ab, ab), dot(bc, bc), dot(ca, ca));
  if (length <= edgeTolerance) return undefined;
  return { vertices: [a, b, c], edges: [ab, bc, ca], normal: scaled(area, 1 / length), edgeTolerance };
}

function insideFace(point: TerraWorldPoint, triangle: Triangle): boolean {
  return triangle.edges.every((edge, i) =>
    dot(cross(edge, difference(point, triangle.vertices[i]!)), triangle.normal) >= -triangle.edgeTolerance);
}

interface ClosestPair {
  readonly point: TerraWorldPoint;
  readonly offset: TerraWorldPoint;
  readonly distanceSquared: number;
}

/** Closest points on the capsule axis and a triangle edge, including degenerate axes. */
function segmentEdgePair(start: TerraWorldPoint, axis: TerraWorldPoint, vertex: TerraWorldPoint, edge: TerraWorldPoint) {
  const offset = difference(start, vertex);
  const axisLength = dot(axis, axis), edgeLength = dot(edge, edge);
  const ab = dot(axis, edge), ao = dot(axis, offset), bo = dot(edge, offset);
  const denominator = axisLength * edgeLength - ab * ab;
  let axisParameter = denominator > 16 * Number.EPSILON * axisLength * edgeLength
    ? clamp01((ab * bo - ao * edgeLength) / denominator) : 0;
  const edgeParameter = (ab * axisParameter + bo) / edgeLength;
  if (axisLength > 0 && (edgeParameter < 0 || edgeParameter > 1)) {
    axisParameter = clamp01((ab * clamp01(edgeParameter) - ao) / axisLength);
  }
  return {
    onAxis: addScaled(start, axis, axisParameter),
    onEdge: addScaled(vertex, edge, clamp01(edgeParameter)),
  };
}

function closestTriangle(start: TerraWorldPoint, axis: TerraWorldPoint, triangle: Triangle): ClosestPair {
  const { normal, vertices, edges } = triangle;
  const startDistance = dot(difference(start, vertices[0]), normal);
  const axisDistance = dot(axis, normal);
  const endDistance = startDistance + axisDistance;
  if (axisDistance !== 0 && startDistance * endDistance <= 0) {
    const point = addScaled(start, axis, -startDistance / axisDistance);
    if (insideFace(point, triangle)) return { point, offset: [0, 0, 0], distanceSquared: 0 };
  }

  let closest: ClosestPair | undefined;
  const consider = (onAxis: TerraWorldPoint, point: TerraWorldPoint) => {
    const offset = difference(onAxis, point);
    const distanceSquared = dot(offset, offset);
    if (!closest || distanceSquared < closest.distanceSquared) closest = { point, offset, distanceSquared };
  };
  const end = addScaled(start, axis, 1);
  const startProjection = addScaled(start, normal, -startDistance);
  if (insideFace(startProjection, triangle)) consider(start, startProjection);
  const endProjection = addScaled(end, normal, -endDistance);
  if (insideFace(endProjection, triangle)) consider(end, endProjection);
  for (let i = 0; i < 3; i++) {
    const { onAxis, onEdge } = segmentEdgePair(start, axis, vertices[i]!, edges[i]!);
    consider(onAxis, onEdge);
  }
  return closest!;
}

function sweepTriangle(
  sweep: TerraCapsuleSweep, start: TerraWorldPoint, axis: TerraWorldPoint,
  triangle: Triangle, index: number, limit: number,
): TerraCapsuleContact | undefined {
  const { radius, delta } = sweep;
  const tolerance = Math.max(1e-9, radius * 1e-6);
  let fraction = 0;
  for (let i = 0; i < 32; i++) {
    const bottom = addScaled(start, delta, fraction);
    const pair = closestTriangle(bottom, axis, triangle);
    const distance = Math.sqrt(pair.distanceSquared);
    const side = dot(difference(addScaled(bottom, axis, .5), triangle.vertices[0]), triangle.normal);
    const normal = distance > tolerance ? scaled(pair.offset, 1 / distance)
      : scaled(triangle.normal, side < 0 ? -1 : 1);
    const closingSpeed = -dot(normal, delta);
    if (closingSpeed <= tolerance * .01) return undefined;
    const advance = (distance - radius) / closingSpeed;
    if (distance - radius <= tolerance || i === 31 || fraction + advance === fraction) {
      return {
        fraction, normal, point: pair.point, triangleIndex: index,
        surfaceNormal: dot(normal, triangle.normal) < 0 ? scaled(triangle.normal, -1) : triangle.normal,
      };
    }
    // The current separating plane gives a lower bound on the time of impact.
    fraction += advance;
    if (fraction > limit) return undefined;
  }
  return undefined;
}

/** Accumulate a capsule sweep over triangles reached by a spatial index. */
export function createCapsuleTriangleSweep(sweep: TerraCapsuleSweep) {
  const start: TerraWorldPoint = [sweep.feet[0], sweep.feet[1] + sweep.radius, sweep.feet[2]];
  const axis: TerraWorldPoint = [0, sweep.height - 2 * sweep.radius, 0];
  let hit: TerraCapsuleContact | undefined;
  return {
    visit(index: number, a: TerraWorldPoint, b: TerraWorldPoint, c: TerraWorldPoint) {
      const triangle = prepareTriangle(a, b, c);
      if (!triangle) return;
      const contact = sweepTriangle(sweep, start, axis, triangle, index, hit?.fraction ?? 1);
      if (contact && (!hit || contact.fraction < hit.fraction ||
          (contact.fraction === hit.fraction && contact.triangleIndex < hit.triangleIndex))) hit = contact;
    },
    get hit() { return hit; },
  };
}

export function sweepMeshCapsule(bvh: IndexedMeshBvh, sweep: TerraCapsuleSweep): TerraCapsuleContact | undefined {
  const bounds = capsuleSweepBounds(sweep);
  const query = createCapsuleTriangleSweep(sweep);
  visitIndexedMeshBvhTriangles(bvh, bounds.min, bounds.max, query.visit);
  return query.hit;
}

/** Build immutable static collision for a standalone scene using the same queries as streamed tiles. */
export function createTerraStaticCollision(positions: ArrayLike<number>, indices: ArrayLike<number>): TerraCapsuleCollision {
  const mesh = buildIndexedMeshBvh(positions, indices);
  return {
    sweepCapsule(sweep) {
      validateCapsuleSweep(sweep);
      return { hit: sweepMeshCapsule(mesh, sweep), complete: true, missingRegions: EMPTY_REGIONS };
    },
  };
}

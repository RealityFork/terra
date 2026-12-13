import { MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES, type AttributeAwareMeshInput, type AttributeAwareMeshResult } from './mesh-simplify-attributes.ts';

export const maxSurfaceCoverTriangles = MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES;

type Point = readonly [number, number, number];
type Mesh = Pick<AttributeAwareMeshInput, 'positions' | 'indices'>;
interface Face {
  a: Point; b: Point; c: Point; center: Point;
  ab: Point; ac: Point; normal: Point; aa: number; cc: number; cross: number;
}

const dot = (a: Point, b: Point) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
const subtract = (a: Point, b: Point): Point => [a[0]-b[0], a[1]-b[1], a[2]-b[2]];
const midpoint = (a: Point, b: Point): Point => [(a[0]+b[0])/2, (a[1]+b[1])/2, (a[2]+b[2])/2];
const unit = (value: number) => Math.min(1, Math.max(0, value));

function faces(mesh: Mesh): Face[] {
  const vertices: Point[] = [];
  for (let i = 0; i < mesh.positions.length; i += 3) {
    vertices.push([mesh.positions[i]!, mesh.positions[i+1]!, mesh.positions[i+2]!]);
  }
  const result: Face[] = [];
  for (let i = 0; i < mesh.indices.length; i += 3) {
    const a = vertices[mesh.indices[i]!]!, b = vertices[mesh.indices[i+1]!]!, c = vertices[mesh.indices[i+2]!]!;
    const ab = subtract(b,a), ac = subtract(c,a);
    const normal: Point = [ab[1]*ac[2] - ab[2]*ac[1], ab[2]*ac[0] - ab[0]*ac[2], ab[0]*ac[1] - ab[1]*ac[0]];
    result.push({ a, b, c, ab, ac, normal, aa:dot(ab,ab), cc:dot(ac,ac), cross:dot(ab,ac),
      center:[(a[0]+b[0]+c[0])/3, (a[1]+b[1]+c[1])/3, (a[2]+b[2]+c[2])/3] });
  }
  return result;
}

// Any convex combination on the target face is a valid witness. Project onto its
// plane inside the simplex or choose the closest of its three segments outside it.
function witnessSquared(p: Point, t: Face): number {
  const ap = subtract(p,t.a), ax = dot(ap,t.ab), ay = dot(ap,t.ac);
  const determinant = t.aa*t.cc - t.cross*t.cross;
  function distance(u: number, v: number) {
    const x = ap[0] - u*t.ab[0] - v*t.ac[0];
    const y = ap[1] - u*t.ab[1] - v*t.ac[1];
    const z = ap[2] - u*t.ab[2] - v*t.ac[2];
    return x*x + y*y + z*z;
  }
  if (determinant > 0) {
    const u = (ax*t.cc - ay*t.cross) / determinant;
    const v = (ay*t.aa - ax*t.cross) / determinant;
    if (u >= 0 && u <= 1 && v >= 0 && v <= 1-u) return distance(u,v);
  }
  const bc = t.aa + t.cc - 2*t.cross;
  const edge = bc > 0 ? unit((ay - ax + t.aa - t.cross)/bc) : 0;
  return Math.min(distance(unit(ax/t.aa),0), distance(0,unit(ay/t.cc)), distance(1-edge,edge));
}

// If each corner has a witness on ONE convex target triangle, barycentric
// interpolation gives every interior point a witness within the same maximum
// distance. Subdivision allows different subtriangles to use different witnesses.
function directed(source: Mesh, src: Face[], srcMap: Uint32Array | undefined,
  target: Mesh, dst: Face[], dstMap: Uint32Array | undefined, limit: number): number {
  // Keep the search bounded while allowing larger meshes comparable work per triangle.
  const maxCandidateVisits = Math.min(12_000_000, Math.max(2_000_000, 256 * Math.max(src.length, dst.length)));
  const fans = new Map<number, Face[]>();
  for (let i = 0; i < target.indices.length; i++) {
    const v = target.indices[i]!, key = dstMap ? dstMap[v]! : v;
    let fan = fans.get(key);
    if (!fan) fans.set(key, fan = []);
    const face = dst[Math.floor(i/3)]!;
    if (fan[fan.length - 1] !== face) fan.push(face);
  }
  const candidates = new Set<Face>();
  let worst = 0, visits = 0;
  const limitSquared = limit * limit;
  const stop = limitSquared / 64;
  function cover(a: Point, b: Point, c: Point, depth: number): number {
    visits += candidates.size;
    if (visits > maxCandidateVisits) return Infinity;
    const x = (a[0]+b[0]+c[0])/3, y = (a[1]+b[1]+c[1])/3, z = (a[2]+b[2]+c[2])/3;
    let closest: Face | undefined, nearest = Infinity;
    for (const other of candidates) {
      const dx = other.center[0]-x, dy = other.center[1]-y, dz = other.center[2]-z;
      const d = dx*dx + dy*dy + dz*dz;
      if (d < nearest) { nearest = d; closest = other; }
    }
    if (!closest) return Infinity;
    const coarse = Math.max(witnessSquared(a,closest), witnessSquared(b,closest), witnessSquared(c,closest));
    if (!depth || coarse <= Math.max(worst,stop)) return coarse;
    const ab = midpoint(a,b), ac = midpoint(a,c), bc = midpoint(b,c);
    return Math.min(coarse, Math.max(cover(a,ab,ac,depth-1), cover(ab,b,bc,depth-1),
      cover(ac,bc,c,depth-1), cover(ab,bc,ac,depth-1)));
  }
  for (let i = 0; i < src.length; i++) {
    candidates.clear();
    const sourceFace = src[i]!;
    for (let j = 0; j < 3; j++) {
      const v = source.indices[3*i+j]!, key = srcMap ? srcMap[v]! : v;
      const fan = fans.get(key);
      if (fan) for (const face of fan) {
        if (dot(sourceFace.normal, face.normal) > 0) candidates.add(face);
      }
    }
    const { a, b, c } = sourceFace;
    worst = Math.max(worst,cover(a,b,c,2));
    if (!(worst < limitSquared) || visits > maxCandidateVisits) return limit;
  }
  return Math.sqrt(worst);
}

/** Optional two-sided bound for untextured opaque LODs. A capped search keeps the original bound. */
export function surfaceCoverBound(source: Mesh, reduced: AttributeAwareMeshResult, original: number): number {
  if (!(original > 0) || source.indices.length > 3 * maxSurfaceCoverTriangles) return original;
  const fine = faces(source), coarse = faces(reduced), map = reduced.sourceVertexToOutputVertex;
  const forward = directed(source,fine,map,reduced,coarse,undefined,original);
  if (!(forward < original)) return original;
  const reverse = directed(reduced,coarse,undefined,source,fine,map,original);
  let magnitude = 0;
  for (const value of source.positions) magnitude = Math.max(magnitude,Math.abs(value));
  for (const value of reduced.positions) magnitude = Math.max(magnitude,Math.abs(value));
  const bound = Math.max(forward,reverse) + magnitude * Number.EPSILON * 256 + Number.MIN_VALUE;
  return Number.isFinite(bound) ? Math.min(original,bound) : original;
}

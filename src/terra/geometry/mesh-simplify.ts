/**
 * Experimental, position-only edge-collapse simplification for one indexed
 * triangle primitive. This is a deliberately narrow subset, not a production
 * mesh simplifier: it rejects non-manifold/degenerate or duplicated-position
 * input, freezes all boundary vertices, preserves local face orientation, and
 * does not accept attributes, seams, morphs, or skin data. It checks local
 * collapse neighborhoods only; it does not test global self-intersections.
 * Per-collapse endpoint displacement yields a conservative object-space
 * symmetric surface-distance bound under the local topology checks documented
 * below; it is not a screen-space bound. The target triangle
 * count is a request; legal collapses may run out before reaching it.
 */

export interface MeshSimplifyOptions {
  readonly targetTriangleCount: number;
}

export interface MeshSimplifyResult {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  /**
   * Initial vertex to compact output representative; 0xffffffff marks unused
   * input vertices. Provenance only; treat as read-only.
   */
  readonly sourceVertexToOutputVertex: Uint32Array;
  readonly inputTriangleCount: number;
  readonly outputTriangleCount: number;
  readonly targetTriangleCount: number;
  readonly collapseCount: number;
  readonly targetReached: boolean;
  /** Always null: this experimental algorithm does not prove a screen-error bound. */
  readonly screenErrorBound: null;
  /** Always false: the API accepts positions/indices only and preserves no attributes. */
  readonly attributesPreserved: false;
  /** Always false: global self-intersections are not checked. */
  readonly selfIntersectionChecksPerformed: false;
  /**
   * Conservative object-space Hausdorff bound for nonempty input/output
   * surfaces, or null for empty surfaces or unsafe accumulation. Not screen-space.
   */
  readonly objectSpaceErrorBound: number | null;
}

export class MeshSimplifyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MeshSimplifyError';
  }
}

type Face = [number, number, number] | null;

interface EdgeCandidate {
  readonly a: number;
  readonly b: number;
  readonly cost: number;
}

interface Adjacency {
  readonly incidentFaces: Set<number>[];
  readonly edgeFaces: Map<string, Set<number>>;
  readonly faceKeys: Map<string, Set<number>>;
  readonly boundaryVertices: Set<number>;
}

function edgeKey(a: number, b: number): string {
  return a < b ? a + ',' + b : b + ',' + a;
}

function faceKey(face: readonly [number, number, number]): string {
  const sorted = [face[0], face[1], face[2]].sort((a, b) => a - b);
  return sorted[0] + ',' + sorted[1] + ',' + sorted[2];
}

function faceEdges(face: readonly [number, number, number]): readonly [readonly [number, number], readonly [number, number], readonly [number, number]] {
  return [[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]];
}

function readFaceNormal(
  positions: readonly number[],
  face: readonly [number, number, number],
  movedVertex = -1,
  movedPosition?: readonly [number, number, number],
): readonly [number, number, number] {
  const point = (vertex: number): readonly [number, number, number] => {
    if (vertex === movedVertex && movedPosition) return movedPosition;
    const offset = vertex * 3;
    return [positions[offset]!, positions[offset + 1]!, positions[offset + 2]!];
  };
  const a = point(face[0]), b = point(face[1]), c = point(face[2]);
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
  return [
    aby * acz - abz * acy,
    abz * acx - abx * acz,
    abx * acy - aby * acx,
  ];
}

function hasUsableArea(normal: readonly [number, number, number]): boolean {
  return Math.hypot(normal[0], normal[1], normal[2]) > 0;
}

function endpointDisplacementBound(
  beforeA: readonly [number, number, number],
  beforeB: readonly [number, number, number],
  after: readonly [number, number, number],
): number {
  let maximumComponent = 0;
  for (let axis = 0; axis < 3; axis += 1) {
    maximumComponent = Math.max(
      maximumComponent,
      Math.abs(beforeA[axis]! - after[axis]!),
      Math.abs(beforeB[axis]! - after[axis]!),
    );
  }
  // ||v||2 <= sqrt(3) * ||v||infinity. Inflate to cover binary64 rounding.
  return maximumComponent * Math.sqrt(3) * (1 + Number.EPSILON * 16) + Number.MIN_VALUE;
}

function accumulateErrorBound(current: number | null, step: number): number | null {
  if (current === null) return null;
  const sum = current + step;
  if (!Number.isFinite(sum)) return null;
  const expanded = sum * (1 + Number.EPSILON * 16) + Number.MIN_VALUE;
  return Number.isFinite(expanded) ? expanded : null;
}

function validatePositionInput(positions: Float32Array, indices: Uint32Array, options: MeshSimplifyOptions): void {
  if (!(positions instanceof Float32Array) || positions.length % 3 !== 0) {
    throw new MeshSimplifyError('positions must be a Float32Array of xyz vertices');
  }
  if (!(indices instanceof Uint32Array) || indices.length % 3 !== 0) {
    throw new MeshSimplifyError('indices must be a Uint32Array of triangle indices');
  }
  if (options === null || typeof options !== 'object' || !Number.isSafeInteger(options.targetTriangleCount) || options.targetTriangleCount < 0) {
    throw new MeshSimplifyError('targetTriangleCount must be a nonnegative safe integer');
  }
  for (let component = 0; component < positions.length; component += 1) {
    if (!Number.isFinite(positions[component])) {
      throw new MeshSimplifyError('positions must contain only finite coordinates');
    }
  }
  const vertexCount = positions.length / 3;
  for (let index = 0; index < indices.length; index += 1) {
    if (indices[index]! >= vertexCount) {
      throw new MeshSimplifyError('index ' + index + ' references a missing vertex');
    }
  }

  // Coincident, separately indexed points may encode UV/normal/material seams.
  // Since this API cannot inspect attributes, reject this ambiguous input.
  const coordinateKeys = new Set<string>();
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const key = positions[offset] + ',' + positions[offset + 1] + ',' + positions[offset + 2];
    if (coordinateKeys.has(key)) {
      throw new MeshSimplifyError('coincident separately indexed vertices may encode unsupported seams');
    }
    coordinateKeys.add(key);
  }
}

function addFace(adjacency: Adjacency, faces: readonly Face[], faceIndex: number): void {
  const face = faces[faceIndex];
  if (!face) return;
  for (const vertex of face) adjacency.incidentFaces[vertex]!.add(faceIndex);
  for (const [a, b] of faceEdges(face)) {
    const key = edgeKey(a, b);
    let incident = adjacency.edgeFaces.get(key);
    if (!incident) {
      incident = new Set<number>();
      adjacency.edgeFaces.set(key, incident);
    }
    incident.add(faceIndex);
  }
  const key = faceKey(face);
  let matching = adjacency.faceKeys.get(key);
  if (!matching) {
    matching = new Set<number>();
    adjacency.faceKeys.set(key, matching);
  }
  matching.add(faceIndex);
}

function removeFace(adjacency: Adjacency, face: readonly [number, number, number], faceIndex: number): void {
  for (const vertex of face) adjacency.incidentFaces[vertex]!.delete(faceIndex);
  for (const [a, b] of faceEdges(face)) {
    const key = edgeKey(a, b);
    const incident = adjacency.edgeFaces.get(key);
    incident?.delete(faceIndex);
    if (incident?.size === 0) adjacency.edgeFaces.delete(key);
  }
  const key = faceKey(face);
  const matching = adjacency.faceKeys.get(key);
  matching?.delete(faceIndex);
  if (matching?.size === 0) adjacency.faceKeys.delete(key);
}

function makeAdjacency(vertexCount: number, faces: readonly Face[]): Adjacency {
  const adjacency: Adjacency = {
    incidentFaces: Array.from({ length: vertexCount }, () => new Set<number>()),
    edgeFaces: new Map<string, Set<number>>(),
    faceKeys: new Map<string, Set<number>>(),
    boundaryVertices: new Set<number>(),
  };
  for (let faceIndex = 0; faceIndex < faces.length; faceIndex += 1) {
    const face = faces[faceIndex];
    if (!face) continue;
    const key = faceKey(face);
    if (adjacency.faceKeys.has(key)) {
      throw new MeshSimplifyError('duplicate triangle faces are not supported');
    }
    addFace(adjacency, faces, faceIndex);
  }

  for (const [key, incident] of adjacency.edgeFaces) {
    if (incident.size > 2) {
      throw new MeshSimplifyError('non-manifold edge ' + key + ' is not supported');
    }
    if (incident.size === 1) {
      const [a, b] = key.split(',').map(Number);
      adjacency.boundaryVertices.add(a!);
      adjacency.boundaryVertices.add(b!);
    } else if (incident.size === 2) {
      const faceIndices = [...incident];
      const first = faces[faceIndices[0]!]!;
      const second = faces[faceIndices[1]!]!;
      const direction = (face: readonly [number, number, number], a: number, b: number): number => {
        for (const [u, v] of faceEdges(face)) {
          if (u === a && v === b) return 1;
          if (u === b && v === a) return -1;
        }
        return 0;
      };
      const [a, b] = key.split(',').map(Number);
      if (direction(first, a!, b!) + direction(second, a!, b!) !== 0) {
        throw new MeshSimplifyError('adjacent faces must have consistent winding');
      }
    }
  }

  // A manifold vertex has one connected link: a cycle in the interior or a
  // path at the boundary. Edge incidence alone misses bow-tie vertices.
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const incidentFaces = adjacency.incidentFaces[vertex]!;
    if (incidentFaces.size === 0) continue;
    const link = new Map<number, Set<number>>();
    const connect = (a: number, b: number): void => {
      let neighbors = link.get(a);
      if (!neighbors) { neighbors = new Set<number>(); link.set(a, neighbors); }
      neighbors.add(b);
    };
    for (const faceIndex of incidentFaces) {
      const face = faces[faceIndex]!;
      const neighbors = face.filter((candidate) => candidate !== vertex);
      if (neighbors.length !== 2) throw new MeshSimplifyError('invalid vertex fan');
      connect(neighbors[0]!, neighbors[1]!);
      connect(neighbors[1]!, neighbors[0]!);
    }
    const degreeOne = [...link.values()].filter((neighbors) => neighbors.size === 1).length;
    if (adjacency.boundaryVertices.has(vertex)) {
      if (degreeOne !== 2 || [...link.values()].some((neighbors) => neighbors.size < 1 || neighbors.size > 2)) {
        throw new MeshSimplifyError('boundary vertex must have one connected path fan');
      }
    } else if ([...link.values()].some((neighbors) => neighbors.size !== 2)) {
      throw new MeshSimplifyError('interior vertex must have one cycle fan');
    }

    const first = link.keys().next().value as number | undefined;
    if (first === undefined) throw new MeshSimplifyError('empty vertex link');
    const visited = new Set<number>([first]);
    const pending = [first];
    while (pending.length > 0) {
      const current = pending.pop()!;
      for (const neighbor of link.get(current)!) {
        if (!visited.has(neighbor)) { visited.add(neighbor); pending.push(neighbor); }
      }
    }
    if (visited.size !== link.size) throw new MeshSimplifyError('disconnected vertex fan is not supported');
  }
  return adjacency;
}

function collectNeighbors(adjacency: Adjacency, faces: readonly Face[], vertex: number): Set<number> {
  const result = new Set<number>();
  for (const faceIndex of adjacency.incidentFaces[vertex]!) {
    const face = faces[faceIndex]!;
    for (const candidate of face) if (candidate !== vertex) result.add(candidate);
  }
  return result;
}

function candidateEdges(positions: readonly number[], edgeFaces: ReadonlyMap<string, Set<number>>): EdgeCandidate[] {
  const candidates: EdgeCandidate[] = [];
  for (const key of edgeFaces.keys()) {
    const [a, b] = key.split(',').map(Number);
    const ax = positions[a! * 3]!, ay = positions[a! * 3 + 1]!, az = positions[a! * 3 + 2]!;
    const bx = positions[b! * 3]!, by = positions[b! * 3 + 1]!, bz = positions[b! * 3 + 2]!;
    const dx = ax - bx, dy = ay - by, dz = az - bz;
    candidates.push({ a: a!, b: b!, cost: dx * dx + dy * dy + dz * dz });
  }
  candidates.sort((left, right) =>
    left.cost - right.cost || left.a - right.a || left.b - right.b);
  return candidates;
}

function collapseEdge(
  keep: number,
  drop: number,
  positions: number[],
  faces: Face[],
  adjacency: Adjacency,
): number | null {
  if (adjacency.boundaryVertices.has(keep) || adjacency.boundaryVertices.has(drop)) return null;
  const sharedFaces = adjacency.edgeFaces.get(edgeKey(keep, drop));
  if (!sharedFaces || sharedFaces.size !== 2) return null;

  const neighborsKeep = collectNeighbors(adjacency, faces, keep);
  const neighborsDrop = collectNeighbors(adjacency, faces, drop);
  const common = new Set([...neighborsKeep].filter((neighbor) => neighborsDrop.has(neighbor)));
  const oppositeVertices: number[] = [];
  for (const faceIndex of sharedFaces) {
    const face = faces[faceIndex]!;
    const opposite = face.find((vertex) => vertex !== keep && vertex !== drop);
    if (opposite === undefined) return null;
    oppositeVertices.push(opposite);
  }
  const expected = new Set(oppositeVertices);
  if (common.size !== expected.size || [...common].some((neighbor) => !expected.has(neighbor))) return null;

  // The two faces removed by the collapse become the segments new-midpoint to
  // each opposite vertex. Require those segments to survive as edges of
  // adjacent faces, rather than silently losing the deleted patch.
  for (const opposite of oppositeVertices) {
    for (const endpoint of [keep, drop]) {
      const edgeFaces = adjacency.edgeFaces.get(edgeKey(endpoint, opposite));
      if (
        !edgeFaces ||
        edgeFaces.size !== 2 ||
        ![...edgeFaces].some((faceIndex) => !sharedFaces.has(faceIndex))
      ) {
        return null;
      }
    }
  }

  const affected = new Set<number>([
    ...adjacency.incidentFaces[keep]!,
    ...adjacency.incidentFaces[drop]!,
  ]);
  const beforeKeep: [number, number, number] = [
    positions[keep * 3]!, positions[keep * 3 + 1]!, positions[keep * 3 + 2]!,
  ];
  const beforeDrop: [number, number, number] = [
    positions[drop * 3]!, positions[drop * 3 + 1]!, positions[drop * 3 + 2]!,
  ];
  const movedPosition: [number, number, number] = [
    Math.fround((beforeKeep[0] + beforeDrop[0]) / 2),
    Math.fround((beforeKeep[1] + beforeDrop[1]) / 2),
    Math.fround((beforeKeep[2] + beforeDrop[2]) / 2),
  ];

  const updated = new Map<number, [number, number, number] | null>();
  const updatedKeys = new Set<string>();
  for (const faceIndex of affected) {
    const face = faces[faceIndex]!;
    if (face.includes(keep) && face.includes(drop)) {
      updated.set(faceIndex, null);
      continue;
    }
    const next: [number, number, number] = face.map((vertex) => vertex === drop ? keep : vertex) as [number, number, number];
    if (new Set(next).size !== 3) return null;
    const previousNormal = readFaceNormal(positions, face);
    const nextNormal = readFaceNormal(positions, next, keep, movedPosition);
    if (!hasUsableArea(nextNormal)) return null;
    const orientation = previousNormal[0] * nextNormal[0] +
      previousNormal[1] * nextNormal[1] +
      previousNormal[2] * nextNormal[2];
    if (!(orientation > 0)) return null;

    const nextKey = faceKey(next);
    if (updatedKeys.has(nextKey)) return null;
    updatedKeys.add(nextKey);
    const collisions = adjacency.faceKeys.get(nextKey);
    if (collisions && [...collisions].some((other) => !affected.has(other))) return null;
    updated.set(faceIndex, next);
  }

  const stepBound = endpointDisplacementBound(beforeKeep, beforeDrop, movedPosition);
  if (!Number.isFinite(stepBound)) return null;

  // Apply the local edit only after all checks succeed.
  for (const faceIndex of affected) {
    const oldFace = faces[faceIndex]!;
    removeFace(adjacency, oldFace, faceIndex);
  }
  positions[keep * 3] = movedPosition[0];
  positions[keep * 3 + 1] = movedPosition[1];
  positions[keep * 3 + 2] = movedPosition[2];
  for (const [faceIndex, next] of updated) {
    faces[faceIndex] = next;
    if (next) addFace(adjacency, faces, faceIndex);
  }
  return stepBound;
}

function compactResult(
  positions: readonly number[],
  faces: readonly Face[],
): { positions: Float32Array; indices: Uint32Array; vertexRemap: Int32Array } {
  const remap = new Int32Array(positions.length / 3);
  remap.fill(-1);
  const compactPositions: number[] = [];
  const compactIndices: number[] = [];
  for (const face of faces) {
    if (!face) continue;
    for (const vertex of face) {
      let mapped = remap[vertex]!;
      if (mapped < 0) {
        mapped = compactPositions.length / 3;
        remap[vertex] = mapped;
        compactPositions.push(positions[vertex * 3]!, positions[vertex * 3 + 1]!, positions[vertex * 3 + 2]!);
      }
      compactIndices.push(mapped);
    }
  }
  return {
    positions: new Float32Array(compactPositions),
    indices: new Uint32Array(compactIndices),
    vertexRemap: remap,
  };
}

function findRepresentative(parent: Int32Array, vertex: number): number {
  let root = vertex;
  while (parent[root] !== root) root = parent[root]!;
  let current = vertex;
  while (parent[current] !== current) {
    const next = parent[current]!;
    parent[current] = root;
    current = next;
  }
  return root;
}

function validateFaces(positions: readonly number[], faces: readonly Face[]): void {
  const seen = new Set<string>();
  for (const face of faces) {
    if (!face) continue;
    if (new Set(face).size !== 3) throw new MeshSimplifyError('simplification produced a repeated-index face');
    const key = faceKey(face);
    if (seen.has(key)) throw new MeshSimplifyError('simplification produced duplicate faces');
    seen.add(key);
    if (!hasUsableArea(readFaceNormal(positions, face))) {
      throw new MeshSimplifyError('simplification produced a zero-area face');
    }
  }
}

/**
 * Greedily collapses legal interior edges in deterministic ascending initial
 * edge-length order. Boundary vertices never move or disappear. This function
 * handles one position/index primitive only; it preserves no attributes and
 * cannot represent their discontinuities. Local orientation checks do not
 * detect global self-intersections. objectSpaceErrorBound is a symmetric
 * geometric set-distance bound under the documented collapse/link conditions;
 * it is not a screen-space bound or a topology/self-intersection guarantee.
 */
export function simplifyIndexedMesh(
  positionsInput: Float32Array,
  indicesInput: Uint32Array,
  options: MeshSimplifyOptions,
): MeshSimplifyResult {
  validatePositionInput(positionsInput, indicesInput, options);
  const positions = Array.from(positionsInput);
  const faces: Face[] = [];
  const inputTriangleCount = indicesInput.length / 3;
  for (let faceIndex = 0; faceIndex < inputTriangleCount; faceIndex += 1) {
    const base = faceIndex * 3;
    const face: [number, number, number] = [
      indicesInput[base]!,
      indicesInput[base + 1]!,
      indicesInput[base + 2]!,
    ];
    if (new Set(face).size !== 3) {
      throw new MeshSimplifyError('repeated-index degenerate faces are not supported');
    }
    if (!hasUsableArea(readFaceNormal(positions, face))) {
      throw new MeshSimplifyError('zero-area degenerate faces are not supported');
    }
    faces.push(face);
  }

  const adjacency = makeAdjacency(positions.length / 3, faces);
  const candidates = candidateEdges(positions, adjacency.edgeFaces);
  const representativeParent = new Int32Array(positions.length / 3);
  for (let vertex = 0; vertex < representativeParent.length; vertex += 1) representativeParent[vertex] = vertex;
  let remainingTriangles = inputTriangleCount;
  let collapseCount = 0;
  // Empty input has no nonempty surface correspondence, so no Hausdorff bound applies.
  let objectSpaceErrorBound: number | null = inputTriangleCount === 0 ? null : 0;

  for (const candidate of candidates) {
    if (remainingTriangles <= options.targetTriangleCount) break;
    if (!adjacency.edgeFaces.has(edgeKey(candidate.a, candidate.b))) continue;
    const stepBound = collapseEdge(candidate.a, candidate.b, positions, faces, adjacency);
    if (stepBound !== null) {
      representativeParent[candidate.b] = candidate.a;
      remainingTriangles -= 2;
      collapseCount += 1;
      objectSpaceErrorBound = accumulateErrorBound(objectSpaceErrorBound, stepBound);
    }
  }

  const compact = compactResult(positions, faces);
  const compactFaces: Face[] = [];
  for (let index = 0; index < compact.indices.length; index += 3) {
    compactFaces.push([compact.indices[index]!, compact.indices[index + 1]!, compact.indices[index + 2]!]);
  }
  validateFaces(Array.from(compact.positions), compactFaces);
  makeAdjacency(compact.positions.length / 3, compactFaces);
  const sourceVertexToOutputVertex = new Uint32Array(representativeParent.length);
  sourceVertexToOutputVertex.fill(0xffff_ffff);
  for (let sourceVertex = 0; sourceVertex < representativeParent.length; sourceVertex += 1) {
    const representative = findRepresentative(representativeParent, sourceVertex);
    const outputVertex = compact.vertexRemap[representative]!;
    if (outputVertex >= 0) sourceVertexToOutputVertex[sourceVertex] = outputVertex;
  }

  return Object.freeze({
    positions: compact.positions,
    indices: compact.indices,
    sourceVertexToOutputVertex,
    inputTriangleCount,
    outputTriangleCount: compact.indices.length / 3,
    targetTriangleCount: options.targetTriangleCount,
    collapseCount,
    targetReached: compact.indices.length / 3 <= options.targetTriangleCount,
    screenErrorBound: null,
    attributesPreserved: false,
    selfIntersectionChecksPerformed: false,
    objectSpaceErrorBound,
  });
}

/**
 * Constrained attribute-aware indexed triangle simplifier.
 *
 * This narrow implementation supports Float32 POSITION plus optional
 * Float32 NORMAL, TEXCOORD_0, TEXCOORD_1, COLOR_0, and TANGENT arrays. Exact coincident
 * position cohorts with differing attributes are treated as protected seams;
 * their vertices never collapse. The implementation preserves these seams,
 * but does not promise a texture/shading error bound.
 */

export interface AttributeAwareMeshInput {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  readonly attributes: {
    readonly NORMAL?: Float32Array;
    readonly TEXCOORD_0?: Float32Array;
    readonly TEXCOORD_1?: Float32Array;
    readonly COLOR_0?: Float32Array;
    readonly TANGENT?: Float32Array;
  };
}

export interface AttributeAwareSimplifyOptions {
  readonly targetTriangleCount: number;
  /** Internal request-scoped budget shared across all levels. */
  readonly workBudget?: AttributeAwareWorkBudget;
}

export interface AttributeAwareMeshResult {
  readonly positions: Float32Array;
  readonly indices: Uint32Array;
  readonly attributes: Readonly<{
    readonly NORMAL?: Float32Array;
    readonly TEXCOORD_0?: Float32Array;
    readonly TEXCOORD_1?: Float32Array;
    readonly COLOR_0?: Float32Array;
    readonly TANGENT?: Float32Array;
  }>;
  /** Initial vertex -> compact output representative; 0xffffffff marks unused inputs. */
  readonly sourceVertexToOutputVertex: Uint32Array;
  readonly inputTriangleCount: number;
  readonly outputTriangleCount: number;
  readonly targetTriangleCount: number;
  readonly collapseCount: number;
  readonly targetReached: boolean;
  /** Geometry-only Hausdorff bound. No attribute or screen-space bound is claimed. */
  readonly objectSpaceErrorBound: number;
  readonly attributesPreserved: true;
  /** True when coincident-position vertices were locked as attribute seams. */
  readonly protectedSeamVertexCount: number;
}

export class AttributeAwareSimplifyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AttributeAwareSimplifyError';
  }
}

/** Topology is valid for source rendering but unsupported by this simplifier. */
export class AttributeAwareUnsupportedTopologyError extends AttributeAwareSimplifyError {
  constructor(message: string) {
    super(message);
    this.name = 'AttributeAwareUnsupportedTopologyError';
  }
}

/** Logical work units, not a wall-clock or physical memory limit. */
export const DEFAULT_ATTRIBUTE_AWARE_WORK_UNITS = 80_000_000;
export class AttributeAwareWorkBudgetExceededError extends Error {
  constructor() { super('attribute-aware LOD work budget exceeded'); this.name = 'AttributeAwareWorkBudgetExceededError'; }
}
export class AttributeAwareWorkBudget {
  private remaining: number;
  constructor(limit = DEFAULT_ATTRIBUTE_AWARE_WORK_UNITS) {
    if (!Number.isSafeInteger(limit) || limit < 0) throw new RangeError('work budget must be a nonnegative safe integer');
    this.remaining = limit;
  }
  charge(units: number): void {
    if (!Number.isSafeInteger(units) || units < 0 || units > this.remaining) throw new AttributeAwareWorkBudgetExceededError();
    this.remaining -= units;
  }
}

type Face = [number, number, number] | null;
type Vec3 = readonly [number, number, number];
type AttributeName = 'NORMAL' | 'TEXCOORD_0' | 'TEXCOORD_1' | 'COLOR_0' | 'TANGENT';

interface AttributeState {
  readonly components: number;
  readonly values: number[];
}

interface Adjacency {
  readonly incidentFaces: Set<number>[];
  readonly edgeFaces: Map<string, Set<number>>;
  readonly faceKeys: Map<string, Set<number>>;
  readonly boundaryVertices: Set<number>;
}

interface Candidate {
  readonly a: number;
  readonly b: number;
  readonly cost: number;
}

export const MAX_ATTRIBUTE_AWARE_LOD_VERTICES = 32_768;
export const MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES = 65_536;
const UNUSED = 0xffff_ffff;

function keyEdge(a: number, b: number): string {
  return a < b ? a + ',' + b : b + ',' + a;
}

function keyFace(face: readonly [number, number, number]): string {
  // Three compare-swaps preserve the sorted key without temporary arrays.
  let low = face[0], middle = face[1], high = face[2];
  if (low > middle) { const temporary = low; low = middle; middle = temporary; }
  if (middle > high) { const temporary = middle; middle = high; high = temporary; }
  if (low > middle) { const temporary = low; low = middle; middle = temporary; }
  return low + ',' + middle + ',' + high;
}

function edges(face: readonly [number, number, number]): readonly (readonly [number, number])[] {
  return [[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]];
}

function normal(positions: readonly number[], face: readonly [number, number, number], moved = -1, movedPosition?: Vec3): Vec3 {
  const point = (vertex: number): Vec3 => {
    if (vertex === moved && movedPosition) return movedPosition;
    const offset = vertex * 3;
    return [positions[offset]!, positions[offset + 1]!, positions[offset + 2]!];
  };
  const a = point(face[0]), b = point(face[1]), c = point(face[2]);
  const abx = b[0] - a[0], aby = b[1] - a[1], abz = b[2] - a[2];
  const acx = c[0] - a[0], acy = c[1] - a[1], acz = c[2] - a[2];
  return [aby * acz - abz * acy, abz * acx - abx * acz, abx * acy - aby * acx];
}

function sameHemisphere(a: Vec3, b: Vec3): boolean {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2] > 0;
}

function usableArea(value: Vec3): boolean {
  return Math.hypot(...value) > 0;
}

function validateInput(input: AttributeAwareMeshInput, options: AttributeAwareSimplifyOptions): void {
  if (input === null || typeof input !== 'object' ||
      !(input.positions instanceof Float32Array) ||
      !(input.indices instanceof Uint32Array) ||
      input.positions.length % 3 !== 0 || input.indices.length % 3 !== 0) {
    throw new AttributeAwareSimplifyError('positions and triangle indices must be xyz Float32Array and Uint32Array');
  }
  if (options === null || typeof options !== 'object' ||
      !Number.isSafeInteger(options.targetTriangleCount) || options.targetTriangleCount < 0) {
    throw new AttributeAwareSimplifyError('targetTriangleCount must be a nonnegative safe integer');
  }
  const vertexCount = input.positions.length / 3;
  if (vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES || input.indices.length / 3 > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES) {
    throw new AttributeAwareSimplifyError('input exceeds the bounded attribute-aware simplifier budget');
  }
  if (input.indices.length === 0 || input.indices.length % 3 !== 0) {
    throw new AttributeAwareSimplifyError('input must contain at least one complete triangle');
  }
  for (const value of input.positions) {
    if (!Number.isFinite(value)) throw new AttributeAwareSimplifyError('positions must contain only finite values');
  }
  for (const index of input.indices) {
    if (index >= vertexCount) throw new AttributeAwareSimplifyError('index references a missing vertex');
  }

  const attributeRecord = input.attributes as unknown as Record<string, unknown>;
  if (attributeRecord === null || typeof attributeRecord !== 'object' || Array.isArray(attributeRecord)) {
    throw new AttributeAwareSimplifyError('attributes must be an object');
  }
  const allowed: readonly AttributeName[] = ['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT'];
  for (const name of Object.keys(attributeRecord)) {
    if (!allowed.includes(name as AttributeName)) {
      throw new AttributeAwareSimplifyError('unsupported vertex attribute ' + name);
    }
  }
  const specs: readonly [AttributeName, number, boolean][] = [
    ['NORMAL', 3, false],
    ['TEXCOORD_0', 2, false],
    ['TEXCOORD_1', 2, false],
    ['COLOR_0', -1, false],
    ['TANGENT', 4, false],
  ];
  for (const [name, fixedComponents] of specs) {
    const value = attributeRecord[name];
    if (value === undefined) continue;
    if (!(value instanceof Float32Array)) {
      throw new AttributeAwareSimplifyError(name + ' must be a Float32Array in this constrained API');
    }
    const components = fixedComponents < 0 ? value.length / vertexCount : fixedComponents;
    const minimumComponents = fixedComponents < 0 ? 3 : 1;
    if (!Number.isInteger(components) || components < minimumComponents || components > 4 ||
        (fixedComponents > 0 && components !== fixedComponents) ||
        value.length !== vertexCount * components) {
      throw new AttributeAwareSimplifyError(name + ' has an unsupported component count or vertex count');
    }
    for (const component of value) {
      if (!Number.isFinite(component)) {
        throw new AttributeAwareSimplifyError(name + ' must contain only finite values');
      }
    }
  }
  if (attributeRecord.TANGENT !== undefined && attributeRecord.NORMAL === undefined) {
    throw new AttributeAwareSimplifyError('TANGENT requires NORMAL');
  }
  const normals = attributeRecord.NORMAL as Float32Array | undefined;
  const tangents = attributeRecord.TANGENT as Float32Array | undefined;
  if (normals) {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const offset = vertex * 3;
      const length = Math.hypot(normals[offset]!, normals[offset + 1]!, normals[offset + 2]!);
      if (Math.abs(length - 1) > 1e-4) {
        throw new AttributeAwareSimplifyError('NORMAL vectors must be unit length within Float32 rounding tolerance');
      }
    }
  }
  if (tangents && normals) {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const no = vertex * 3, to = vertex * 4;
      const nx = normals[no]!, ny = normals[no + 1]!, nz = normals[no + 2]!;
      const tx = tangents[to]!, ty = tangents[to + 1]!, tz = tangents[to + 2]!;
      const nl = Math.hypot(nx, ny, nz), tl = Math.hypot(tx, ty, tz);
      const w = tangents[to + 3]!;
      if (Math.abs(tl - 1) > 1e-4 || (w !== 1 && w !== -1) ||
          Math.abs(nx * tx + ny * ty + nz * tz) / nl > 0.05) {
        throw new AttributeAwareSimplifyError('TANGENT must be unit length, orthogonal to NORMAL, with handedness +/-1');
      }
    }
  }
}

function faceEdges(face: readonly [number, number, number]): readonly (readonly [number, number])[] {
  return [[face[0], face[1]], [face[1], face[2]], [face[2], face[0]]];
}

function addFace(adjacency: Adjacency, faces: readonly Face[], faceIndex: number): void {
  const face = faces[faceIndex];
  if (!face) return;
  for (const vertex of face) adjacency.incidentFaces[vertex]!.add(faceIndex);
  for (const [a, b] of faceEdges(face)) {
    const key = keyEdge(a, b);
    let linked = adjacency.edgeFaces.get(key);
    if (!linked) { linked = new Set<number>(); adjacency.edgeFaces.set(key, linked); }
    linked.add(faceIndex);
  }
  const faceId = keyFace(face);
  let identical = adjacency.faceKeys.get(faceId);
  if (!identical) { identical = new Set<number>(); adjacency.faceKeys.set(faceId, identical); }
  identical.add(faceIndex);
}

function removeFace(adjacency: Adjacency, face: readonly [number, number, number], faceIndex: number): void {
  for (const vertex of face) adjacency.incidentFaces[vertex]!.delete(faceIndex);
  for (const [a, b] of faceEdges(face)) {
    const key = keyEdge(a, b);
    const linked = adjacency.edgeFaces.get(key);
    linked?.delete(faceIndex);
    if (linked?.size === 0) adjacency.edgeFaces.delete(key);
  }
  const faceId = keyFace(face);
  const identical = adjacency.faceKeys.get(faceId);
  identical?.delete(faceIndex);
  if (identical?.size === 0) adjacency.faceKeys.delete(faceId);
}

function validateAndBuildAdjacency(vertexCount: number, faces: readonly Face[]): Adjacency {
  const adjacency: Adjacency = {
    incidentFaces: Array.from({ length: vertexCount }, () => new Set<number>()),
    edgeFaces: new Map(),
    faceKeys: new Map(),
    boundaryVertices: new Set(),
  };
  for (let i = 0; i < faces.length; i += 1) {
    const face = faces[i];
    if (!face) continue;
    const id = keyFace(face);
    if (adjacency.faceKeys.has(id)) throw new AttributeAwareUnsupportedTopologyError('duplicate triangle faces are unsupported');
    addFace(adjacency, faces, i);
  }

  for (const [edge, linked] of adjacency.edgeFaces) {
    if (linked.size > 2) throw new AttributeAwareUnsupportedTopologyError('non-manifold edges are unsupported');
    if (linked.size === 1) {
      for (const vertex of edge.split(',').map(Number)) adjacency.boundaryVertices.add(vertex);
    } else if (linked.size === 2) {
      const facesForEdge = [...linked].map((faceIndex) => faces[faceIndex]!);
      const direction = (face: readonly [number, number, number], a: number, b: number): number => {
        for (const [u, v] of faceEdges(face)) {
          if (u === a && v === b) return 1;
          if (u === b && v === a) return -1;
        }
        return 0;
      };
      const [a, b] = edge.split(',').map(Number) as [number, number];
      if (direction(facesForEdge[0]!, a, b) + direction(facesForEdge[1]!, a, b) !== 0) {
        throw new AttributeAwareUnsupportedTopologyError('adjacent faces must have consistent winding');
      }
    }
  }

  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const incident = adjacency.incidentFaces[vertex]!;
    if (incident.size === 0) continue;
    const link = new Map<number, Set<number>>();
    const connect = (a: number, b: number): void => {
      let neighbors = link.get(a);
      if (!neighbors) { neighbors = new Set(); link.set(a, neighbors); }
      neighbors.add(b);
    };
    for (const faceIndex of incident) {
      const fan = faces[faceIndex]!;
      const around = fan.filter((value) => value !== vertex);
      if (around.length !== 2) throw new AttributeAwareSimplifyError('invalid vertex fan');
      connect(around[0]!, around[1]!);
      connect(around[1]!, around[0]!);
    }
    const degreeOne = [...link.values()].filter((neighbors) => neighbors.size === 1).length;
    if (adjacency.boundaryVertices.has(vertex)) {
      if (degreeOne !== 2 || [...link.values()].some((neighbors) => neighbors.size < 1 || neighbors.size > 2)) {
        throw new AttributeAwareUnsupportedTopologyError('boundary vertex must have one connected path fan');
      }
    } else if ([...link.values()].some((neighbors) => neighbors.size !== 2)) {
      throw new AttributeAwareSimplifyError('interior vertex must have one connected cycle fan');
    }
    const first = link.keys().next().value as number | undefined;
    if (first === undefined) throw new AttributeAwareSimplifyError('empty vertex link');
    const visited = new Set<number>([first]);
    const pending = [first];
    while (pending.length > 0) {
      const current = pending.pop()!;
      for (const neighbor of link.get(current)!) {
        if (!visited.has(neighbor)) { visited.add(neighbor); pending.push(neighbor); }
      }
    }
    if (visited.size !== link.size) throw new AttributeAwareUnsupportedTopologyError('disconnected vertex fans are unsupported');
  }
  return adjacency;
}

function detectSeams(
  positions: Float32Array,
  indices: Uint32Array,
  attributes: Map<AttributeName, AttributeState>,
): Set<number> {
  const referenced = new Set<number>(indices);
  const cohorts = new Map<string, number[]>();
  for (const vertex of referenced) {
    const offset = vertex * 3;
    const key = positions[offset] + ',' + positions[offset + 1] + ',' + positions[offset + 2];
    let cohort = cohorts.get(key);
    if (!cohort) { cohort = []; cohorts.set(key, cohort); }
    cohort.push(vertex);
  }
  const protectedVertices = new Set<number>();
  for (const cohort of cohorts.values()) {
    if (cohort.length < 2) continue;
    let differs = false;
    for (const [name, state] of attributes) {
      const first = cohort[0]! * state.components;
      for (let member = 1; member < cohort.length && !differs; member += 1) {
        const current = cohort[member]! * state.components;
        for (let component = 0; component < state.components; component += 1) {
          if (state.values[first + component] !== state.values[current + component]) {
            differs = true;
            break;
          }
        }
      }
    }
    if (!differs) {
      throw new AttributeAwareUnsupportedTopologyError('coincident referenced vertices without an attribute seam are ambiguous');
    }
    for (const vertex of cohort) protectedVertices.add(vertex);
  }
  return protectedVertices;
}

function makeAttributeStates(input: AttributeAwareMeshInput): Map<AttributeName, AttributeState> {
  const result = new Map<AttributeName, AttributeState>();
  const names: readonly AttributeName[] = ['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT'];
  for (const name of names) {
    const values = input.attributes[name];
    if (!values) continue;
    const components = values.length / (input.positions.length / 3);
    result.set(name, { components, values: Array.from(values) });
  }
  return result;
}

function neighbors(adjacency: Adjacency, faces: readonly Face[], vertex: number): Set<number> {
  const result = new Set<number>();
  for (const faceIndex of adjacency.incidentFaces[vertex]!) {
    const face = faces[faceIndex]!;
    for (const candidate of face) if (candidate !== vertex) result.add(candidate);
  }
  return result;
}

function candidateList(positions: readonly number[], edgeFaces: ReadonlyMap<string, Set<number>>, budget: AttributeAwareWorkBudget): Candidate[] {
  const result: Candidate[] = [];
  for (const edge of edgeFaces.keys()) {
    const [a, b] = edge.split(',').map(Number) as [number, number];
    const dx = positions[a * 3]! - positions[b * 3]!;
    const dy = positions[a * 3 + 1]! - positions[b * 3 + 1]!;
    const dz = positions[a * 3 + 2]! - positions[b * 3 + 2]!;
    result.push({ a, b, cost: dx * dx + dy * dy + dz * dz });
  }
  result.sort((a, b) => { budget.charge(1); return a.cost - b.cost || a.a - b.a || a.b - b.b; });
  return result;
}

function normalize3(x: number, y: number, z: number): [number, number, number] | null {
  const length = Math.hypot(x, y, z);
  if (!Number.isFinite(length) || length <= 1e-12) return null;
  return [x / length, y / length, z / length];
}

function interpolateAttributes(
  keep: number,
  drop: number,
  states: Map<AttributeName, AttributeState>,
): Map<AttributeName, number[]> | null {
  const output = new Map<AttributeName, number[]>();
  const normalState = states.get('NORMAL');
  let mergedNormal: [number, number, number] | undefined;
  if (normalState) {
    const no = keep * 3, nd = drop * 3;
    const value = normalize3(
      (normalState.values[no]! + normalState.values[nd]!) / 2,
      (normalState.values[no + 1]! + normalState.values[nd + 1]!) / 2,
      (normalState.values[no + 2]! + normalState.values[nd + 2]!) / 2,
    );
    if (!value) return null;
    mergedNormal = value;
    output.set('NORMAL', value);
  }

  for (const [name, state] of states) {
    if (name === 'NORMAL') continue;
    const a = keep * state.components, b = drop * state.components;
    const value = Array.from({ length: state.components }, (_, component) =>
      (state.values[a + component]! + state.values[b + component]!) / 2);
    if (name === 'TANGENT') {
      const tangentState = state;
      const signA = Math.sign(tangentState.values[a + 3]!);
      const signB = Math.sign(tangentState.values[b + 3]!);
      if (signA !== signB || Math.abs(signA) !== 1) return null;
      if (!mergedNormal) return null;
      const tangent = normalize3(value[0]!, value[1]!, value[2]!);
      if (!tangent) return null;
      const projection = tangent[0] * mergedNormal[0] +
        tangent[1] * mergedNormal[1] + tangent[2] * mergedNormal[2];
      const orthogonal = normalize3(
        tangent[0] - projection * mergedNormal[0],
        tangent[1] - projection * mergedNormal[1],
        tangent[2] - projection * mergedNormal[2],
      );
      if (!orthogonal) return null;
      value[0] = orthogonal[0]; value[1] = orthogonal[1]; value[2] = orthogonal[2];
      value[3] = signA;
    }
    output.set(name, value);
  }
  return output;
}

function setMergedAttributes(keep: number, merged: Map<AttributeName, number[]>, states: Map<AttributeName, AttributeState>): void {
  for (const [name, values] of merged) {
    const state = states.get(name)!;
    for (let component = 0; component < state.components; component += 1) {
      state.values[keep * state.components + component] = Math.fround(values[component]!);
    }
  }
}

function endpointDisplacement(a: Vec3, b: Vec3, midpoint: Vec3): number {
  return Math.max(
    Math.hypot(a[0] - midpoint[0], a[1] - midpoint[1], a[2] - midpoint[2]),
    Math.hypot(b[0] - midpoint[0], b[1] - midpoint[1], b[2] - midpoint[2]),
  ) * (1 + Number.EPSILON * 32) + Number.MIN_VALUE;
}

function collapse(
  keep: number,
  drop: number,
  positions: number[],
  faces: Face[],
  adjacency: Adjacency,
  protectedVertices: ReadonlySet<number>,
  positionOwners: Map<string, Set<number>>,
  attributes: Map<AttributeName, AttributeState>,
  budget: AttributeAwareWorkBudget,
  originalNormals?: readonly Vec3[],
): number | null {
  if (adjacency.boundaryVertices.has(keep) || adjacency.boundaryVertices.has(drop) ||
      protectedVertices.has(keep) || protectedVertices.has(drop)) return null;
  const shared = adjacency.edgeFaces.get(keyEdge(keep, drop));
  if (!shared || shared.size !== 2) return null;
  const neighborsKeep = neighbors(adjacency, faces, keep);
  const neighborsDrop = neighbors(adjacency, faces, drop);
  const common = new Set([...neighborsKeep].filter((vertex) => neighborsDrop.has(vertex)));
  const opposite: number[] = [];
  for (const faceIndex of shared) {
    const face = faces[faceIndex]!;
    const value = face.find((vertex) => vertex !== keep && vertex !== drop);
    if (value === undefined) return null;
    opposite.push(value);
  }
  const expected = new Set(opposite);
  if (common.size !== expected.size || [...common].some((vertex) => !expected.has(vertex))) return null;
  for (const vertex of opposite) {
    for (const endpoint of [keep, drop]) {
      const incident = adjacency.edgeFaces.get(keyEdge(endpoint, vertex));
      if (!incident || incident.size !== 2 ||
          ![...incident].some((faceIndex) => !shared.has(faceIndex))) return null;
    }
  }

  const beforeKeep: [number, number, number] = [
    positions[keep * 3]!, positions[keep * 3 + 1]!, positions[keep * 3 + 2]!,
  ];
  const beforeDrop: [number, number, number] = [
    positions[drop * 3]!, positions[drop * 3 + 1]!, positions[drop * 3 + 2]!,
  ];
  const midpoint: [number, number, number] = [
    Math.fround((beforeKeep[0] + beforeDrop[0]) * 0.5),
    Math.fround((beforeKeep[1] + beforeDrop[1]) * 0.5),
    Math.fround((beforeKeep[2] + beforeDrop[2]) * 0.5),
  ];
  const mergedAttributes = interpolateAttributes(keep, drop, attributes);
  if (!mergedAttributes) return null;

  const midpointKey = midpoint.join(',');
  const previousKeepKey = beforeKeep.join(',');
  const previousDropKey = beforeDrop.join(',');
  const collisions = positionOwners.get(midpointKey);
  budget.charge(collisions?.size ?? 0);
  if (collisions && [...collisions].some((vertex) => vertex !== keep && vertex !== drop)) return null;

  const affected = new Set<number>([
    ...adjacency.incidentFaces[keep]!,
    ...adjacency.incidentFaces[drop]!,
  ]);
  const updates = new Map<number, [number, number, number] | null>();
  const updatedFaces = new Set<string>();
  for (const faceIndex of affected) {
    const face = faces[faceIndex]!;
    if (face.includes(keep) && face.includes(drop)) {
      updates.set(faceIndex, null);
      continue;
    }
    const next = face.map((vertex) => vertex === drop ? keep : vertex) as [number, number, number];
    if (new Set(next).size !== 3) return null;
    const oldNormal = normal(positions, face);
    const newNormal = normal(positions, next, keep, midpoint);
    if (!usableArea(newNormal) || !sameHemisphere(oldNormal, newNormal) ||
        (originalNormals && !sameHemisphere(originalNormals[faceIndex]!, newNormal))) {
      return null;
    }
    const faceId = keyFace(next);
    if (updatedFaces.has(faceId)) return null;
    updatedFaces.add(faceId);
    const collisionFaces = adjacency.faceKeys.get(faceId);
    budget.charge(collisionFaces?.size ?? 0);
    if (collisionFaces && [...collisionFaces].some((other) => !affected.has(other))) return null;
    updates.set(faceIndex, next);
  }

  for (const faceIndex of affected) removeFace(adjacency, faces[faceIndex]!, faceIndex);
  positions[keep * 3] = midpoint[0]; positions[keep * 3 + 1] = midpoint[1]; positions[keep * 3 + 2] = midpoint[2];
  setMergedAttributes(keep, mergedAttributes, attributes);
  for (const [faceIndex, next] of updates) {
    faces[faceIndex] = next;
    if (next) addFace(adjacency, faces, faceIndex);
  }

  const oldKeep = positionOwners.get(previousKeepKey);
  oldKeep?.delete(keep);
  if (oldKeep?.size === 0) positionOwners.delete(previousKeepKey);
  const oldDrop = positionOwners.get(previousDropKey);
  oldDrop?.delete(drop);
  if (oldDrop?.size === 0) positionOwners.delete(previousDropKey);
  let newOwners = positionOwners.get(midpointKey);
  if (!newOwners) { newOwners = new Set<number>(); positionOwners.set(midpointKey, newOwners); }
  newOwners.add(keep);

  return endpointDisplacement(beforeKeep, beforeDrop, midpoint);
}

function compact(
  positions: readonly number[],
  attributes: Map<AttributeName, AttributeState>,
  faces: readonly Face[],
  sourceVertexCount: number,
): {
  positions: Float32Array;
  indices: Uint32Array;
  attributes: Record<string, Float32Array>;
  vertexRemap: Int32Array;
} {
  const remap = new Int32Array(sourceVertexCount);
  remap.fill(-1);
  const outPositions: number[] = [], outIndices: number[] = [];
  const outAttributes = new Map<AttributeName, number[]>();
  for (const name of attributes.keys()) outAttributes.set(name, []);
  for (const face of faces) {
    if (!face) continue;
    for (const vertex of face) {
      let output = remap[vertex]!;
      if (output < 0) {
        output = outPositions.length / 3;
        remap[vertex] = output;
        const offset = vertex * 3;
        outPositions.push(positions[offset]!, positions[offset + 1]!, positions[offset + 2]!);
        for (const [name, state] of attributes) {
          const source = vertex * state.components;
          const destination = outAttributes.get(name)!;
          for (let component = 0; component < state.components; component += 1) {
            destination.push(state.values[source + component]!);
          }
        }
      }
      outIndices.push(output);
    }
  }
  const typedAttributes: Record<string, Float32Array> = {};
  for (const [name, values] of outAttributes) typedAttributes[name] = new Float32Array(values);
  return {
    positions: new Float32Array(outPositions),
    indices: new Uint32Array(outIndices),
    attributes: typedAttributes,
    vertexRemap: remap,
  };
}

function findRoot(parent: Int32Array, vertex: number, budget: AttributeAwareWorkBudget): number {
  let root = vertex;
  while (parent[root] !== root) { budget.charge(1); root = parent[root]!; }
  let current = vertex;
  while (parent[current] !== current) {
    budget.charge(1);
    const next = parent[current]!;
    parent[current] = root;
    current = next;
  }
  return root;
}

/** A request-local deterministic collapse stream for descending targets. */
function createAttributeAwareSimplifierSessionInternal(
  input: AttributeAwareMeshInput,
  workBudget: AttributeAwareWorkBudget,
  preserveSourceOrientation = false,
): { snapshot(targetTriangleCount: number): AttributeAwareMeshResult } {
  const budget = workBudget;
  const scanUnits = input.positions.length / 3 + input.indices.length;
  // Charge initialization and each subsequent compact/revalidation separately.
  budget.charge(64 * scanUnits);
  const positions = Array.from(input.positions);
  const attributeStates = makeAttributeStates(input);
  const sourceTriangleCount = input.indices.length / 3;
  const faces: Face[] = [];
  // Consecutive locally valid collapses may together turn a face through more than 90 degrees.
  const originalNormals: Vec3[] | undefined = preserveSourceOrientation ? [] : undefined;
  const referenced = new Set<number>();
  for (let triangle = 0; triangle < sourceTriangleCount; triangle += 1) {
    const face: [number, number, number] = [
      input.indices[triangle * 3]!, input.indices[triangle * 3 + 1]!, input.indices[triangle * 3 + 2]!,
    ];
    if (new Set(face).size !== 3) throw new AttributeAwareUnsupportedTopologyError('repeated-index degenerate faces are unsupported');
    const faceNormal = normal(positions, face);
    if (!usableArea(faceNormal)) throw new AttributeAwareUnsupportedTopologyError('zero-area faces are unsupported');
    originalNormals?.push(faceNormal);
    for (const vertex of face) referenced.add(vertex);
    faces.push(face);
  }
  const adjacency = validateAndBuildAdjacency(positions.length / 3, faces);
  const protectedVertices = detectSeams(input.positions, input.indices, attributeStates);
  const positionOwners = new Map<string, Set<number>>();
  for (const vertex of referenced) {
    const offset = vertex * 3;
    const key = [input.positions[offset], input.positions[offset + 1], input.positions[offset + 2]].join(',');
    let owners = positionOwners.get(key);
    if (!owners) { owners = new Set<number>(); positionOwners.set(key, owners); }
    owners.add(vertex);
  }

  const parent = new Int32Array(positions.length / 3);
  for (let vertex = 0; vertex < parent.length; vertex += 1) parent[vertex] = vertex;
  const candidates = candidateList(positions, adjacency.edgeFaces, budget);
  let remaining = sourceTriangleCount;
  let collapseCount = 0;
  let errorBound = 0;
  let nextCandidate = 0, previousTarget = Number.MAX_SAFE_INTEGER, failed = false;
  return {
    snapshot(targetTriangleCount: number): AttributeAwareMeshResult {
      if (failed) throw new AttributeAwareSimplifyError('simplifier session is no longer usable');
      if (!Number.isSafeInteger(targetTriangleCount) || targetTriangleCount < 0 || targetTriangleCount > previousTarget) {
        throw new AttributeAwareSimplifyError('session targets must be nonnegative safe integers in descending order');
      }
      previousTarget = targetTriangleCount;
      try {
        while (remaining > targetTriangleCount && nextCandidate < candidates.length) {
          const candidate = candidates[nextCandidate++]!;
          if (!adjacency.edgeFaces.has(keyEdge(candidate.a, candidate.b))) continue;
          // Account for repeated neighbor/fan/affected-face traversals before they allocate.
          budget.charge(64 * (1 + adjacency.incidentFaces[candidate.a]!.size + adjacency.incidentFaces[candidate.b]!.size));
          const step = collapse(
            candidate.a, candidate.b, positions, faces, adjacency,
            protectedVertices, positionOwners, attributeStates, budget, originalNormals,
          );
          if (step === null) continue;
          parent[candidate.b] = candidate.a;
          remaining -= 2;
          collapseCount += 1;
          errorBound += step;
          if (!Number.isFinite(errorBound)) throw new AttributeAwareSimplifyError('position error bound overflowed');
          errorBound = errorBound * (1 + Number.EPSILON * 32) + Number.MIN_VALUE;
        }

        budget.charge(32 * scanUnits);
        const output = compact(positions, attributeStates, faces, parent.length);
        const outputFaces: Face[] = [];
        for (let offset = 0; offset < output.indices.length; offset += 3) {
          outputFaces.push([output.indices[offset]!, output.indices[offset + 1]!, output.indices[offset + 2]!]);
        }
        validateAndBuildAdjacency(output.positions.length / 3, outputFaces);
        const sourceVertexToOutputVertex = new Uint32Array(parent.length);
        sourceVertexToOutputVertex.fill(UNUSED);
        for (let source = 0; source < parent.length; source += 1) {
          const root = findRoot(parent, source, budget);
          const outputIndex = output.vertexRemap[root]!;
          if (outputIndex >= 0) sourceVertexToOutputVertex[source] = outputIndex;
        }

        const attributes = Object.freeze({ ...output.attributes });
        return Object.freeze({
          positions: output.positions,
          indices: output.indices,
          attributes,
          sourceVertexToOutputVertex,
          inputTriangleCount: sourceTriangleCount,
          outputTriangleCount: output.indices.length / 3,
          targetTriangleCount,
          collapseCount,
          targetReached: output.indices.length / 3 <= targetTriangleCount,
          objectSpaceErrorBound: errorBound,
          attributesPreserved: true as const,
          protectedSeamVertexCount: protectedVertices.size,
        });
      } catch (error) { failed = true; throw error; }
    },
  };
}

/** Validate once before creating a bounded request-local collapse session. */
export function createAttributeAwareSimplifierSession(
  input: AttributeAwareMeshInput, workBudget = new AttributeAwareWorkBudget(), preserveSourceOrientation = false,
): { snapshot(targetTriangleCount: number): AttributeAwareMeshResult } {
  validateInput(input, { targetTriangleCount: 0, workBudget });
  return createAttributeAwareSimplifierSessionInternal(input, workBudget, preserveSourceOrientation);
}

/** Simplify one primitive with the original one-shot API. */
export function simplifyAttributeAwareMesh(input: AttributeAwareMeshInput, options: AttributeAwareSimplifyOptions): AttributeAwareMeshResult {
  validateInput(input, options);
  return createAttributeAwareSimplifierSessionInternal(input, options.workBudget ?? new AttributeAwareWorkBudget()).snapshot(options.targetTriangleCount);
}

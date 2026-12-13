/**
 * Deterministic, area-weighted tangent construction for indexed triangle lists.
 *
 * This is Terra's simple per-source-vertex algorithm, not MikkTSpace. It does
 * not split vertices or weld seams: callers must encode UV/normal seams as
 * separate vertices in the supplied indexed mesh.
 */

export interface GltfTangentInput {
  /** Packed XYZ positions, one tuple per source vertex. */
  positions: ArrayLike<number>;
  /** Packed XYZ normals, one tuple per source vertex. */
  normals: ArrayLike<number>;
  /** Packed XY TEXCOORD_0 values, one tuple per source vertex. */
  texcoords: ArrayLike<number>;
  /** Indexed TRIANGLES element stream. */
  indices: ArrayLike<number>;
}

export class GltfTangentGenerationError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfTangentGenerationError';
  }
}

function finiteAt(values: ArrayLike<number>, index: number, label: string): number {
  const value = values[index];
  if (value === undefined || !Number.isFinite(value)) {
    throw new GltfTangentGenerationError(`${label}[${index}] must be finite`);
  }
  return value;
}

function cross(a: number[], b: number[]): number[] {
  return [
    a[1]! * b[2]! - a[2]! * b[1]!,
    a[2]! * b[0]! - a[0]! * b[2]!,
    a[0]! * b[1]! - a[1]! * b[0]!,
  ];
}

function dot(a: number[], b: number[]): number {
  return a[0]! * b[0]! + a[1]! * b[1]! + a[2]! * b[2]!;
}

function length(a: number[]): number {
  return Math.hypot(a[0]!, a[1]!, a[2]!);
}

/**
 * Builds one normalized (x,y,z,handedness) tangent per input vertex.
 *
 * Face tangent and bitangent derivatives are accumulated with geometric-area
 * weights, then each tangent is projected off its source normal. Degenerate
 * triangles/UV charts and shared vertices whose incident charts disagree on
 * handedness are rejected rather than receiving an arbitrary basis.
 */
export function generateGltfTangents(input: GltfTangentInput): Float32Array {
  return buildTangents(input, false).tangents;
}

/** Builds tangents and a vertex remap for imported meshes with mirrored UV charts. */
export function generateGltfTangentsWithSeams(input: GltfTangentInput) {
  const { tangents, sourceVertices, indices } = buildTangents(input, true);
  return { tangents, sourceVertices: sourceVertices!, indices: indices! };
}

function buildTangents(input: GltfTangentInput, splitSeams: boolean) {
  if (input === null || typeof input !== 'object') {
    throw new GltfTangentGenerationError('input must be an object');
  }
  const vertexCount = input.positions.length / 3;
  if (!Number.isSafeInteger(vertexCount) || vertexCount <= 0) {
    throw new GltfTangentGenerationError('positions must contain one or more complete XYZ vertices');
  }
  if (input.normals.length !== vertexCount * 3) {
    throw new GltfTangentGenerationError('normals must contain exactly one XYZ tuple per position');
  }
  if (input.texcoords.length !== vertexCount * 2) {
    throw new GltfTangentGenerationError('texcoords must contain exactly one XY tuple per position');
  }
  if (input.indices.length === 0 || input.indices.length % 3 !== 0) {
    throw new GltfTangentGenerationError('indices must contain one or more complete TRIANGLES');
  }

  const positions = new Float64Array(input.positions.length);
  const normals = new Float64Array(input.normals.length);
  const texcoords = new Float64Array(input.texcoords.length);
  for (let i = 0; i < positions.length; i += 1) {
    positions[i] = finiteAt(input.positions, i, 'positions');
    normals[i] = finiteAt(input.normals, i, 'normals');
  }
  for (let i = 0; i < texcoords.length; i += 1) {
    texcoords[i] = finiteAt(input.texcoords, i, 'texcoords');
  }

  const unitNormals: number[][] = [];
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    const offset = vertex * 3;
    const normal = [normals[offset]!, normals[offset + 1]!, normals[offset + 2]!];
    const normalLength = length(normal);
    if (!Number.isFinite(normalLength) || normalLength <= 1e-12) {
      throw new GltfTangentGenerationError(`normal at vertex ${vertex} has no direction`);
    }
    unitNormals.push(normal.map((component) => component / normalLength));
  }

  const tangentSums = Array.from({ length: vertexCount }, () => [0, 0, 0]);
  const handedness = new Int8Array(splitSeams ? vertexCount * 2 : vertexCount);
  const sourceVertices = splitSeams ? Array.from({ length: vertexCount }, (_, index) => index) : undefined;
  const otherChart = splitSeams ? new Map<number, number>() : undefined;
  const remappedIndices = splitSeams ? new Uint32Array(input.indices.length) : undefined;

  for (let triangle = 0; triangle < input.indices.length; triangle += 3) {
    const vertexIds = [0, 1, 2].map((corner) => {
      const index = input.indices[triangle + corner];
      if (index === undefined || !Number.isSafeInteger(index) || index < 0 || index >= vertexCount) {
        throw new GltfTangentGenerationError(`indices[${triangle + corner}] is outside the vertex range`);
      }
      return index;
    });
    remappedIndices?.set(vertexIds, triangle);
    const [i0, i1, i2] = vertexIds;
    const p0 = [positions[i0! * 3]!, positions[i0! * 3 + 1]!, positions[i0! * 3 + 2]!];
    const p1 = [positions[i1! * 3]!, positions[i1! * 3 + 1]!, positions[i1! * 3 + 2]!];
    const p2 = [positions[i2! * 3]!, positions[i2! * 3 + 1]!, positions[i2! * 3 + 2]!];
    const edge1 = p1.map((value, axis) => value - p0[axis]!);
    const edge2 = p2.map((value, axis) => value - p0[axis]!);
    const edge3 = p2.map((value, axis) => value - p1[axis]!);
    const geometricArea2 = length(cross(edge1, edge2));
    const maxEdgeLength2 = Math.max(dot(edge1, edge1), dot(edge2, edge2), dot(edge3, edge3));
    if (!Number.isFinite(geometricArea2) || maxEdgeLength2 === 0 ||
        geometricArea2 <= 1e-12 * maxEdgeLength2) {
      if (splitSeams) continue;
      throw new GltfTangentGenerationError(`triangle ${triangle / 3} has degenerate geometry`);
    }

    const t0 = i0! * 2;
    const t1 = i1! * 2;
    const t2 = i2! * 2;
    const du1 = texcoords[t1]! - texcoords[t0]!;
    const dv1 = texcoords[t1 + 1]! - texcoords[t0 + 1]!;
    const du2 = texcoords[t2]! - texcoords[t0]!;
    const dv2 = texcoords[t2 + 1]! - texcoords[t0 + 1]!;
    const determinant = du1 * dv2 - dv1 * du2;
    const determinantScale = Math.max(Math.abs(du1 * dv2), Math.abs(dv1 * du2));
    if (!Number.isFinite(determinant) || determinantScale === 0 ||
        Math.abs(determinant) <= 1e-12 * determinantScale) {
      if (splitSeams) continue;
      throw new GltfTangentGenerationError(`triangle ${triangle / 3} has degenerate UV coordinates`);
    }

    const inverseDeterminant = 1 / determinant;
    const tangent = edge1.map((value, axis) =>
      (value * dv2 - edge2[axis]! * dv1) * inverseDeterminant);
    const bitangent = edge2.map((value, axis) =>
      (value * du1 - edge1[axis]! * du2) * inverseDeterminant);
    if (tangent.some((value) => !Number.isFinite(value)) ||
        bitangent.some((value) => !Number.isFinite(value))) {
      throw new GltfTangentGenerationError(`triangle ${triangle / 3} produces a non-finite tangent basis`);
    }

    for (const [corner, vertex] of vertexIds.entries()) {
      const normal = unitNormals[vertex]!;
      const normalDotTangent = dot(normal, tangent);
      const projected = tangent.map((value, axis) => value - normal[axis]! * normalDotTangent);
      const projectedLength = length(projected);
      if (projectedLength <= 1e-12 * length(tangent)) {
        if (splitSeams) continue;
        throw new GltfTangentGenerationError(
          `triangle ${triangle / 3} has no tangent direction orthogonal to vertex ${vertex}'s normal`,
        );
      }
      const orientation = dot(cross(normal, projected), bitangent);
      const orientationScale = length(cross(normal, projected)) * length(bitangent);
      if (!Number.isFinite(orientation) || orientationScale === 0 ||
          Math.abs(orientation) <= 1e-12 * orientationScale) {
        if (splitSeams) continue;
        throw new GltfTangentGenerationError(
          `triangle ${triangle / 3} has an indeterminate tangent handedness at vertex ${vertex}`,
        );
      }
      const sign = orientation < 0 ? -1 : 1;
      let target = vertex;
      if (handedness[vertex] !== 0 && handedness[vertex] !== sign) {
        if (!otherChart || !sourceVertices) throw new GltfTangentGenerationError(
          `vertex ${vertex} is shared by tangent charts with conflicting handedness; split the vertex at the seam`,
        );
        const existing = otherChart.get(vertex);
        if (existing === undefined) {
          target = sourceVertices.length;
          sourceVertices.push(vertex);
          tangentSums.push([0, 0, 0]);
          otherChart.set(vertex, target);
        } else {
          target = existing;
        }
        remappedIndices![triangle + corner] = target;
      }
      handedness[target] = sign;
      const sum = tangentSums[target]!;
      sum[0] += tangent[0]! * geometricArea2;
      sum[1] += tangent[1]! * geometricArea2;
      sum[2] += tangent[2]! * geometricArea2;
    }
  }

  const outputVertexCount = sourceVertices?.length ?? vertexCount;
  const result = new Float32Array(outputVertexCount * 4);
  for (let vertex = 0; vertex < outputVertexCount; vertex += 1) {
    if (!splitSeams && handedness[vertex] === 0) {
      throw new GltfTangentGenerationError(`vertex ${vertex} is not referenced by any triangle`);
    }
    const normal = unitNormals[sourceVertices?.[vertex] ?? vertex]!;
    const sum = tangentSums[vertex]!;
    let projected = sum.map((value, axis) => value - normal[axis]! * dot(normal, sum));
    let tangentLength = length(projected);
    if (!Number.isFinite(tangentLength) || tangentLength <= 1e-12 * length(sum)) {
      if (!splitSeams) throw new GltfTangentGenerationError(`accumulated tangent at vertex ${vertex} is undefined`);
      const axis = Math.abs(normal[0]!) < 0.75 ? [1, 0, 0] : [0, 1, 0];
      projected = cross(axis, normal);
      tangentLength = length(projected);
    }
    const offset = vertex * 4;
    result[offset] = projected[0]! / tangentLength;
    result[offset + 1] = projected[1]! / tangentLength;
    result[offset + 2] = projected[2]! / tangentLength;
    result[offset + 3] = handedness[vertex] || 1;
  }
  return { tangents: result, sourceVertices, indices: remappedIndices };
}

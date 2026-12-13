import type { StaticPrimitive } from '../gltf/gltf-static-mesh.ts';
import { VIEWER_VERTEX_FLOATS, VIEWER_VERTEX_OFFSETS } from './geometry/viewer-vertex-layout.ts';
import { validateGltfColor0, writeGltfColor0, type DecodedColor0 } from './materials/viewer-vertex-color.ts';

const { POSITION, NORMAL, TEXCOORD_0, TANGENT, COLOR_0 } = VIEWER_VERTEX_OFFSETS;

export interface InterleavedGeometry {
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
}

interface VertexStreams {
  positions: Float32Array;
  uvs?: Float32Array | Float64Array;
  tangents?: Float32Array | Float64Array;
  colors?: DecodedColor0;
}

/** Write directly into the final allocation. Temporary array views are costly for dense meshes. */
function writeVertex(
  streams: VertexStreams, vertex: number, output: Float32Array, target: number,
  nx: number, ny: number, nz: number,
) {
  const { positions, uvs, tangents, colors } = streams;
  const position = target + POSITION;
  output[position] = positions[vertex * 3]!;
  output[position + 1] = positions[vertex * 3 + 1]!;
  output[position + 2] = positions[vertex * 3 + 2]!;
  const normal = target + NORMAL;
  output[normal] = nx;
  output[normal + 1] = ny;
  output[normal + 2] = nz;
  if (uvs) {
    const uv = target + TEXCOORD_0;
    output[uv] = uvs[vertex * 2]!;
    output[uv + 1] = uvs[vertex * 2 + 1]!;
  }
  if (tangents) {
    const tangent = target + TANGENT;
    output[tangent] = tangents[vertex * 4]!;
    output[tangent + 1] = tangents[vertex * 4 + 1]!;
    output[tangent + 2] = tangents[vertex * 4 + 2]!;
    output[tangent + 3] = tangents[vertex * 4 + 3]!;
  }
  writeGltfColor0(colors, vertex, output, target + COLOR_0);
}

/** Shared by imported primitives and prepared LODs after each path validates its own input. */
export function packViewerVertices(streams: VertexStreams, normals: Float32Array): Float32Array {
  const count = streams.positions.length / 3;
  const output = new Float32Array(count * VIEWER_VERTEX_FLOATS);
  for (let vertex = 0; vertex < count; vertex++) {
    const source = vertex * 3;
    writeVertex(streams, vertex, output, vertex * VIEWER_VERTEX_FLOATS,
      normals[source]!, normals[source + 1]!, normals[source + 2]!);
  }
  return output;
}

export function createInterleavedGeometry(primitive: StaticPrimitive, generatedTangents?: Float32Array): InterleavedGeometry {
  const { positions, indices, normals, attributes } = primitive;
  const color = attributes.COLOR_0;
  const streams: VertexStreams = {
    positions,
    uvs: attributes.TEXCOORD_0?.values,
    tangents: attributes.TANGENT?.values ?? generatedTangents,
    // Match the prepared LOD stream shape so mixed loads use one color layout in the hot loop.
    colors: color && { values: color.values, componentsPerElement: color.componentsPerElement },
  };
  validateGltfColor0(color, positions.length / 3, `mesh ${primitive.meshIndex} / primitive ${primitive.primitiveIndex}`);
  if (positions.length === 0 || indices.length === 0) {
    throw new Error(`Mesh ${primitive.meshIndex}, primitive ${primitive.primitiveIndex} has no triangles to render.`);
  }
  if (normals !== null) return { vertices: packViewerVertices(streams, normals), indices };

  // Expand indexed triangles so each face keeps its own flat normal.
  const vertices = new Float32Array(indices.length * VIEWER_VERTEX_FLOATS);
  const sequentialIndices = new Uint32Array(indices.length);
  for (let triangle = 0; triangle < indices.length; triangle += 3) {
    const ia = indices[triangle]! * 3;
    const ib = indices[triangle + 1]! * 3;
    const ic = indices[triangle + 2]! * 3;
    const ax = positions[ia]!;
    const ay = positions[ia + 1]!;
    const az = positions[ia + 2]!;
    const abx = positions[ib]! - ax;
    const aby = positions[ib + 1]! - ay;
    const abz = positions[ib + 2]! - az;
    const acx = positions[ic]! - ax;
    const acy = positions[ic + 1]! - ay;
    const acz = positions[ic + 2]! - az;
    const nx = aby * acz - abz * acy;
    const ny = abz * acx - abx * acz;
    const nz = abx * acy - aby * acx;
    const normalLength = Math.hypot(nx, ny, nz);
    const valid = normalLength > 1e-20;
    const x = valid ? nx / normalLength : 0;
    const y = valid ? ny / normalLength : 0;
    const z = valid ? nz / normalLength : 0;
    for (let corner = triangle; corner < triangle + 3; corner++) {
      writeVertex(streams, indices[corner]!, vertices, corner * VIEWER_VERTEX_FLOATS, x, y, z);
      sequentialIndices[corner] = corner;
    }
  }
  return { vertices, indices: sequentialIndices };
}

import type { StaticAttribute, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { createInterleavedGeometry, type InterleavedGeometry } from '../viewer-geometry.ts';

/** Conservative per-primitive cap for the separate packed TEXCOORD_1 vertex stream. */
export const MAX_VIEWER_TEXCOORD1_VERTEX_BYTES = 64 * 1024 * 1024;

export interface ViewerTexcoord1Geometry {
  /** Existing 64-byte vertex geometry and indices, unchanged. */
  readonly geometry: InterleavedGeometry;
  /** Separate tightly-packed FLOAT VEC2 stream, one entry for each packed geometry vertex. */
  readonly texcoord1: Float32Array;
  readonly vertexCount: number;
  readonly byteLength: number;
}

export interface ViewerTexcoord1VertexStream {
  /** Separate tightly-packed FLOAT VEC2 stream matching packed viewer vertex order. */
  readonly texcoord1: Float32Array;
  readonly vertexCount: number;
  readonly byteLength: number;
}

export interface ViewerTexcoord1GeometryOptions {
  readonly maxVertexBytes?: number;
}

export class ViewerTexcoord1GeometryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerTexcoord1GeometryError';
  }
}

function positiveLimit(value: unknown): number {
  if (!Number.isSafeInteger(value) || (value as number) < 8) {
    throw new ViewerTexcoord1GeometryError('maxVertexBytes must be a safe integer of at least 8 bytes');
  }
  return value as number;
}

function validateUv1(attribute: StaticAttribute | undefined, vertexCount: number): StaticAttribute {
  if (!attribute) {
    throw new ViewerTexcoord1GeometryError('primitive is missing TEXCOORD_1');
  }
  if (!(attribute.values instanceof Float64Array) ||
      !Number.isSafeInteger(attribute.count) || attribute.count !== vertexCount ||
      attribute.componentsPerElement !== 2 ||
      attribute.values.length !== vertexCount * 2) {
    throw new ViewerTexcoord1GeometryError('TEXCOORD_1 must be a decoded VEC2 accessor matching POSITION');
  }
  const isFloat = attribute.componentType === 5126 && !attribute.normalized;
  const isNormalizedUnsigned =
    (attribute.componentType === 5121 || attribute.componentType === 5123) && attribute.normalized;
  if (!isFloat && !isNormalizedUnsigned) {
    throw new ViewerTexcoord1GeometryError(
      'TEXCOORD_1 must be FLOAT VEC2 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC2',
    );
  }
  for (let i = 0; i < attribute.values.length; i += 1) {
    const value = attribute.values[i]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new ViewerTexcoord1GeometryError('TEXCOORD_1[' + i + '] must fit a finite Float32 value');
    }
    if (isNormalizedUnsigned && (value < 0 || value > 1)) {
      throw new ViewerTexcoord1GeometryError('normalized unsigned TEXCOORD_1 values must be in [0, 1]');
    }
  }
  return attribute;
}

/**
 * Prepare only the bounded TEXCOORD_1 stream, remapped to the same packed
 * vertex order as createInterleavedGeometry. No duplicate base geometry is
 * created, which makes it suitable for independent material-slot sidecars.
 */
export function createViewerTexcoord1VertexStream(
  primitive: StaticPrimitive,
  options: ViewerTexcoord1GeometryOptions = {},
): ViewerTexcoord1VertexStream {
  const maxVertexBytes = positiveLimit(options.maxVertexBytes ?? MAX_VIEWER_TEXCOORD1_VERTEX_BYTES);
  if (!(primitive.positions instanceof Float32Array) || primitive.positions.length === 0 ||
      primitive.positions.length % 3 !== 0) {
    throw new ViewerTexcoord1GeometryError('POSITION must be a non-empty FLOAT VEC3 stream');
  }
  if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length < 3 ||
      primitive.indices.length % 3 !== 0) {
    throw new ViewerTexcoord1GeometryError('primitive indices must be a non-empty Uint32 triangle list');
  }
  const sourceVertexCount = primitive.positions.length / 3;
  const attribute = validateUv1(primitive.attributes?.TEXCOORD_1, sourceVertexCount);
  if (primitive.normals !== null &&
      (!(primitive.normals instanceof Float32Array) || primitive.normals.length !== sourceVertexCount * 3)) {
    throw new ViewerTexcoord1GeometryError('NORMAL must be null or match POSITION as FLOAT VEC3');
  }
  const outputVertexCount = primitive.normals === null ? primitive.indices.length : sourceVertexCount;
  const byteLength = outputVertexCount * 2 * Float32Array.BYTES_PER_ELEMENT;
  if (!Number.isSafeInteger(outputVertexCount) || !Number.isSafeInteger(byteLength) ||
      byteLength > maxVertexBytes) {
    throw new ViewerTexcoord1GeometryError(
      'packed TEXCOORD_1 output exceeds the ' + maxVertexBytes + '-byte per-primitive limit',
    );
  }
  for (let i = 0; i < primitive.indices.length; i += 1) {
    if (primitive.indices[i]! >= sourceVertexCount) {
      throw new ViewerTexcoord1GeometryError('primitive index ' + i + ' exceeds POSITION vertex count');
    }
  }
  const texcoord1 = new Float32Array(outputVertexCount * 2);
  for (let outputVertex = 0; outputVertex < outputVertexCount; outputVertex += 1) {
    const sourceVertex = primitive.normals === null ? primitive.indices[outputVertex]! : outputVertex;
    const sourceOffset = sourceVertex * 2;
    const targetOffset = outputVertex * 2;
    texcoord1[targetOffset] = Math.fround(attribute.values[sourceOffset]!);
    texcoord1[targetOffset + 1] = Math.fround(attribute.values[sourceOffset + 1]!);
  }
  return Object.freeze({ texcoord1, vertexCount: outputVertexCount, byteLength });
}

/**
 * Prepare a UV1 vertex stream alongside the unchanged viewer geometry packer.
 *
 * Parsed glTF accessors remain in StaticPrimitive.attributes. This helper
 * remaps UV1 when createInterleavedGeometry expands unnormaled triangles, so
 * its output vertex order matches the packed 64-byte stream without modifying
 * source arrays. It does not apply texture transforms or alter viewer layouts.
 */
export function createViewerTexcoord1Geometry(
  primitive: StaticPrimitive,
  options: ViewerTexcoord1GeometryOptions = {},
): ViewerTexcoord1Geometry {
  const maxVertexBytes = positiveLimit(options.maxVertexBytes ?? MAX_VIEWER_TEXCOORD1_VERTEX_BYTES);
  if (!(primitive.positions instanceof Float32Array) || primitive.positions.length === 0 ||
      primitive.positions.length % 3 !== 0) {
    throw new ViewerTexcoord1GeometryError('POSITION must be a non-empty FLOAT VEC3 stream');
  }
  if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length < 3) {
    throw new ViewerTexcoord1GeometryError('primitive indices must be a non-empty Uint32 triangle list');
  }
  const sourceVertexCount = primitive.positions.length / 3;
  const attribute = validateUv1(primitive.attributes?.TEXCOORD_1, sourceVertexCount);
  if (primitive.normals !== null &&
      (!(primitive.normals instanceof Float32Array) || primitive.normals.length !== sourceVertexCount * 3)) {
    throw new ViewerTexcoord1GeometryError('NORMAL must be null or match POSITION as FLOAT VEC3');
  }

  const outputVertexCount = primitive.normals === null ? primitive.indices.length : sourceVertexCount;
  const byteLength = outputVertexCount * 2 * Float32Array.BYTES_PER_ELEMENT;
  if (!Number.isSafeInteger(outputVertexCount) || !Number.isSafeInteger(byteLength) ||
      byteLength > maxVertexBytes) {
    throw new ViewerTexcoord1GeometryError(
      'packed TEXCOORD_1 output exceeds the ' + maxVertexBytes + '-byte per-primitive limit',
    );
  }
  if (primitive.indices.length % 3 !== 0) {
    throw new ViewerTexcoord1GeometryError('primitive indices must contain complete triangles');
  }
  for (let i = 0; i < primitive.indices.length; i += 1) {
    if (primitive.indices[i]! >= sourceVertexCount) {
      throw new ViewerTexcoord1GeometryError('primitive index ' + i + ' exceeds POSITION vertex count');
    }
  }

  const geometry = createInterleavedGeometry(primitive);
  if (geometry.vertices.length !== outputVertexCount * 16) {
    throw new ViewerTexcoord1GeometryError('viewer geometry packing returned an unexpected vertex count');
  }
  const texcoord1 = new Float32Array(outputVertexCount * 2);
  for (let outputVertex = 0; outputVertex < outputVertexCount; outputVertex += 1) {
    const sourceVertex = primitive.normals === null ? primitive.indices[outputVertex]! : outputVertex;
    const sourceOffset = sourceVertex * 2;
    const targetOffset = outputVertex * 2;
    texcoord1[targetOffset] = Math.fround(attribute.values[sourceOffset]!);
    texcoord1[targetOffset + 1] = Math.fround(attribute.values[sourceOffset + 1]!);
  }
  return Object.freeze({ geometry, texcoord1, vertexCount: outputVertexCount, byteLength });
}

import type { AttributeAwareMeshInput } from '../geometry/mesh-simplify-attributes.ts';
import {
  MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES,
  MAX_ATTRIBUTE_AWARE_LOD_VERTICES,
} from '../geometry/attribute-aware-lod-preparation.ts';
import type { StaticAttribute, StaticPrimitive } from './gltf-static-mesh.ts';

export class GltfAttributeAwareLodAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfAttributeAwareLodAdapterError';
  }
}

type SupportedAttributeName = 'POSITION' | 'NORMAL' | 'TEXCOORD_0' | 'TEXCOORD_1' | 'COLOR_0' | 'TANGENT';

const SUPPORTED_ATTRIBUTE_NAMES = new Set<SupportedAttributeName>([
  'POSITION',
  'NORMAL',
  'TEXCOORD_0',
  'TEXCOORD_1',
  'COLOR_0',
  'TANGENT',
]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function fail(label: string, detail: string): never {
  throw new GltfAttributeAwareLodAdapterError(label + ' ' + detail);
}

function validatePrimitiveGeometry(primitive: StaticPrimitive): number {
  if (!isRecord(primitive)) fail('primitive', 'must be an object');
  if (primitive.mode !== 4) fail('primitive.mode', 'must be TRIANGLES (4)');
  if (!(primitive.positions instanceof Float32Array) ||
      primitive.positions.length === 0 ||
      primitive.positions.length % 3 !== 0) {
    fail('primitive.positions', 'must contain complete xyz Float32 vertices');
  }
  if (!(primitive.indices instanceof Uint32Array) ||
      primitive.indices.length === 0 ||
      primitive.indices.length % 3 !== 0) {
    fail('primitive.indices', 'must contain complete Uint32 triangle indices');
  }

  const vertexCount = primitive.positions.length / 3;
  const triangleCount = primitive.indices.length / 3;
  if (vertexCount < 3 || triangleCount < 1 ||
      vertexCount > MAX_ATTRIBUTE_AWARE_LOD_VERTICES ||
      triangleCount > MAX_ATTRIBUTE_AWARE_LOD_TRIANGLES) {
    fail('primitive', 'exceeds the bounded attribute-aware LOD geometry limits');
  }
  for (let component = 0; component < primitive.positions.length; component += 1) {
    if (!Number.isFinite(primitive.positions[component])) {
      fail('primitive.positions[' + component + ']', 'must be finite');
    }
  }
  for (let index = 0; index < primitive.indices.length; index += 1) {
    if (primitive.indices[index]! >= vertexCount) {
      fail('primitive.indices[' + index + ']', 'references a missing vertex');
    }
  }
  return vertexCount;
}

function validateAttributeFormat(
  semantic: SupportedAttributeName,
  input: unknown,
  vertexCount: number,
): asserts input is StaticAttribute {
  if (!isRecord(input) ||
      !(input.values instanceof Float64Array) ||
      typeof input.count !== 'number' ||
      !Number.isSafeInteger(input.count) ||
      input.count !== vertexCount ||
      typeof input.componentsPerElement !== 'number' ||
      !Number.isSafeInteger(input.componentsPerElement) ||
      input.values.length !== vertexCount * input.componentsPerElement) {
    fail(semantic, 'has malformed decoded values or vertex count');
  }
  const attribute = input as unknown as StaticAttribute;

  const components = attribute.componentsPerElement;
  const allowedComponents = semantic === 'POSITION' || semantic === 'NORMAL' ? [3]
    : semantic === 'TEXCOORD_0' || semantic === 'TEXCOORD_1' ? [2]
    : semantic === 'COLOR_0' ? [3, 4]
    : [4];
  if (!allowedComponents.includes(components)) {
    fail(semantic, 'has an unsupported component count');
  }

  const isFloat = attribute.componentType === 5126 && attribute.normalized === false;
  const isNormalizedUnsigned = (attribute.componentType === 5121 || attribute.componentType === 5123) &&
    attribute.normalized === true;
  const floatOnly = semantic === 'POSITION' || semantic === 'NORMAL' || semantic === 'TANGENT';
  if ((floatOnly && !isFloat) || (!floatOnly && !isFloat && !isNormalizedUnsigned)) {
    fail(semantic, 'uses an unsupported component type/normalized combination');
  }

  for (let index = 0; index < attribute.values.length; index += 1) {
    const value = attribute.values[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      fail(semantic + '[' + index + ']', 'cannot be represented as a finite Float32 value');
    }
    if ((isNormalizedUnsigned || semantic === 'COLOR_0') && (value < 0 || value > 1)) {
      fail(semantic + '[' + index + ']', 'is outside the required [0, 1] value range');
    }
  }
  if (semantic === 'NORMAL') {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const offset = vertex * 3;
      const length = Math.hypot(
        attribute.values[offset]!,
        attribute.values[offset + 1]!,
        attribute.values[offset + 2]!,
      );
      if (Math.abs(length - 1) > 1e-4) {
        fail('NORMAL[' + vertex + ']', 'must be unit length within Float32 rounding tolerance');
      }
    }
  }
  if (semantic === 'TANGENT') {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const offset = vertex * 4;
      const length = Math.hypot(
        attribute.values[offset]!,
        attribute.values[offset + 1]!,
        attribute.values[offset + 2]!,
      );
      if (Math.abs(length - 1) > 1e-4) {
        fail('TANGENT[' + vertex + '].xyz', 'must be unit length within Float32 rounding tolerance');
      }
      const handedness = attribute.values[offset + 3]!;
      if (handedness !== 1 && handedness !== -1) {
        fail('TANGENT[' + vertex + '].w', 'must be exactly +1 or -1');
      }
    }
  }
}

function toFloat32(attribute: StaticAttribute): Float32Array {
  const output = new Float32Array(attribute.values.length);
  for (let index = 0; index < attribute.values.length; index += 1) {
    output[index] = attribute.values[index]!;
  }
  return output;
}

/**
 * Convert imported mesh-local glTF attributes to the constrained simplifier's
 * Float32 input. The returned positions/indices are read-only by convention and
 * alias the imported arrays; attribute arrays are newly allocated. No source
 * data is modified.
 *
 * This adapter validates attribute semantics and encoding, but does not claim
 * a texture, normal/shading, or screen-space error bound. The simplifier's
 * reported error is geometric and object-space only.
 */
export function adaptStaticPrimitiveForAttributeAwareLod(
  primitive: StaticPrimitive,
): AttributeAwareMeshInput {
  const vertexCount = validatePrimitiveGeometry(primitive);
  if (!isRecord(primitive.attributes)) fail('primitive.attributes', 'must be an object');

  for (const name of Object.keys(primitive.attributes)) {
    if (!SUPPORTED_ATTRIBUTE_NAMES.has(name as SupportedAttributeName)) {
      fail(name, 'is an unsupported vertex attribute');
    }
  }

  const sourceAttributes = primitive.attributes as Record<string, StaticAttribute>;
  const position = sourceAttributes.POSITION;
  if (position === undefined) fail('POSITION', 'is required');
  validateAttributeFormat('POSITION', position, vertexCount);
  for (let component = 0; component < primitive.positions.length; component += 1) {
    if (position.values[component] !== primitive.positions[component]) {
      fail('POSITION', 'does not match primitive.positions');
    }
  }

  const attributes: {
    NORMAL?: Float32Array;
    TEXCOORD_0?: Float32Array;
    TEXCOORD_1?: Float32Array;
    COLOR_0?: Float32Array;
    TANGENT?: Float32Array;
  } = {};

  for (const semantic of ['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT'] as const) {
    const attribute: unknown = sourceAttributes[semantic];
    if (attribute === undefined) continue;
    validateAttributeFormat(semantic, attribute, vertexCount);
    attributes[semantic] = toFloat32(attribute);
  }

  if (attributes.NORMAL === undefined) {
    fail('NORMAL', 'is required for viewer-compatible attribute-aware LOD');
  }

  if (!(primitive.normals instanceof Float32Array) ||
      primitive.normals.length !== vertexCount * 3) {
    fail('primitive.normals', 'must match a VEC3 NORMAL attribute');
  }
  for (let component = 0; component < primitive.normals.length; component += 1) {
    if (primitive.normals[component] !== attributes.NORMAL[component]) {
      fail('NORMAL', 'does not match primitive.normals');
    }
  }
  const tangents = attributes.TANGENT;
  if (tangents) {
    for (let vertex = 0; vertex < vertexCount; vertex += 1) {
      const no = vertex * 3;
      const to = vertex * 4;
      const nx = attributes.NORMAL[no]!;
      const ny = attributes.NORMAL[no + 1]!;
      const nz = attributes.NORMAL[no + 2]!;
      const tx = tangents[to]!;
      const ty = tangents[to + 1]!;
      const tz = tangents[to + 2]!;
      const normalLength = Math.hypot(nx, ny, nz);
      const orthogonality = Math.abs(nx * tx + ny * ty + nz * tz) / normalLength;
      if (!Number.isFinite(normalLength) || normalLength <= 1e-8 ||
          !Number.isFinite(orthogonality) || orthogonality > 0.05) {
        fail('TANGENT[' + vertex + ']', 'must be orthogonal to NORMAL within the simplifier tolerance');
      }
    }
  }

  return {
    positions: primitive.positions,
    indices: primitive.indices,
    attributes,
  };
}

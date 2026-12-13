import type { StaticAttribute, StaticPrimitive } from './gltf-static-mesh.ts';

// Keep this module runtime-independent of the importer to avoid ESM cycles.
const decodedPositions = new WeakMap<StaticPrimitive, {
  attribute: StaticAttribute;
  values: Float64Array;
  positions: Float32Array;
  componentType: number;
  normalized: boolean;
  count: number;
}>();

const decodedTangents = new WeakMap<StaticPrimitive, {
  attribute: StaticAttribute; values: Float64Array; decoded: Float32Array; componentType: number; normalized: boolean; count: number;
}>();

/** Called by the decoder only after validating quantized tangent data. */
export function registerValidatedQuantizedTangent(primitive: StaticPrimitive): void {
  const attribute = primitive.attributes.TANGENT!;
  decodedTangents.set(primitive, { attribute, values: attribute.values, decoded: Float32Array.from(attribute.values), componentType: attribute.componentType,
    normalized: attribute.normalized, count: attribute.count });
}

/** Internal identity/metadata provenance; callers still validate decoded values. */
export function hasValidatedQuantizedTangent(primitive: StaticPrimitive): boolean {
  const entry = decodedTangents.get(primitive), attribute = primitive.attributes.TANGENT;
  return !!entry && attribute === entry.attribute && attribute.values === entry.values &&
    attribute.componentType === entry.componentType && attribute.normalized === entry.normalized &&
    attribute.count === entry.count && attribute.componentsPerElement === 4 && attribute.values.length === entry.decoded.length &&
    !entry.decoded.some((value, index) => !Object.is(value, Math.fround(attribute.values[index]!)));
}

/** Called by the decoder only after validating KHR_mesh_quantization. */
export function registerValidatedQuantizedPosition(primitive: StaticPrimitive): void {
  const attribute = primitive.attributes.POSITION!;
  decodedPositions.set(primitive, {
    attribute, values: attribute.values, positions: primitive.positions,
    componentType: attribute.componentType, normalized: attribute.normalized, count: attribute.count,
  });
}

/** Internal provenance check for consumers of decoded POSITION data. */
export function hasValidatedQuantizedPosition(primitive: StaticPrimitive): boolean {
  const entry = decodedPositions.get(primitive);
  const attribute = primitive.attributes.POSITION;
  return !!entry && attribute === entry.attribute && attribute.values === entry.values &&
    primitive.positions === entry.positions && attribute.componentType === entry.componentType &&
    attribute.normalized === entry.normalized && attribute.count === entry.count;
}

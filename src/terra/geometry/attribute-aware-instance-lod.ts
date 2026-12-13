import {
  MAX_ATTRIBUTE_AWARE_LOD_LEVELS,
  type PreparedAttributeAwareLodSet,
} from './attribute-aware-lod-preparation.ts';
import type {
  PreparedPositionLodLevel,
  PreparedPositionLodSet,
} from './mesh-lod-preparation.ts';

export class AttributeAwareInstanceLodAdapterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'AttributeAwareInstanceLodAdapterError';
  }
}

/**
 * Adapt prepared attribute-aware geometry and object-space errors to the
 * existing conservative per-instance position selector. The selector only
 * consumes positions/bounds, while the returned level index addresses the
 * matching attribute-carrying level in the same order.
 */
export function adaptAttributeAwareLodSet(
  source: PreparedAttributeAwareLodSet,
): PreparedPositionLodSet {
  if (source === null || typeof source !== 'object' || !Array.isArray(source.levels) ||
      !Array.isArray(source.diagnostics) || source.levels.length < 1 ||
      source.levels.length > MAX_ATTRIBUTE_AWARE_LOD_LEVELS) {
    throw new AttributeAwareInstanceLodAdapterError('prepared attribute-aware set has an invalid level/diagnostic array');
  }
  if (!Number.isSafeInteger(source.sourceTriangleCount) || source.sourceTriangleCount < 1) {
    throw new AttributeAwareInstanceLodAdapterError('source triangle count must be a positive safe integer');
  }
  if ((source.status === 'prepared') !== (source.levels.length > 1) ||
      (source.status !== 'prepared' && source.status !== 'source-only')) {
    throw new AttributeAwareInstanceLodAdapterError('prepared status does not match its level count');
  }

  const metadata: { errorBound: number; triangleCount: number }[] = [];
  const geometry: PreparedPositionLodLevel[] = [];
  let previousTriangleCount = Number.POSITIVE_INFINITY;
  let previousErrorBound = -1;
  for (let index = 0; index < source.levels.length; index += 1) {
    const level = source.levels[index]!;
    if (level === null || typeof level !== 'object' ||
        !(level.positions instanceof Float32Array) || level.positions.length === 0 || level.positions.length % 3 !== 0 ||
        !(level.indices instanceof Uint32Array) || level.indices.length === 0 || level.indices.length % 3 !== 0) {
      throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' has malformed position or index arrays');
    }
    const vertices = level.positions.length / 3;
    const triangles = level.indices.length / 3;
    if (!Number.isSafeInteger(level.triangleCount) || level.triangleCount !== triangles ||
        (index === 0 && (level.kind !== 'source' || triangles !== source.sourceTriangleCount)) ||
        (index > 0 && (level.kind !== 'reduced' || triangles >= previousTriangleCount))) {
      throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' triangle metadata/order is inconsistent');
    }
    if (!Number.isFinite(level.objectSpaceErrorBound) || level.objectSpaceErrorBound < 0 ||
        level.objectSpaceErrorBound < previousErrorBound ||
        (index === 0 && level.objectSpaceErrorBound !== 0)) {
      throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' has a nonconservative or nonmonotonic object-space error bound');
    }
    for (const component of level.positions) {
      if (!Number.isFinite(component)) throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' positions contain a non-finite value');
    }
    for (const vertex of level.indices) {
      if (vertex >= vertices) throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' index references a missing vertex');
    }

    const attrs = level.attributes as unknown as Record<string, unknown>;
    if (attrs === null || typeof attrs !== 'object' || Array.isArray(attrs)) {
      throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' attributes must be an object');
    }
    const allowed = new Set(['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT']);
    for (const [name, value] of Object.entries(attrs)) {
      if (!allowed.has(name) || !(value instanceof Float32Array)) {
        throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' contains unsupported attribute ' + name);
      }
      const expected = name === 'NORMAL' ? [3]
        : name === 'TEXCOORD_0' || name === 'TEXCOORD_1' ? [2]
        : name === 'TANGENT' ? [4]
        : [3, 4];
      if (!expected.some((components) => value.length === vertices * components)) {
        throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' attribute ' + name + ' has the wrong vertex count or component count');
      }
      for (const component of value) {
        if (!Number.isFinite(component)) throw new AttributeAwareInstanceLodAdapterError('level ' + index + ' attribute ' + name + ' contains a non-finite value');
      }
    }

    const targetReached = index === 0 ? true : level.targetReached;
    geometry.push(Object.freeze({
      positions: level.positions,
      indices: level.indices,
      triangleCount: triangles,
      errorBound: level.objectSpaceErrorBound,
      requestedTargetTriangleCount: level.requestedTargetTriangleCount,
      targetReached,
    }));
    metadata.push(Object.freeze({ errorBound: level.objectSpaceErrorBound, triangleCount: triangles }));
    previousTriangleCount = triangles;
    previousErrorBound = level.objectSpaceErrorBound;
  }

  // The position selector does not consume target attempts. Attribute-aware
  // diagnostics do not claim targetReached, so preserve them on the original
  // set and leave this adapter's selector-facing attempts empty.
  return Object.freeze({
    lodSet: Object.freeze({ errorSpace: 'object' as const, levels: Object.freeze(metadata) }),
    levels: Object.freeze(geometry),
    attempts: Object.freeze([]),
  });
}

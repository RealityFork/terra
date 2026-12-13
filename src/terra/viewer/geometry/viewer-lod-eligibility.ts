/**
 * Conservative gate for the viewer's position-only LOD prototype.
 *
 * Only static triangle primitives containing POSITION alone are eligible. The
 * caller must pass deformation metadata because StaticPrimitive does not carry
 * node animation, skin, or morph state. This module does not simplify geometry.
 */
export type ViewerLodSkipReason =
  | 'malformed-primitive'
  | 'dynamic-primitive'
  | 'skinned-primitive'
  | 'morph-targets'
  | 'non-triangle-mode'
  | 'normals-present'
  | 'attributes-not-position-only'
  | 'invalid-position-data'
  | 'invalid-index-data';

export interface ViewerLodEligibilityContext {
  /** Explicitly false when the primitive is deformed or otherwise dynamic. */
  readonly isStatic: boolean;
  /** True when skinning affects the primitive. */
  readonly hasSkin: boolean;
  /** True when morph targets affect the primitive. */
  readonly hasMorphTargets: boolean;
}

export type ViewerLodEligibility =
  | {
      readonly eligible: true;
      readonly reason: null;
      readonly positionCount: number;
      readonly triangleCount: number;
    }
  | {
      readonly eligible: false;
      readonly reason: ViewerLodSkipReason;
      readonly detail: string;
    };

type RecordValue = Record<string, unknown>;

function isRecord(value: unknown): value is RecordValue {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function skipped(reason: ViewerLodSkipReason, detail: string): ViewerLodEligibility {
  return { eligible: false, reason, detail };
}

/**
 * Decide whether a parsed primitive is safe for the viewer's position-only
 * simplifier. Any attribute beyond POSITION is rejected; the caller must also
 * explicitly confirm static, unskinned, unmorphed geometry.
 */
export function assessViewerLodEligibility(
  primitiveValue: unknown,
  context: ViewerLodEligibilityContext,
): ViewerLodEligibility {
  try {
    if (!isRecord(primitiveValue) || !isRecord(context)) {
      return skipped('malformed-primitive', 'primitive and context must be non-null objects');
    }
    if (typeof context.isStatic !== 'boolean' ||
        typeof context.hasSkin !== 'boolean' ||
        typeof context.hasMorphTargets !== 'boolean') {
      return skipped('malformed-primitive', 'context must explicitly provide isStatic, hasSkin, and hasMorphTargets booleans');
    }
    if (!context.isStatic) return skipped('dynamic-primitive', 'only static primitive geometry can use this LOD path');
    if (context.hasSkin ||
        (isRecord(primitiveValue.attributes) &&
         ['JOINTS_0', 'JOINTS_1', 'WEIGHTS_0', 'WEIGHTS_1'].some((name) =>
           Object.prototype.hasOwnProperty.call(primitiveValue.attributes, name)))) {
      return skipped('skinned-primitive', 'skinning attributes or skin deformation are not supported');
    }
    if (context.hasMorphTargets ||
        Object.prototype.hasOwnProperty.call(primitiveValue, 'targets')) {
      return skipped('morph-targets', 'morph target geometry is not supported');
    }
    if (primitiveValue.mode !== 4) {
      return skipped('non-triangle-mode', 'primitive mode must be TRIANGLES (glTF mode 4)');
    }

    const attributes = primitiveValue.attributes;
    if (!isRecord(attributes) || !Object.prototype.hasOwnProperty.call(attributes, 'POSITION')) {
      return skipped('malformed-primitive', 'primitive must contain a POSITION attribute record');
    }
    if (Object.keys(attributes).some((name) => name !== 'POSITION')) {
      return skipped('attributes-not-position-only', 'only the POSITION vertex attribute is supported');
    }
    if (primitiveValue.normals !== null) {
      return skipped('normals-present', 'provided normals cannot be preserved by the position-only simplifier');
    }

    const positions = primitiveValue.positions;
    if (!(positions instanceof Float32Array) || positions.length === 0 || positions.length % 3 !== 0) {
      return skipped('invalid-position-data', 'positions must be a non-empty finite Float32 XYZ array');
    }
    for (let i = 0; i < positions.length; i += 1) {
      if (!Number.isFinite(positions[i])) {
        return skipped('invalid-position-data', 'positions must be a non-empty finite Float32 XYZ array');
      }
    }
    const indices = primitiveValue.indices;
    if (!(indices instanceof Uint32Array) || indices.length === 0 || indices.length % 3 !== 0) {
      return skipped('invalid-index-data', 'indices must be a non-empty Uint32 triangle list');
    }
    const positionCount = positions.length / 3;
    for (let i = 0; i < indices.length; i += 1) {
      if (indices[i]! >= positionCount) {
        return skipped('invalid-index-data', 'index ' + i + ' is outside POSITION vertex count');
      }
    }
    const positionAttribute = attributes.POSITION;
    if (!isRecord(positionAttribute) ||
        positionAttribute.count !== positionCount ||
        positionAttribute.componentsPerElement !== 3) {
      return skipped('invalid-position-data', 'POSITION metadata must match the XYZ position array');
    }

    return {
      eligible: true,
      reason: null,
      positionCount,
      triangleCount: indices.length / 3,
    };
  } catch {
    // Treat throwing accessors/proxies as malformed input; this gate is a safe
    // preflight and must not leak an exception into viewer load handling.
    return skipped('malformed-primitive', 'primitive or context could not be inspected safely');
  }
}

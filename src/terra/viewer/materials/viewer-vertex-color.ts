import type { StaticAttribute } from '../../gltf/gltf-static-mesh.ts';

export class ViewerVertexColorError extends Error {
  constructor(message: string) { super(message); this.name = 'ViewerVertexColorError'; }
}

/** Validate the core glTF COLOR_0 accessor subset supported by the viewer. */
export function validateGltfColor0(
  attribute: StaticAttribute | undefined,
  vertexCount: number,
  label = 'primitive',
): void {
  if (!Number.isSafeInteger(vertexCount) || vertexCount < 1) {
    throw new ViewerVertexColorError(`${label} has an invalid vertex count for COLOR_0`);
  }
  if (!attribute) return;
  const supportedFloat = attribute.componentType === 5126 && !attribute.normalized;
  const supportedNormalizedInteger = (attribute.componentType === 5121 || attribute.componentType === 5123) && attribute.normalized;
  if ((attribute.componentsPerElement !== 3 && attribute.componentsPerElement !== 4) ||
      (!supportedFloat && !supportedNormalizedInteger)) {
    throw new ViewerVertexColorError(
      `${label} COLOR_0 must be an unnormalized FLOAT VEC3/VEC4 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC3/VEC4`,
    );
  }
  if (attribute.count !== vertexCount || attribute.values.length !== vertexCount * attribute.componentsPerElement) {
    throw new ViewerVertexColorError(`${label} COLOR_0 count does not match POSITION`);
  }
  for (let index = 0; index < attribute.values.length; index += 1) {
    const value = attribute.values[index]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new ViewerVertexColorError(`${label} COLOR_0 component ${index} must be finite and in [0, 1]`);
    }
  }
}

export interface DecodedColor0 {
  readonly values: Float32Array | Float64Array;
  readonly componentsPerElement: number;
}

/** Write one decoded linear RGBA vertex multiplier. Missing COLOR_0 defaults to white. */
export function writeGltfColor0(
  attribute: DecodedColor0 | undefined,
  vertexIndex: number,
  target: Float32Array,
  targetOffset: number,
): void {
  if (!attribute) {
    target[targetOffset] = 1;
    target[targetOffset + 1] = 1;
    target[targetOffset + 2] = 1;
    target[targetOffset + 3] = 1;
    return;
  }
  const sourceOffset = vertexIndex * attribute.componentsPerElement;
  target[targetOffset] = attribute.values[sourceOffset]!;
  target[targetOffset + 1] = attribute.values[sourceOffset + 1]!;
  target[targetOffset + 2] = attribute.values[sourceOffset + 2]!;
  target[targetOffset + 3] = attribute.componentsPerElement === 4 ? attribute.values[sourceOffset + 3]! : 1;
}

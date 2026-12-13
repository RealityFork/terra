import type { StaticMaterial, StaticPrimitive, StaticAttribute } from './gltf-static-mesh.ts';
import {
  TerraPatchGiError,
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
  validateTerraPatchGiInput,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../gi/patch/patch-diffuse-gi.ts';

export const TERRA_GLTF_PATCH_GI_MAX_INSTANCES = 256;
export const TERRA_GLTF_PATCH_GI_MAX_SCANNED_VERTICES = 16_384;

export class GltfPatchGiExtractionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfPatchGiExtractionError';
  }
}

export interface GltfPatchGiPrimitiveInstance {
  readonly primitive: StaticPrimitive;
  readonly material: StaticMaterial;
  /** Prepared node-to-world matrix, column-major glTF convention. */
  readonly worldMatrix: ArrayLike<number>;
  /** Must be true only when this instance is not animated at the prepared pose. */
  readonly isStatic: boolean;
  /** Caller inspects original material JSON; StaticMaterial omits texture references. */
  readonly hasMaterialTextures: boolean;
  /** Caller marks unsupported material extensions explicitly from the source document. */
  readonly hasUnsupportedMaterialExtensions: boolean;
  readonly hasSkin: boolean;
  readonly hasMorphTargets: boolean;
  /** Patch role contributes one diffuse patch per triangle; both roles block visibility. */
  readonly role: 'patch' | 'blocker';
}

export interface GltfPatchGiGeometry {
  readonly patches: readonly TerraDiffusePatch[];
  readonly triangles: readonly TerraGiTriangle[];
}

function fail(label: string, reason: string): never {
  throw new GltfPatchGiExtractionError(label + ': ' + reason);
}

function affineTransform(matrix: ArrayLike<number>, label: string): {
  point(p: readonly number[]): [number, number, number];
  determinantSign: number;
} {
  if (!matrix || !Number.isSafeInteger(matrix.length) || matrix.length !== 16) {
    fail(label, 'worldMatrix must contain exactly 16 components');
  }
  for (let i = 0; i < 16; i += 1) {
    if (!Number.isFinite(matrix[i])) fail(label, 'worldMatrix component ' + i + ' must be finite');
  }
  const tolerance = 1e-7;
  if (Math.abs(matrix[3]!) > tolerance || Math.abs(matrix[7]!) > tolerance ||
      Math.abs(matrix[11]!) > tolerance || Math.abs(matrix[15]! - 1) > tolerance) {
    fail(label, 'worldMatrix must be affine');
  }
  const a = matrix[0]!, b = matrix[4]!, c = matrix[8]!;
  const d = matrix[1]!, e = matrix[5]!, f = matrix[9]!;
  const g = matrix[2]!, h = matrix[6]!, i = matrix[10]!;
  const determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
  if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-12) {
    fail(label, 'worldMatrix linear transform must be nonsingular');
  }
  return {
    determinantSign: determinant < 0 ? -1 : 1,
    point(p) {
      const x = p[0]!, y = p[1]!, z = p[2]!;
      const result: [number, number, number] = [
        matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!,
        matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!,
        matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!,
      ];
      if (!result.every(Number.isFinite)) fail(label, 'transformed vertex must be finite');
      return result;
    },
  };
}

function validateColorShape(attribute: StaticAttribute | undefined, vertexCount: number, label: string): void {
  if (!attribute) return;
  const validFloat = attribute.componentType === 5126 && !attribute.normalized;
  const validInteger = (attribute.componentType === 5121 || attribute.componentType === 5123) && attribute.normalized;
  if ((attribute.componentsPerElement !== 3 && attribute.componentsPerElement !== 4) || (!validFloat && !validInteger)) {
    fail(label, 'COLOR_0 must be FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC3/VEC4');
  }
  if (attribute.count !== vertexCount || attribute.values.length !== vertexCount * attribute.componentsPerElement) {
    fail(label, 'COLOR_0 count must match POSITION');
  }
}

function validateSourceShape(source: GltfPatchGiPrimitiveInstance, index: number): void {
  const label = 'instances[' + index + ']';
  if (!source || typeof source !== 'object') fail(label, 'source must be an object');
  if (source.isStatic !== true) fail(label, 'only static instances are supported');
  if (source.hasMaterialTextures !== false) fail(label, 'all material textures are unsupported');
  if (source.hasUnsupportedMaterialExtensions !== false) fail(label, 'unsupported material extensions are not allowed');
  if (source.hasSkin !== false) fail(label, 'skinned instances are unsupported');
  if (source.hasMorphTargets !== false) fail(label, 'morph targets are unsupported');
  if (source.material?.alphaMode !== 'OPAQUE') fail(label, 'only OPAQUE materials are supported');
  if (source.material.doubleSided !== false) fail(label, 'double-sided materials are unsupported');
  if (source.material.metallicFactor !== 0) fail(label, 'only non-metallic materials are supported');
  const emissive = source.material.emissiveFactor;
  if (!emissive || emissive.length !== 3 || ![emissive[0], emissive[1], emissive[2]].every((v) => v === 0)) {
    fail(label, 'emissive materials are unsupported');
  }
  if (source.role !== 'patch' && source.role !== 'blocker') fail(label, 'role must be patch or blocker');
  const primitive = source.primitive;
  if (!primitive || primitive.mode !== 4) fail(label, 'primitive must be a triangle list');
  if (primitive.positions.length === 0 || primitive.positions.length % 3 !== 0) fail(label, 'POSITION must contain complete VEC3 values');
  const vertexCount = primitive.positions.length / 3;
  if (primitive.indices.length === 0 || primitive.indices.length % 3 !== 0) fail(label, 'indices must contain complete triangles');
  const factor = source.material.baseColorFactor;
  if (!factor || factor.length < 4 || ![factor[0], factor[1], factor[2], factor[3]].every((v) => Number.isFinite(v) && v >= 0 && v <= 1)) {
    fail(label, 'baseColorFactor must be finite and in [0, 1]');
  }
  validateColorShape(primitive.attributes.COLOR_0, vertexCount, label);
  affineTransform(source.worldMatrix, label);
}

function validateSourceValues(source: GltfPatchGiPrimitiveInstance, index: number): void {
  const label = 'instances[' + index + ']';
  const primitive = source.primitive;
  const vertexCount = primitive.positions.length / 3;
  for (const value of primitive.positions) if (!Number.isFinite(value)) fail(label, 'POSITION values must be finite');
  for (const indexValue of primitive.indices) {
    if (!Number.isSafeInteger(indexValue) || indexValue < 0 || indexValue >= vertexCount) fail(label, 'index is outside POSITION');
  }
  const colors = primitive.attributes.COLOR_0;
  if (colors) {
    for (const value of colors.values) {
      if (!Number.isFinite(value) || value < 0 || value > 1) fail(label, 'COLOR_0 values must be finite and in [0, 1]');
    }
  }
}

/**
 * Convert an explicitly opted-in, static, opaque, non-metallic, non-emissive,
 * non-textured subset into world-space centroid patches and visibility triangles.
 * Each patch-role triangle becomes one patch. Duplicate or overlapping source
 * triangles are preserved as supplied and can over-count aggregate transport.
 * No sampling, merging, truncation, texture lookup, animation evaluation,
 * skinning, or morphing occurs.
 */
export function extractGltfPatchGiGeometry(
  sources: readonly GltfPatchGiPrimitiveInstance[],
): GltfPatchGiGeometry {
  if (!Array.isArray(sources) || sources.length === 0) {
    throw new GltfPatchGiExtractionError('at least one opted-in primitive instance is required');
  }
  if (sources.length > TERRA_GLTF_PATCH_GI_MAX_INSTANCES) {
    throw new GltfPatchGiExtractionError('instance count exceeds hard limit ' + TERRA_GLTF_PATCH_GI_MAX_INSTANCES + '; no geometry was scanned');
  }

  let patchCount = 0;
  let triangleCount = 0;
  let scannedVertexCount = 0;
  for (let i = 0; i < sources.length; i += 1) {
    const source = sources[i]!;
    validateSourceShape(source, i);
    scannedVertexCount += source.primitive.positions.length / 3;
    if (!Number.isSafeInteger(scannedVertexCount) || scannedVertexCount > TERRA_GLTF_PATCH_GI_MAX_SCANNED_VERTICES) {
      throw new GltfPatchGiExtractionError('scanned vertex count exceeds hard limit ' + TERRA_GLTF_PATCH_GI_MAX_SCANNED_VERTICES + '; no geometry was scanned');
    }
    const count = source.primitive.indices.length / 3;
    triangleCount += count;
    if (source.role === 'patch') patchCount += count;
    if (!Number.isSafeInteger(triangleCount) || triangleCount > TERRA_PATCH_GI_MAX_TRIANGLES) {
      throw new GltfPatchGiExtractionError('triangle count exceeds hard limit ' + TERRA_PATCH_GI_MAX_TRIANGLES + '; no geometry was truncated');
    }
    if (!Number.isSafeInteger(patchCount) || patchCount > TERRA_PATCH_GI_MAX_PATCHES) {
      throw new GltfPatchGiExtractionError('patch count exceeds hard limit ' + TERRA_PATCH_GI_MAX_PATCHES + '; no geometry was truncated');
    }
  }
  if (patchCount < 1) throw new GltfPatchGiExtractionError('at least one patch-role triangle is required');

  for (let i = 0; i < sources.length; i += 1) validateSourceValues(sources[i]!, i);

  const patches: TerraDiffusePatch[] = [];
  const triangles: TerraGiTriangle[] = [];
  for (let sourceIndex = 0; sourceIndex < sources.length; sourceIndex += 1) {
    const source = sources[sourceIndex]!;
    const primitive = source.primitive;
    const transform = affineTransform(source.worldMatrix, 'instances[' + sourceIndex + ']');
    const colors = primitive.attributes.COLOR_0;
    const factor = source.material.baseColorFactor;
    for (let offset = 0; offset < primitive.indices.length; offset += 3) {
      const vertexIndices = [primitive.indices[offset]!, primitive.indices[offset + 1]!, primitive.indices[offset + 2]!];
      const points = vertexIndices.map((vertex) => {
        const p = vertex * 3;
        return transform.point([primitive.positions[p]!, primitive.positions[p + 1]!, primitive.positions[p + 2]!]);
      }) as [[number, number, number], [number, number, number], [number, number, number]];
      const triangle: TerraGiTriangle = { a: points[0], b: points[1], c: points[2] };
      triangles.push(triangle);
      if (source.role !== 'patch') continue;

      const ab = [points[1][0] - points[0][0], points[1][1] - points[0][1], points[1][2] - points[0][2]];
      const ac = [points[2][0] - points[0][0], points[2][1] - points[0][1], points[2][2] - points[0][2]];
      const cross = [
        ab[1]! * ac[2]! - ab[2]! * ac[1]!,
        ab[2]! * ac[0]! - ab[0]! * ac[2]!,
        ab[0]! * ac[1]! - ab[1]! * ac[0]!,
      ];
      const twiceArea = Math.hypot(cross[0]!, cross[1]!, cross[2]!);
      if (!Number.isFinite(twiceArea) || twiceArea < 1e-10) {
        throw new GltfPatchGiExtractionError('instances[' + sourceIndex + '] contains a degenerate world-space triangle');
      }
      const orientation = transform.determinantSign;
      const normal = [
        Math.fround(cross[0]! * orientation / twiceArea),
        Math.fround(cross[1]! * orientation / twiceArea),
        Math.fround(cross[2]! * orientation / twiceArea),
      ] as const;
      const center = [
        Math.fround((points[0][0] + points[1][0] + points[2][0]) / 3),
        Math.fround((points[0][1] + points[1][1] + points[2][1]) / 3),
        Math.fround((points[0][2] + points[1][2] + points[2][2]) / 3),
      ] as const;
      const colorAt = (vertexIndex: number, channel: number): number =>
        colors ? colors.values[vertexIndex * colors.componentsPerElement + channel]! : 1;
      const albedo = [0, 1, 2].map((channel) =>
        Math.fround(factor[channel]! * (vertexIndices.reduce((sum, vertex) => sum + colorAt(vertex, channel), 0) / 3)),
      ) as [number, number, number];
      patches.push({
        center,
        area: Math.fround(twiceArea * 0.5),
        normal,
        albedo,
        radiance: [0, 0, 0],
      });
    }
  }

  try {
    const validated = validateTerraPatchGiInput(patches, triangles);
    return { patches: validated.patches, triangles: validated.triangles };
  } catch (error) {
    if (error instanceof TerraPatchGiError) {
      throw new GltfPatchGiExtractionError('extracted data exceeds GI numeric safety limits: ' + error.message);
    }
    throw error;
  }
}

export {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
};

import type { GltfSkinnedPrimitive } from './gltf-skinned-scene.ts';
import type { StaticAttribute, StaticPrimitive, StaticMaterial, StaticTextureInfos } from '../gltf-static-mesh.ts';
import type { GltfMaterialDescriptor, GltfTextureInfoDescriptor } from '../materials/gltf-materials.ts';

/** Convert validated material data; optional texture records preserve renderer bindings. */
export function staticMaterialFromSkinnedDescriptor(descriptor: GltfMaterialDescriptor, preserveTextures = false): StaticMaterial {
  const info = (texture: GltfTextureInfoDescriptor | null): Readonly<Record<string, unknown>> | null => {
    if (!texture) return null;
    if (texture.textureTransform !== undefined) throw new GltfSkinnedViewerGeometryError('skinned material texture transforms are unsupported');
    return { index: texture.index, texCoord: texture.texCoord };
  };
  const textureInfos: StaticTextureInfos | undefined = preserveTextures ? {
    baseColor: info(descriptor.textures.baseColor), metallicRoughness: info(descriptor.textures.metallicRoughness),
    normal: info(descriptor.textures.normal), occlusion: info(descriptor.textures.occlusion), emissive: info(descriptor.textures.emissive),
  } : undefined;
  return {
    ...(descriptor.name === undefined ? {} : { name: descriptor.name }),
    ...(textureInfos ? { textureInfos } : {}),
    baseColorFactor: new Float32Array(descriptor.parameters.pbrMetallicRoughness.baseColorFactor),
    metallicFactor: descriptor.parameters.pbrMetallicRoughness.metallicFactor,
    roughnessFactor: descriptor.parameters.pbrMetallicRoughness.roughnessFactor,
    emissiveFactor: new Float32Array(descriptor.parameters.emissiveFactor),
    alphaMode: descriptor.parameters.alphaMode, alphaCutoff: descriptor.parameters.alphaCutoff,
    doubleSided: descriptor.parameters.doubleSided,
  };
}

export class GltfSkinnedViewerGeometryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSkinnedViewerGeometryError';
  }
}

function fail(label: string, detail: string): never {
  throw new GltfSkinnedViewerGeometryError(label + ' ' + detail);
}

function validateFloatArray(values: unknown, expectedLength: number, label: string): asserts values is Float32Array {
  if (!(values instanceof Float32Array) || values.length !== expectedLength) {
    fail(label, 'must be a Float32Array with the expected vertex count');
  }
  for (let index = 0; index < values.length; index += 1) {
    if (!Number.isFinite(values[index])) {
      fail(label + '[' + index + ']', 'must be finite');
    }
  }
}

function attribute(values: Float32Array, vertexCount: number, components: number): StaticAttribute {
  return {
    values: Float64Array.from(values),
    count: vertexCount,
    componentsPerElement: components,
    componentType: 5126,
    normalized: false,
  };
}

/**
 * Adapt imported skinned source geometry to the viewer's StaticPrimitive and
 * 64-byte interleaved packing contract. COLOR_0 is already decoded and clamped
 * by the skinned importer, so it is copied as FLOAT data for the normal viewer
 * color packer. Tangents are rejected until deformation updates the tangent
 * basis along with positions/normals; omitting them would silently break
 * tangent-space normal mapping.
 *
 * This only adapts source geometry. Callers must still use deformed position
 * and normal streams for rendering a skinned pose and retain the viewer's
 * existing skinned-scene feature gates.
 */
export function adaptSkinnedPrimitiveForViewerGeometry(
  primitive: GltfSkinnedPrimitive,
): StaticPrimitive {
  if (primitive === null || typeof primitive !== 'object') {
    fail('primitive', 'must be an object');
  }
  if (!Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
      !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) {
    fail('primitive', 'must have non-negative safe mesh and primitive indices');
  }
  if (!Number.isSafeInteger(primitive.vertexCount) || primitive.vertexCount < 3) {
    fail('primitive.vertexCount', 'must describe at least three vertices');
  }
  if (primitive.tangents !== null) {
    fail('TANGENT', 'is gated for skinned viewer geometry until the deformer transforms tangent directions');
  }

  const vertexCount = primitive.vertexCount;
  validateFloatArray(primitive.positions, vertexCount * 3, 'POSITION');
  validateFloatArray(primitive.normals, vertexCount * 3, 'NORMAL');
  if (!(primitive.indices instanceof Uint32Array) ||
      primitive.indices.length === 0 || primitive.indices.length % 3 !== 0) {
    fail('indices', 'must be a non-empty Uint32 triangle list');
  }
  for (let index = 0; index < primitive.indices.length; index += 1) {
    if (primitive.indices[index]! >= vertexCount) {
      fail('indices[' + index + ']', 'references a missing vertex');
    }
  }
  if (!Number.isSafeInteger(primitive.triangleCount) ||
      primitive.triangleCount !== primitive.indices.length / 3) {
    fail('triangleCount', 'does not match the indexed triangle list');
  }

  const attributes: Record<string, StaticAttribute> = {
    POSITION: attribute(primitive.positions, vertexCount, 3),
    NORMAL: attribute(primitive.normals, vertexCount, 3),
  };
  if (primitive.texcoords0 !== null) {
    validateFloatArray(primitive.texcoords0, vertexCount * 2, 'TEXCOORD_0');
    attributes.TEXCOORD_0 = attribute(primitive.texcoords0, vertexCount, 2);
  }
  if (primitive.colors0 !== null) {
    if (!(primitive.colors0 instanceof Float32Array) ||
        (primitive.colors0.length !== vertexCount * 3 && primitive.colors0.length !== vertexCount * 4)) {
      fail('COLOR_0', 'must contain three or four Float32 components per vertex');
    }
    const components = primitive.colors0.length / vertexCount;
    validateFloatArray(primitive.colors0, vertexCount * components, 'COLOR_0');
    for (let index = 0; index < primitive.colors0.length; index += 1) {
      const value = primitive.colors0[index]!;
      if (value < 0 || value > 1) fail('COLOR_0[' + index + ']', 'must be clamped to [0, 1]');
    }
    attributes.COLOR_0 = attribute(primitive.colors0, vertexCount, components);
  }

  return {
    meshIndex: primitive.meshIndex,
    primitiveIndex: primitive.primitiveIndex,
    mode: 4,
    positions: primitive.positions,
    normals: primitive.normals,
    indices: Uint32Array.from(primitive.indices),
    attributes,
    ...(primitive.materialIndex === null ? {} : { materialIndex: primitive.materialIndex }),
  };
}

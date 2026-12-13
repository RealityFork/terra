import {
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from '../../gltf/materials/gltf-texture-transform.ts';
import { type StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { createViewerTexcoord1Geometry, type ViewerTexcoord1Geometry } from './viewer-texcoord1-geometry.ts';

export const TERRA_VIEWER_PBR_UV1_SHADER_MARKER = 'terraViewerPbrUv1' as const;
/** Prepared geometry + UV1 stream + index payload; excludes source scene and textures. */
export const MAX_VIEWER_PBR_UV1_PREPARED_BYTES = 64 * 1024 * 1024;

/** Append to the existing vertex buffers for shaders composed with UV1 support. */
export const TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT: GPUVertexBufferLayout = {
  arrayStride: 2 * Float32Array.BYTES_PER_ELEMENT,
  stepMode: 'vertex',
  attributes: [{ shaderLocation: 5, offset: 0, format: 'float32x2' }],
};

export interface ViewerPbrUv1Slot {
  readonly texCoord: 0 | 1;
  readonly transform: GltfTextureTransformGpuInputs;
}

export interface ViewerPbrUv1Material {
  readonly metallicRoughness?: ViewerPbrUv1Slot;
  readonly emissive?: ViewerPbrUv1Slot;
}

export interface ViewerPbrUv1Preparation {
  /** One independent UV1 stream per primitive that needs it; keyed by primitive identity. */
  readonly streams: ReadonlyMap<StaticPrimitive, ViewerTexcoord1Geometry>;
  /** Per-material UV set and transform for MR/emissive; each slot is independent. */
  readonly materials: ReadonlyMap<number, ViewerPbrUv1Material>;
}

export class ViewerPbrUv1Error extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerPbrUv1Error';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ViewerPbrUv1Error(label + ' must be an object');
  }
  return value as JsonObject;
}

function objectOrUndefined(value: unknown): JsonObject | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : undefined;
}

function textureInfoTexCoord(
  document: GltfTextureTransformDocument,
  value: unknown,
  label: string,
): ViewerPbrUv1Slot {
  let descriptor;
  try {
    descriptor = resolveGltfTextureTransform(document, value);
  } catch (error) {
    throw new ViewerPbrUv1Error(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  if (descriptor.texCoord !== 0 && descriptor.texCoord !== 1) {
    throw new ViewerPbrUv1Error(label + ' selects unsupported TEXCOORD_' + descriptor.texCoord);
  }
  let transform: GltfTextureTransformGpuInputs;
  try {
    transform = prepareGltfTextureTransformGpuInputs(descriptor);
  } catch (error) {
    throw new ViewerPbrUv1Error(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  return Object.freeze({ texCoord: descriptor.texCoord, transform });
}

function hasTransform(value: unknown): boolean {
  return objectOrUndefined(objectOrUndefined(value)?.extensions)?.KHR_texture_transform !== undefined;
}

function validateOtherSlotUv0(
  document: GltfTextureTransformDocument,
  value: unknown,
  label: string,
  allowTransform = false,
  allowTexCoord1 = false,
): void {
  if (value === undefined || value === null) return;
  if (!allowTransform && hasTransform(value)) {
    throw new ViewerPbrUv1Error(label + ' KHR_texture_transform is unsupported by this UV1 subset');
  }
  const info = object(value, label);
  let descriptor;
  try {
    descriptor = resolveGltfTextureTransform(document, info);
  } catch (error) {
    throw new ViewerPbrUv1Error(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  if (descriptor.texCoord !== 0 && !(allowTexCoord1 && descriptor.texCoord === 1)) {
    throw new ViewerPbrUv1Error(label + ' selects TEXCOORD_' + descriptor.texCoord + '; only TEXCOORD_0 is supported here');
  }
}

function validateSlotStream(primitive: StaticPrimitive, slot: ViewerPbrUv1Slot, label: string): void {
  const semantic = 'TEXCOORD_' + slot.texCoord;
  const attribute = primitive.attributes?.[semantic];
  if (!attribute) throw new ViewerPbrUv1Error(label + ' requires ' + semantic);
  if (attribute.componentsPerElement !== 2 || attribute.count !== primitive.positions.length / 3 ||
      !(attribute.values instanceof Float64Array) || attribute.values.length !== attribute.count * 2) {
    throw new ViewerPbrUv1Error(label + ' requires a decoded matching ' + semantic + ' VEC2 accessor');
  }
  for (let i = 0; i < attribute.values.length; i += 1) {
    const value = attribute.values[i]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new ViewerPbrUv1Error(semantic + '[' + i + '] must fit finite Float32');
    }
  }
}

function packRows(slot: ViewerPbrUv1Slot | undefined, label: string, output: Float32Array, offset: number): void {
  const source = slot?.transform;
  const uvSet = slot?.texCoord ?? 0;
  const transform = source ?? {
    offset: [0, 0] as const,
    scale: [1, 1] as const,
    rotation: 0,
    texCoord: uvSet,
  };
  if (transform.texCoord !== uvSet || (uvSet !== 0 && uvSet !== 1)) {
    throw new ViewerPbrUv1Error(label + ' has inconsistent UV set metadata');
  }
  const [ox, oy] = transform.offset;
  const [sx, sy] = transform.scale;
  const angle = transform.rotation;
  if (![ox, oy, sx, sy, angle].every(Number.isFinite)) {
    throw new ViewerPbrUv1Error(label + ' transform values must be finite');
  }
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const values = [
    Math.fround(c * sx), Math.fround(-s * sy), Math.fround(ox), uvSet,
    Math.fround(s * sx), Math.fround(c * sy), Math.fround(oy), 0,
  ];
  if (values.some((value) => !Number.isFinite(value))) {
    throw new ViewerPbrUv1Error(label + ' transform must fit finite Float32 uniform rows');
  }
  output.set(values, offset);
}

/** Pack MR then emissive row pairs into 16 floats. row0.w stores that slot's UV selector. */
export function packViewerPbrUv1MaterialRows(material: ViewerPbrUv1Material): Float32Array {
  const packed = new Float32Array(16);
  packRows(material.metallicRoughness, 'metallicRoughnessTexture', packed, 0);
  packRows(material.emissive, 'emissiveTexture', packed, 8);
  return packed;
}

export interface PrepareViewerPbrUv1Options {
  readonly enabled: boolean;
  readonly isStatic: boolean;
  readonly maxPreparedBytes?: number;
  readonly usedMeshIndices?: ReadonlySet<number>;
  /** Allow separately prepared normal/occlusion transforms in the 224-byte composer. */
  readonly allowNormalOcclusionTransforms?: boolean;
  /** Allow the separate normal/occlusion UV helper to own their TEXCOORD_1 selectors. */
  readonly allowNormalOcclusionTexCoord1?: boolean;
}

/**
 * Prepare MR/emissive UV0 or UV1 bindings for static OPAQUE primitives.
 * Other texture slots are deliberately restricted to untransformed UV0.
 * The returned UV1 stream and interleaved geometry form a paired output:
 * callers should consume both from this result rather than repacking the
 * primitive. The byte cap counts packed geometry vertices, index payload, and
 * UV1 streams; source scene data and textures are outside this per-preparation cap.
 */
export function prepareViewerPbrTextureUv1(
  documentValue: GltfTextureTransformDocument,
  primitives: readonly StaticPrimitive[],
  options: PrepareViewerPbrUv1Options,
): ViewerPbrUv1Preparation {
  const document = object(documentValue, 'glTF document');
  if (options.enabled !== true) throw new ViewerPbrUv1Error('TEXCOORD_1 PBR textures require the explicit opt-in');
  if (options.isStatic !== true) throw new ViewerPbrUv1Error('TEXCOORD_1 PBR textures support static scenes only');
  const materialsValue = document.materials;
  if (materialsValue !== undefined && !Array.isArray(materialsValue)) {
    throw new ViewerPbrUv1Error('glTF materials must be an array');
  }
  const materials = (materialsValue ?? []) as unknown[];
  const usedByMaterial = new Map<number, StaticPrimitive[]>();
  for (const primitive of primitives) {
    if (options.usedMeshIndices && !options.usedMeshIndices.has(primitive.meshIndex)) continue;
    if (primitive.materialIndex === undefined) continue;
    const list = usedByMaterial.get(primitive.materialIndex) ?? [];
    list.push(primitive);
    usedByMaterial.set(primitive.materialIndex, list);
  }

  const materialBindings = new Map<number, ViewerPbrUv1Material>();
  const streamPrimitives = new Set<StaticPrimitive>();
  for (const [materialIndex, usedPrimitives] of usedByMaterial) {
    const material = object(materials[materialIndex], 'materials[' + materialIndex + ']');
    if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
      throw new ViewerPbrUv1Error('materials[' + materialIndex + '] must be OPAQUE for this UV1 subset');
    }
    const pbr = objectOrUndefined(material.pbrMetallicRoughness);
    const baseColor = pbr?.baseColorTexture;
    const normal = material.normalTexture;
    const occlusion = material.occlusionTexture;
    validateOtherSlotUv0(document, baseColor, 'materials[' + materialIndex + '].baseColorTexture', true);
    validateOtherSlotUv0(
      document,
      normal,
      'materials[' + materialIndex + '].normalTexture',
      options.allowNormalOcclusionTransforms === true,
      options.allowNormalOcclusionTexCoord1 === true,
    );
    validateOtherSlotUv0(
      document,
      occlusion,
      'materials[' + materialIndex + '].occlusionTexture',
      options.allowNormalOcclusionTransforms === true,
      options.allowNormalOcclusionTexCoord1 === true,
    );

    const mrInfo = pbr?.metallicRoughnessTexture;
    const emissiveInfo = material.emissiveTexture;
    const mr = mrInfo == null ? undefined :
      textureInfoTexCoord(document, mrInfo, 'materials[' + materialIndex + '].metallicRoughnessTexture');
    const emissive = emissiveInfo == null ? undefined :
      textureInfoTexCoord(document, emissiveInfo, 'materials[' + materialIndex + '].emissiveTexture');
    for (const primitive of usedPrimitives) {
      if (mr) validateSlotStream(primitive, mr, 'metallicRoughnessTexture');
      if (emissive) validateSlotStream(primitive, emissive, 'emissiveTexture');
      if (mr?.texCoord === 1 || emissive?.texCoord === 1) streamPrimitives.add(primitive);
    }
    materialBindings.set(materialIndex, Object.freeze({ metallicRoughness: mr, emissive }));
  }

  const streams = new Map<StaticPrimitive, ViewerTexcoord1Geometry>();
  const maxPreparedBytes = options.maxPreparedBytes ?? MAX_VIEWER_PBR_UV1_PREPARED_BYTES;
  if (!Number.isSafeInteger(maxPreparedBytes) || maxPreparedBytes < 8) {
    throw new ViewerPbrUv1Error('maxPreparedBytes must be a safe integer >= 8');
  }

  // Preflight the whole owned output before creating any packed vertex arrays.
  const plannedBytes = new Map<StaticPrimitive, number>();
  let totalPreparedBytes = 0;
  for (const primitive of streamPrimitives) {
    const sourceVertices = primitive.positions.length / 3;
    const outputVertices = primitive.normals === null ? primitive.indices.length : sourceVertices;
    const packedGeometryBytes = outputVertices * 16 * Float32Array.BYTES_PER_ELEMENT;
    const packedIndexBytes = primitive.indices.length * Uint32Array.BYTES_PER_ELEMENT;
    const uv1Bytes = outputVertices * 2 * Float32Array.BYTES_PER_ELEMENT;
    const bytes = packedGeometryBytes + packedIndexBytes + uv1Bytes;
    if (!Number.isSafeInteger(outputVertices) || !Number.isSafeInteger(bytes) || bytes < 0) {
      throw new ViewerPbrUv1Error('prepared UV1 output size is outside the safe integer range');
    }
    plannedBytes.set(primitive, bytes);
    totalPreparedBytes += bytes;
    if (!Number.isSafeInteger(totalPreparedBytes) || totalPreparedBytes > maxPreparedBytes) {
      throw new ViewerPbrUv1Error(
        'prepared geometry, index, and TEXCOORD_1 output exceeds the ' + maxPreparedBytes + '-byte limit',
      );
    }
  }

  for (const primitive of streamPrimitives) {
    let packed: ViewerTexcoord1Geometry;
    try {
      packed = createViewerTexcoord1Geometry(primitive, { maxVertexBytes: maxPreparedBytes });
    } catch (error) {
      throw new ViewerPbrUv1Error(error instanceof Error ? error.message : String(error));
    }
    const actualBytes = packed.geometry.vertices.byteLength + packed.geometry.indices.byteLength + packed.byteLength;
    if (actualBytes !== plannedBytes.get(primitive)) {
      throw new ViewerPbrUv1Error('packed UV1 output size changed after preflight');
    }
    streams.set(primitive, packed);
  }
  return Object.freeze({ streams, materials: materialBindings });
}

/**
 * Add a separate UV1 vertex stream to a production viewer shader source.
 * Material ABI remains 160 bytes; row0.w independently selects UV1 for MR
 * or emissive while the xyz transform rows stay unchanged.
 */
export function withTerraViewerPbrTextureUv1(shader: string, options: { readonly allowBaseColorUv1?: boolean } = {}): string {
  const marker = 'struct VertexInput {';
  if (!shader.includes(marker) || shader.includes('@location(5) uv1: vec2<f32>')) {
    throw new ViewerPbrUv1Error('shader is already composed or has an incompatible VertexInput');
  }
  const replacements: readonly [string, string][] = [
    [
      '  @location(4) color: vec4<f32>,\n}',
      '  @location(4) color: vec4<f32>,\n  @location(5) uv1: vec2<f32>,\n}',
    ],
    [
      '  @location(5) color: vec4<f32>,\n}',
      '  @location(5) color: vec4<f32>,\n  @location(6) uv1: vec2<f32>,\n}',
    ],
    [
      '  output.uv = input.uv;\n',
      '  output.uv = input.uv;\n  output.uv1 = input.uv1;\n',
    ],
    [
      '  let metallicRoughnessUv = terraViewerTransformTextureUvRows(\n    input.uv, material.metallicRoughnessUvRow0, material.metallicRoughnessUvRow1);',
      '  let metallicRoughnessSourceUv = select(input.uv, input.uv1, material.metallicRoughnessUvRow0.w > 0.5);\n  let metallicRoughnessUv = terraViewerTransformTextureUvRows(\n    metallicRoughnessSourceUv, material.metallicRoughnessUvRow0, material.metallicRoughnessUvRow1);',
    ],
    [
      '  let emissiveUv = terraViewerTransformTextureUvRows(\n    input.uv, material.emissiveUvRow0, material.emissiveUvRow1);',
      '  let emissiveSourceUv = select(input.uv, input.uv1, material.emissiveUvRow0.w > 0.5);\n  let emissiveUv = terraViewerTransformTextureUvRows(\n    emissiveSourceUv, material.emissiveUvRow0, material.emissiveUvRow1);',
    ],
  ];
  let result = shader;
  for (const [search, replacement] of replacements) {
    const count = result.split(search).length - 1;
    if (count !== 1) throw new ViewerPbrUv1Error('production shader source marker was missing or ambiguous');
    result = result.replace(search, replacement);
  }
  if (options.allowBaseColorUv1) {
    const marker = '  let uvHomogeneous = vec3<f32>(input.uv, 1.0);';
    if (result.split(marker).length !== 2) throw new ViewerPbrUv1Error('base-color UV shader marker is missing or ambiguous');
    result = result.replace(marker, '  let baseColorSourceUv = select(input.uv, input.uv1, material.baseColorUvRow0.w > 0.5);\n  let uvHomogeneous = vec3<f32>(baseColorSourceUv, 1.0);');
  }
  if (!result.includes('fn fragmentMain(') || !result.includes('output.uv1 = input.uv1;')) {
    throw new ViewerPbrUv1Error('composed shader did not receive both UV streams');
  }
  return result;
}

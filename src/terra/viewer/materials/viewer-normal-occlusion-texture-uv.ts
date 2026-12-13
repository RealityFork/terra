import {
  prepareGltfTextureTransformGpuInputs,
  resolveGltfTextureTransform,
  type GltfTextureTransformDocument,
  type GltfTextureTransformGpuInputs,
} from '../../gltf/materials/gltf-texture-transform.ts';
import { prepareGltfTextureTransformBinding } from '../../gltf/materials/gltf-texture-transform-binding.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  createViewerTexcoord1VertexStream,
  MAX_VIEWER_TEXCOORD1_VERTEX_BYTES,
  type ViewerTexcoord1VertexStream,
} from './viewer-texcoord1-geometry.ts';

/**
 * Four added vec4 rows (64 bytes): normalTexture row0/1 then occlusionTexture
 * row0/1. The existing 160-byte material ABI has no unused row pairs.
 */
export const TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES = 64;

export interface ViewerNormalOcclusionUvBinding {
  readonly texCoord: 0 | 1;
  readonly transform: GltfTextureTransformGpuInputs;
}

export interface ViewerNormalOcclusionUvMaterial {
  readonly normal?: ViewerNormalOcclusionUvBinding;
  readonly occlusion?: ViewerNormalOcclusionUvBinding;
}

export class ViewerNormalOcclusionUvError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerNormalOcclusionUvError';
  }
}

type JsonObject = Record<string, unknown>;

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ViewerNormalOcclusionUvError(label + ' must be an object');
  }
  return value as JsonObject;
}

function objectOrUndefined(value: unknown): JsonObject | undefined {
  return value !== null && typeof value === 'object' && !Array.isArray(value)
    ? value as JsonObject
    : undefined;
}

function prepareSlot(
  document: GltfTextureTransformDocument,
  info: unknown,
  primitives: readonly StaticPrimitive[],
  label: string,
  allowTexCoord1: boolean,
): ViewerNormalOcclusionUvBinding | undefined {
  if (info === undefined || info === null) return undefined;
  let descriptor;
  try {
    descriptor = resolveGltfTextureTransform(document, info);
  } catch (error) {
    throw new ViewerNormalOcclusionUvError(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  if (descriptor.texCoord !== 0 && (descriptor.texCoord !== 1 || !allowTexCoord1)) {
    throw new ViewerNormalOcclusionUvError(
      label + ' resolves to TEXCOORD_' + descriptor.texCoord + '; ' +
        (allowTexCoord1 ? 'only TEXCOORD_0 and TEXCOORD_1 are supported' : 'only TEXCOORD_0 is supported'),
    );
  }
  for (const primitive of primitives) {
    try {
      const binding = prepareGltfTextureTransformBinding(document, info, primitive);
      if (!binding || binding.texCoord !== descriptor.texCoord) {
        throw new ViewerNormalOcclusionUvError(label + ' binding does not match its selected TEXCOORD_' + descriptor.texCoord);
      }
    } catch (error) {
      throw new ViewerNormalOcclusionUvError(error instanceof Error ? error.message : String(error));
    }
  }
  let transform: GltfTextureTransformGpuInputs;
  try {
    transform = prepareGltfTextureTransformGpuInputs(descriptor);
  } catch (error) {
    throw new ViewerNormalOcclusionUvError(label + ': ' + (error instanceof Error ? error.message : String(error)));
  }
  return Object.freeze({ texCoord: descriptor.texCoord as 0 | 1, transform });
}

function packRows(
  binding: ViewerNormalOcclusionUvBinding | undefined,
  label: string,
  packed: Float32Array,
  offset: number,
): void {
  const transform = binding?.transform ?? {
    offset: [0, 0] as const,
    rotation: 0,
    scale: [1, 1] as const,
    texCoord: 0,
  };
  const texCoord = binding?.texCoord ?? 0;
  if ((texCoord !== 0 && texCoord !== 1) || transform.texCoord !== texCoord) {
    throw new ViewerNormalOcclusionUvError(label + ' has inconsistent TEXCOORD selector metadata');
  }
  const [ox, oy] = transform.offset;
  const [sx, sy] = transform.scale;
  const { rotation } = transform;
  if (![ox, oy, sx, sy, rotation].every(Number.isFinite)) {
    throw new ViewerNormalOcclusionUvError(label + ' transform values must be finite');
  }
  const c = Math.cos(rotation);
  const s = Math.sin(rotation);
  const rows = [
    Math.fround(c * sx), Math.fround(-s * sy), Math.fround(ox), texCoord,
    Math.fround(s * sx), Math.fround(c * sy), Math.fround(oy), 0,
  ];
  if (rows.some((value) => !Number.isFinite(value))) {
    throw new ViewerNormalOcclusionUvError(label + ' transform must fit finite Float32 uniform rows');
  }
  packed.set(rows, offset);
}

/** Pack normal then occlusion rows; absent slots receive identity transforms. */
export function packViewerNormalOcclusionUvRows(
  material: ViewerNormalOcclusionUvMaterial,
): Float32Array {
  const packed = new Float32Array(TERRA_VIEWER_NORMAL_OCCLUSION_UV_UNIFORM_BYTES / 4);
  packRows(material.normal, 'normalTexture', packed, 0);
  packRows(material.occlusion, 'occlusionTexture', packed, 8);
  return packed;
}

export type ViewerNormalOcclusionUvRenderPath =
  | 'direct'
  | 'hiz'
  | 'cluster'
  | 'shadow'
  | 'ssao'
  | 'specular'
  | 'punctual';

export interface PrepareViewerNormalOcclusionUvOptions {
  readonly enabled: boolean;
  readonly isStatic: boolean;
  /** Explicit deformation flags from the selected scene, not document-wide mesh scans. */
  readonly hasSkin?: boolean;
  readonly hasMorphTargets?: boolean;
  /** Initial 224-byte integration is fail-closed outside the ordinary direct path. */
  readonly renderPath?: ViewerNormalOcclusionUvRenderPath;
  readonly usedMeshIndices?: ReadonlySet<number>;
  /** Explicitly allow normal/occlusion slots to select TEXCOORD_1. */
  readonly allowTexCoord1?: boolean;
}

/**
 * Resolve independent normal/occlusion transforms for static OPAQUE primitives.
 * UV1 selection requires allowTexCoord1 and a separately prepared UV1 stream.
 * This helper adds only CPU-side material rows and does not bind textures.
 */
export function prepareViewerNormalOcclusionTextureUv(
  documentValue: GltfTextureTransformDocument,
  primitives: readonly StaticPrimitive[],
  options: PrepareViewerNormalOcclusionUvOptions,
): ReadonlyMap<number, ViewerNormalOcclusionUvMaterial> {
  if (options.enabled !== true) {
    throw new ViewerNormalOcclusionUvError('normal/occlusion UV transforms require the explicit viewer option');
  }
  if (options.isStatic !== true) {
    throw new ViewerNormalOcclusionUvError('normal/occlusion UV transforms support static scenes only');
  }
  if (options.hasSkin === true || options.hasMorphTargets === true) {
    throw new ViewerNormalOcclusionUvError('normal/occlusion UV transforms do not support skinned or morphed geometry');
  }
  if (options.renderPath !== undefined && options.renderPath !== 'direct') {
    throw new ViewerNormalOcclusionUvError(
      'normal/occlusion UV transforms require direct rendering; ' + options.renderPath + ' is unsupported',
    );
  }
  const document = object(documentValue, 'glTF document');
  if (document.materials !== undefined && !Array.isArray(document.materials)) {
    throw new ViewerNormalOcclusionUvError('glTF materials must be an array');
  }
  const materials = (document.materials ?? []) as unknown[];
  const used = new Map<number, StaticPrimitive[]>();
  for (const primitive of primitives) {
    if (primitive.materialIndex === undefined ||
        (options.usedMeshIndices !== undefined && !options.usedMeshIndices.has(primitive.meshIndex))) continue;
    const list = used.get(primitive.materialIndex) ?? [];
    list.push(primitive);
    used.set(primitive.materialIndex, list);
  }

  const prepared = new Map<number, ViewerNormalOcclusionUvMaterial>();
  for (const [materialIndex, materialPrimitives] of used) {
    const material = object(materials[materialIndex], 'materials[' + materialIndex + ']');
    if (material.alphaMode !== undefined && material.alphaMode !== 'OPAQUE') {
      throw new ViewerNormalOcclusionUvError('materials[' + materialIndex + '] must be OPAQUE for this subset');
    }
    const extensions = objectOrUndefined(material.extensions);
    if (extensions?.KHR_materials_unlit !== undefined) {
      throw new ViewerNormalOcclusionUvError(
        'materials[' + materialIndex + '] uses KHR_materials_unlit, which is unsupported by the direct PBR UV path',
      );
    }
    const normal = prepareSlot(
      document,
      material.normalTexture,
      materialPrimitives,
      'materials[' + materialIndex + '].normalTexture',
      options.allowTexCoord1 === true,
    );
    const occlusion = prepareSlot(
      document,
      material.occlusionTexture,
      materialPrimitives,
      'materials[' + materialIndex + '].occlusionTexture',
      options.allowTexCoord1 === true,
    );
    if (normal || occlusion) {
      prepared.set(materialIndex, Object.freeze({ normal, occlusion }));
    }
  }
  return prepared;
}

export interface ViewerNormalOcclusionUv1Streams {
  readonly streams: ReadonlyMap<StaticPrimitive, ViewerTexcoord1VertexStream>;
  readonly byteLength: number;
}

/**
 * Prepare only the UV1 sidecars required by normal/occlusion material slots.
 * The cap is aggregate across unique primitive identities and checked before
 * allocation. Existing base geometry and indices are not duplicated.
 */
export function prepareViewerNormalOcclusionUv1Streams(
  primitives: readonly StaticPrimitive[],
  materials: ReadonlyMap<number, ViewerNormalOcclusionUvMaterial>,
  options: { readonly maxStreamBytes?: number } = {},
): ViewerNormalOcclusionUv1Streams {
  const maxStreamBytes = options.maxStreamBytes ?? MAX_VIEWER_TEXCOORD1_VERTEX_BYTES;
  if (!Number.isSafeInteger(maxStreamBytes) || maxStreamBytes < 8) {
    throw new ViewerNormalOcclusionUvError('maxStreamBytes must be a safe integer >= 8');
  }
  const required = new Set<StaticPrimitive>();
  for (const primitive of primitives) {
    if (primitive.materialIndex === undefined) continue;
    const material = materials.get(primitive.materialIndex);
    if (material?.normal?.texCoord === 1 || material?.occlusion?.texCoord === 1) required.add(primitive);
  }
  const plan = new Map<StaticPrimitive, number>();
  let totalBytes = 0;
  for (const primitive of required) {
    const sourceVertices = primitive.positions.length / 3;
    const outputVertices = primitive.normals === null ? primitive.indices.length : sourceVertices;
    const byteLength = outputVertices * 2 * Float32Array.BYTES_PER_ELEMENT;
    if (!Number.isSafeInteger(outputVertices) || !Number.isSafeInteger(byteLength) || byteLength < 8) {
      throw new ViewerNormalOcclusionUvError('TEXCOORD_1 sidecar size is outside the safe integer range');
    }
    plan.set(primitive, byteLength);
    totalBytes += byteLength;
    if (!Number.isSafeInteger(totalBytes) || totalBytes > maxStreamBytes) {
      throw new ViewerNormalOcclusionUvError(
        'TEXCOORD_1 sidecars exceed the ' + maxStreamBytes + '-byte aggregate limit',
      );
    }
  }
  const streams = new Map<StaticPrimitive, ViewerTexcoord1VertexStream>();
  for (const [primitive, byteLength] of plan) {
    let stream: ViewerTexcoord1VertexStream;
    try {
      stream = createViewerTexcoord1VertexStream(primitive, { maxVertexBytes: byteLength });
    } catch (error) {
      throw new ViewerNormalOcclusionUvError(error instanceof Error ? error.message : String(error));
    }
    if (stream.byteLength !== byteLength) {
      throw new ViewerNormalOcclusionUvError('TEXCOORD_1 sidecar size changed after preflight');
    }
    streams.set(primitive, stream);
  }
  return Object.freeze({ streams, byteLength: totalBytes });
}

/**
 * Compose independent normal/occlusion UV0/UV1 row transforms onto a production
 * viewer shader. UV1 selection requires the PBR UV1 vertex input composer. Four vec4 rows append to MaterialUniforms, growing this
 * opt-in shader ABI from 160 to 224 bytes. Existing layouts remain unchanged
 * for callers that do not use this composer.
 */
export function withTerraViewerNormalOcclusionTextureUv(
  shader: string,
  options: { readonly allowTexCoord1?: boolean } = {},
): string {
  const materialField = '  emissiveUvRow1: vec4<f32>,\n}';
  if (options.allowTexCoord1 === true && !shader.includes('@location(5) uv1: vec2<f32>')) {
    throw new ViewerNormalOcclusionUvError('TEXCOORD_1 normal/occlusion sampling requires the UV1 vertex input composer');
  }
  if (!shader.includes('struct MaterialUniforms {') ||
      shader.includes('normalUvRow0: vec4<f32>') ||
      !shader.includes('fn terraViewerTransformTextureUvRows(')) {
    throw new ViewerNormalOcclusionUvError('shader has no compatible production material UV ABI');
  }
  const replacements: readonly [string, string][] = [
    [
      materialField,
      '  emissiveUvRow1: vec4<f32>,\n' +
        '  normalUvRow0: vec4<f32>,\n' +
        '  normalUvRow1: vec4<f32>,\n' +
        '  occlusionUvRow0: vec4<f32>,\n' +
        '  occlusionUvRow1: vec4<f32>,\n}',
    ],
    [
      '  let normalTexel = textureSample(normalTexture, normalSampler, input.uv).xyz * 2.0 - vec3<f32>(1.0);',
      (options.allowTexCoord1 === true
        ? '  let normalSourceUv = select(input.uv, input.uv1, material.normalUvRow0.w > 0.5);\n'
        : '  let normalSourceUv = input.uv;\n') +
        '  let normalUv = terraViewerTransformTextureUvRows(\n' +
        '    normalSourceUv, material.normalUvRow0, material.normalUvRow1);\n' +
        '  let normalTexel = textureSample(normalTexture, normalSampler, normalUv).xyz * 2.0 - vec3<f32>(1.0);',
    ],
    [
      '    let sampledOcclusion = textureSample(occlusionTexture, occlusionSampler, input.uv).r;',
      (options.allowTexCoord1 === true
        ? '    let occlusionSourceUv = select(input.uv, input.uv1, material.occlusionUvRow0.w > 0.5);\n'
        : '    let occlusionSourceUv = input.uv;\n') +
        '    let occlusionUv = terraViewerTransformTextureUvRows(\n' +
        '      occlusionSourceUv, material.occlusionUvRow0, material.occlusionUvRow1);\n' +
        '    let sampledOcclusion = textureSample(occlusionTexture, occlusionSampler, occlusionUv).r;',
    ],
  ];
  let result = shader;
  for (const [search, replacement] of replacements) {
    const count = result.split(search).length - 1;
    if (count !== 1) throw new ViewerNormalOcclusionUvError('production shader source marker was missing or ambiguous');
    result = result.replace(search, replacement);
  }
  return result;
}

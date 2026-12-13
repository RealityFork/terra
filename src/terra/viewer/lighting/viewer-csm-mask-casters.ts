import type { GltfTextureTransformDocument, GltfTextureTransformGpuInputs } from '../../gltf/materials/gltf-texture-transform.ts';
import { prepareGltfTextureTransformBinding } from '../../gltf/materials/gltf-texture-transform-binding.ts';
import type { StaticMaterial, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import { validateGltfColor0 } from '../materials/viewer-vertex-color.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { packViewerBaseColorUvTransform } from '../materials/viewer-base-color-uv.ts';
import {
  VIEWER_CSM_MAX_PACKED_CASTER_BYTES,
  VIEWER_CSM_MAX_PACKED_CASTER_VERTICES,
} from './viewer-cascaded-shadow-controller.ts';

/** Interleaved shadow input: world position.xyz, TEXCOORD_0.xy, COLOR_0 alpha. */
export const VIEWER_CSM_MASK_VERTEX_FLOATS = 6;
export const VIEWER_CSM_MASK_VERTEX_STRIDE = VIEWER_CSM_MASK_VERTEX_FLOATS * Float32Array.BYTES_PER_ELEMENT;
export const VIEWER_CSM_MASK_MATERIAL_UNIFORM_BYTES = 64;
export const VIEWER_CSM_MASK_VERTEX_BUFFER_LAYOUT = {
  arrayStride: VIEWER_CSM_MASK_VERTEX_STRIDE,
  attributes: [
    { shaderLocation: 0, offset: 0, format: 'float32x3' },
    { shaderLocation: 1, offset: 12, format: 'float32x2' },
    { shaderLocation: 2, offset: 20, format: 'float32' },
  ],
} satisfies GPUVertexBufferLayout;

export interface ViewerCsmMaskDraw {
  readonly firstVertex: number;
  readonly vertexCount: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly nodeIndex: number;
  readonly materialIndex: number;
  /** Per-instance metadata; omitted by legacy external plans. */
  readonly doubleSided?: boolean;
  readonly mirrored?: boolean;
  /** Null means bind the caller's opaque-white 1x1 fallback. */
  readonly textureIndex: number | null;
  readonly baseColorFactorAlpha: number;
  readonly alphaCutoff: number;
  readonly uvTransform: GltfTextureTransformGpuInputs;
}

export interface ViewerCsmPreparedMaskCasters {
  readonly vertices: Float32Array;
  readonly draws: readonly ViewerCsmMaskDraw[];
  readonly vertexCount: number;
  readonly byteLength: number;
}

export class ViewerCsmMaskCasterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerCsmMaskCasterError';
  }
}

type JsonObject = Record<string, unknown>;

interface PendingDraw {
  instance: StaticSceneGLB['scene']['meshInstances'][number];
  primitive: StaticPrimitive;
  material: StaticMaterial;
  materialIndex: number;
  textureIndex: number | null;
  uv: Float32Array;
  uvTransform: GltfTextureTransformGpuInputs;
  vertexCount: number;
}

function object(value: unknown, label: string): JsonObject {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new ViewerCsmMaskCasterError(label + ' must be an object');
  }
  return value as JsonObject;
}

function f32(value: number, label: string): number {
  const rounded = Math.fround(value);
  if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
    throw new ViewerCsmMaskCasterError(label + ' must fit in finite Float32');
  }
  return rounded;
}

function affineMatrix(value: ArrayLike<number>): Float32Array {
  if (value === null || value === undefined || value.length !== 16) {
    throw new ViewerCsmMaskCasterError('world matrix must contain 16 values');
  }
  const result = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) result[i] = f32(value[i]!, 'world matrix');
  if (result[3] !== 0 || result[7] !== 0 || result[11] !== 0 || result[15] !== 1) {
    throw new ViewerCsmMaskCasterError('projective world matrices are unsupported');
  }
  return result;
}

function alphaMode(primitive: StaticPrimitive, materials: readonly StaticMaterial[]): 'OPAQUE' | 'MASK' | 'BLEND' {
  if (primitive.materialIndex === undefined) return 'OPAQUE';
  const index = primitive.materialIndex;
  if (!Number.isSafeInteger(index) || index < 0 || index >= materials.length) {
    throw new ViewerCsmMaskCasterError('primitive materialIndex is outside the parsed material array');
  }
  const mode = materials[index]!.alphaMode;
  if (mode !== 'OPAQUE' && mode !== 'MASK' && mode !== 'BLEND') {
    throw new ViewerCsmMaskCasterError('primitive material alphaMode is unsupported');
  }
  return mode;
}

function vertexUv(
  document: GltfTextureTransformDocument,
  primitive: StaticPrimitive,
  material: StaticMaterial,
): { textureIndex: number | null; values: Float32Array; transform: GltfTextureTransformGpuInputs } {
  const info = material.textureInfos?.baseColor;
  const identity: GltfTextureTransformGpuInputs = Object.freeze({
    offset: Object.freeze([0, 0] as const),
    rotation: 0,
    scale: Object.freeze([1, 1] as const),
    texCoord: 0,
  });
  if (info === undefined) {
    throw new ViewerCsmMaskCasterError(
      'MASK materials require preserved TextureInfo records; parse with textureHandling external',
    );
  }
  if (info === null) {
    return { textureIndex: null, values: new Float32Array(primitive.positions.length / 3 * 2), transform: identity };
  }

  let binding;
  try {
    binding = prepareGltfTextureTransformBinding(document, info, primitive);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new ViewerCsmMaskCasterError('MASK baseColorTexture binding is invalid: ' + detail);
  }
  if (!binding) throw new ViewerCsmMaskCasterError('MASK baseColorTexture unexpectedly resolved as absent');
  if (binding.texCoord !== 0) {
    throw new ViewerCsmMaskCasterError('MASK shadow caster supports TEXCOORD_0 only');
  }
  return {
    textureIndex: binding.textureIndex,
    values: binding.uvValues,
    transform: binding.transform,
  };
}

function validateAndCount(primitive: StaticPrimitive): number {
  if (primitive.mode !== 4) throw new ViewerCsmMaskCasterError('MASK shadow casters must use TRIANGLES');
  if (!(primitive.positions instanceof Float32Array) || primitive.positions.length % 3 !== 0) {
    throw new ViewerCsmMaskCasterError('MASK POSITION must be tightly packed float32x3');
  }
  if (!(primitive.indices instanceof Uint32Array) || primitive.indices.length % 3 !== 0) {
    throw new ViewerCsmMaskCasterError('MASK indices must be a uint32 triangle list');
  }
  const vertexCount = primitive.positions.length / 3;
  for (let i = 0; i < primitive.positions.length; i += 1) {
    if (!Number.isFinite(primitive.positions[i]!)) {
      throw new ViewerCsmMaskCasterError('MASK POSITION contains a non-finite component');
    }
  }
  for (let i = 0; i < primitive.indices.length; i += 1) {
    if (primitive.indices[i]! >= vertexCount) {
      throw new ViewerCsmMaskCasterError('MASK index references a vertex outside POSITION');
    }
  }
  try {
    validateGltfColor0(primitive.attributes.COLOR_0, vertexCount,
      'mesh ' + primitive.meshIndex + ' / primitive ' + primitive.primitiveIndex);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new ViewerCsmMaskCasterError(detail);
  }
  return primitive.indices.length;
}

function transformPosition(
  positions: Float32Array,
  sourceOffset: number,
  matrix: Float32Array,
): readonly [number, number, number] {
  const x = positions[sourceOffset]!;
  const y = positions[sourceOffset + 1]!;
  const z = positions[sourceOffset + 2]!;
  const tx = f32(matrix[0]! * x + matrix[4]! * y + matrix[8]! * z + matrix[12]!, 'transformed caster position');
  const ty = f32(matrix[1]! * x + matrix[5]! * y + matrix[9]! * z + matrix[13]!, 'transformed caster position');
  const tz = f32(matrix[2]! * x + matrix[6]! * y + matrix[10]! * z + matrix[14]!, 'transformed caster position');
  return [tx, ty, tz];
}

/**
 * Prepare bounded world-space MASK triangles for an alpha-tested depth pass.
 * Texture transforms are retained as per-draw uniform inputs; UVs remain raw.
 * Required texture extensions, nonzero effective UV sets, missing accessors and
 * malformed factors fail closed. This adapter never treats MASK as OPAQUE.
 *
 * The caller binds the indexed baseColor texture with a sampler, or an opaque
 * white fallback for factor-only MASK materials, and uses the exported WGSL.
 */
export function prepareViewerCsmMaskCasters(
  scene: StaticSceneGLB,
  documentValue: GltfTextureTransformDocument,
): ViewerCsmPreparedMaskCasters {
  if (!scene || typeof scene !== 'object' || !Array.isArray(scene.primitives) ||
      !Array.isArray(scene.materials) || !scene.scene || !Array.isArray(scene.scene.meshInstances)) {
    throw new TypeError('MASK CSM preparation requires a parsed static scene');
  }
  const document = object(documentValue, 'glTF document') as GltfTextureTransformDocument;
  if (document.textures !== undefined && !Array.isArray(document.textures)) {
    throw new ViewerCsmMaskCasterError('glTF textures must be an array when present');
  }
  if (scene.scene.meshInstances.length > 65_536) {
    throw new ViewerCsmMaskCasterError('scene mesh-instance count exceeds the CSM limit');
  }
  const meshPrimitives = new Map<number, StaticPrimitive[]>();
  for (const primitive of scene.primitives) {
    if (!Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0) {
      throw new ViewerCsmMaskCasterError('primitive meshIndex must be a nonnegative safe integer');
    }
    const list = meshPrimitives.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    meshPrimitives.set(primitive.meshIndex, list);
  }

  const pending: PendingDraw[] = [];
  let totalVertices = 0;
  let visits = 0;
  for (const instance of scene.scene.meshInstances) {
    if (!Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
        !Number.isSafeInteger(instance.nodeIndex) || instance.nodeIndex < 0) {
      throw new ViewerCsmMaskCasterError('mesh instance indices must be nonnegative safe integers');
    }
    const matrix = affineMatrix(instance.node.worldMatrix);
    for (const primitive of meshPrimitives.get(instance.meshIndex) ?? []) {
      visits += 1;
      if (visits > 262_144) throw new ViewerCsmMaskCasterError('MASK primitive-instance visits exceed the CSM limit');
      const mode = alphaMode(primitive, scene.materials);
      if (mode !== 'MASK') continue;
      if (primitive.materialIndex === undefined) {
        throw new ViewerCsmMaskCasterError('MASK primitive must reference an explicit material');
      }
      const material = scene.materials[primitive.materialIndex]!;
      const indexCount = validateAndCount(primitive);
      const uv = vertexUv(document, primitive, material);
      const factorAlpha = f32(material.baseColorFactor[3]!, 'baseColorFactor alpha');
      const cutoff = f32(material.alphaCutoff, 'alphaCutoff');
      if (factorAlpha < 0 || factorAlpha > 1 || cutoff < 0) {
        throw new ViewerCsmMaskCasterError('MASK alpha factor/cutoff is outside the glTF domain');
      }
      for (let i = 0; i < indexCount; i += 1) {
        const sourceIndex = primitive.indices[i]!;
        const sourceOffset = sourceIndex * 3;
        // Validate transform result before the sole packed output allocation.
        transformPosition(primitive.positions, sourceOffset, matrix);
      }
      if (indexCount > VIEWER_CSM_MAX_PACKED_CASTER_VERTICES - totalVertices) {
        throw new ViewerCsmMaskCasterError('expanded MASK casters exceed the CSM vertex limit');
      }
      totalVertices += indexCount;
      if (totalVertices * VIEWER_CSM_MASK_VERTEX_STRIDE > VIEWER_CSM_MAX_PACKED_CASTER_BYTES) {
        throw new ViewerCsmMaskCasterError('expanded MASK caster vertex data exceeds the CSM byte limit');
      }
      pending.push({ instance, primitive, material, materialIndex: primitive.materialIndex, textureIndex: uv.textureIndex,
        uv: uv.values, uvTransform: uv.transform, vertexCount: indexCount });
    }
  }

  const vertices = new Float32Array(totalVertices * VIEWER_CSM_MASK_VERTEX_FLOATS);
  const draws: ViewerCsmMaskDraw[] = [];
  let destinationVertex = 0;
  for (const record of pending) {
    const matrix = affineMatrix(record.instance.node.worldMatrix);
    const color = record.primitive.attributes.COLOR_0;
    const firstVertex = destinationVertex;
    for (let i = 0; i < record.primitive.indices.length; i += 1) {
      const sourceVertex = record.primitive.indices[i]!;
      const position = transformPosition(record.primitive.positions, sourceVertex * 3, matrix);
      const uvOffset = sourceVertex * 2;
      const uvX = f32(record.uv[uvOffset]!, 'TEXCOORD_0');
      const uvY = f32(record.uv[uvOffset + 1]!, 'TEXCOORD_0');
      const colorOffset = sourceVertex * (color?.componentsPerElement ?? 0);
      const vertexAlpha = color?.componentsPerElement === 4 ? f32(color.values[colorOffset + 3]!, 'COLOR_0 alpha') : 1;
      const base = destinationVertex * VIEWER_CSM_MASK_VERTEX_FLOATS;
      vertices[base] = position[0];
      vertices[base + 1] = position[1];
      vertices[base + 2] = position[2];
      vertices[base + 3] = uvX;
      vertices[base + 4] = uvY;
      vertices[base + 5] = vertexAlpha;
      destinationVertex += 1;
    }
    draws.push(Object.freeze({
      firstVertex,
      vertexCount: record.vertexCount,
      meshIndex: record.primitive.meshIndex,
      primitiveIndex: record.primitive.primitiveIndex,
      nodeIndex: record.instance.nodeIndex,
      materialIndex: record.materialIndex,
      doubleSided: record.material.doubleSided,
      mirrored: determinant3x3(matrix) < 0,
      textureIndex: record.textureIndex,
      baseColorFactorAlpha: f32(record.material.baseColorFactor[3]!, 'baseColorFactor alpha'),
      alphaCutoff: f32(record.material.alphaCutoff, 'alphaCutoff'),
      uvTransform: record.uvTransform,
    }));
  }
  return Object.freeze({ vertices, draws: Object.freeze(draws), vertexCount: totalVertices, byteLength: vertices.byteLength });
}

/** CPU reference for factor × sampled alpha × COLOR_0 alpha against the inclusive glTF cutoff. */
export function viewerCsmMaskAlphaPass(
  baseColorFactorAlpha: number,
  sampledTextureAlpha: number,
  vertexColorAlpha: number,
  alphaCutoff: number,
): boolean {
  const values = [baseColorFactorAlpha, sampledTextureAlpha, vertexColorAlpha, alphaCutoff];
  if (!values.every((value) => Number.isFinite(value) && Number.isFinite(Math.fround(value))) ||
      values.slice(0, 3).some((value) => value < 0 || value > 1) || alphaCutoff < 0) {
    throw new ViewerCsmMaskCasterError('MASK alpha inputs are outside the supported finite-f32 domain');
  }
  const product = Math.fround(
    Math.fround(Math.fround(baseColorFactorAlpha) * Math.fround(sampledTextureAlpha)) *
    Math.fround(vertexColorAlpha),
  );
  return product >= Math.fround(alphaCutoff);
}

/** Pack the 64-byte uniform ABI consumed by viewerCsmMaskShader. */
export function packViewerCsmMaskMaterialUniforms(draw: ViewerCsmMaskDraw): Float32Array {
  if (!Number.isFinite(draw.baseColorFactorAlpha) || draw.baseColorFactorAlpha < 0 || draw.baseColorFactorAlpha > 1 ||
      !Number.isFinite(draw.alphaCutoff) || draw.alphaCutoff < 0) {
    throw new ViewerCsmMaskCasterError('MASK material alpha values are invalid');
  }
  let uv;
  try {
    uv = packViewerBaseColorUvTransform(draw.uvTransform);
  } catch (error) {
    const detail = error instanceof Error ? error.message : String(error);
    throw new ViewerCsmMaskCasterError('MASK UV transform is invalid: ' + detail);
  }
  const result = new Float32Array(16);
  result[0] = 1;
  result[1] = 1;
  result[2] = 1;
  result[3] = draw.baseColorFactorAlpha;
  result.set(uv, 4);
  result[12] = draw.alphaCutoff;
  return result;
}

/** Depth-only alpha-tested shader; group0 is light VP, group1 is material+texture+sampler. */
export const viewerCsmMaskShader = /* wgsl */ `
struct Light { viewProjection: mat4x4<f32> };
struct MaskMaterial {
  baseColorFactor: vec4<f32>,
  uvRow0: vec4<f32>,
  uvRow1: vec4<f32>,
  alpha: vec4<f32>,
}
@group(0) @binding(0) var<uniform> light: Light;
@group(1) @binding(0) var<uniform> material: MaskMaterial;
@group(1) @binding(1) var baseColorTexture: texture_2d<f32>;
@group(1) @binding(2) var baseColorSampler: sampler;
struct VertexOut {
  @builtin(position) clip: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) colorAlpha: f32,
}
@vertex fn vs(
  @location(0) worldPosition: vec3<f32>,
  @location(1) uv: vec2<f32>,
  @location(2) colorAlpha: f32,
) -> VertexOut {
  var out: VertexOut;
  out.clip = light.viewProjection * vec4<f32>(worldPosition, 1.0);
  out.uv = uv;
  out.colorAlpha = colorAlpha;
  return out;
}
@fragment fn fs(input: VertexOut) {
  let uvHomogeneous = vec3<f32>(input.uv, 1.0);
  let transformedUv = vec2<f32>(
    dot(material.uvRow0.xyz, uvHomogeneous),
    dot(material.uvRow1.xyz, uvHomogeneous),
  );
  let textureAlpha = textureSample(baseColorTexture, baseColorSampler, transformedUv).a;
  let alpha = material.baseColorFactor.a * textureAlpha * input.colorAlpha;
  if (alpha < material.alpha.x) { discard; }
}
`;

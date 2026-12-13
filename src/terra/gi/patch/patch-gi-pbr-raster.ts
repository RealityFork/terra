import { terraViewerShader } from '../../viewer/materials/viewer-shader.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticPrimitive, StaticAttribute, StaticMaterial } from '../../gltf/gltf-static-mesh.ts';
import { determinant3x3 } from '../../geometry/normal-transform.ts';
import { validateWorldGiBaseColorGeometry } from '../world/world-gi-base-color-geometry.ts';
import {
  VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
  VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
} from '../../viewer/viewer-patch-gi-scene-adapter.ts';

export const TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES = 128;
export const TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES = 32 * 1024;
export const TERRA_PATCH_GI_PBR_RASTER_SENTINEL = 0xffffffff;

export interface TerraPatchGiPbrRasterDraw {
  readonly meshInstanceIndex: number;
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly material: StaticMaterial | undefined;
  /** Mesh-local PBR attributes, expanded to one vertex per triangle corner (16 f32s per vertex). */
  readonly vertices: Float32Array;
  /** One flat GI sample index per expanded vertex; identical for each triangle's three corners. */
  readonly patchIndices: Uint32Array;
  /** Sequential triangle-list indices for the expanded vertex stream. */
  readonly indices: Uint32Array;
  readonly worldMatrix: Float32Array;
  readonly firstPatchIndex: number;
  readonly patchCount: number;
}

export interface TerraPatchGiPbrRasterScene {
  readonly draws: readonly TerraPatchGiPbrRasterDraw[];
  readonly patchCount: number;
  readonly expandedVertexCount: number;
  readonly packedGpuBytes: number;
}

export class TerraPatchGiPbrRasterError extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'TerraPatchGiPbrRasterError';
  }
}

/**
 * Variant of the existing Terra PBR shader with one additional flat triangle
 * id and a read-only storage binding for the GPU surface-interpolation output.
 * The indirect term is added in linear radiance after direct lighting; it is
 * not multiplied by material albedo a second time and never substitutes for
 * direct, emissive, or ambient/IBL terms.
 */
export function createTerraPatchGiPbrRasterShader(): string {
  let shader = terraViewerShader;
  const replacements: readonly [string, string][] = [
    [
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;',
      '@group(2) @binding(0) var<uniform> model: ModelUniforms;\n' +
        '@group(3) @binding(0) var<storage, read> terraPatchGiSurface: array<vec4<f32>>;',
    ],
    [
      '  @location(4) color: vec4<f32>,\n}\nstruct VertexOutput {',
      '  @location(4) color: vec4<f32>,\n' +
        '  @location(5) patchIndex: u32,\n}\nstruct VertexOutput {',
    ],
    [
      '  @location(5) color: vec4<f32>,\n}',
      '  @location(5) color: vec4<f32>,\n' +
        '  @location(6) @interpolate(flat) patchIndex: u32,\n}',
    ],
    [
      '  output.color = input.color;\n  output.uv = input.uv;',
      '  output.color = input.color;\n  output.patchIndex = input.patchIndex;\n  output.uv = input.uv;',
    ],
    [
      '  var linearRadiance = direct;',
      '  var linearRadiance = direct;\n' +
        '  if (material.alpha.x < 0.5 && input.patchIndex != 0xffffffffu) {\n' +
        '    linearRadiance += terraPatchGiSurface[input.patchIndex].rgb;\n' +
        '  }',
    ],
  ];
  for (const [marker, replacement] of replacements) {
    if (!shader.includes(marker)) {
      throw new TerraPatchGiPbrRasterError('PBR GI shader source no longer matches a required production seam');
    }
    shader = shader.replace(marker, replacement);
  }
  return shader;
}

/** Match the built-in static renderer's explicit clamped linear-to-sRGB SDR output. */
export function createTerraPatchGiPbrRasterSdrShader(): string {
  let shader = createTerraPatchGiPbrRasterShader();
  shader = shader.replace(
    'struct SceneUniforms {',
    `fn terraStaticLinearToSrgb(value: vec3<f32>) -> vec3<f32> {
  let c = clamp(value, vec3<f32>(0.0), vec3<f32>(1.0));
  let low = 12.92 * c;
  let high = 1.055 * pow(c, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
  return select(high, low, c <= vec3<f32>(0.0031308));
}
struct SceneUniforms {`,
  );
  shader = shader.replace(
    'return vec4<f32>(linearColor, outputAlpha);',
    'return vec4<f32>(terraStaticLinearToSrgb(linearColor), outputAlpha);',
  );
  if (!shader.includes('terraStaticLinearToSrgb(linearColor)')) {
    throw new TerraPatchGiPbrRasterError('PBR GI SDR output transform could not be installed');
  }
  return shader;
}

function materialFor(scene: StaticSceneGLB, primitive: StaticPrimitive, worldTextured = false): StaticMaterial | undefined {
  if (primitive.materialIndex === undefined) {
    if (worldTextured) throw new TerraPatchGiPbrRasterError('world textured geometry requires a material');
    return undefined;
  }
  const index = primitive.materialIndex;
  if (!Number.isSafeInteger(index) || index < 0 || index >= scene.materials.length) {
    throw new TerraPatchGiPbrRasterError('primitive references an invalid material');
  }
  const material = scene.materials[index]!;
  if (worldTextured) validateWorldGiBaseColorGeometry(material, primitive);
  if (!material || material.alphaMode !== 'OPAQUE') {
    throw new TerraPatchGiPbrRasterError('patch GI PBR raster supports OPAQUE materials only');
  }
  if (material.doubleSided) {
    throw new TerraPatchGiPbrRasterError('double-sided materials are unsupported by the patch GI raster subset');
  }
  if (!worldTextured && material.textureInfos && Object.values(material.textureInfos).some(info => info !== null)) {
    throw new TerraPatchGiPbrRasterError('textured materials are unsupported by this bounded patch GI raster path');
  }
  return material;
}

function getAttribute(
  primitive: StaticPrimitive,
  semantic: string,
  components: number,
  vertexCount: number,
): StaticAttribute | undefined {
  const attribute = primitive.attributes[semantic];
  if (!attribute) return undefined;
  if (attribute.componentsPerElement !== components || attribute.count !== vertexCount ||
      attribute.values.length !== vertexCount * components) {
    throw new TerraPatchGiPbrRasterError(semantic + ' must match the supported VEC' + components + ' vertex layout');
  }
  for (let index = 0; index < attribute.values.length; index += 1) {
    if (!Number.isFinite(attribute.values[index]!)) {
      throw new TerraPatchGiPbrRasterError(semantic + ' contains a non-finite value');
    }
  }
  return attribute;
}

function worldMatrixF32(matrix: ArrayLike<number>, instanceIndex: number): Float32Array {
  if (!matrix || matrix.length !== 16) {
    throw new TerraPatchGiPbrRasterError('mesh instance ' + instanceIndex + ' world matrix must have 16 values');
  }
  const result = new Float32Array(16);
  for (let index = 0; index < 16; index += 1) {
    const value = matrix[index];
    if (value === undefined || !Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new TerraPatchGiPbrRasterError('mesh instance ' + instanceIndex + ' world matrix is not finite Float32');
    }
    result[index] = Math.fround(value);
  }
  if (Math.abs(result[3]!) > 1e-6 || Math.abs(result[7]!) > 1e-6 ||
      Math.abs(result[11]!) > 1e-6 || Math.abs(result[15]! - 1) > 1e-6) {
    throw new TerraPatchGiPbrRasterError('mesh instance world matrix must be affine');
  }
  const determinant = determinant3x3(result);
  if (!Number.isFinite(determinant) || Math.abs(determinant) < 1e-10) {
    throw new TerraPatchGiPbrRasterError('mesh instance world matrix must be invertible for PBR normals');
  }
  return result;
}

/**
 * Build GPU-ready PBR triangle streams in exactly the selected-scene traversal
 * order used by prepareViewerPatchGiScene. Expanding only supported triangles
 * gives each primitive face one stable index into the coordinator's surface
 * output, including repeated mesh instances.
 *
 * Caps: 128 patches total, 4096 instances, 1024 source primitives, 384 indices
 * per primitive, and at most 32 KiB of expanded vertex/index data. Only
 * untextured, single-sided OPAQUE geometry is accepted. COLOR_0 is rejected
 * because the current GI scene adapter does not include vertex-color energy in
 * its outgoing diffuse patch reflectance. Caller owns resulting CPU arrays and
 * uploaded GPU buffers. Unsupported input throws before returning any draws.
 */
export function prepareTerraPatchGiPbrRasterScene(
  scene: StaticSceneGLB,
  expectedPatchCount: number,
): TerraPatchGiPbrRasterScene {
  return prepareTerraPatchGiPbrRasterSceneInternal(scene, expectedPatchCount, false);
}

/** World-only raster geometry; material textures remain owned by the caller. */
export function prepareTerraWorldGiTexturedRasterScene(scene: StaticSceneGLB, expectedPatchCount: number): TerraPatchGiPbrRasterScene {
  return prepareTerraPatchGiPbrRasterSceneInternal(scene, expectedPatchCount, true);
}

function prepareTerraPatchGiPbrRasterSceneInternal(
  scene: StaticSceneGLB,
  expectedPatchCount: number,
  worldTextured: boolean,
): TerraPatchGiPbrRasterScene {
  if (!scene || !scene.scene || !Array.isArray(scene.primitives) || !Array.isArray(scene.materials) ||
      !Array.isArray(scene.scene.meshInstances)) {
    throw new TerraPatchGiPbrRasterError('scene must be a parsed selected StaticSceneGLB');
  }
  if (!Number.isSafeInteger(expectedPatchCount) || expectedPatchCount < 1 ||
      expectedPatchCount > TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES) {
    throw new TerraPatchGiPbrRasterError('expectedPatchCount must be in [1, 128]');
  }
  if (scene.primitives.length > VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES ||
      scene.scene.meshInstances.length > VIEWER_PATCH_GI_MAX_MESH_INSTANCES) {
    throw new TerraPatchGiPbrRasterError('selected scene exceeds bounded primitive or instance traversal');
  }
  const byMesh = new Map<number, StaticPrimitive[]>();
  let sourcePositionValues = 0;
  for (const primitive of scene.primitives) {
    if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
        primitive.mode !== 4 || !(primitive.positions instanceof Float32Array) ||
        primitive.positions.length === 0 || primitive.positions.length % 3 !== 0 ||
        !(primitive.indices instanceof Uint32Array) || primitive.indices.length === 0 ||
        primitive.indices.length % 3 !== 0 || primitive.indices.length > 3 * TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES) {
      throw new TerraPatchGiPbrRasterError('source primitive is outside the bounded triangle-list geometry subset');
    }
    sourcePositionValues += primitive.positions.length;
    if (sourcePositionValues > TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES * 9) {
      throw new TerraPatchGiPbrRasterError('source POSITION storage exceeds the bounded PBR GI geometry input budget');
    }
    if (primitive.attributes.COLOR_0) {
      throw new TerraPatchGiPbrRasterError('COLOR_0 is unsupported by patch GI because its energy is absent from the GI adapter');
    }
    for (const value of primitive.positions) {
      if (!Number.isFinite(value) || Math.abs(value) > 1e4) {
        throw new TerraPatchGiPbrRasterError('primitive position is outside the finite supported world-space range');
      }
    }
    if (primitive.normals !== null &&
        (!(primitive.normals instanceof Float32Array) || primitive.normals.length !== primitive.positions.length ||
          !primitive.normals.every(Number.isFinite))) {
      throw new TerraPatchGiPbrRasterError('primitive normals must be finite Float32 XYZ values');
    }
    const vertexCount = primitive.positions.length / 3;
    const uv = getAttribute(primitive, 'TEXCOORD_0', 2, vertexCount);
    const tangent = getAttribute(primitive, 'TANGENT', 4, vertexCount);
    for (const index of primitive.indices) {
      if (index >= vertexCount) throw new TerraPatchGiPbrRasterError('primitive index references a missing vertex');
    }
    materialFor(scene, primitive, worldTextured);
    const list = byMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    byMesh.set(primitive.meshIndex, list);
    void uv;
    void tangent;
  }

  const draws: TerraPatchGiPbrRasterDraw[] = [];
  let patchCursor = 0;
  let expandedVertexCount = 0;
  let packedGpuBytes = 0;
  for (let instanceIndex = 0; instanceIndex < scene.scene.meshInstances.length; instanceIndex += 1) {
    const instance = scene.scene.meshInstances[instanceIndex]!;
    if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0) {
      throw new TerraPatchGiPbrRasterError('mesh instance ' + instanceIndex + ' is invalid');
    }
    const matrix = worldMatrixF32(instance.node.worldMatrix, instanceIndex);
    for (const primitive of byMesh.get(instance.meshIndex) ?? []) {
      const material = materialFor(scene, primitive, worldTextured);
      const triangleCount = primitive.indices.length / 3;
      if (patchCursor + triangleCount > expectedPatchCount ||
          patchCursor + triangleCount > TERRA_PATCH_GI_PBR_RASTER_MAX_PATCHES) {
        throw new TerraPatchGiPbrRasterError('triangle traversal exceeds the GI surface output patch count');
      }
      const vertexCount = primitive.positions.length / 3;
      const uv = getAttribute(primitive, 'TEXCOORD_0', 2, vertexCount);
      const tangent = getAttribute(primitive, 'TANGENT', 4, vertexCount);
      const vertices = new Float32Array(primitive.indices.length * 16);
      const patchIndices = new Uint32Array(primitive.indices.length);
      const indices = new Uint32Array(primitive.indices.length);
      for (let triangle = 0; triangle < triangleCount; triangle += 1) {
        const ia = primitive.indices[triangle * 3]!;
        const ib = primitive.indices[triangle * 3 + 1]!;
        const ic = primitive.indices[triangle * 3 + 2]!;
        const a = [primitive.positions[ia * 3]!, primitive.positions[ia * 3 + 1]!, primitive.positions[ia * 3 + 2]!];
        const b = [primitive.positions[ib * 3]!, primitive.positions[ib * 3 + 1]!, primitive.positions[ib * 3 + 2]!];
        const c = [primitive.positions[ic * 3]!, primitive.positions[ic * 3 + 1]!, primitive.positions[ic * 3 + 2]!];
        const ab = [b[0]! - a[0]!, b[1]! - a[1]!, b[2]! - a[2]!];
        const ac = [c[0]! - a[0]!, c[1]! - a[1]!, c[2]! - a[2]!];
        const face = [
          ab[1]! * ac[2]! - ab[2]! * ac[1]!,
          ab[2]! * ac[0]! - ab[0]! * ac[2]!,
          ab[0]! * ac[1]! - ab[1]! * ac[0]!,
        ];
        const length = Math.hypot(face[0]!, face[1]!, face[2]!);
        if (!(length > 1e-12) || !Number.isFinite(length)) {
          throw new TerraPatchGiPbrRasterError('primitive contains a degenerate triangle');
        }
        const flatNormal = face.map(component => Math.fround(component / length));
        for (let corner = 0; corner < 3; corner += 1) {
          const sourceVertex = primitive.indices[triangle * 3 + corner]!;
          const targetVertex = triangle * 3 + corner;
          const target = targetVertex * 16;
          const source = sourceVertex * 3;
          vertices[target] = primitive.positions[source]!;
          vertices[target + 1] = primitive.positions[source + 1]!;
          vertices[target + 2] = primitive.positions[source + 2]!;
          for (let axis = 0; axis < 3; axis += 1) {
            vertices[target + 3 + axis] = primitive.normals
              ? primitive.normals[source + axis]!
              : flatNormal[axis]!;
          }
          if (uv) {
            vertices[target + 6] = Math.fround(uv.values[sourceVertex * 2]!);
            vertices[target + 7] = Math.fround(uv.values[sourceVertex * 2 + 1]!);
          }
          if (tangent) {
            for (let component = 0; component < 4; component += 1) {
              vertices[target + 8 + component] = Math.fround(tangent.values[sourceVertex * 4 + component]!);
            }
          }
          vertices[target + 12] = 1;
          vertices[target + 13] = 1;
          vertices[target + 14] = 1;
          vertices[target + 15] = 1;
          patchIndices[targetVertex] = patchCursor + triangle;
          indices[targetVertex] = targetVertex;
        }
      }
      const firstPatchIndex = patchCursor;
      patchCursor += triangleCount;
      expandedVertexCount += primitive.indices.length;
      packedGpuBytes += vertices.byteLength + patchIndices.byteLength + indices.byteLength;
      if (packedGpuBytes > TERRA_PATCH_GI_PBR_RASTER_MAX_GPU_BYTES) {
        throw new TerraPatchGiPbrRasterError('expanded PBR geometry exceeds the 32 KiB GPU-data cap');
      }
      draws.push(Object.freeze({
        meshInstanceIndex: instanceIndex,
        meshIndex: instance.meshIndex,
        primitiveIndex: primitive.primitiveIndex,
        material,
        vertices,
        patchIndices,
        indices,
        worldMatrix: matrix,
        firstPatchIndex,
        patchCount: triangleCount,
      }));
    }
  }
  if (patchCursor !== expectedPatchCount) {
    throw new TerraPatchGiPbrRasterError(
      'PBR raster triangle map produced ' + patchCursor + ' patches but GI output contains ' + expectedPatchCount,
    );
  }
  return Object.freeze({
    draws: Object.freeze(draws),
    patchCount: patchCursor,
    expandedVertexCount,
    packedGpuBytes,
  });
}

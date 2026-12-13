import {
  TERRA_PATCH_GI_MAX_PATCHES,
  TERRA_PATCH_GI_MAX_TRIANGLES,
} from '../gi/patch/patch-diffuse-gi.ts';
import {
  prepareViewerPatchGiScene,
  VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
  VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
  type ViewerPatchGiSceneAdapterOptions,
  type ViewerPatchGiSceneAdapterResult,
} from './viewer-patch-gi-scene-adapter.ts';
import type { StaticMaterial, StaticPrimitive, StaticAttribute } from '../gltf/gltf-static-mesh.ts';
import type { StaticSceneGLB } from '../gltf/gltf-static-scene.ts';

export class ViewerPatchGiColor0Error extends Error {
  constructor(message: string, options?: ErrorOptions) {
    super(message, options);
    this.name = 'ViewerPatchGiColor0Error';
  }
}

export interface ViewerPatchGiColor0Plan {
  /** A bounded copy containing selected OPAQUE geometry with COLOR_0 baked per triangle into material factors. */
  readonly preparedScene: StaticSceneGLB;
  /** Existing patch solver output for preparedScene, preserving instance/primitive/triangle order. */
  readonly giScene: ViewerPatchGiSceneAdapterResult;
  /** Number of selected OPAQUE colored triangles across instances. */
  readonly color0TriangleCount: number;
  /** Selected MASK/BLEND primitive instances omitted under the existing adapter contract. */
  readonly skippedNonOpaquePrimitiveInstanceCount: number;
}

interface Color0Data {
  readonly values: Float64Array;
  readonly count: number;
  readonly components: 3 | 4;
}

function positiveLimit(value: number, max: number, label: string): number {
  if (!Number.isSafeInteger(value) || value < 1 || value > max) {
    throw new ViewerPatchGiColor0Error(label + ' must be an integer in [1, ' + max + ']');
  }
  return value;
}

function color0For(primitive: StaticPrimitive): Color0Data | undefined {
  const attributes = primitive.attributes;
  if (!attributes || typeof attributes !== 'object' || Array.isArray(attributes)) {
    throw new ViewerPatchGiColor0Error('primitive attributes must be a record');
  }
  if (!Object.prototype.hasOwnProperty.call(attributes, 'COLOR_0')) return undefined;
  const color = attributes.COLOR_0 as StaticAttribute | undefined;
  if (!color || !(color.values instanceof Float64Array) ||
      !Number.isSafeInteger(color.count) || color.count !== primitive.positions.length / 3 ||
      (color.componentsPerElement !== 3 && color.componentsPerElement !== 4) ||
      color.values.length !== color.count * color.componentsPerElement) {
    throw new ViewerPatchGiColor0Error('COLOR_0 must be tightly packed VEC3/VEC4 with one element per POSITION vertex');
  }
  const supportedFloat = color.componentType === 5126 && color.normalized === false;
  const supportedNormalizedInteger =
    (color.componentType === 5121 || color.componentType === 5123) && color.normalized === true;
  if (!supportedFloat && !supportedNormalizedInteger) {
    throw new ViewerPatchGiColor0Error('COLOR_0 supports FLOAT or normalized UNSIGNED_BYTE/UNSIGNED_SHORT only');
  }
  for (let index = 0; index < color.values.length; index += 1) {
    const value = color.values[index]!;
    if (!Number.isFinite(value) || value < 0 || value > 1) {
      throw new ViewerPatchGiColor0Error('COLOR_0 values must be finite linear values in [0, 1]');
    }
  }
  return {
    values: color.values,
    count: color.count,
    components: color.componentsPerElement,
  };
}

function averageVertexColor(color: Color0Data, a: number, b: number, c: number): [number, number, number, number] {
  for (const index of [a, b, c]) {
    if (!Number.isSafeInteger(index) || index < 0 || index >= color.count) {
      throw new ViewerPatchGiColor0Error('COLOR_0 triangle index references a missing vertex');
    }
  }
  const result: [number, number, number, number] = [0, 0, 0, 1];
  for (let channel = 0; channel < color.components; channel += 1) {
    const first = Math.fround(color.values[a * color.components + channel]!);
    const second = Math.fround(color.values[b * color.components + channel]!);
    const third = Math.fround(color.values[c * color.components + channel]!);
    const sum = Math.fround(Math.fround(first + second) + third);
    result[channel] = Math.fround(sum / 3);
  }
  return result;
}

function getOpaqueMaterial(scene: StaticSceneGLB, primitive: StaticPrimitive): StaticMaterial | undefined {
  if (primitive.materialIndex === undefined) return undefined;
  if (!Number.isSafeInteger(primitive.materialIndex) || primitive.materialIndex < 0 ||
      primitive.materialIndex >= scene.materials.length) {
    throw new ViewerPatchGiColor0Error('primitive references an invalid material index');
  }
  const material = scene.materials[primitive.materialIndex]!;
  if (!material || (material.alphaMode !== 'OPAQUE' && material.alphaMode !== 'MASK' && material.alphaMode !== 'BLEND')) {
    throw new ViewerPatchGiColor0Error('material alphaMode is unsupported');
  }
  return material;
}

function colorMaterial(
  original: StaticMaterial | undefined,
  averaged: readonly [number, number, number, number],
): StaticMaterial {
  const factor = original?.baseColorFactor ?? new Float32Array([1, 1, 1, 1]);
  if (!(factor instanceof Float32Array) || factor.length < 3) {
    throw new ViewerPatchGiColor0Error('material baseColorFactor must contain at least three values');
  }
  const alpha = factor.length >= 4 ? factor[3]! : 1;
  const baseColorFactor = new Float32Array([
    Math.fround(Math.fround(factor[0]!) * averaged[0]),
    Math.fround(Math.fround(factor[1]!) * averaged[1]),
    Math.fround(Math.fround(factor[2]!) * averaged[2]),
    Math.fround(Math.fround(alpha) * averaged[3]),
  ]);
  if (original) return { ...original, baseColorFactor };
  // glTF's default material is metallic. COLOR_0 is preserved but therefore
  // still has no diffuse contribution in this one-bounce approximation.
  return {
    baseColorFactor,
    metallicFactor: 1,
    roughnessFactor: 1,
    emissiveFactor: new Float32Array([0, 0, 0]),
    alphaMode: 'OPAQUE',
    alphaCutoff: 0.5,
    doubleSided: false,
  };
}

function withoutColor0(attributes: Record<string, StaticAttribute>): Record<string, StaticAttribute> {
  const result: Record<string, StaticAttribute> = {};
  for (const [semantic, value] of Object.entries(attributes)) {
    if (semantic !== 'COLOR_0') result[semantic] = value;
  }
  return result;
}

/**
 * Prepare the existing patch-GI subset with COLOR_0 support, without modifying
 * its core adapter or renderer. Each linear vertex color is averaged over its
 * source triangle (the exact area mean of linear interpolation), multiplied
 * once into baseColorFactor, then routed through the ordinary patch path.
 *
 * RGB/RGBA FLOAT and normalized unsigned byte/short are accepted with values in
 * [0,1]. OPAQUE alpha is validated but does not affect diffuse reflectance.
 * MASK/BLEND remain omitted by the existing adapter. Textures/UV sampling,
 * double-sided transport, specular transport, and renderer integration are not
 * provided by this planner.
 */
export function prepareViewerPatchGiSceneWithColor0(
  scene: StaticSceneGLB,
  options: ViewerPatchGiSceneAdapterOptions = {},
): ViewerPatchGiColor0Plan {
  if (!scene || typeof scene !== 'object' || !Array.isArray(scene.primitives) ||
      !Array.isArray(scene.materials) || !scene.scene || !Array.isArray(scene.scene.meshInstances)) {
    throw new ViewerPatchGiColor0Error('scene must be a parsed StaticSceneGLB with a selected scene');
  }
  if (!options || typeof options !== 'object') throw new ViewerPatchGiColor0Error('options must be an object');
  const sourceLimit = positiveLimit(
    options.maxSourcePrimitives ?? VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
    VIEWER_PATCH_GI_MAX_SOURCE_PRIMITIVES,
    'maxSourcePrimitives',
  );
  const instanceLimit = positiveLimit(
    options.maxMeshInstances ?? VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
    VIEWER_PATCH_GI_MAX_MESH_INSTANCES,
    'maxMeshInstances',
  );
  const patchLimit = positiveLimit(options.maxPatches ?? TERRA_PATCH_GI_MAX_PATCHES, TERRA_PATCH_GI_MAX_PATCHES, 'maxPatches');
  const blockerLimit = positiveLimit(
    options.maxBlockerTriangles ?? TERRA_PATCH_GI_MAX_TRIANGLES,
    TERRA_PATCH_GI_MAX_TRIANGLES,
    'maxBlockerTriangles',
  );
  if (scene.primitives.length > sourceLimit) {
    throw new ViewerPatchGiColor0Error('source primitive count exceeds maxSourcePrimitives');
  }
  if (scene.scene.meshInstances.length > instanceLimit) {
    throw new ViewerPatchGiColor0Error('selected scene mesh instances exceed maxMeshInstances');
  }

  const primitivesByMesh = new Map<number, StaticPrimitive[]>();
  for (const primitive of scene.primitives) {
    if (!primitive || !Number.isSafeInteger(primitive.meshIndex) || primitive.meshIndex < 0 ||
        !Number.isSafeInteger(primitive.primitiveIndex) || primitive.primitiveIndex < 0) {
      throw new ViewerPatchGiColor0Error('primitive mesh/primitive indices are invalid');
    }
    const list = primitivesByMesh.get(primitive.meshIndex) ?? [];
    list.push(primitive);
    primitivesByMesh.set(primitive.meshIndex, list);
  }

  const selectedMeshes = new Set<number>();
  let selectedOpaqueTriangleCount = 0;
  let skippedNonOpaquePrimitiveInstanceCount = 0;
  let color0TriangleCount = 0;
  for (let instanceIndex = 0; instanceIndex < scene.scene.meshInstances.length; instanceIndex += 1) {
    const instance = scene.scene.meshInstances[instanceIndex]!;
    if (!instance || !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0) {
      throw new ViewerPatchGiColor0Error('mesh instance ' + instanceIndex + ' is invalid');
    }
    selectedMeshes.add(instance.meshIndex);
    for (const primitive of primitivesByMesh.get(instance.meshIndex) ?? []) {
      if (primitive.mode !== 4 || !(primitive.positions instanceof Float32Array) ||
          !(primitive.indices instanceof Uint32Array) || primitive.positions.length % 3 !== 0 ||
          primitive.indices.length % 3 !== 0) {
        throw new ViewerPatchGiColor0Error('selected mesh instance contains unsupported triangle geometry');
      }
      const material = getOpaqueMaterial(scene, primitive);
      if (material && material.alphaMode !== 'OPAQUE') {
        skippedNonOpaquePrimitiveInstanceCount += 1;
        continue;
      }
      const color = color0For(primitive);
      const triangles = primitive.indices.length / 3;
      selectedOpaqueTriangleCount += triangles;
      if (color) color0TriangleCount += triangles;
      if (selectedOpaqueTriangleCount > Math.min(patchLimit, blockerLimit)) {
        throw new ViewerPatchGiColor0Error(
          'selected OPAQUE triangle count exceeds the patch/blocker cap; no partial GI scene was returned',
        );
      }
      if (material?.doubleSided) {
        throw new ViewerPatchGiColor0Error('double-sided OPAQUE materials are unsupported');
      }
      if (material?.textureInfos && Object.values(material.textureInfos).some(info => info !== null)) {
        throw new ViewerPatchGiColor0Error('textured materials are unsupported; UVs and texture colors are not sampled');
      }
    }
  }

  const materials = [...scene.materials];
  const preparedPrimitives: StaticPrimitive[] = [];
  for (const primitive of scene.primitives) {
    if (!selectedMeshes.has(primitive.meshIndex)) continue;
    const material = getOpaqueMaterial(scene, primitive);
    if (material && material.alphaMode !== 'OPAQUE') continue;
    const color = color0For(primitive);
    if (!color) {
      preparedPrimitives.push(primitive);
      continue;
    }
    const triangleCount = primitive.indices.length / 3;
    for (let triangle = 0; triangle < triangleCount; triangle += 1) {
      const indexOffset = triangle * 3;
      const indices = [
        primitive.indices[indexOffset]!,
        primitive.indices[indexOffset + 1]!,
        primitive.indices[indexOffset + 2]!,
      ] as const;
      const averaged = averageVertexColor(color, indices[0], indices[1], indices[2]);
      const materialIndex = materials.length;
      materials.push(colorMaterial(material, averaged));
      preparedPrimitives.push({
        ...primitive,
        indices: new Uint32Array(indices),
        attributes: withoutColor0(primitive.attributes),
        materialIndex,
      });
    }
  }

  if (preparedPrimitives.length > Math.min(patchLimit, blockerLimit)) {
    // The planner's generated primitive count is bounded by selected triangle
    // count; retain this explicit check before calling the downstream adapter.
    throw new ViewerPatchGiColor0Error('prepared primitive count exceeds the bounded triangle cap');
  }
  const preparedScene: StaticSceneGLB = {
    scene: scene.scene,
    primitives: preparedPrimitives,
    materials,
  };
  const giScene = prepareViewerPatchGiScene(preparedScene, {
    ...options,
    maxSourcePrimitives: Math.max(1, preparedPrimitives.length),
    maxMeshInstances: Math.max(1, scene.scene.meshInstances.length),
  });
  return Object.freeze({
    preparedScene,
    giScene: Object.freeze({
      ...giScene,
      skippedNonOpaquePrimitiveInstanceCount,
    }),
    color0TriangleCount,
    skippedNonOpaquePrimitiveInstanceCount,
  });
}

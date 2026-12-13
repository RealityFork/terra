import type { GltfClusterSceneInput } from '../../gltf/gltf-cluster-scene.ts';
import { adaptAttributeAwareLodSet } from '../../geometry/attribute-aware-instance-lod.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../../gltf/gltf-attribute-aware-lod-adapter.ts';
import type { AttributeAwareMeshInput } from '../../geometry/mesh-simplify-attributes.ts';
import type { PreparedAttributeAwareLodSet } from '../../geometry/attribute-aware-lod-preparation.ts';
import type { SelectedPositionLod } from '../../geometry/mesh-lod-preparation.ts';
import type { StaticAttribute, StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import {
  TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT,
  type ViewerPbrUv1Material,
} from '../materials/viewer-pbr-texture-uv1.ts';

export const VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS = Object.freeze({
  maxInstances: 2_048,
  maxSourcePrimitives: 512,
  maxMeshVariants: 256,
  maxVariantTriangles: 1_000_000,
  maxVariantAttributeBytes: 64 * 1024 * 1024,
});

export class ViewerHiZAttributeAwareLodError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'ViewerHiZAttributeAwareLodError';
  }
}

export interface ViewerHiZAttributeAwareLodInstanceSelection {
  readonly nodeIndex: number;
  /** Index into GltfClusterSceneInput.primitives, stable for this preparation. */
  readonly sourcePrimitiveArrayIndex: number;
  /** Must be the selected result produced from lodSets[sourcePrimitiveArrayIndex]. */
  readonly selected: SelectedPositionLod;
}

export interface ViewerHiZAttributeAwareLodVariant {
  readonly sourcePrimitiveArrayIndex: number;
  readonly sourceMeshIndex: number;
  readonly virtualMeshIndex: number;
  readonly levelIndex: number;
  readonly level: PreparedAttributeAwareLodSet['levels'][number];
  /** Mesh primitive with level positions/indices and the original material assignment. */
  readonly primitive: StaticPrimitive;
  /** Separate location-5 UV1 stream for the explicitly composed UV1 shader, when present. */
  readonly texcoord1Stream?: Float32Array;
}

export interface ViewerHiZAttributeAwareLodScene {
  /** Input for the existing prepareGltfClusterScene and Hi-Z GLB cluster adapter. */
  readonly clusterSceneInput: GltfClusterSceneInput;
  /** One entry per unique virtual mesh primitive; share its matching LOD vertex buffer. */
  readonly variants: readonly ViewerHiZAttributeAwareLodVariant[];
  /** Maps each original scene node to the virtual mesh variant selected for that instance. */
  readonly instanceMeshVariants: readonly {
    readonly nodeIndex: number;
    readonly sourceMeshIndex: number;
    readonly virtualMeshIndex: number;
  }[];
  /** UV selectors consumed by the composed shader when UV1 material bindings are present. */
  readonly uv1MaterialBindings?: ReadonlyMap<number, ViewerPbrUv1Material>;
}

export interface ViewerHiZAttributeAwareLodOptions {
  readonly maxInstances?: number;
  readonly maxSourcePrimitives?: number;
  readonly maxMeshVariants?: number;
  readonly maxVariantTriangles?: number;
  /** Counts Float64 decoded attribute arrays copied into unique virtual primitive records. */
  readonly maxVariantAttributeBytes?: number;
  /** Must be the actual output of withTerraViewerPbrTextureUv1 for this draw shader. */
  readonly uv1AwareShaderSource?: string;
  /** Must be the matching location-5 float32x2 stream layout from viewer-pbr-texture-uv1.ts. */
  readonly uv1VertexBufferLayout?: GPUVertexBufferLayout;
  /** Prepared MR/emissive UV selectors, cross-checked against imported effective texCoord. */
  readonly uv1MaterialBindings?: ReadonlyMap<number, ViewerPbrUv1Material>;
}

interface PreparedPrimitiveLevels {
  readonly primitive: StaticPrimitive;
  readonly sourcePrimitiveArrayIndex: number;
  readonly levels: PreparedAttributeAwareLodSet['levels'];
  readonly adaptedLevels: ReturnType<typeof adaptAttributeAwareLodSet>['levels'];
}

function fail(message: string): never {
  throw new ViewerHiZAttributeAwareLodError(message);
}

function validatePositiveCap(value: number, label: string): number {
  if (!Number.isSafeInteger(value) || value <= 0) fail(label + ' must be a positive safe integer');
  return value;
}

function sourceLevelMatchesPrimitive(
  primitive: StaticPrimitive,
  source: PreparedAttributeAwareLodSet['levels'][number],
  adapted: AttributeAwareMeshInput,
): boolean {
  if (source.positions !== primitive.positions || source.indices !== primitive.indices ||
      adapted.positions !== primitive.positions || adapted.indices !== primitive.indices ||
      source.triangleCount !== primitive.indices.length / 3) return false;
  const preparedAttributes = source.attributes;
  const sourceAttributes = adapted.attributes;
  const preparedNames = Object.keys(preparedAttributes).sort();
  const sourceNames = Object.keys(sourceAttributes).sort();
  if (preparedNames.length !== sourceNames.length ||
      preparedNames.some((name, index) => name !== sourceNames[index])) return false;
  for (const name of preparedNames) {
    const expected = preparedAttributes[name as keyof typeof preparedAttributes];
    const actual = sourceAttributes[name as keyof typeof sourceAttributes];
    if (!(expected instanceof Float32Array) || !(actual instanceof Float32Array) ||
        expected.length !== actual.length) return false;
    for (let i = 0; i < expected.length; i += 1) {
      if (expected[i] !== actual[i]) return false;
    }
  }
  return true;
}

function validateUv1ShaderSource(
  source: string | undefined,
  layout: GPUVertexBufferLayout | undefined,
): boolean {
  if (source === undefined && layout === undefined) return false;
  const expected = TERRA_VIEWER_PBR_UV1_VERTEX_BUFFER_LAYOUT;
  const attributes = layout?.attributes?.[Symbol.iterator]();
  const firstAttribute = attributes?.next();
  const secondAttribute = attributes?.next();
  if (!layout || layout.arrayStride !== expected.arrayStride || layout.stepMode !== expected.stepMode ||
      !firstAttribute || firstAttribute.done || secondAttribute?.done !== true ||
      firstAttribute.value.shaderLocation !== 5 || firstAttribute.value.offset !== 0 ||
      firstAttribute.value.format !== 'float32x2') {
    fail('TEXCOORD_1 requires the matching location-5 float32x2 vertex-buffer layout');
  }
  if (typeof source !== 'string' ||
      !source.includes('@location(5) uv1: vec2<f32>') ||
      !source.includes('@location(6) uv1: vec2<f32>') ||
      !source.includes('output.uv1 = input.uv1;') ||
      !source.includes('select(input.uv, input.uv1, material.metallicRoughnessUvRow0.w > 0.5)') ||
      !source.includes('select(input.uv, input.uv1, material.emissiveUvRow0.w > 0.5)')) {
    fail('TEXCOORD_1 requires the output of withTerraViewerPbrTextureUv1 and its matching location-5 vertex layout');
  }
  return true;
}

function validateOpaqueMaterialForPrimitive(
  input: GltfClusterSceneInput,
  primitive: StaticPrimitive,
  options: ViewerHiZAttributeAwareLodOptions,
  uv1ShaderReady: boolean,
): void {
  if (primitive.attributes.TEXCOORD_1 && !uv1ShaderReady) {
    fail('primitive TEXCOORD_1 requires a UV1-aware shader and matching separate vertex stream');
  }
  if (primitive.materialIndex === undefined) return;
  const materialIndex = primitive.materialIndex;
  const material = input.materials[materialIndex];
  if (!material) fail('primitive materialIndex is outside the imported material array');
  if (material.alphaMode !== 'OPAQUE') fail('Hi-Z attribute-aware LOD only supports OPAQUE materials');
  const textureInfos = material.textureInfos;
  if (textureInfos === undefined) return;
  if (textureInfos === null || typeof textureInfos !== 'object') fail('material textureInfos is malformed');
  if (textureInfos.normal !== null) fail('Hi-Z attribute-aware LOD does not support normal maps');
  const bindings = options.uv1MaterialBindings?.get(materialIndex);
  for (const [slot, info] of Object.entries(textureInfos)) {
    if (info === null) continue;
    if (info === undefined || typeof info !== 'object' || Array.isArray(info)) {
      fail('material textureInfo ' + slot + ' is malformed');
    }
    const textureInfo = info as Readonly<Record<string, unknown>>;
    const texCoord = textureInfo.texCoord;
    if (texCoord !== undefined && (!Number.isSafeInteger(texCoord) || (texCoord as number) < 0)) {
      fail('material textureInfo ' + slot + ' has an invalid texCoord');
    }
    const extensions = textureInfo.extensions;
    if (extensions !== undefined && (extensions === null || typeof extensions !== 'object' || Array.isArray(extensions))) {
      fail('material textureInfo ' + slot + ' extensions are malformed');
    }
    const textureTransform = extensions === undefined
      ? undefined
      : (extensions as Readonly<Record<string, unknown>>).KHR_texture_transform;
    if (textureTransform !== undefined &&
        (textureTransform === null || typeof textureTransform !== 'object' || Array.isArray(textureTransform))) {
      fail('material textureInfo ' + slot + ' KHR_texture_transform is malformed');
    }
    const transformTexCoord = textureTransform === undefined
      ? undefined
      : (textureTransform as Readonly<Record<string, unknown>>).texCoord;
    if (transformTexCoord !== undefined &&
        (!Number.isSafeInteger(transformTexCoord) || (transformTexCoord as number) < 0)) {
      fail('material textureInfo ' + slot + ' KHR_texture_transform.texCoord is invalid');
    }
    const effectiveTexCoord = transformTexCoord ?? texCoord ?? 0;
    if (effectiveTexCoord === 1) {
      if (slot !== 'metallicRoughness' && slot !== 'emissive') {
        fail('UV1-aware Hi-Z shader supports TEXCOORD_1 only for metallicRoughness/emissive material slots');
      }
      if (!uv1ShaderReady) {
        fail('effective TEXCOORD_1 material binding requires a UV1-aware shader and separate stream');
      }
      if (!primitive.attributes.TEXCOORD_1) {
        fail('effective TEXCOORD_1 material binding requires a matching TEXCOORD_1 accessor');
      }
      const binding = slot === 'metallicRoughness'
        ? bindings?.metallicRoughness
        : bindings?.emissive;
      if (!binding || binding.texCoord !== 1 || binding.transform.texCoord !== 1) {
        fail('prepared UV1 material binding does not match effective TEXCOORD_1 for material ' + materialIndex + ' slot ' + slot);
      }
    } else if (effectiveTexCoord === 0) {
      if (!primitive.attributes.TEXCOORD_0) {
        fail('textured Hi-Z attribute-aware LOD primitive must have TEXCOORD_0');
      }
      const binding = bindings?.[slot as 'metallicRoughness' | 'emissive'];
      if ((slot === 'metallicRoughness' || slot === 'emissive') &&
          binding && (binding.texCoord !== 0 || binding.transform.texCoord !== 0)) {
        fail('prepared UV material binding does not match effective TEXCOORD_0 for material ' + materialIndex + ' slot ' + slot);
      }
    } else {
      fail('Hi-Z attribute-aware LOD only supports effective TEXCOORD_0 or TEXCOORD_1 material bindings');
    }
  }
}

function makeStaticAttribute(values: Float32Array, componentsPerElement: number): StaticAttribute {
  return {
    values: Float64Array.from(values),
    count: values.length / componentsPerElement,
    componentsPerElement,
    componentType: 5126,
    normalized: false,
  };
}

function clonePrimitiveForLevel(
  source: StaticPrimitive,
  virtualMeshIndex: number,
  level: PreparedAttributeAwareLodSet['levels'][number],
): StaticPrimitive {
  const vertexCount = level.positions.length / 3;
  const attributes: Record<string, StaticAttribute> = {
    POSITION: makeStaticAttribute(level.positions, 3),
  };
  const componentCounts: Readonly<Record<string, number>> = {
    NORMAL: 3,
    TEXCOORD_0: 2,
    TEXCOORD_1: 2,
    COLOR_0: source.attributes.COLOR_0?.componentsPerElement ?? 0,
    TANGENT: 4,
  };
  for (const semantic of ['NORMAL', 'TEXCOORD_0', 'TEXCOORD_1', 'COLOR_0', 'TANGENT'] as const) {
    const values = level.attributes[semantic];
    if (values === undefined) continue;
    const components = componentCounts[semantic];
    if (components === 0 || values.length !== vertexCount * components) {
      fail('prepared ' + semantic + ' does not match the selected LOD vertex count');
    }
    attributes[semantic] = makeStaticAttribute(values, components);
  }
  const normals = level.attributes.NORMAL;
  if (!(normals instanceof Float32Array) || normals.length !== vertexCount * 3) {
    fail('selected LOD must carry per-vertex NORMAL data');
  }
  return Object.freeze({
    ...source,
    meshIndex: virtualMeshIndex,
    positions: level.positions,
    normals,
    indices: level.indices,
    attributes,
  });
}

type ViewerHiZLodCapKey =
  | 'maxInstances'
  | 'maxSourcePrimitives'
  | 'maxMeshVariants'
  | 'maxVariantTriangles'
  | 'maxVariantAttributeBytes';

function optionCap(
  options: ViewerHiZAttributeAwareLodOptions,
  key: ViewerHiZLodCapKey,
  defaultValue: number,
): number {
  return validatePositiveCap(options[key] ?? defaultValue, key);
}

/**
 * Build bounded mesh variants for existing GLB cluster preparation from the
 * actual per-instance screen-space LOD results. Each distinct selected LOD
 * signature gets a virtual mesh index, so instances sharing source geometry may
 * safely choose different levels without reusing source-topology indirect ranges.
 *
 * The caller must prepare fresh GLB cluster data and packed cluster index buffers
 * from clusterSceneInput. Depth and color draws must use the same returned variant
 * geometry for the frame. This helper does not create GPU resources or submit
 * commands. Limits account for the copied decoded Float64 attribute records.
 *
 * Rejects animated/skinned/morphed or malformed inputs via prepared-set
 * validation; the caller must keep the ordinary direct LOD path as fallback.
 */
export function prepareViewerHiZAttributeAwareLodScene(
  input: GltfClusterSceneInput,
  lodSets: readonly PreparedAttributeAwareLodSet[],
  selections: readonly ViewerHiZAttributeAwareLodInstanceSelection[],
  options: ViewerHiZAttributeAwareLodOptions = {},
): ViewerHiZAttributeAwareLodScene {
  if (!input || typeof input !== 'object' || !input.scene || !Array.isArray(input.scene.meshInstances) ||
      !Array.isArray(input.primitives) || !Array.isArray(input.materials)) {
    fail('input must be a parsed static GLB cluster scene');
  }
  if (!Array.isArray(lodSets) || lodSets.length !== input.primitives.length) {
    fail('lodSets must align one-to-one with source primitive array order');
  }
  if (!Array.isArray(selections)) fail('selections must be an array');
  if (!options || typeof options !== 'object') fail('options must be an object');

  const maxInstances = optionCap(options, 'maxInstances', VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS.maxInstances);
  const maxSourcePrimitives = optionCap(options, 'maxSourcePrimitives', VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS.maxSourcePrimitives);
  const maxMeshVariants = optionCap(options, 'maxMeshVariants', VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS.maxMeshVariants);
  const maxVariantTriangles = optionCap(options, 'maxVariantTriangles', VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS.maxVariantTriangles);
  const maxVariantAttributeBytes = optionCap(options, 'maxVariantAttributeBytes', VIEWER_HIZ_ATTRIBUTE_AWARE_LOD_LIMITS.maxVariantAttributeBytes);
  const uv1ShaderReady = validateUv1ShaderSource(options.uv1AwareShaderSource, options.uv1VertexBufferLayout);
  if (options.uv1MaterialBindings !== undefined && !(options.uv1MaterialBindings instanceof Map)) {
    fail('uv1MaterialBindings must be a prepared Map from the UV1 PBR helper');
  }

  const instances = input.scene.meshInstances;
  if (instances.length === 0 || instances.length > maxInstances) fail('scene instance count exceeds the configured limit');
  if (input.primitives.length === 0 || input.primitives.length > maxSourcePrimitives) fail('source primitive count exceeds the configured limit');

  const referencedMeshIndices = new Set<number>();
  for (const instance of instances) {
    if (!instance || !Number.isSafeInteger(instance.nodeIndex) || instance.nodeIndex < 0 ||
        !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
        !input.scene.nodes.includes(instance.node) || input.scene.getNode(instance.nodeIndex) !== instance.node) {
      fail('scene contains an invalid mesh instance');
    }
    referencedMeshIndices.add(instance.meshIndex);
  }

  const primitiveLevels: PreparedPrimitiveLevels[] = [];
  input.primitives.forEach((primitive, sourcePrimitiveArrayIndex) => {
    // Unreferenced meshes cannot contribute commands to the selected scene.
    // They may contain unsupported materials or deformation, so leave them out
    // before validating or adapting their geometry.
    if (!primitive || !referencedMeshIndices.has(primitive.meshIndex)) return;
    const prepared = lodSets[sourcePrimitiveArrayIndex];
    if (!prepared) fail('source primitive or corresponding prepared LOD set is missing');
    validateOpaqueMaterialForPrimitive(input, primitive, options, uv1ShaderReady);
    let adaptedLevels: ReturnType<typeof adaptAttributeAwareLodSet>['levels'];
    try {
      adaptedLevels = adaptAttributeAwareLodSet(prepared).levels;
    } catch (error) {
      fail('source primitive ' + sourcePrimitiveArrayIndex + ' has an invalid LOD set: ' +
        (error instanceof Error ? error.message : String(error)));
    }
    const source = prepared.levels[0]!;
    let adaptedSource: AttributeAwareMeshInput;
    try {
      adaptedSource = adaptStaticPrimitiveForAttributeAwareLod(primitive);
    } catch (error) {
      fail('source primitive ' + sourcePrimitiveArrayIndex + ' is not supported by the attribute-aware LOD path: ' +
        (error instanceof Error ? error.message : String(error)));
    }
    if (!sourceLevelMatchesPrimitive(primitive, source, adaptedSource)) {
      fail('LOD source level does not match source primitive ' + sourcePrimitiveArrayIndex);
    }
    primitiveLevels.push({ primitive, sourcePrimitiveArrayIndex, levels: prepared.levels, adaptedLevels });
  });

  const selectionsByKey = new Map<string, ViewerHiZAttributeAwareLodInstanceSelection>();
  for (const selection of selections) {
    if (!selection || !Number.isSafeInteger(selection.nodeIndex) || selection.nodeIndex < 0 ||
        !Number.isSafeInteger(selection.sourcePrimitiveArrayIndex) || selection.sourcePrimitiveArrayIndex < 0 ||
        !selection.selected || typeof selection.selected !== 'object') {
      fail('selection entries must identify a node, source primitive, and selected LOD');
    }
    const key = selection.nodeIndex + ':' + selection.sourcePrimitiveArrayIndex;
    if (selectionsByKey.has(key)) fail('duplicate LOD selection for ' + key);
    selectionsByKey.set(key, selection);
  }

  const primitivesByMesh = new Map<number, PreparedPrimitiveLevels[]>();
  for (const entry of primitiveLevels) {
    if (!Number.isSafeInteger(entry.primitive.meshIndex) || entry.primitive.meshIndex < 0 ||
        !Number.isSafeInteger(entry.primitive.primitiveIndex) || entry.primitive.primitiveIndex < 0) {
      fail('source primitive mesh/primitive indices must be nonnegative safe integers');
    }
    let list = primitivesByMesh.get(entry.primitive.meshIndex);
    if (!list) {
      list = [];
      primitivesByMesh.set(entry.primitive.meshIndex, list);
    }
    list.push(entry);
  }

  const instanceSelections: {
    readonly nodeIndex: number;
    readonly sourceMeshIndex: number;
    readonly signature: string;
    readonly entries: readonly { readonly source: PreparedPrimitiveLevels; readonly levelIndex: number }[];
  }[] = [];
  const expectedSelectionKeys = new Set<string>();
  for (const instance of instances) {
    if (!instance || !Number.isSafeInteger(instance.nodeIndex) || instance.nodeIndex < 0 ||
        !Number.isSafeInteger(instance.meshIndex) || instance.meshIndex < 0 ||
        !input.scene.nodes.includes(instance.node) || input.scene.getNode(instance.nodeIndex) !== instance.node) {
      fail('scene contains an invalid mesh instance');
    }
    const meshPrimitives = primitivesByMesh.get(instance.meshIndex);
    if (!meshPrimitives || meshPrimitives.length === 0) fail('scene instance references a mesh without prepared primitives');
    const entries = meshPrimitives.map((source) => {
      const key = instance.nodeIndex + ':' + source.sourcePrimitiveArrayIndex;
      expectedSelectionKeys.add(key);
      const selected = selectionsByKey.get(key);
      if (!selected) fail('missing LOD selection for node/primitive ' + key);
      const { selection, level } = selected.selected;
      const levelIndex = selection.levelIndex;
      const sourceLevel = source.levels[levelIndex];
      const adaptedLevel = source.adaptedLevels[levelIndex];
      if (!Number.isSafeInteger(levelIndex) || levelIndex < 0 || !sourceLevel || !adaptedLevel ||
          level.positions !== sourceLevel.positions || level.indices !== sourceLevel.indices ||
          level.triangleCount !== sourceLevel.triangleCount || level.errorBound !== sourceLevel.objectSpaceErrorBound ||
          selection.triangleCount !== sourceLevel.triangleCount ||
          selection.errorSpace !== 'object' || selection.suppliedErrorBound !== sourceLevel.objectSpaceErrorBound) {
        fail('selected screen-space LOD does not match its source primitive set at ' + key);
      }
      return { source, levelIndex };
    });
    const signature = instance.meshIndex + '|' + entries
      .map((entry) => entry.source.sourcePrimitiveArrayIndex + ':' + entry.levelIndex)
      .join(',');
    instanceSelections.push({
      nodeIndex: instance.nodeIndex,
      sourceMeshIndex: instance.meshIndex,
      signature,
      entries,
    });
  }
  if (selectionsByKey.size !== expectedSelectionKeys.size ||
      [...selectionsByKey.keys()].some((key) => !expectedSelectionKeys.has(key))) {
    fail('selections contain entries for nodes/primitives outside the parsed scene');
  }

  const signatures = new Map<string, { virtualMeshIndex: number; entries: typeof instanceSelections[number]['entries'] }>();
  let maxSourceMeshIndex = -1;
  for (const meshIndex of primitivesByMesh.keys()) maxSourceMeshIndex = Math.max(maxSourceMeshIndex, meshIndex);
  let nextVirtualMeshIndex = maxSourceMeshIndex + 1;
  let totalTriangles = 0;
  let totalAttributeBytes = 0;
  for (const instance of instanceSelections) {
    if (!signatures.has(instance.signature)) {
      if (signatures.size >= maxMeshVariants) fail('distinct per-instance LOD variants exceed maxMeshVariants');
      if (!Number.isSafeInteger(nextVirtualMeshIndex)) fail('virtual mesh index exceeds safe integer range');
      const virtualMeshIndex = nextVirtualMeshIndex++;
      const entries = instance.entries;
      for (const entry of entries) {
        const level = entry.source.levels[entry.levelIndex]!;
        const triangleCount = level.triangleCount;
        if (triangleCount > maxVariantTriangles - totalTriangles) {
          fail('variant triangle total exceeds maxVariantTriangles');
        }
        totalTriangles += triangleCount;
        let attributeComponents = 3;
        for (const [semantic, values] of Object.entries(level.attributes)) {
          if (!(values instanceof Float32Array)) fail('selected LOD contains malformed ' + semantic);
          attributeComponents += values.length / (level.positions.length / 3);
        }
        const bytes = (level.positions.length / 3) * attributeComponents * Float64Array.BYTES_PER_ELEMENT;
        if (!Number.isSafeInteger(bytes) || bytes > maxVariantAttributeBytes - totalAttributeBytes) {
          fail('variant attribute bytes exceed maxVariantAttributeBytes');
        }
        totalAttributeBytes += bytes;
      }
      signatures.set(instance.signature, { virtualMeshIndex, entries });
    }
  }

  const variants: ViewerHiZAttributeAwareLodVariant[] = [];
  const variantPrimitives: StaticPrimitive[] = [];
  for (const variant of signatures.values()) {
    for (const entry of variant.entries) {
      const level = entry.source.levels[entry.levelIndex]!;
      const primitive = clonePrimitiveForLevel(entry.source.primitive, variant.virtualMeshIndex, level);
      variantPrimitives.push(primitive);
      variants.push(Object.freeze({
        sourcePrimitiveArrayIndex: entry.source.sourcePrimitiveArrayIndex,
        sourceMeshIndex: entry.source.primitive.meshIndex,
        virtualMeshIndex: variant.virtualMeshIndex,
        levelIndex: entry.levelIndex,
        level,
        primitive,
        ...(level.attributes.TEXCOORD_1 === undefined
          ? {}
          : { texcoord1Stream: level.attributes.TEXCOORD_1 }),
      }));
    }
  }

  const variantInstances = instanceSelections.map((instance) => Object.freeze({
    nodeIndex: instance.nodeIndex,
    sourceMeshIndex: instance.sourceMeshIndex,
    virtualMeshIndex: signatures.get(instance.signature)!.virtualMeshIndex,
  }));
  const scene = Object.freeze({
    sceneIndex: input.scene.sceneIndex,
    roots: input.scene.roots,
    nodes: input.scene.nodes,
    meshInstances: Object.freeze(instances.map((instance, index) => Object.freeze({
      node: instance.node,
      nodeIndex: instance.nodeIndex,
      meshIndex: variantInstances[index]!.virtualMeshIndex,
    }))),
    getNode: (nodeIndex: number) => input.scene.getNode(nodeIndex),
  });

  return Object.freeze({
    clusterSceneInput: Object.freeze({
      scene,
      primitives: Object.freeze(variantPrimitives),
      materials: input.materials,
    }),
    variants: Object.freeze(variants),
    instanceMeshVariants: Object.freeze(variantInstances),
    ...(options.uv1MaterialBindings === undefined
      ? {}
      : { uv1MaterialBindings: options.uv1MaterialBindings }),
  });
}

import { parseGLB } from '../glb.ts';
import { AccessorError, readAccessor, type AccessorData } from '../gltf-accessor.ts';
import { resolveGltfMaterialDescriptors, type GltfMaterialDescriptor } from '../materials/gltf-materials.ts';
import { resolveGltfTextureImages, type GltfImageOptions, type GltfImageResolution } from '../gltf-images.ts';
import { prepareSceneAnimations } from './gltf-animated-scene.ts';
import { prepareGltfAnimation, type GltfAnimationClip } from './gltf-animation.ts';
import { computeSkinJointMatrices, readGltfSkins, type GltfSkin, type ImportedGltfSkins } from './gltf-skinning.ts';
import { skinVertexAttributesCpu, type CpuSkinnedVertexData, type GltfSkinAttributeAccessors } from './gltf-cpu-skinning.ts';
import { importGltfScene, type ImportedGltfScene } from '../gltf-scene.ts';
import { validateGltfAssetVersion } from '../gltf-asset-version.ts';
import { gltfVertexAttributeLayoutError } from '../gltf-vertex-layout.ts';

export class GltfSkinnedSceneError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfSkinnedSceneError';
  }
}

export interface GltfSkinnedSceneOptions {
  /** Selected scene index. Defaults to the glTF default or sole scene. */
  readonly sceneIndex?: number;
  /**
   * Cap for decoded Float64 accessor data. The primitive-accessor cache is
   * capped independently from the aggregate unique target-accessor validation
   * pass used by morphHandling:'external'. Excludes inverse-bind/animation
   * accessors decoded by existing helpers, input JSON/BIN, and later
   * skinPrimitiveCpu() calls. Defaults to 128 MiB for each capped pass.
   */
  readonly maxDecodedBytes?: number;
  /**
   * Cap for retained primitive POSITION/NORMAL/indices/JOINTS_0/WEIGHTS_0
   * and optional TEXCOORD_0/COLOR_0/TANGENT arrays. Excludes input storage, skin/animation
   * data, material/image descriptors, decode-cache arrays, and CPU outputs.
   * Defaults to 128 MiB.
   */
  readonly maxOutputBytes?: number;
  /** Allow core POSITION/NORMAL morph metadata for a separate evaluator; default is reject. */
  readonly morphHandling?: 'reject' | 'external';
}

export interface GltfSkinnedPrimitive {
  readonly meshIndex: number;
  readonly primitiveIndex: number;
  readonly positions: Float32Array;
  readonly normals: Float32Array;
  readonly indices: Uint32Array;
  /** TEXCOORD_0 decoded to float UV pairs, or null when the source omitted it. */
  readonly texcoords0: Float32Array | null;
  /** COLOR_0 decoded to Float32 RGB/RGBA components, or null when omitted. */
  readonly colors0: Float32Array | null;
  /** TANGENT decoded to Float32 XYZW elements, or null when omitted. */
  readonly tangents: Float32Array | null;
  /** Source material index, or null to identify the implicit default. */
  readonly materialIndex: number | null;
  /** Shared descriptor reference; primitives using one glTF material share this object. */
  readonly material: GltfMaterialDescriptor;
  /** Decoded JOINTS_0 expanded to Uint32 VEC4 values for GPU storage input. */
  readonly jointIndices0: Uint32Array;
  /** Decoded/normalized WEIGHTS_0 as Float32 VEC4 values. */
  readonly weights0: Float32Array;
  readonly vertexCount: number;
  readonly triangleCount: number;
  readonly attributeAccessors: GltfSkinAttributeAccessors;
}

export interface GltfSkinnedMeshInstance {
  readonly meshIndex: number;
  readonly nodeIndex: number;
  readonly node: ImportedGltfScene['nodes'][number];
  readonly skinIndex: number;
  readonly skin: GltfSkin;
  /** References shared mesh primitives; vertex arrays are not copied per instance. */
  readonly primitives: readonly GltfSkinnedPrimitive[];
}

export interface ImportedGltfSkinnedScene {
  readonly scene: ImportedGltfScene;
  readonly skins: ImportedGltfSkins;
  /** Shared core material descriptors in source materials[] order. */
  readonly materials: readonly GltfMaterialDescriptor[];
  /** Implicit glTF default material used when a primitive omits material. */
  readonly defaultMaterial: GltfMaterialDescriptor;
  readonly primitives: readonly GltfSkinnedPrimitive[];
  readonly meshInstances: readonly GltfSkinnedMeshInstance[];
  /** With morphHandling:'external', these clips apply TRS only; a separate evaluator owns weights channels. */
  readonly animations: readonly GltfAnimationClip[];
  /** Compute current joint transforms in mesh-local space for this mesh instance. */
  computeJointMatrices(instance: GltfSkinnedMeshInstance): Float32Array;
  /** Deform one source mesh primitive at the instance's current Node pose. */
  skinPrimitiveCpu(instance: GltfSkinnedMeshInstance, primitiveIndex: number): CpuSkinnedVertexData;
  /**
   * Lazily decode embedded PNG/JPEG images referenced by textures[].
   * The returned ImageBitmaps are shared per image within the result and owned
   * by that result; call its idempotent dispose() when uploads/use are complete.
   */
  resolveTextureImages(options?: GltfImageOptions): Promise<GltfImageResolution>;
}

type JsonRecord = Record<string, unknown>;

const DEFAULT_DECODED_BYTES = 128 * 1024 * 1024;
const DEFAULT_OUTPUT_BYTES = 128 * 1024 * 1024;
const MAX_BUFFER_PADDING = 3;

function record(value: unknown, label: string): JsonRecord {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new GltfSkinnedSceneError(`${label} must be an object`);
  }
  return value as JsonRecord;
}

function array(value: unknown, label: string): unknown[] {
  if (!Array.isArray(value)) throw new GltfSkinnedSceneError(`${label} must be an array`);
  return value;
}

function validIndex(value: unknown, limit: number, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0 || value >= limit) {
    throw new GltfSkinnedSceneError(`${label} must be an integer in [0, ${limit})`);
  }
  return value;
}

function nonNegativeSafeInteger(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfSkinnedSceneError(`${label} must be a non-negative safe integer`);
  }
  return value;
}

function validateLimit(value: unknown, fallback: number, label: string): number {
  const result = value === undefined ? fallback : value;
  if (typeof result !== 'number' || !Number.isSafeInteger(result) || result < 1) {
    throw new GltfSkinnedSceneError(`${label} must be a positive safe integer`);
  }
  return result;
}

function rejectExtensionsAndMorphs(value: unknown, path: string, allowExternalMorph = false): void {
  if (Array.isArray(value)) {
    value.forEach((entry, index) => rejectExtensionsAndMorphs(entry, `${path}[${index}]`, allowExternalMorph));
    return;
  }
  if (value === null || typeof value !== 'object') return;
  const object = value as JsonRecord;
  if (Object.prototype.hasOwnProperty.call(object, 'extensions')) {
    throw new GltfSkinnedSceneError(`${path}.extensions are not supported`);
  }
  for (const key of ['extensionsRequired', 'extensionsUsed']) {
    if (!Object.prototype.hasOwnProperty.call(object, key)) continue;
    const entries = array(object[key], `${path}.${key}`);
    if (entries.length === 0) {
      throw new GltfSkinnedSceneError(`${path}.${key} must contain at least one extension when present`);
    }
    if (key === 'extensionsRequired') {
      throw new GltfSkinnedSceneError(`${path}.extensionsRequired are not supported: ${entries.join(', ')}`);
    }
    throw new GltfSkinnedSceneError(`${path}.extensionsUsed are not supported`);
  }
  if (Object.prototype.hasOwnProperty.call(object, 'weights') &&
      (!allowExternalMorph || !/^glTF\.(?:nodes|meshes)\[\d+\]$/.test(path))) {
    throw new GltfSkinnedSceneError(`${path}.weights morph features are not supported`);
  }
  if (Object.prototype.hasOwnProperty.call(object, 'targets') &&
      (!allowExternalMorph || !/^glTF\.meshes\[\d+\]\.primitives\[\d+\]$/.test(path))) {
    throw new GltfSkinnedSceneError(`${path}.targets morph features are not supported`);
  }
  for (const [key, child] of Object.entries(object)) {
    if (key === 'extensions' || key === 'extensionsUsed' || key === 'extensionsRequired') continue;
    rejectExtensionsAndMorphs(child, `${path}.${key}`, allowExternalMorph);
  }
}

function validateExternalMorphMetadata(document: JsonRecord): readonly number[] {
  const meshes = array(document.meshes ?? [], 'meshes');
  const nodes = array(document.nodes ?? [], 'nodes');
  const accessors = array(document.accessors ?? [], 'accessors');
  const targetCountByMesh: number[] = [];
  const validateWeights = (value: unknown, count: number, label: string): void => {
    const weights = array(value, label);
    if (weights.length !== count) throw new GltfSkinnedSceneError(`${label} count must match morph target count ${count}`);
    for (let index = 0; index < weights.length; index += 1) {
      const component = weights[index];
      const rounded = typeof component === 'number' ? Math.fround(component) : NaN;
      if (typeof component !== 'number' || !Number.isFinite(component) || !Number.isFinite(rounded)) {
        throw new GltfSkinnedSceneError(`${label}[${index}] must be finite and representable as FLOAT`);
      }
    }
  };
  meshes.forEach((meshValue, meshIndex) => {
    const mesh = record(meshValue, `meshes[${meshIndex}]`);
    const primitives = array(mesh.primitives, `meshes[${meshIndex}].primitives`);
    let meshTargetCount: number | undefined;
    primitives.forEach((primitiveValue, primitiveIndex) => {
      const label = `meshes[${meshIndex}].primitives[${primitiveIndex}]`;
      const primitive = record(primitiveValue, label);
      const attributes = record(primitive.attributes, `${label}.attributes`);
      const positionIndex = validIndex(attributes.POSITION, accessors.length, `${label}.attributes.POSITION`);
      const position = record(accessors[positionIndex], `${label}.POSITION accessor`);
      const targets = primitive.targets === undefined ? [] : array(primitive.targets, `${label}.targets`);
      if (meshTargetCount !== undefined && meshTargetCount !== targets.length) {
        throw new GltfSkinnedSceneError(`meshes[${meshIndex}] primitives must have the same morph target count`);
      }
      meshTargetCount = targets.length;
      targets.forEach((targetValue, targetIndex) => {
        const targetLabel = `${label}.targets[${targetIndex}]`;
        const target = record(targetValue, targetLabel);
        for (const [semantic, accessorValue] of Object.entries(target)) {
          if (semantic !== 'POSITION' && semantic !== 'NORMAL') {
            throw new GltfSkinnedSceneError(`${targetLabel}.${semantic} is unsupported for external morph handling`);
          }
          const accessorIndex = validIndex(accessorValue, accessors.length, `${targetLabel}.${semantic}`);
          const accessor = record(accessors[accessorIndex], `${targetLabel}.${semantic} accessor`);
          if (accessor.type !== 'VEC3' || accessor.componentType !== 5126 || accessor.normalized === true ||
              accessor.count !== position.count) {
            throw new GltfSkinnedSceneError(`${targetLabel}.${semantic} must be FLOAT VEC3 with the base POSITION count`);
          }
        }
      });
    });
    const targetCount = meshTargetCount ?? 0;
    targetCountByMesh[meshIndex] = targetCount;
    if (mesh.weights !== undefined) validateWeights(mesh.weights, targetCount, `meshes[${meshIndex}].weights`);
  });
  nodes.forEach((nodeValue, nodeIndex) => {
    const node = record(nodeValue, `nodes[${nodeIndex}]`);
    if (node.weights === undefined) return;
    const meshIndex = validIndex(node.mesh, meshes.length, `nodes[${nodeIndex}].mesh`);
    validateWeights(node.weights, targetCountByMesh[meshIndex] ?? 0, `nodes[${nodeIndex}].weights`);
  });
  return targetCountByMesh;
}

function validateExternalMorphAccessorData(
  document: JsonRecord,
  buffers: readonly Uint8Array[],
  maxDecodedBytes: number,
): void {
  const meshes = array(document.meshes ?? [], 'meshes');
  const accessors = array(document.accessors ?? [], 'accessors');
  const decodedAccessors = new Set<number>();
  let aggregateDecodedBytes = 0;
  for (let meshIndex = 0; meshIndex < meshes.length; meshIndex += 1) {
    const mesh = record(meshes[meshIndex], `meshes[${meshIndex}]`);
    const primitives = array(mesh.primitives, `meshes[${meshIndex}].primitives`);
    for (let primitiveIndex = 0; primitiveIndex < primitives.length; primitiveIndex += 1) {
      const label = `meshes[${meshIndex}].primitives[${primitiveIndex}]`;
      const primitive = record(primitives[primitiveIndex], label);
      const targets = primitive.targets === undefined ? [] : array(primitive.targets, `${label}.targets`);
      for (let targetIndex = 0; targetIndex < targets.length; targetIndex += 1) {
        const targetLabel = `${label}.targets[${targetIndex}]`;
        const target = record(targets[targetIndex], targetLabel);
        for (const semantic of ['POSITION', 'NORMAL'] as const) {
          const accessorValue = target[semantic];
          if (accessorValue === undefined) continue;
          const accessorIndex = Number(accessorValue);
          if (decodedAccessors.has(accessorIndex)) continue;
          const accessor = record(accessors[accessorIndex], `accessors[${accessorIndex}]`);
          const count = accessor.count;
          if (typeof count !== 'number' || !Number.isSafeInteger(count) || count < 1) {
            throw new GltfSkinnedSceneError(`accessors[${accessorIndex}].count must be a positive integer`);
          }
          const bytes = count * 3 * Float64Array.BYTES_PER_ELEMENT;
          if (!Number.isSafeInteger(bytes) || bytes < 1 || aggregateDecodedBytes > maxDecodedBytes - bytes) {
            throw new GltfSkinnedSceneError('external morph target accessors exceed aggregate maxDecodedBytes (' + maxDecodedBytes + ')');
          }
          aggregateDecodedBytes += bytes;
          decodedAccessors.add(accessorIndex);
        }
      }
    }
  }
  for (const accessorIndex of decodedAccessors) {
    const accessorLabel = `external morph accessor ${accessorIndex}`;
    let decoded: AccessorData;
    try {
      decoded = readAccessor(document, buffers, accessorIndex, { maxDecodedBytes });
    } catch (error) {
      throw new GltfSkinnedSceneError(accessorLabel + ' could not be decoded: ' +
        (error instanceof Error ? error.message : String(error)));
    }
    if (decoded.type !== 'VEC3' || decoded.componentType !== 5126 || decoded.normalized) {
      throw new GltfSkinnedSceneError(accessorLabel + ' must decode as FLOAT VEC3');
    }
    for (let component = 0; component < decoded.values.length; component += 1) {
      const value = decoded.values[component]!;
      if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
        throw new GltfSkinnedSceneError(accessorLabel + '[' + component + '] must be finite and representable as FLOAT');
      }
    }
  }
}

function prepareExternalMorphSceneAnimations(
  document: JsonRecord,
  buffers: readonly Uint8Array[],
  scene: ImportedGltfScene,
): GltfAnimationClip[] {
  const animations = array(document.animations ?? [], 'animations');
  const nodeDefinitions = array(document.nodes ?? [], 'nodes');
  const nodeMap = new Map<number, ImportedGltfScene['nodes'][number]>();
  for (let nodeIndex = 0; nodeIndex < nodeDefinitions.length; nodeIndex += 1) {
    const node = scene.getNode(nodeIndex);
    if (node) nodeMap.set(nodeIndex, node);
  }
  const result: GltfAnimationClip[] = [];
  animations.forEach((animationValue, animationIndex) => {
    const animation = record(animationValue, `animations[${animationIndex}]`);
    const channels = array(animation.channels, `animations[${animationIndex}].channels`);
    const sceneChannels = channels.filter((channelValue, channelIndex) => {
      const channel = record(channelValue, `animations[${animationIndex}].channels[${channelIndex}]`);
      const target = record(channel.target, `animations[${animationIndex}].channels[${channelIndex}].target`);
      return target.path !== 'weights';
    });
    if (sceneChannels.length === 0) return;
    const clipDocument = { ...document, animations: [{ ...animation, channels: sceneChannels }] };
    const prepared = prepareGltfAnimation(clipDocument, buffers, nodeMap, 0);
    let wrapped: GltfAnimationClip;
    wrapped = Object.freeze({
      animationIndex,
      startTime: prepared.startTime,
      duration: prepared.duration,
      update(elapsedSeconds: number, updateOptions?: Parameters<GltfAnimationClip['update']>[1]): GltfAnimationClip {
        prepared.update(elapsedSeconds, updateOptions);
        return wrapped;
      },
      reset(): GltfAnimationClip {
        prepared.reset();
        return wrapped;
      },
    });
    result.push(wrapped);
  });
  return result;
}

function resolveBuffers(document: JsonRecord, bin: Uint8Array | undefined): Uint8Array[] {
  const sourceBuffers = array(document.buffers ?? [], 'buffers');
  if (sourceBuffers.length > 1) {
    throw new GltfSkinnedSceneError('Only one core buffer in a self-contained GLB is supported');
  }
  if (sourceBuffers.length === 0) {
    if (bin !== undefined && bin.byteLength > 0) {
      throw new GltfSkinnedSceneError('GLB has a BIN chunk but no buffers[0] definition');
    }
    return [];
  }
  const definition = record(sourceBuffers[0], 'buffers[0]');
  if (definition.uri !== undefined) {
    throw new GltfSkinnedSceneError('External and data-URI buffers are unsupported; provide a self-contained GLB');
  }
  const byteLength = nonNegativeSafeInteger(definition.byteLength, 'buffers[0].byteLength');
  const bytes = bin ?? new Uint8Array(0);
  if (bytes.byteLength < byteLength) {
    throw new GltfSkinnedSceneError(`buffers[0].byteLength exceeds available GLB BIN bytes (${byteLength} > ${bytes.byteLength})`);
  }
  if (bytes.byteLength - byteLength > MAX_BUFFER_PADDING) {
    throw new GltfSkinnedSceneError('GLB BIN chunk has more than three padding bytes');
  }
  // Keep the original BIN view; do not repack or duplicate potentially large payloads.
  return [bytes.subarray(0, byteLength)];
}

function sanitizeSkinMetadata(document: JsonRecord, nodes: readonly unknown[]): JsonRecord {
  const sanitizedNodes = nodes.map((nodeValue, nodeIndex) => {
    const node = record(nodeValue, `nodes[${nodeIndex}]`);
    const { skin: _skin, ...copy } = node;
    return copy;
  });
  const { skins: _skins, ...copy } = document;
  return { ...copy, nodes: sanitizedNodes };
}

function validateAnimationTargets(
  document: JsonRecord,
  scene: ImportedGltfScene,
  nodeCount: number,
  externalMorphTargetCounts?: readonly number[],
): void {
  const animations = array(document.animations ?? [], 'animations');
  animations.forEach((animationValue, animationIndex) => {
    const animation = record(animationValue, `animations[${animationIndex}]`);
    const channels = array(animation.channels, `animations[${animationIndex}].channels`);
    channels.forEach((channelValue, channelIndex) => {
      const channel = record(channelValue, `animations[${animationIndex}].channels[${channelIndex}]`);
      const target = record(channel.target, `animations[${animationIndex}].channels[${channelIndex}].target`);
      const nodeIndex = validIndex(
        target.node,
        nodeCount,
        `animations[${animationIndex}].channels[${channelIndex}].target.node`,
      );
      if (scene.getNode(nodeIndex) === undefined) {
        throw new GltfSkinnedSceneError(
          `animation channel target node ${nodeIndex} is outside the selected scene`,
        );
      }
      if (target.path === 'weights' && externalMorphTargetCounts !== undefined) {
        const node = record(array(document.nodes ?? [], 'nodes')[nodeIndex], `nodes[${nodeIndex}]`);
        const meshIndex = validIndex(node.mesh, externalMorphTargetCounts.length, `nodes[${nodeIndex}].mesh`);
        if ((externalMorphTargetCounts[meshIndex] ?? 0) < 1) {
          throw new GltfSkinnedSceneError(`weights animation target node ${nodeIndex} has no external morph targets`);
        }
        return;
      }
      if (target.path !== 'translation' && target.path !== 'rotation' && target.path !== 'scale') {
        throw new GltfSkinnedSceneError(
          `animations[${animationIndex}].channels[${channelIndex}] path ${String(target.path)} is unsupported`,
        );
      }
    });
  });
}

function accessorIndex(attributes: JsonRecord, semantic: string, label: string): number {
  return nonNegativeSafeInteger(attributes[semantic], `${label}.attributes.${semantic}`);
}

function readAccessorCached(
  document: unknown,
  buffers: readonly Uint8Array[],
  index: number,
  label: string,
  cache: Map<number, AccessorData>,
  budget: { used: number; maximum: number },
): AccessorData {
  const cached = cache.get(index);
  if (cached !== undefined) return cached;
  try {
    const remaining = budget.maximum - budget.used;
    if (remaining < 1) throw new GltfSkinnedSceneError('decoded accessor memory limit exceeded');
    const data = readAccessor(document, buffers, index, { maxDecodedBytes: remaining });
    const decodedBytes = data.values.byteLength;
    if (decodedBytes > remaining) {
      throw new GltfSkinnedSceneError(`${label} exceeds the aggregate decoded accessor memory limit`);
    }
    budget.used += decodedBytes;
    cache.set(index, data);
    return data;
  } catch (error) {
    if (error instanceof GltfSkinnedSceneError) throw error;
    if (error instanceof AccessorError) {
      throw new GltfSkinnedSceneError(`${label}: ${error.message}`);
    }
    throw error;
  }
}

function validateFloatVec3(data: AccessorData, label: string): void {
  if (data.type !== 'VEC3' || data.componentType !== 5126 || data.normalized) {
    throw new GltfSkinnedSceneError(`${label} must be an unnormalized FLOAT VEC3 accessor`);
  }
  for (const value of data.values) {
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfSkinnedSceneError(`${label} contains a non-finite value`);
    }
  }
}

function validatePositionBounds(
  rawDocument: JsonRecord,
  index: number,
  data: AccessorData,
  label: string,
): void {
  const accessors = array(rawDocument.accessors, 'accessors');
  const accessor = record(accessors[index], `accessors[${index}]`);
  if (!Array.isArray(accessor.min) || accessor.min.length !== 3 ||
      !Array.isArray(accessor.max) || accessor.max.length !== 3) {
    throw new GltfSkinnedSceneError(`${label} POSITION accessor requires VEC3 min and max`);
  }
  for (let axis = 0; axis < 3; axis += 1) {
    let minimum = Infinity;
    let maximum = -Infinity;
    for (let vertex = 0; vertex < data.count; vertex += 1) {
      const value = data.values[vertex * 3 + axis]!;
      minimum = Math.min(minimum, value);
      maximum = Math.max(maximum, value);
    }
    const declaredMin = accessor.min[axis];
    const declaredMax = accessor.max[axis];
    if (typeof declaredMin !== 'number' || !Number.isFinite(declaredMin) ||
        typeof declaredMax !== 'number' || !Number.isFinite(declaredMax) ||
        Math.fround(declaredMin) !== minimum || Math.fround(declaredMax) !== maximum) {
      throw new GltfSkinnedSceneError(`${label} POSITION min/max do not match decoded values`);
    }
  }
}

function validateTexcoord0(data: AccessorData, label: string): void {
  const floatValues = data.componentType === 5126 && !data.normalized;
  const normalizedUnsigned = (data.componentType === 5121 || data.componentType === 5123) && data.normalized;
  if (data.type !== 'VEC2' || (!floatValues && !normalizedUnsigned)) {
    throw new GltfSkinnedSceneError(
      `${label} TEXCOORD_0 must be FLOAT VEC2 or normalized UNSIGNED_BYTE/SHORT VEC2`,
    );
  }
  for (const value of data.values) {
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfSkinnedSceneError(`${label} TEXCOORD_0 contains a non-finite value`);
    }
  }
}

function validateColor0(data: AccessorData, label: string): void {
  const floatColor = data.componentType === 5126 && !data.normalized;
  const normalizedUnsigned = (data.componentType === 5121 || data.componentType === 5123) && data.normalized;
  if ((data.type !== 'VEC3' && data.type !== 'VEC4') || (!floatColor && !normalizedUnsigned)) {
    throw new GltfSkinnedSceneError(
      `${label}.COLOR_0 must be FLOAT or normalized UNSIGNED_BYTE/SHORT VEC3/VEC4`,
    );
  }
  for (let index = 0; index < data.values.length; index += 1) {
    const value = data.values[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfSkinnedSceneError(`${label}.COLOR_0 component ${index} must be finite and representable as Float32`);
    }
  }
}

function validateTangents(data: AccessorData, label: string): void {
  if (data.type !== 'VEC4' || data.componentType !== 5126 || data.normalized) {
    throw new GltfSkinnedSceneError(`${label}.TANGENT must be an unnormalized FLOAT VEC4 accessor`);
  }
  for (let index = 0; index < data.values.length; index += 1) {
    const value = data.values[index]!;
    if (!Number.isFinite(value) || !Number.isFinite(Math.fround(value))) {
      throw new GltfSkinnedSceneError(`${label}.TANGENT component ${index} must be finite and representable as Float32`);
    }
  }
  for (let vertex = 0; vertex < data.count; vertex += 1) {
    const offset = vertex * 4;
    const length = Math.hypot(
      data.values[offset]!,
      data.values[offset + 1]!,
      data.values[offset + 2]!,
    );
    if (Math.abs(length - 1) > 1e-4) {
      throw new GltfSkinnedSceneError(`${label}.TANGENT[${vertex}].xyz must be unit length`);
    }
    const handedness = data.values[offset + 3]!;
    if (handedness !== 1 && handedness !== -1) {
      throw new GltfSkinnedSceneError(`${label}.TANGENT[${vertex}].w must be exactly +1 or -1`);
    }
  }
}

function materialHasTextures(material: GltfMaterialDescriptor): boolean {
  return Object.values(material.textures).some((texture) => texture !== null);
}

function validateEmbeddedTextureReferences(document: JsonRecord, buffers: readonly Uint8Array[]): void {
  const textures = array(document.textures ?? [], 'textures');
  const images = array(document.images ?? [], 'images');
  const samplers = array(document.samplers ?? [], 'samplers');
  const bufferViews = array(document.bufferViews ?? [], 'bufferViews');
  const bufferDefinitions = array(document.buffers ?? [], 'buffers');

  textures.forEach((textureValue, textureIndex) => {
    const texture = record(textureValue, `textures[${textureIndex}]`);
    const imageIndex = validIndex(texture.source, images.length, `textures[${textureIndex}].source`);
    if (texture.sampler !== undefined) {
      validIndex(texture.sampler, samplers.length, `textures[${textureIndex}].sampler`);
    }
    const image = record(images[imageIndex], `images[${imageIndex}]`);
    if (image.uri !== undefined) {
      throw new GltfSkinnedSceneError(
        `images[${imageIndex}].uri is unsupported; only embedded bufferView images are accepted`,
      );
    }
    if (image.mimeType !== 'image/png' && image.mimeType !== 'image/jpeg') {
      throw new GltfSkinnedSceneError(`images[${imageIndex}].mimeType must be image/png or image/jpeg`);
    }
    const viewIndex = validIndex(image.bufferView, bufferViews.length, `images[${imageIndex}].bufferView`);
    const view = record(bufferViews[viewIndex], `bufferViews[${viewIndex}]`);
    const bufferIndex = validIndex(view.buffer, bufferDefinitions.length, `bufferViews[${viewIndex}].buffer`);
    const bufferDefinition = record(bufferDefinitions[bufferIndex], `buffers[${bufferIndex}]`);
    const buffer = buffers[bufferIndex];
    if (!(buffer instanceof Uint8Array)) {
      throw new GltfSkinnedSceneError(`images[${imageIndex}] references unresolved buffer ${bufferIndex}`);
    }
    const declaredLength = nonNegativeSafeInteger(
      bufferDefinition.byteLength,
      `buffers[${bufferIndex}].byteLength`,
    );
    const offset = view.byteOffset === undefined
      ? 0
      : nonNegativeSafeInteger(view.byteOffset, `bufferViews[${viewIndex}].byteOffset`);
    const length = nonNegativeSafeInteger(view.byteLength, `bufferViews[${viewIndex}].byteLength`);
    if (length === 0 || offset > declaredLength || length > declaredLength - offset ||
        offset > buffer.byteLength || length > buffer.byteLength - offset) {
      throw new GltfSkinnedSceneError(`images[${imageIndex}] bufferView range is invalid`);
    }
  });
}

function validateJointAttributes(
  joints: AccessorData,
  weights: AccessorData,
  jointCount: number,
  label: string,
): void {
  if (joints.type !== 'VEC4' || (joints.componentType !== 5121 && joints.componentType !== 5123) || joints.normalized) {
    throw new GltfSkinnedSceneError(`${label} JOINTS_0 must be unnormalized UNSIGNED_BYTE/SHORT VEC4`);
  }
  const floatWeights = weights.type === 'VEC4' && weights.componentType === 5126 && !weights.normalized;
  const normalizedWeights = weights.type === 'VEC4' &&
    (weights.componentType === 5121 || weights.componentType === 5123) && weights.normalized;
  if (!floatWeights && !normalizedWeights) {
    throw new GltfSkinnedSceneError(`${label} WEIGHTS_0 must be FLOAT VEC4 or normalized UNSIGNED_BYTE/SHORT VEC4`);
  }
  if (joints.count !== weights.count) {
    throw new GltfSkinnedSceneError(`${label} JOINTS_0 and WEIGHTS_0 counts do not match`);
  }

  for (let vertex = 0; vertex < joints.count; vertex += 1) {
    let sum = 0;
    let nonZero = 0;
    const nonZeroJointIndices = new Set<number>();
    for (let influence = 0; influence < 4; influence += 1) {
      const offset = vertex * 4 + influence;
      const joint = joints.values[offset]!;
      const weight = weights.values[offset]!;
      if (!Number.isInteger(joint) || joint < 0 || joint >= jointCount) {
        throw new GltfSkinnedSceneError(`${label} JOINTS_0 vertex ${vertex} references joint ${joint} outside [0, ${jointCount})`);
      }
      if (!Number.isFinite(weight) || weight < 0 || !Number.isFinite(Math.fround(weight))) {
        throw new GltfSkinnedSceneError(`${label} WEIGHTS_0 vertex ${vertex} has an invalid weight`);
      }
      if (weight > 0) {
        if (nonZeroJointIndices.has(joint)) {
          throw new GltfSkinnedSceneError(`${label} JOINTS_0 vertex ${vertex} repeats joint ${joint} with non-zero weights`);
        }
        nonZeroJointIndices.add(joint);
        sum += weight;
        nonZero += 1;
      }
    }
    const tolerance = floatWeights ? 2e-7 * Math.max(nonZero, 1) : 2e-7;
    if (!(sum > 0) || Math.abs(sum - 1) > tolerance) {
      throw new GltfSkinnedSceneError(`${label} WEIGHTS_0 vertex ${vertex} must have nonzero weights summing to one`);
    }
  }
}

function decodePrimitive(
  rawDocument: JsonRecord,
  buffers: readonly Uint8Array[],
  meshIndex: number,
  primitiveIndex: number,
  primitiveValue: unknown,
  cache: Map<number, AccessorData>,
  decodedBudget: { used: number; maximum: number },
  outputBudget: { used: number; maximum: number },
  materials: readonly GltfMaterialDescriptor[],
  defaultMaterial: GltfMaterialDescriptor,
): GltfSkinnedPrimitive {
  const label = `meshes[${meshIndex}].primitives[${primitiveIndex}]`;
  const primitive = record(primitiveValue, label);
  if (primitive.mode !== undefined && primitive.mode !== 4) {
    throw new GltfSkinnedSceneError(`${label} must use TRIANGLES mode`);
  }
  if (primitive.indices === undefined) {
    throw new GltfSkinnedSceneError(`${label} must have an indexed triangle list`);
  }
  const attributes = record(primitive.attributes, `${label}.attributes`);
  const allowed = new Set(['POSITION', 'NORMAL', 'JOINTS_0', 'WEIGHTS_0', 'TEXCOORD_0', 'COLOR_0', 'TANGENT']);
  for (const semantic of Object.keys(attributes)) {
    if (!allowed.has(semantic)) {
      throw new GltfSkinnedSceneError(`${label} attribute ${semantic} is outside this adapter's supported subset`);
    }
  }
  for (const semantic of ['POSITION', 'NORMAL', 'JOINTS_0', 'WEIGHTS_0']) {
    if (attributes[semantic] === undefined) {
      throw new GltfSkinnedSceneError(`${label} requires ${semantic}`);
    }
  }
  const materialIndex = primitive.material === undefined
    ? null
    : validIndex(primitive.material, materials.length, `${label}.material`);
  const material = materialIndex === null ? defaultMaterial : materials[materialIndex]!;
  const texcoordAccessorIndex = attributes.TEXCOORD_0 === undefined
    ? null
    : accessorIndex(attributes, 'TEXCOORD_0', label);
  const colorAccessorIndex = attributes.COLOR_0 === undefined
    ? null
    : accessorIndex(attributes, 'COLOR_0', label);
  const tangentAccessorIndex = attributes.TANGENT === undefined
    ? null
    : accessorIndex(attributes, 'TANGENT', label);
  if (materialHasTextures(material) && texcoordAccessorIndex === null) {
    throw new GltfSkinnedSceneError(`${label} uses a textured material but has no TEXCOORD_0`);
  }
  const accessorIndices: GltfSkinAttributeAccessors = {
    position: accessorIndex(attributes, 'POSITION', label),
    normal: accessorIndex(attributes, 'NORMAL', label),
    joints0: accessorIndex(attributes, 'JOINTS_0', label),
    weights0: accessorIndex(attributes, 'WEIGHTS_0', label),
    ...(colorAccessorIndex === null ? {} : { color0: colorAccessorIndex }),
    ...(tangentAccessorIndex === null ? {} : { tangent: tangentAccessorIndex }),
  };
  const position = readAccessorCached(rawDocument, buffers, accessorIndices.position, `${label}.POSITION`, cache, decodedBudget);
  const normal = readAccessorCached(rawDocument, buffers, accessorIndices.normal!, `${label}.NORMAL`, cache, decodedBudget);
  const joints = readAccessorCached(rawDocument, buffers, accessorIndices.joints0, `${label}.JOINTS_0`, cache, decodedBudget);
  const weights = readAccessorCached(rawDocument, buffers, accessorIndices.weights0, `${label}.WEIGHTS_0`, cache, decodedBudget);
  const texcoords = texcoordAccessorIndex === null ? null : readAccessorCached(
    rawDocument, buffers, texcoordAccessorIndex, `${label}.TEXCOORD_0`, cache, decodedBudget,
  );
  const colors = colorAccessorIndex === null ? null : readAccessorCached(
    rawDocument, buffers, colorAccessorIndex, `${label}.COLOR_0`, cache, decodedBudget,
  );
  const tangents = tangentAccessorIndex === null ? null : readAccessorCached(
    rawDocument, buffers, tangentAccessorIndex, `${label}.TANGENT`, cache, decodedBudget,
  );

  if (joints.type !== 'VEC4' || (joints.componentType !== 5121 && joints.componentType !== 5123) || joints.normalized) {
    throw new GltfSkinnedSceneError(`${label}.JOINTS_0 must be unnormalized UNSIGNED_BYTE/SHORT VEC4`);
  }
  const floatWeights = weights.type === 'VEC4' && weights.componentType === 5126 && !weights.normalized;
  const normalizedWeights = weights.type === 'VEC4' && (weights.componentType === 5121 || weights.componentType === 5123) && weights.normalized;
  if (!floatWeights && !normalizedWeights) {
    throw new GltfSkinnedSceneError(`${label}.WEIGHTS_0 must be FLOAT VEC4 or normalized UNSIGNED_BYTE/SHORT VEC4`);
  }

  validateFloatVec3(position, `${label}.POSITION`);
  validateFloatVec3(normal, `${label}.NORMAL`);
  validatePositionBounds(rawDocument, accessorIndices.position, position, label);
  if (position.count !== normal.count || position.count !== joints.count || position.count !== weights.count) {
    throw new GltfSkinnedSceneError(`${label} POSITION/NORMAL/JOINTS_0/WEIGHTS_0 counts must match`);
  }
  if (texcoords !== null) {
    validateTexcoord0(texcoords, label);
    if (position.count !== texcoords.count) {
      throw new GltfSkinnedSceneError(`${label} POSITION and TEXCOORD_0 counts must match`);
    }
  }
  if (colors !== null) {
    validateColor0(colors, label);
    if (position.count !== colors.count) {
      throw new GltfSkinnedSceneError(`${label} POSITION and COLOR_0 counts must match`);
    }
  }
  if (tangents !== null) {
    validateTangents(tangents, label);
    if (position.count !== tangents.count) {
      throw new GltfSkinnedSceneError(`${label} POSITION and TANGENT counts must match`);
    }
  }

  const indexAccessorIndex = nonNegativeSafeInteger(primitive.indices, `${label}.indices`);
  const indexData = readAccessorCached(rawDocument, buffers, indexAccessorIndex, `${label}.indices`, cache, decodedBudget);
  if (indexData.type !== 'SCALAR' || indexData.normalized ||
      (indexData.componentType !== 5121 && indexData.componentType !== 5123 && indexData.componentType !== 5125)) {
    throw new GltfSkinnedSceneError(`${label}.indices must be an unnormalized unsigned byte/short/int SCALAR accessor`);
  }
  if (indexData.count === 0 || indexData.count % 3 !== 0) {
    throw new GltfSkinnedSceneError(`${label}.indices must contain a nonempty number of triangle indices`);
  }

  const outputBytes = position.values.length * Float32Array.BYTES_PER_ELEMENT +
    normal.values.length * Float32Array.BYTES_PER_ELEMENT +
    indexData.count * Uint32Array.BYTES_PER_ELEMENT +
    joints.values.length * Uint32Array.BYTES_PER_ELEMENT +
    weights.values.length * Float32Array.BYTES_PER_ELEMENT +
    (texcoords?.values.length ?? 0) * Float32Array.BYTES_PER_ELEMENT +
    (colors?.values.length ?? 0) * Float32Array.BYTES_PER_ELEMENT +
    (tangents?.values.length ?? 0) * Float32Array.BYTES_PER_ELEMENT;
  if (!Number.isSafeInteger(outputBytes) || outputBytes > outputBudget.maximum - outputBudget.used) {
    throw new GltfSkinnedSceneError('retained skinned primitive memory limit exceeded');
  }

  const positions = new Float32Array(position.values.length);
  const normals = new Float32Array(normal.values.length);
  const jointIndices0 = new Uint32Array(joints.values.length);
  const weights0 = new Float32Array(weights.values.length);
  const texcoords0 = texcoords === null ? null : new Float32Array(texcoords.values.length);
  const colors0 = colors === null ? null : new Float32Array(colors.values.length);
  const tangentValues = tangents === null ? null : new Float32Array(tangents.values.length);
  for (let i = 0; i < position.values.length; i += 1) positions[i] = position.values[i]!;
  for (let i = 0; i < normal.values.length; i += 1) normals[i] = normal.values[i]!;
  for (let i = 0; i < joints.values.length; i += 1) jointIndices0[i] = joints.values[i]!;
  for (let i = 0; i < weights.values.length; i += 1) weights0[i] = weights.values[i]!;
  if (texcoords !== null && texcoords0 !== null) {
    for (let i = 0; i < texcoords.values.length; i += 1) texcoords0[i] = texcoords.values[i]!;
  }
  if (colors !== null && colors0 !== null) {
    // glTF requires COLOR_0 components to be clamped by the client.
    for (let i = 0; i < colors.values.length; i += 1) {
      colors0[i] = Math.max(0, Math.min(1, colors.values[i]!));
    }
  }
  if (tangents !== null && tangentValues !== null) {
    for (let i = 0; i < tangents.values.length; i += 1) tangentValues[i] = tangents.values[i]!;
  }
  const indices = new Uint32Array(indexData.count);
  for (let i = 0; i < indexData.count; i += 1) {
    const value = indexData.values[i]!;
    if (!Number.isSafeInteger(value) || value < 0 || value >= position.count) {
      throw new GltfSkinnedSceneError(`${label}.indices[${i}] value ${value} is outside vertex range [0, ${position.count})`);
    }
    indices[i] = value;
  }

  outputBudget.used += outputBytes;

  return {
    meshIndex,
    primitiveIndex,
    positions,
    normals,
    indices,
    texcoords0,
    colors0,
    tangents: tangentValues,
    materialIndex,
    material,
    jointIndices0,
    weights0,
    vertexCount: position.count,
    triangleCount: indexData.count / 3,
    attributeAccessors: accessorIndices,
  };
}

/**
 * Parse a strict, self-contained skinned GLB subset. Skin metadata is validated
 * against the original document. A shallow sanitized JSON view is used only to
 * invoke the existing scene and TRS animation importers, which intentionally
 * reject skin metadata; the original BIN is retained as a zero-copy view. The
 * opt-in external morph mode validates core POSITION/NORMAL target metadata
 * and decodes target deltas once for bounded storage/range/finite validation, but
 * returns base geometry and TRS-only scene clips; the external evaluator owns
 * morph weights and deformed outputs.
 *
 * Memory options cap only primitive accessor cache and retained geometry/
 * influence/UV arrays. Skin and animation helpers decode independently; each
 * later skinPrimitiveCpu() call decodes primitive accessors again. Core material
 * factors and textureInfo links are returned as shared descriptors, not rendered.
 * Extension payloads and extension declarations are outside this importer's subset;
 * any extensionsRequired entry is rejected before geometry decoding.
 * Embedded PNG/JPEG image decoding is lazy through resolveTextureImages(); callers
 * own and must dispose each returned GltfImageResolution.
 */
export function parseSkinnedSceneGLB(
  input: ArrayBuffer | Uint8Array,
  options: GltfSkinnedSceneOptions = {},
): ImportedGltfSkinnedScene {
  const maxDecodedBytes = validateLimit(options.maxDecodedBytes, DEFAULT_DECODED_BYTES, 'maxDecodedBytes');
  const maxOutputBytes = validateLimit(options.maxOutputBytes, DEFAULT_OUTPUT_BYTES, 'maxOutputBytes');
  const morphHandling = options.morphHandling ?? 'reject';
  if (morphHandling !== 'reject' && morphHandling !== 'external') {
    throw new GltfSkinnedSceneError('morphHandling must be reject or external');
  }

  let document: JsonRecord;
  let buffers: Uint8Array[];
  let sanitized: JsonRecord;
  let scene: ImportedGltfScene;
  let skins: ImportedGltfSkins;
  let animations: GltfAnimationClip[];
  let primitives: GltfSkinnedPrimitive[];
  let instances: GltfSkinnedMeshInstance[];
  let materials: readonly GltfMaterialDescriptor[];
  let defaultMaterial: GltfMaterialDescriptor;

  try {
    const parsed = parseGLB(input);
    document = record(parsed.json, 'glTF document');
    const asset = record(document.asset, 'asset');
    try {
      validateGltfAssetVersion(asset);
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      throw new GltfSkinnedSceneError(message);
    }
    rejectExtensionsAndMorphs(document, 'glTF', morphHandling === 'external');
    buffers = resolveBuffers(document, parsed.bin);
    const externalMorphTargetCounts = morphHandling === 'external'
      ? validateExternalMorphMetadata(document)
      : undefined;
    if (morphHandling === 'external') {
      validateExternalMorphAccessorData(document, buffers, maxDecodedBytes);
    }
    validateEmbeddedTextureReferences(document, buffers);
    const textureCount = array(document.textures ?? [], 'textures').length;
    const materialDescriptors = resolveGltfMaterialDescriptors(document, textureCount);
    materials = materialDescriptors.materials;
    defaultMaterial = materialDescriptors.defaultMaterial;
    const rawNodes = array(document.nodes, 'nodes');
    const rawMeshes = array(document.meshes, 'meshes');
    const vertexLayoutError = gltfVertexAttributeLayoutError(document, rawMeshes);
    if (vertexLayoutError !== null) throw new GltfSkinnedSceneError(vertexLayoutError);
    const rawSkinArray = array(document.skins, 'skins');
    if (rawSkinArray.length === 0) throw new GltfSkinnedSceneError('at least one skin is required');

    sanitized = sanitizeSkinMetadata(document, rawNodes);
    scene = importGltfScene(sanitized, options.sceneIndex, { morphHandling });
    skins = readGltfSkins(document, buffers, (nodeIndex) => scene.getNode(nodeIndex));
    validateAnimationTargets(document, scene, rawNodes.length, externalMorphTargetCounts);
    animations = morphHandling === 'external'
      ? prepareExternalMorphSceneAnimations(sanitized, buffers, scene)
      : prepareSceneAnimations(sanitized, buffers, scene);

    const cache = new Map<number, AccessorData>();
    const decodedBudget = { used: 0, maximum: maxDecodedBytes };
    const outputBudget = { used: 0, maximum: maxOutputBytes };
    primitives = [];
    const primitivesByMesh = new Map<number, GltfSkinnedPrimitive[]>();
    const primitiveSkinAttributes = new WeakMap<GltfSkinnedPrimitive, { joints: AccessorData; weights: AccessorData }>();
    rawMeshes.forEach((meshValue, meshIndex) => {
      const mesh = record(meshValue, `meshes[${meshIndex}]`);
      const sourcePrimitives = array(mesh.primitives, `meshes[${meshIndex}].primitives`);
      if (sourcePrimitives.length === 0) {
        throw new GltfSkinnedSceneError(`meshes[${meshIndex}].primitives must not be empty`);
      }
      const decoded = sourcePrimitives.map((primitiveValue, primitiveIndex) =>
        decodePrimitive(
          document,
          buffers,
          meshIndex,
          primitiveIndex,
          primitiveValue,
          cache,
          decodedBudget,
          outputBudget,
          materials,
          defaultMaterial,
        ));
      for (const primitive of decoded) {
        const joints = cache.get(primitive.attributeAccessors.joints0)!;
        const weights = cache.get(primitive.attributeAccessors.weights0)!;
        primitiveSkinAttributes.set(primitive, { joints, weights });
      }
      primitives.push(...decoded);
      primitivesByMesh.set(meshIndex, decoded);
    });

    instances = [];
    for (const sourceInstance of scene.meshInstances) {
      const skin = skins.getSkinForNode(sourceInstance.nodeIndex);
      if (skin === undefined) {
        throw new GltfSkinnedSceneError(`mesh node ${sourceInstance.nodeIndex} must reference a skin in this adapter`);
      }
      const instance: GltfSkinnedMeshInstance = {
        meshIndex: sourceInstance.meshIndex,
        nodeIndex: sourceInstance.nodeIndex,
        node: sourceInstance.node,
        skinIndex: skin.skinIndex,
        skin,
        primitives: primitivesByMesh.get(sourceInstance.meshIndex)!,
      };
      for (const primitive of instance.primitives) {
        const attributes = primitiveSkinAttributes.get(primitive);
        if (attributes === undefined) {
          throw new GltfSkinnedSceneError('internal skin attribute cache is missing a decoded primitive');
        }
        validateJointAttributes(
          attributes.joints,
          attributes.weights,
          skin.joints.length,
          `mesh node ${instance.nodeIndex} primitive ${primitive.primitiveIndex}`,
        );
      }
      instances.push(instance);
    }
  } catch (error) {
    if (error instanceof GltfSkinnedSceneError) throw error;
    const message = error instanceof Error ? error.message : String(error);
    throw new GltfSkinnedSceneError(message);
  }

  const primitiveLookup = new Map<string, GltfSkinnedPrimitive>();
  for (const primitive of primitives) {
    primitiveLookup.set(`${primitive.meshIndex}:${primitive.primitiveIndex}`, primitive);
  }
  return {
    scene,
    skins,
    materials,
    defaultMaterial,
    primitives,
    meshInstances: instances,
    animations,
    computeJointMatrices(instance): Float32Array {
      assertInstance(instances, instance);
      return computeSkinJointMatrices(instance.skin, instance.node);
    },
    resolveTextureImages(imageOptions): Promise<GltfImageResolution> {
      return resolveGltfTextureImages({ ...document, buffers: document.buffers }, buffers, imageOptions);
    },
    skinPrimitiveCpu(instance, primitiveIndex): CpuSkinnedVertexData {
      assertInstance(instances, instance);
      if (!Number.isSafeInteger(primitiveIndex) || primitiveIndex < 0) {
        throw new GltfSkinnedSceneError('primitiveIndex must be a non-negative safe integer');
      }
      const primitive = primitiveLookup.get(`${instance.meshIndex}:${primitiveIndex}`);
      if (!primitive || !instance.primitives.includes(primitive)) {
        throw new GltfSkinnedSceneError(`mesh ${instance.meshIndex} has no primitive ${primitiveIndex}`);
      }
      return skinVertexAttributesCpu(
        document,
        buffers,
        primitive.attributeAccessors,
        computeSkinJointMatrices(instance.skin, instance.node),
      );
    },
  };
}

function assertInstance(instances: readonly GltfSkinnedMeshInstance[], value: GltfSkinnedMeshInstance): void {
  if (!instances.includes(value)) {
    throw new GltfSkinnedSceneError('mesh instance does not belong to this imported skinned scene');
  }
}

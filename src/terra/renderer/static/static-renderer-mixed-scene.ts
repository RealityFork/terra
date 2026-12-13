import { hasFiniteMat4Values, mat4 } from '../../../math.ts';
import { getNodeHierarchyRevision, getNodeLocalRevision, Node, nodeWorldRevision } from '../../scene/scene-graph.ts';
import { createNodeHierarchy, type NodePlacement } from './static-renderer-node-hierarchy.ts';
import type { TerraDracoDecoderSource } from '../../gltf/gltf-draco.ts';
import type { TerraMeshoptDecoderSource } from '../../gltf/gltf-meshopt.ts';
import type { BasisTextureTranscoder } from '../../materials/ktx2.ts';
import type { TerraStaticDirectionalShadowResources } from './static-renderer-directional-shadow.ts';
import { packMaterial } from './static-renderer-material-rows.ts';
import { usesExtendedDirectMaterial } from './static-renderer-frame-input.ts';
import type { TerraStaticGlbRendererInstance } from './static-glb-renderer.ts';
import { pickTerraSourceDraws, primitiveBounds } from './static-renderer-picking.ts';
import { expandTerraAffineBounds, getTerraSourceDrawBounds } from './static-renderer-world-bounds.ts';
import { determinant3x3, writeFiniteInverseTranspose3x3 } from '../../geometry/normal-transform.ts';
import { INSTANCE_MATERIAL_BYTES, INSTANCE_MATERIAL_FLOATS, MODEL_BYTES, matrixF32, packModelInto, writeModelFlags } from './static-renderer-draw-model.ts';
import { TerraStaticGlbRendererError } from './static-renderer-error.ts';
import { popErrorScopes, type ErrorScopeStack } from './static-renderer-extension-pipelines.ts';
import { createMixedGpuPoseStreams, type TerraSceneGpuPoseSource } from './static-renderer-gpu-poses.ts';
import { createMixedSceneBatches, type MixedSceneBatchPipelines, type MixedColorBundleState } from './static-renderer-mixed-batches.ts';
import { createMixedLodCache, createMixedSourceCache } from './static-renderer-mixed-lod-cache.ts';
import { prepareMixedSceneLods, type MixedLodGeometry } from './static-renderer-mixed-lod.ts';
import type { StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import type { TerraProgrammaticSceneInput } from './static-renderer-programmatic-scene.ts';
import type { ActiveScene, DrawPrimitive, RendererLayouts } from './static-renderer-state.ts';

export interface TerraMixedSceneOptions {
  /** Maximum number of active primitive draws. Defaults to the smaller of 1024 and the renderer draw limit. */
  readonly drawCapacity?: number;
  /** Aggregate compatible OPAQUE/MASK primitive instances into GPU draw calls. */
  readonly instancing?: true;
  /** Compact visible instances on the GPU before drawing. Requires instancing. */
  readonly gpuFrustumCulling?: true;
  /** Reuse the native LOD simplifier and select levels by screen error. Requires GPU frustum culling. */
  readonly gpuLod?: { readonly pixelTolerance?: number };
}

export interface TerraSceneAssetHandle {
  readonly kind: 'asset';
  readonly id: string;
  readonly generation: number;
}

export interface TerraSceneInstanceHandle {
  readonly kind: 'instance';
  readonly id: string;
  readonly generation: number;
}

export type TerraSceneAssetInput = {
  readonly kind: 'glb';
  readonly bytes: ArrayBuffer | Uint8Array;
  readonly sceneIndex?: number;
  readonly meshoptDecoder?: TerraMeshoptDecoderSource;
  readonly dracoDecoder?: TerraDracoDecoderSource;
  readonly basisTranscoder?: BasisTextureTranscoder;
} | {
  readonly kind: 'programmatic';
  readonly scene: TerraProgrammaticSceneInput;
};

export interface TerraSceneAssetAnimationClip {
  readonly index: number;
  readonly name?: string;
  readonly startTime: number;
  readonly duration: number;
}

export interface TerraSceneInstanceAnimation {
  readonly clipIndex: number;
  readonly elapsedSeconds: number;
  readonly loop?: boolean;
}

export interface TerraSceneInstanceCreate {
  readonly id: string;
  readonly asset: TerraSceneAssetHandle;
  /** Follow this scene node and its ancestors. Exclusive with worldMatrix and animation. */
  readonly node?: Node;
  readonly worldMatrix?: ArrayLike<number>;
  readonly animation?: TerraSceneInstanceAnimation;
  /** Permit the display cutout on this static or rigid scene instance. */
  readonly cameraCutout?: boolean;
}

export interface TerraSceneInstanceChanges {
  readonly creates?: readonly TerraSceneInstanceCreate[];
  readonly updates?: readonly {
    readonly handle: TerraSceneInstanceHandle;
    readonly worldMatrix?: ArrayLike<number>;
    readonly animation?: TerraSceneInstanceAnimation;
  }[];
  readonly removes?: readonly TerraSceneInstanceHandle[];
}

export interface SceneAssetLimits {
  readonly maxSceneCpuBytes: number;
  readonly maxSceneGpuBytes: number;
  readonly maxSceneTextureBytes: number;
  readonly maxDrawCount: number;
}

interface SceneAssetSizes { cpu: number; gpu: number; texture: number }

export interface SceneAssetDestination {
  readonly signal?: AbortSignal;
  readonly limits: SceneAssetLimits;
  readonly planSourceGeometry: ReturnType<typeof createMixedSourceCache>['plan'];
  prepare(scene: ActiveScene, bytes: SceneAssetSizes): Promise<void>;
  publish(scene: ActiveScene, bytes: SceneAssetSizes): void;
}

interface Asset {
  readonly handle: TerraSceneAssetHandle;
  readonly scene: ActiveScene;
  readonly bytes: SceneAssetSizes;
  readonly lod?: ReadonlyMap<DrawPrimitive, MixedLodGeometry>;
  readonly lodBytes: number;
  readonly localModels: readonly Float32Array[];
  readonly opaqueFactors: ReadonlyMap<number, Float32Array>;
  references: number;
  retiring?: true;
}

interface MixedDraw extends DrawPrimitive {
  preparedModelMirrored: boolean;
}

interface Instance {
  readonly handle: TerraSceneInstanceHandle;
  readonly asset: Asset;
  readonly slots: readonly number[];
  readonly draws: readonly MixedDraw[];
  readonly root: Float32Array;
  /** For one identity-local draw the first 16 model words are also the placed root. */
  readonly rootModelSlot?: number;
  pendingRoot?: Float32Array;
  pendingModels?: Float32Array[];
  poseRevision?: number;
  readonly cameraCutout: boolean;
  readonly animation?: Required<TerraSceneInstanceAnimation>;
}

export interface MixedAnimatedInstance {
  readonly scene: ActiveScene & { morphSkin: NonNullable<ActiveScene['morphSkin']> };
  readonly root: Float32Array;
  readonly animation: Required<TerraSceneInstanceAnimation>;
}

const startingPose = Object.freeze({ clipIndex: 0, elapsedSeconds: 0, loop: false });

const identity = mat4.create();
const cpuBytesPerSlot = 512;
const translationDirty = 1;
const modelDirty = 2;
const materialDirty = 4;

function validId(id: unknown): id is string {
  return typeof id === 'string' && id.trim().length > 0 && id.length <= 256;
}

function fail(message: string): never {
  throw new TerraStaticGlbRendererError(message);
}

export function mixedSceneModelStride(device: GPUDevice): number {
  const alignment = device.limits.minUniformBufferOffsetAlignment;
  return Math.ceil(MODEL_BYTES / alignment) * alignment;
}

/** Owns model slots. Geometry, material groups and textures belong to resident assets. */
export function createStaticRendererMixedScene(
  device: GPUDevice, layouts: RendererLayouts, capacity: number, limits: SceneAssetLimits,
  lifetime: StaticRendererGpuLifetime, retire: (scene: ActiveScene) => Promise<void>,
  pipelines?: MixedSceneBatchPipelines,
  gpuFrustumCulling?: true,
  gpuLod?: { readonly pixelTolerance: number; readonly maxBytes: number },
  directionalShadow = false,
) {
  const sourceCache = createMixedSourceCache();
  const lodCache = gpuLod ? createMixedLodCache() : undefined;
  const stride = mixedSceneModelStride(device);
  const modelBytes = capacity * stride;
  const batches = pipelines ? createMixedSceneBatches(device, capacity, pipelines, stride, gpuFrustumCulling, gpuLod?.pixelTolerance,
    () => remaining().maxSceneGpuBytes) : undefined;
  const poolCpuBytes = capacity * (cpuBytesPerSlot + (directionalShadow ? MODEL_BYTES + 32 : 0)) +
    (batches ? modelBytes + batches.cpuBytes + capacity * (64 + MODEL_BYTES + 32) : 0);
  let staging: Float32Array<ArrayBuffer> | undefined;
  const assets = new Map<string, Asset>();
  const instances = new Map<string, Instance>();
  const nodePlacements = new Map<TerraSceneInstanceHandle, NodePlacement>();
  const nodeUpdates: NodePlacement[] = [];
  let hierarchy: ReturnType<typeof createNodeHierarchy>;
  let hierarchyCheckedAt = -1;
  let syncedTopology = -1, syncedLocals = -1;
  let hierarchyPipeline: GPUComputePipeline | undefined;
  const animatedInstances = new Map<string, MixedAnimatedInstance>();
  const dirty = new Map<number, Float32Array<ArrayBuffer>>();
  const dirtySlots = new Uint8Array(batches ? capacity : 0);
  let firstDirty = capacity, lastDirty = -1, dirtyCount = 0;
  const strideFloats = stride / 4;
  const poseTargets: Instance[] = [];
  const poseKinds = new Uint8Array(batches ? capacity : 0);
  const translations = new Float32Array(batches ? capacity * 3 : 0);
  const composed = mat4.create();
  let poseRevision = 0;
  let applying = false;
  const shadowModels = directionalShadow ? new Map<number, Float32Array<ArrayBuffer>>() : undefined;
  let shadowRevision = 0;
  const free: number[] = [];
  const groups: GPUBindGroup[] = [];
  let modelBuffer: GPUBuffer | undefined;
  let nextSlot = 0;
  let assetGeneration = 0;
  let instanceGeneration = 0;
  let drawCount = 0;
  let triangleCount = 0;
  let draws: DrawPrimitive[] = [];
  let gpuPoses: ReturnType<typeof createMixedGpuPoseStreams> | undefined;
  const indexBySlot = new Int32Array(capacity);
  const drawScene = {
    get draws() { return draws; },
    hasBlend: false,
    worldOverrides: new Map<DrawPrimitive['instance'], Float32Array>(),
  };

  function remaining(): SceneAssetLimits {
    let maxSceneCpuBytes = limits.maxSceneCpuBytes - poolCpuBytes - nodePlacements.size * 128 - (hierarchy?.cpuBytes ?? 0) - (gpuPoses?.cpuBytes ?? 0);
    let maxSceneGpuBytes = limits.maxSceneGpuBytes - modelBytes - (hierarchy?.gpuBytes ?? 0) - (batches?.gpuBytes ?? 0) - (gpuPoses?.bytes ?? 0) - (lodCache?.levels.gpuBytes ?? 0) - sourceCache.gpuBytes;
    let maxSceneTextureBytes = limits.maxSceneTextureBytes;
    for (const { bytes } of assets.values()) {
      maxSceneCpuBytes -= bytes.cpu;
      maxSceneGpuBytes -= bytes.gpu;
      maxSceneTextureBytes -= bytes.texture;
    }
    return { maxSceneCpuBytes, maxSceneGpuBytes, maxSceneTextureBytes, maxDrawCount: capacity };
  }

  async function prepareModels(): Promise<void> {
    if (modelBuffer) return;
    if (!Number.isSafeInteger(modelBytes) || modelBytes > device.limits.maxBufferSize ||
        modelBytes + (batches?.gpuBytes ?? 0) >= limits.maxSceneGpuBytes || poolCpuBytes >= limits.maxSceneCpuBytes ||
        (batches && modelBytes > device.limits.maxStorageBufferBindingSize)) {
      fail('Mixed scene draw capacity exceeds its resource budget');
    }
    const scopes: ErrorScopeStack = { count: 0 };
    let buffer: GPUBuffer | undefined;
    try {
      device.pushErrorScope('out-of-memory'); scopes.count++;
      device.pushErrorScope('validation'); scopes.count++;
      buffer = device.createBuffer({ label: 'Terra mixed scene models', size: modelBytes,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST | (batches ? GPUBufferUsage.STORAGE : 0) });
      if (batches) {
        staging = new Float32Array(modelBytes / Float32Array.BYTES_PER_ELEMENT);
        batches.prepare(buffer);
      } else {
        for (let slot = 0; slot < capacity; slot++) groups.push(createModelGroup(buffer, slot));
      }
      const errors = await lifetime.raceDeviceLoss(popErrorScopes(device, scopes));
      const first = errors.find(error => error !== null);
      if (first) fail('Mixed scene models could not be prepared: ' + first.message);
      modelBuffer = buffer;
    } finally {
      if (scopes.count) await popErrorScopes(device, scopes).catch(() => undefined);
      if (!modelBuffer) {
        groups.length = 0;
        batches?.dispose();
        staging = undefined;
        buffer?.destroy();
      }
    }
  }

  // Direct fallback and shadow passes request these bindings on first use.
  function createModelGroup(buffer: GPUBuffer, slot: number) {
    return device.createBindGroup({ label: 'Terra mixed scene model ' + slot, layout: layouts.model,
      entries: [{ binding: 0, resource: { buffer, offset: slot * stride, size: MODEL_BYTES } }] });
  }

  function modelGroupAt(slot: number) {
    return groups[slot] ??= createModelGroup(modelBuffer!, slot);
  }

  function markDirty(slot: number, kind = modelDirty) {
    const previous = dirtySlots[slot]!;
    dirtySlots[slot] = previous | kind;
    if (previous) return;
    dirtyCount++;
    firstDirty = Math.min(firstDirty, slot);
    lastDirty = Math.max(lastDirty, slot);
  }

  function resetHierarchy() {
    if (hierarchy) {
      // The GPU may have advanced past the CPU mirror. Restore every surviving row on fallback.
      for (const { handle, slot: modelSlot } of hierarchy.gpuPlacements) {
        const slot = modelSlot!;
        const draw = instances.get(handle.id)!.draws[0]!;
        const mirrored = staging![slot * strideFloats + 32]! < 0;
        if (draw.preparedModelMirrored !== mirrored) { draw.preparedModelMirrored = mirrored; batches!.invalidate(); }
        markDirty(slot);
      }
      hierarchy.dispose();
      hierarchy = undefined;
    }
    hierarchyCheckedAt = -1;
    syncedTopology = -1;
  }

  function syncNodes() {
    if (!nodePlacements.size) return;
    const topology = getNodeHierarchyRevision(), locals = getNodeLocalRevision();
    if (syncedTopology === topology && syncedLocals === locals) return;
    syncNodePlacements();
    // Only advance after both CPU validation and GPU uploads succeed.
    syncedTopology = topology;
    syncedLocals = locals;
  }

  function syncNodePlacements() {
    if (hierarchy && !hierarchy.sync(markDirty)) resetHierarchy();
    if (!hierarchy && batches && !shadowModels && modelBuffer && hierarchyCheckedAt !== getNodeHierarchyRevision()) {
      hierarchy = createNodeHierarchy(device, modelBuffer, stride, nodePlacements, remaining(), hierarchyPipeline);
      hierarchyCheckedAt = getNodeHierarchyRevision();
      if (hierarchy) {
        hierarchyPipeline = hierarchy.pipeline;
        for (const { handle } of hierarchy.gpuPlacements) {
          const draw = instances.get(handle.id)!.draws[0]!;
          if (draw.preparedModelMirrored) {
            draw.preparedModelMirrored = false;
            batches.invalidate();
          }
        }
        hierarchy.sync();
      }
    }
    if (hierarchy && !hierarchy.cpuPlacements.length) return;
    nodeUpdates.length = 0;
    for (const placement of hierarchy?.cpuPlacements ?? nodePlacements.values()) {
      if (placement.worldRevision === placement.node[nodeWorldRevision]) continue;
      placement.node.getWorldMatrix(placement.worldMatrix);
      nodeUpdates.push(placement);
    }
    if (nodeUpdates.length) {
      if (staging) applyRigidPoses(nodeUpdates, staging);
      else apply({ updates: nodeUpdates });
      for (const placement of nodeUpdates) placement.worldRevision = placement.node[nodeWorldRevision];
    }
  }

  function allocatePendingRoot(instance: Instance): Float32Array {
    if (instance.rootModelSlot === undefined) return new Float32Array(16);
    const record = new Float32Array(MODEL_BYTES / 4);
    instance.pendingModels = [record];
    return record.subarray(0, 16);
  }

  // Stage every pose before changing the live mirror, winding or visibility.
  function applyRigidPoses(updates: NonNullable<TerraSceneInstanceChanges['updates']>, mirror: Float32Array) {
    const revision = ++poseRevision;
    const count = updates.length;
    for (let i = 0; i < count; i++) {
      const update = updates[i]!;
      const handle = update?.handle;
      let instance: Instance | undefined = poseTargets[i];
      if (!instance || instance.handle !== handle) {
        instance = instances.get(handle?.id);
        if (!instance || instance.handle !== handle) fail('Stale or foreign scene instance handle');
        poseTargets[i] = instance;
      }
      if (gpuPoses?.has(handle)) fail('Release the GPU pose binding before editing its base transform');
      if (instance.poseRevision === revision) fail('Duplicate scene instance operation');
      instance.poseRevision = revision;
      if (update.animation !== undefined) fail('Only skinned scene instances accept animation');
      const matrix = update.worldMatrix;
      if (!matrix) fail('Scene instance update is empty');
      if (matrix.length !== 16) fail('scene instance world matrix must contain exactly 16 values');
      const root = instance.root;
      // Translation preserves both the normal matrix and the winding of the existing draw.
      const rootModelSlot = instance.rootModelSlot;
      if (matrix instanceof Float32Array && rootModelSlot !== undefined &&
          matrix[0] === root[0] && matrix[1] === root[1] && matrix[2] === root[2] && matrix[3] === 0 &&
          matrix[4] === root[4] && matrix[5] === root[5] && matrix[6] === root[6] && matrix[7] === 0 &&
          matrix[8] === root[8] && matrix[9] === root[9] && matrix[10] === root[10] && matrix[11] === 0 && matrix[15] === 1) {
        const x = matrix[12]!, y = matrix[13]!, z = matrix[14]!;
        if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) fail('Scene instance translation must be finite');
        poseKinds[i] = Number(x !== root[12] || y !== root[13] || z !== root[14]);
        translations[3*i] = x; translations[3*i+1] = y; translations[3*i+2] = z;
        continue;
      }

      const next = instance.pendingRoot ??= allocatePendingRoot(instance);
      let changed = false;
      if (rootModelSlot !== undefined && matrix instanceof Float32Array) {
        // Equal and translation-only poses have already been handled. Validate the owned copy before publication.
        next.set(matrix);
        if (!hasFiniteMat4Values(next)) fail('Scene instance matrix must contain finite Float32 values');
        changed = true;
      } else {
        for (let c = 0; c < 16; c++) {
          const value = matrix[c];
          if (typeof value !== 'number' || !Number.isFinite(Math.fround(value))) fail('Scene instance matrix must contain finite Float32 values');
          next[c] = value;
          if (next[c] !== root[c]) changed = true;
        }
      }
      if (next[3] !== 0 || next[7] !== 0 || next[11] !== 0 || next[15] !== 1) fail('Scene instance world matrix must be affine');
      poseKinds[i] = changed ? 2 : 0;
      if (!changed) continue;
      if (rootModelSlot !== undefined) {
        const record = instance.pendingModels![0]!;
        writeModelFlags(record, writeFiniteInverseTranspose3x3(next, record, 16), instance.cameraCutout);
        continue;
      }
      const records = instance.pendingModels ??= instance.slots.map(() => new Float32Array(MODEL_BYTES / 4));
      for (let j = 0; j < records.length; j++) {
        const local = instance.asset.localModels[j]!;
        const world = local === identity ? next : mat4.multiply(composed, next, local);
        packModelInto(world, records[j]!, instance.cameraCutout);
      }
    }

    let moved = false, windingChanged = false;
    for (let i = 0; i < count; i++) {
      const kind = poseKinds[i];
      if (!kind) continue;
      const instance = poseTargets[i]!;
      moved = true;
      if (kind === 1) {
        const slot = instance.rootModelSlot!;
        for (let axis = 0; axis < 3; axis++) instance.root[12 + axis] = translations[3*i + axis]!;
        markDirty(slot, translationDirty);
      } else {
        if (instance.rootModelSlot === undefined) instance.root.set(instance.pendingRoot!);
        for (let j = 0; j < instance.slots.length; j++) {
          const slot = instance.slots[j]!, packed = instance.pendingModels![j]!;
          const draw = instance.draws[j]!, mirrored = packed[32]! < 0;
          if (draw.preparedModelMirrored !== mirrored) windingChanged = true;
          draw.preparedModelMirrored = mirrored;
          mirror.set(packed, slot * strideFloats);
          markDirty(slot);
        }
      }
    }
    if (moved) {
      batches!.invalidateModels();
      if (shadowModels) shadowRevision++;
      if (windingChanged) batches!.invalidate();
    }
  }

  function apply(changes: TerraSceneInstanceChanges): readonly TerraSceneInstanceHandle[] {
    if (!changes || typeof changes !== 'object') fail('Invalid mixed scene batch');
    const { creates = [], updates = [], removes = [] } = changes;
    if (![creates, updates, removes].every(Array.isArray) ||
        creates.length + updates.length + removes.length > capacity * 2) fail('Mixed scene batch exceeds capacity');

    if (!creates.length && !removes.length && staging && !animatedInstances.size) {
      applyRigidPoses(updates, staging);
      return [];
    }
    const touched = new Set<string>();
    function lookup(handle: TerraSceneInstanceHandle): Instance {
      const instance = instances.get(handle?.id);
      if (!instance || instance.handle !== handle) fail('Stale or foreign scene instance handle');
      if (touched.has(handle.id)) fail('Duplicate scene instance operation');
      touched.add(handle.id);
      return instance;
    }

    const resolvedRemoves = Array.from(removes, lookup);
    const removeIds = new Set(resolvedRemoves.map(instance => instance.handle.id));
    const resolvedUpdates = Array.from(updates, update => {
      const instance = lookup(update?.handle);
      if (gpuPoses?.has(instance.handle)) fail('Release the GPU pose binding before editing its base transform');
      if (update.worldMatrix === undefined && update.animation === undefined) fail('Scene instance update is empty');
      return { instance, matrix: update.worldMatrix === undefined ? instance.root : update.worldMatrix, animation: update.animation };
    });
    const createIds = new Set<string>();
    let removedAssets: Set<Asset> | undefined;
    let addedAnimatedAssets: Set<Asset> | undefined;
    let targetDraws = drawCount - resolvedRemoves.reduce((sum, instance) => sum + instance.slots.length, 0);
    const resolvedCreates = Array.from(creates, create => {
      if (!validId(create?.id) || createIds.has(create.id) ||
          (instances.has(create.id) && !removeIds.has(create.id))) fail('Invalid or duplicate scene instance ID');
      createIds.add(create.id);
      if (create.node !== undefined && (!(create.node instanceof Node) || create.worldMatrix !== undefined || create.animation !== undefined)) {
        fail('A scene node placement requires a Node and owns its transform');
      }
      const asset = assets.get(create.asset?.id);
      if (!asset || asset.handle !== create.asset || asset.retiring) fail('Stale or foreign scene asset handle');
      if (asset.scene.morphSkin) {
        if (create.node) fail('Scene node placements require rigid assets');
        addedAnimatedAssets ??= new Set<Asset>();
        if (asset.references) removedAssets ??= new Set(resolvedRemoves.map(instance => instance.asset));
        if (addedAnimatedAssets.has(asset) || (asset.references && !removedAssets?.has(asset))) {
          fail('An animated scene asset supports one live placement');
        }
        addedAnimatedAssets.add(asset);
      }
      targetDraws += asset.scene.draws.length;
      return { create, asset };
    });
    if (targetDraws > capacity) fail('Mixed scene draw capacity exceeded');
    const netNodes = resolvedCreates.filter(({ create }) => create.node).length -
      resolvedRemoves.filter(instance => nodePlacements.has(instance.handle)).length;
    if (netNodes > 0 && netNodes * 128 > remaining().maxSceneCpuBytes) fail('Scene node placements exceed the scene budget');
    if (instanceGeneration + creates.length > Number.MAX_SAFE_INTEGER) fail('Scene instance generations exhausted');
    if (!creates.length && !updates.length && !removes.length) return [];

    const structural = resolvedCreates.length > 0 || resolvedRemoves.length > 0;
    const recycled = structural ? [...free, ...resolvedRemoves.flatMap(instance => instance.slots)] : free;
    let used = nextSlot, generation = instanceGeneration;
    const writes = new Map<number, Float32Array<ArrayBuffer>>();
    function build(handle: TerraSceneInstanceHandle, asset: Asset, slots: readonly number[], input: ArrayLike<number>,
      cameraCutout: boolean, requestedAnimation?: TerraSceneInstanceAnimation): Instance {
      const root = matrixF32(input, 'scene instance world matrix');
      if (root[3] !== 0 || root[7] !== 0 || root[11] !== 0 || root[15] !== 1) fail('Scene instance world matrix must be affine');
      if (asset.scene.morphSkin) {
        if (!(determinant3x3(root) > 1e-12)) fail('Animated scene instance matrix must be positive and nonsingular');
        const pose = requestedAnimation === undefined ? startingPose : requestedAnimation;
        if (!pose || !Number.isSafeInteger(pose.clipIndex) || !asset.scene.morphSkin.clips[pose.clipIndex] ||
            !Number.isFinite(pose.elapsedSeconds) || pose.elapsedSeconds < 0 ||
            (pose.loop !== undefined && typeof pose.loop !== 'boolean')) fail('Invalid scene instance animation');
        const { clipIndex, elapsedSeconds, loop = false } = pose;
        return { handle, asset, slots, root, cameraCutout: false, animation: { clipIndex, elapsedSeconds, loop }, draws: [] };
      }
      if (requestedAnimation !== undefined) fail('Only skinned scene instances accept animation');
      const model = new Float32Array(16);
      const instanceDraws = asset.scene.draws.map((source, index) => {
        mat4.multiply(model, root, asset.localModels[index]!);
        const materialId = source.primitive.materialIndex;
        const attributes = source.primitive.attributes;
        const factors = !cameraCutout && !attributes.COLOR_0 && !attributes.TANGENT && materialId !== undefined
          ? asset.opaqueFactors.get(materialId) : undefined;
        const packed = new Float32Array((factors ? INSTANCE_MATERIAL_BYTES : MODEL_BYTES) / 4);
        packModelInto(model, packed, cameraCutout);
        if (factors) packed.set(factors, MODEL_BYTES / 4);
        if (!packed.every(Number.isFinite)) fail('Scene instance model exceeds Float32 range');
        const slot = slots[index]!;
        writes.set(slot, packed);
        const material = source.primitive.materialIndex === undefined ? undefined : asset.scene.parsed.materials[source.primitive.materialIndex];
        return { ...source, modelBuffer: modelBuffer!, get modelGroup() { return modelGroupAt(slot); },
          preparedModelMirrored: determinant3x3(model) < 0, mixedModelSlot: slot, mixedLod: asset.lod?.get(source),
          mixedUntexturedOpaque: pipelines?.instanceMaterials ? !!factors : material === undefined || (material.alphaMode === 'OPAQUE' && !material.textureInfos),
          mixedMask: material?.alphaMode === 'MASK' };
      });
      if (staging && slots.length === 1 && asset.localModels[0] === identity) {
        const slot = slots[0]!, offset = slot * strideFloats;
        // Publication writes the staged record after all validation. The view then follows every committed pose.
        return { handle, asset, slots, root: staging.subarray(offset, offset + 16), rootModelSlot: slot, cameraCutout, draws: instanceDraws };
      }
      return { handle, asset, slots, root, cameraCutout, draws: instanceDraws };
    }

    const refreshed = resolvedUpdates.map(({ instance, matrix, animation }) =>
      build(instance.handle, instance.asset, instance.slots, matrix, instance.cameraCutout,
        animation === undefined ? instance.animation : animation));
    const additions = resolvedCreates.map(({ create, asset }) => build(
      Object.freeze({ kind: 'instance', id: create.id, generation: ++generation }),
      asset, asset.scene.draws.map(() => recycled.pop() ?? used++), create.node?.worldMatrix ?? create.worldMatrix ?? identity,
      create.cameraCutout === true, create.animation,
    ));

    // CPU validation is complete. GPU writes are ordered with the next frame.
    poseTargets.length = 0;
    if (structural && (nodePlacements.size || netNodes)) { resetHierarchy(); nodeUpdates.length = 0; }
    if (structural || refreshed.some((instance, i) => instance.draws.some((draw, j) =>
      draw.preparedModelMirrored !== resolvedUpdates[i]!.instance.draws[j]!.preparedModelMirrored))) batches?.invalidate();
    for (const instance of resolvedRemoves) {
      gpuPoses?.remove(instance.handle);
      nodePlacements.delete(instance.handle);
      instances.delete(instance.handle.id);
      animatedInstances.delete(instance.handle.id);
      instance.asset.references--;
      for (const slot of instance.slots) {
        dirty.delete(slot);
        if (dirtySlots[slot]) { dirtySlots[slot] = 0; dirtyCount--; }
        shadowModels?.delete(slot);
      }
      triangleCount -= instance.asset.scene.sourceTriangleInstances;
    }
    function publishInstance(instance: Instance) {
      instances.set(instance.handle.id, instance);
      const scene = instance.asset.scene;
      if (instance.animation && scene.morphSkin) {
        animatedInstances.set(instance.handle.id, {
          scene: scene as MixedAnimatedInstance['scene'], root: instance.root, animation: instance.animation,
        });
      }
    }
    for (const instance of refreshed) publishInstance(instance);
    for (const [index, instance] of additions.entries()) {
      const node = resolvedCreates[index]!.create.node;
      if (node) nodePlacements.set(instance.handle, { node, handle: instance.handle, slot: instance.rootModelSlot, worldMatrix: mat4.create() });
      publishInstance(instance);
      instance.asset.references++;
      triangleCount += instance.asset.scene.sourceTriangleInstances;
    }
    for (const [slot, data] of writes) {
      if (staging) {
        const offset = slot * strideFloats;
        staging.set(data, offset);
        markDirty(slot, data.byteLength > MODEL_BYTES ? modelDirty | materialDirty : modelDirty);
        if (shadowModels) shadowModels.set(slot, staging.subarray(offset, offset + data.length));
      } else {
        dirty.set(slot, data);
        shadowModels?.set(slot, data);
      }
    }
    if (shadowModels) shadowRevision++;
    if (writes.size) batches?.invalidateModels();
    if (structural) {
      free.length = 0;
      for (const slot of recycled) free.push(slot);
    }
    nextSlot = used;
    instanceGeneration = generation;
    drawCount = targetDraws;
    if (structural) {
      draws = [];
      for (const instance of instances.values()) for (const [index, draw] of instance.draws.entries()) {
        indexBySlot[instance.slots[index]!] = draws.length;
        draws.push(draw);
      }
    } else {
      for (const instance of refreshed) for (const [index, draw] of instance.draws.entries()) {
        draws[indexBySlot[instance.slots[index]!]!] = draw;
      }
    }
    return additions.map(instance => instance.handle);
  }

  // Build snapshots only on explicit CPU queries. Draws sharing a mesh node share its placed transform.
  function queryMeshes(includeDraws: boolean, skipGpuPoses = false) {
    const meshes: TerraStaticGlbRendererInstance[] = [];
    const sourceDraws: MixedDraw[] = [];
    const meshForDraw: TerraStaticGlbRendererInstance[] = [];
    for (const placement of instances.values()) {
      if (skipGpuPoses && gpuPoses?.has(placement.handle)) continue;
      if (placement.animation || gpuPoses?.has(placement.handle)) {
        fail('Mixed CPU scene queries require rigid CPU-authored poses');
      }
      const root = nodePlacements.get(placement.handle)?.node.worldMatrix ?? placement.root;
      const bySource = new Map<DrawPrimitive['instance'], TerraStaticGlbRendererInstance>();
      for (const mesh of placement.asset.scene.scene.meshInstances) {
        const worldMatrix = mat4.multiply(mat4.create(), root, matrixF32(mesh.node.worldMatrix, 'asset node world matrix'));
        const snapshot = Object.freeze({ instanceIndex: meshes.length, sceneInstanceHandle: placement.handle,
          nodeIndex: mesh.nodeIndex, meshIndex: mesh.meshIndex, worldMatrix });
        meshes.push(snapshot);
        if (includeDraws) bySource.set(mesh, snapshot);
      }
      if (includeDraws) for (const draw of placement.draws) {
        sourceDraws.push(draw);
        meshForDraw.push(bySource.get(draw.instance)!);
      }
    }
    return { meshes, sourceDraws, meshForDraw };
  }

  function lookupAsset(handle: TerraSceneAssetHandle): Asset {
    const asset = assets.get(handle?.id);
    if (!asset || asset.handle !== handle || asset.retiring) fail('Stale or foreign scene asset handle');
    return asset;
  }

  return {
    getDirectDrawScene(instanced: boolean) {
      if (!instanced) return drawScene;
      const remainder = batches?.directDraws;
      return remainder?.length ? { ...drawScene, draws: remainder } : undefined;
    },
    getInstances() { return Object.freeze(queryMeshes(false).meshes); },
    getWorldBounds() {
      const { sourceDraws, meshForDraw } = queryMeshes(true, true);
      const rigid = getTerraSourceDrawBounds(sourceDraws, (_, index) => meshForDraw[index]!.worldMatrix);
      if (!gpuPoses?.bytes) return rigid;
      const min: [number, number, number] = rigid ? [...rigid.min] : [Infinity, Infinity, Infinity];
      const max: [number, number, number] = rigid ? [...rigid.max] : [-Infinity, -Infinity, -Infinity];
      gpuPoses.expandWorldBounds(min, max);
      return Object.freeze({ min: Object.freeze(min), max: Object.freeze(max) });
    },
    pickRay(origin: ArrayLike<number>, direction: ArrayLike<number>) {
      const { sourceDraws, meshForDraw } = queryMeshes(true);
      return pickTerraSourceDraws(sourceDraws, origin, direction, draw => !draw.blend && !draw.mixedMask,
        (_, index) => meshForDraw[index]!.worldMatrix, (_, index) => {
          const { instanceIndex, nodeIndex, sceneInstanceHandle } = meshForDraw[index]!;
          return { instanceIndex, nodeIndex, sceneInstanceHandle };
        });
    },
    get drawCount() { return drawCount; },
    get animatedCount() { return animatedInstances.size; },
    get animatedInstances(): Iterable<MixedAnimatedInstance> { return animatedInstances.values(); },
    get triangleCount() { return triangleCount; },
    destination(id: string, signal?: AbortSignal) {
      if (!validId(id) || assets.has(id)) fail('Invalid or duplicate scene asset ID');
      if (assets.size >= 1024) fail('Mixed scene resident asset count exceeded');
      if (assetGeneration >= Number.MAX_SAFE_INTEGER) fail('Scene asset generations exhausted');
      const available = remaining();
      const handle = Object.freeze({ kind: 'asset', id, generation: assetGeneration + 1 } as const);
      let lod: Awaited<ReturnType<typeof prepareMixedSceneLods>> | undefined;
      const destination: SceneAssetDestination = {
        signal, limits: available, planSourceGeometry: sourceCache.plan,
        async prepare(scene, bytes) {
          await prepareModels();
          if (!gpuLod || !lodCache || scene.morphSkin) return;
          const remainingLod = gpuLod.maxBytes - lodCache.levels.gpuBytes - [...assets.values()].reduce((sum, asset) => sum + asset.lodBytes, 0);
          lod = await prepareMixedSceneLods(device, scene, lifetime, lodCache,
            Math.min(remainingLod, remaining().maxSceneGpuBytes - bytes.gpu),
            available.maxSceneCpuBytes - bytes.cpu, signal);
        },
        publish(scene, bytes) {
          if (!scene.draws.length) fail('Scene asset has no renderable geometry');
          const localModels = scene.draws.map(draw => {
            const local = matrixF32(draw.instance.node.worldMatrix, 'asset node world matrix');
            return local.every((v, i) => v === identity[i]) ? identity : local;
          });
          const opaqueFactors = new Map<number, Float32Array>();
          if (pipelines?.instanceMaterials) for (const draw of scene.draws) {
            const index = draw.primitive.materialIndex;
            if (index === undefined || opaqueFactors.has(index) || draw.transmission || usesExtendedDirectMaterial(draw)) continue;
            const material = scene.parsed.materials[index]!;
            const slot = scene.source.kind === 'programmatic' ? scene.source.materialSlots.get(index) : undefined;
            if (material.alphaMode !== 'OPAQUE' || material.textureInfos || (slot && Object.keys(slot.textures).length)) continue;
            const row = packMaterial(material).slice(0, INSTANCE_MATERIAL_FLOATS);
            if (slot) row[11] = slot.normalScale;
            opaqueFactors.set(index, row);
          }
          const lodBytes = lod?.gpuBytes ?? 0;
          const reserved = { ...bytes, gpu: bytes.gpu + lodBytes, cpu: bytes.cpu + localModels.length * 64 + opaqueFactors.size * INSTANCE_MATERIAL_FLOATS * Float32Array.BYTES_PER_ELEMENT };
          const current = remaining();
          if (reserved.cpu > current.maxSceneCpuBytes || reserved.gpu > current.maxSceneGpuBytes ||
              reserved.texture > current.maxSceneTextureBytes) fail('Scene asset exceeds the remaining resource budget');
          assets.set(id, { handle, scene, bytes: reserved, lod: lod?.byDraw, lodBytes, localModels, opaqueFactors, references: 0 });
          assetGeneration = handle.generation;
        },
      };
      return { destination, handle };
    },
    bindGpuPoses(handles: readonly TerraSceneInstanceHandle[], source: TerraSceneGpuPoseSource, assertReady: () => void) {
      if (!batches || !staging || !modelBuffer) fail('GPU poses require resident instanced scene models');
      gpuPoses ??= createMixedGpuPoseStreams(device, stride, lifetime, handle => {
        const instance = instances.get(handle?.id);
        return instance?.handle === handle && !nodePlacements.has(handle) ? instance : undefined;
      }, slot => {
        markDirty(slot);
        batches.invalidateModels();
        if (shadowModels) shadowRevision++;
      });
      return gpuPoses.bind(handles, source, modelBuffer, staging, remaining(), !!shadowModels, assertReady);
    },
    apply(changes: TerraSceneInstanceChanges) {
      if (applying) fail('Cannot change scene instances during another update');
      applying = true;
      try {
        if (nodePlacements.size && Array.isArray(changes?.updates) &&
            changes.updates.some(update => nodePlacements.has(update?.handle))) fail('Edit the bound scene node to change its transform');
        return apply(changes);
      } finally {
        applying = false;
      }
    },
    getAnimationClips(handle: TerraSceneAssetHandle): readonly TerraSceneAssetAnimationClip[] {
      const skin = lookupAsset(handle).scene.morphSkin;
      return skin?.clips.map(clip => {
        const name = skin.clipName(clip.index);
        return { ...clip, ...(name === undefined ? {} : { name }) };
      }) ?? [];
    },
    getNodeTransform(handle: TerraSceneAssetHandle, name: string): Float32Array | null {
      if (typeof name !== 'string' || !name.length) fail('Scene asset node name is required');
      const nodes = lookupAsset(handle).scene.parsed.scene.nodes;
      const matches = nodes.filter(node => node.name === name);
      if (matches.length > 1) fail('Scene asset node name is ambiguous');
      return matches[0] ? new Float32Array(matches[0].worldMatrix) : null;
    },
    flushModels() {
      if (!modelBuffer) return;
      syncNodes();
      if (!staging) {
        for (const [slot, data] of dirty) device.queue.writeBuffer(modelBuffer, slot * stride, data);
        dirty.clear();
        return;
      }
      if (dirtyCount) {
        const writeRun = (first: number, last: number) => {
          // Pose-only updates leave the immutable material vectors beyond the model untouched.
          const begin = first * stride + (dirtySlots[first] === translationDirty ? 48 : 0);
          const lastKind = dirtySlots[last]!;
          const end = last * stride + (lastKind & materialDirty ? INSTANCE_MATERIAL_BYTES : lastKind === translationDirty ? 60 : MODEL_BYTES);
          device.queue.writeBuffer(modelBuffer!, begin, staging!.buffer, begin, end - begin);
        };
        if (dirtyCount === lastDirty - firstDirty + 1) {
          if (dirtyCount > 1 && (dirtySlots[firstDirty]! & modelDirty) && (dirtySlots[lastDirty]! & modelDirty)) {
            const offset = firstDirty * stride;
            device.queue.writeBuffer(modelBuffer, offset, staging.buffer, offset, dirtyCount * stride);
          } else {
            writeRun(firstDirty, lastDirty);
          }
        } else {
          // For scattered CPU poses, resending one clean row can avoid a queue call.
          // A GPU pose stream owns its rows between frames, so never bridge them.
          const bridgeOneSlot = dirtyCount >= 8 && stride <= 256 && !gpuPoses?.bytes && !hierarchy;
          for (let slot = firstDirty; slot <= lastDirty;) {
            if (!dirtySlots[slot]) { slot++; continue; }
            const start = slot++;
            while (slot <= lastDirty) {
              if (dirtySlots[slot]) { slot++; continue; }
              if (bridgeOneSlot && slot < lastDirty && dirtySlots[slot + 1]) { slot += 2; continue; }
              break;
            }
            writeRun(start, slot - 1);
          }
        }
        dirtySlots.fill(0, firstDirty, lastDirty + 1);
      }
      firstDirty = capacity; lastDirty = -1; dirtyCount = 0;
    },
    prepareInstancedFrame(encoder: GPUCommandEncoder, viewProjection: Float32Array, width: number, height: number) {
      if (hierarchy?.encode(encoder)) batches!.invalidateModels();
      if (gpuPoses?.encode(encoder)) {
        batches!.invalidateModels();
        if (shadowModels) shadowRevision++;
      }
      return batches?.prepareFrame(encoder, draws, viewProjection, width, height) ?? false;
    },
    get supportsOpaqueDisplay() { return !!batches?.supportsOpaqueDisplay; },
    markCullSubmitted() { batches?.markSubmitted(); },
    markNodeTransformsSubmitted() { hierarchy?.submitted(); },
    drawInstanced(pass: GPURenderPassEncoder, bounded: boolean, culled: boolean, shadow?: TerraStaticDirectionalShadowResources, state?: MixedColorBundleState) {
      return batches?.draw(pass, bounded, culled, shadow, state);
    },
    get shadowRevision() { return shadowRevision; },
    getShadowBounds() {
      if (!shadowModels) fail('Mixed scene directional shadows are disabled');
      if (!draws.length && !animatedInstances.size) return null;
      const min = [Infinity, Infinity, Infinity], max = [-Infinity, -Infinity, -Infinity];
      for (const draw of draws) {
        const bounds = draw.mixedLod?.bounds ?? primitiveBounds(draw.primitive);
        if (!bounds) fail('Mixed scene shadow bounds require finite source positions');
        expandTerraAffineBounds(min, max, bounds, shadowModels.get(draw.mixedModelSlot!)!);
      }
      const model = mat4.create();
      for (const { scene, root } of animatedInstances.values()) for (const draw of scene.draws) {
        const bounds = primitiveBounds(draw.primitive);
        if (!bounds) continue;
        mat4.multiply(model, root, draw.instance.node.worldMatrix);
        expandTerraAffineBounds(min, max, bounds, model);
      }
      gpuPoses?.expandWorldBounds(min, max);
      return { min, max };
    },
    drawShadowCasters(pass: GPURenderPassEncoder, shadow: TerraStaticDirectionalShadowResources): number {
      const batched = batches?.drawShadowCasters(pass, shadow);
      const remainingDraws = batched === undefined ? draws : batches!.directDraws;
      for (const draw of remainingDraws) {
        const variant = Number(!!draw.preparedModelMirrored) + 2 * Number(draw.doubleSided) + 4 * Number(!!draw.mixedMask);
        if (draw.usesIorSpecularPipeline && shadow.texturedSpecularCasterPipelines) {
          pass.setPipeline(shadow.texturedSpecularCasterPipelines[variant]!);
          pass.setBindGroup(0, shadow.lightMatrixGroup);
          pass.setBindGroup(1, draw.modelGroup);
        } else {
          if (usesExtendedDirectMaterial(draw) || draw.blend || draw.transmission) {
            fail('Mixed scene directional shadows require core OPAQUE/MASK or textured specular materials');
          }
          pass.setPipeline(shadow.indexedCasterPipelines![variant]!);
          pass.setBindGroup(0, shadow.sceneGroup);
          pass.setBindGroup(1, draw.materialGroup);
          pass.setBindGroup(2, draw.modelGroup);
        }
        pass.setVertexBuffer(0, draw.vertex);
        if (draw.uv1Vertex) pass.setVertexBuffer(1, draw.uv1Vertex);
        pass.setIndexBuffer(draw.index, 'uint32');
        pass.drawIndexed(draw.indexCount);
      }
      return (batched ?? 0) + remainingDraws.length;
    },
    async release(handle: TerraSceneAssetHandle) {
      const asset = lookupAsset(handle);
      if (asset.references) fail('Scene asset still has active instances');
      asset.retiring = true;
      await retire(asset.scene);
      assets.delete(handle.id);
    },
    async dispose() {
      lodCache?.worker.dispose();
      gpuPoses?.dispose();
      hierarchy?.dispose();
      nodePlacements.clear();
      nodeUpdates.length = 0;
      instances.clear();
      poseTargets.length = 0;
      animatedInstances.clear();
      dirty.clear();
      shadowModels?.clear();
      draws = [];
      drawCount = triangleCount = 0;
      await Promise.all([...assets.values()].map(asset => retire(asset.scene)));
      assets.clear();
      batches?.dispose();
      modelBuffer?.destroy();
      modelBuffer = undefined;
      staging = undefined;
      groups.length = 0;
    },
  };
}

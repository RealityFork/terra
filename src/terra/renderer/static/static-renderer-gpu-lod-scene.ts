import { createStaticRendererGpuLifetime, type StaticRendererGpuLifetime } from './static-renderer-gpu-lifetime.ts';
import { createTerraLodModelSnapshot, terraLodModelSnapshotWorkspaceBytes, type TerraLodModelSnapshot } from './static-renderer-lod-model-snapshot.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import { hasValidatedQuantizedTangent } from '../../gltf/gltf-quantized-position-provenance.ts';
import type { GltfMaterialDescriptors } from '../../gltf/materials/gltf-materials.ts';
import type { Node } from '../../scene/scene-graph.ts';
import { prepareGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import { createViewerHiZGltfClusterAdapter } from '../../viewer/geometry/viewer-hiz-gltf-cluster-adapter.ts';
import { buildViewerHiZLodGltfDrawBounds } from '../../viewer/geometry/viewer-hiz-lod-gltf-draw-bounds.ts';
import {
  adaptViewerHiZLodDrawItems,
  type ViewerHiZLodDrawItemAdapterReady,
  type ViewerHiZLodDrawItemSnapshot,
} from '../../viewer/geometry/viewer-hiz-lod-draw-item-adapter.ts';
import {
  createViewerHiZLodSceneOwner,
  type ViewerHiZLodSceneLevel,
  type ViewerHiZLodSceneOwner,
} from '../../viewer/geometry/viewer-hiz-lod-scene-owner.ts';
import { ViewerAttributeAwareLodWorkerClient, ViewerAttributeAwareLodWorkerUnsupportedTopologyError,
  ViewerAttributeAwareLodWorkerWorkBudgetExceededError,
  type PreparedAndRepackedAttributeAwareLods } from '../../viewer/geometry/viewer-attribute-aware-lod-worker.ts';
import { ViewerAttributeAwareLodSceneCache, type ViewerAttributeAwareLodSceneGeometry } from '../../viewer/geometry/viewer-attribute-aware-lod-scene-cache.ts';
import { assessViewerAttributeAwareLodEligibility, VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS } from '../../viewer/geometry/viewer-attribute-aware-lod-eligibility.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../../gltf/gltf-attribute-aware-lod-adapter.ts';
import { viewerAttributeAwareLodSphere, viewerAttributeAwareLodTargets } from '../../viewer/geometry/viewer-attribute-aware-lod-runtime.ts';

/** Source geometry and material are borrowed and must outlive the returned owner. */
export interface TerraStaticGpuLodSourceDraw {
  readonly identity: object;
  readonly primitive: StaticPrimitive;
  readonly node: Node;
  /** Effective model matrix, when distinct from the imported node transform. */
  readonly effectiveWorldMatrix?: ArrayLike<number>;
  readonly instanceIdentity: StaticSceneGLB['scene']['meshInstances'][number];
  readonly materialIdentity: object;
  readonly vertexBuffer: GPUBuffer;
  readonly indexBuffer: GPUBuffer;
  /** Borrowed source UV1 stream; required when a selected base/normal/AO slot uses UV1. */
  readonly uv1VertexBuffer?: GPUBuffer;
  readonly uv1VertexCount?: number;
  readonly usesUv1?: boolean;
  readonly indexCount: number;
  readonly doubleSided: boolean;
}

export interface TerraStaticGpuLodBuildInput {
  readonly gpuLifetime?: StaticRendererGpuLifetime;
  readonly parsed: StaticSceneGLB;
  readonly materials: GltfMaterialDescriptors;
  readonly draws: readonly TerraStaticGpuLodSourceDraw[];
  readonly width: number;
  readonly height: number;
  readonly initialClipFromWorld: ArrayLike<number>;
  readonly sceneGeneration: number;
  /** Bounded scene draw cap; default 2048, maximum 4096. */
  readonly maxDrawItems?: number;
  /** Additional scene GPU bytes, including one diagnostics readback, excluding borrowed source buffers. */
  readonly maxGpuBytes: number;
  /** Enable the shared world color pass to encode per-tile selection directly. */
  readonly selectionOnly?: true;
  /** Builds each immutable 144-byte model record when compact instancing is requested. */
  readonly compactModelRecord?: (draw: TerraStaticGpuLodSourceDraw) => Float32Array;
  readonly compactModelLayout?: GPUBindGroupLayout;
  /** Internal GI path: one reduced level per primitive, selected before owner creation. */
  readonly giReducedLevels?: true;
  /** Keep vertex lineage for transferring a streamed world tile's baked Surface GI. */
  readonly surfaceGiVertexMapping?: true;
  /** Internal only: geometry arrays are owned by a detached programmatic scene snapshot. */
  readonly trustedProgrammaticGeometry?: true;
  /** Logical typed-array snapshot workspace cap; excludes JS/GC and callback allocations. Default 2 MiB. */
  readonly maxGpuLodCpuSnapshotBytes?: number;
  /** Must remain true until disposal; false cancels pending setup and invalidates diagnostics. */
  readonly isCurrent: () => boolean;
}

export interface TerraStaticGpuLodGiReducedGeometry {
  readonly drawIdentity: object;
  readonly instanceIdentity: TerraStaticGpuLodSourceDraw['instanceIdentity'];
  readonly primitiveIdentity: StaticPrimitive;
  readonly materialIdentity: object;
  readonly levelIndex: 1;
  readonly vertices: Float32Array;
  readonly indices: Uint32Array;
  readonly worldMatrix: Float32Array;
}

export interface TerraStaticGpuLodSurfaceLevel {
  readonly vertexCount: number;
  readonly sourceVertexToOutputVertex: Uint32Array;
}

export interface TerraStaticGpuLodReady {
  readonly state: 'ready';
  /** Trusted reduced CPU snapshots; present only for the internal GI request. */
  readonly giReducedGeometry?: readonly TerraStaticGpuLodGiReducedGeometry[];
  /** Reduced levels in the GPU buffers' order, excluding the source level. */
  readonly surfaceGiLevels?: ReadonlyMap<StaticPrimitive, readonly TerraStaticGpuLodSurfaceLevel[]>;
  /** Number of unique primitives left source-only after the simplifier work limit. */
  readonly workBudgetSourceOnlyPrimitiveCount: number;
  /** Additional logical GPU bytes, including selector commands and budgeted readback. */
  readonly additionalGpuBytes: number;
  readonly owner: ViewerHiZLodSceneOwner;
  readonly adapter: ViewerHiZLodDrawItemAdapterReady;
  /** Immutable model storage in adapter group/instance order, owned by this scene. */
  readonly compactModelBuffers?: readonly GPUBuffer[];
  /** Immutable CPU source for exactly the uploaded compact model matrices. */
  readonly compactModelSnapshot?: TerraLodModelSnapshot;
  /** Bindings correspond one-to-one to owner.compactBuckets. */
  readonly compactBindings?: readonly GPUBindGroup[];
  /** Indexed by group then instance, suitable for recordIndirect without repeated searches. */
  readonly drawsByGroup: readonly (readonly TerraStaticGpuLodSourceDraw[])[];
  /** Rechecks current source identities, draw order, buffers and world transforms. */
  validateCurrent(draws: readonly TerraStaticGpuLodSourceDraw[]): string | undefined;
  /** Wait before destroying any borrowed source buffers, including on scene replacement. */
  dispose(): Promise<void>;
}

export type TerraStaticGpuLodBuildResult = TerraStaticGpuLodReady | Readonly<{ state: 'fallback'; reason: string; workBudgetSourceOnlyPrimitiveCount: number | null }>;

/** Injectable resource factories for deterministic lifecycle tests. */
export interface TerraStaticGpuLodFactories {
  readonly createWorker: () => Pick<ViewerAttributeAwareLodWorkerClient, 'prepare' | 'dispose'>;
  readonly createCache: (device: GPUDevice, maxBytes: number) => Pick<ViewerAttributeAwareLodSceneCache, 'acquire' | 'dispose'>;
  readonly createOwner: typeof createViewerHiZLodSceneOwner;
}

const gate = Object.freeze({
  enabled: true, directPath: true, staticScene: true, opaqueMaterials: true,
  animationActive: false, skinActive: false, morphActive: false, ssaoActive: false,
  shadowsActive: false, punctualLightsActive: false, clusterActive: false,
  compactActive: false, sourceBuffersStable: true,
});

function fallback(reason: string, workBudgetSourceOnlyPrimitiveCount: number | null = null): TerraStaticGpuLodBuildResult {
  return Object.freeze({ state: 'fallback', reason, workBudgetSourceOnlyPrimitiveCount });
}

/**
 * Use the exact decoded Float32 values sent to the renderer as simplifier
 * attributes. Adapt the bounded POSITION/NORMAL subset and importer-validated
 * quantized tangents; malformed, mutated or mismatched data remain fail-closed.
 */
function decodedQuantizedLodView(primitive: StaticPrimitive): StaticPrimitive {
  if (primitive.positions.length / 3 > VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxVertices ||
      primitive.indices.length / 3 > VIEWER_ATTRIBUTE_AWARE_LOD_LIMITS.maxTriangles) return primitive;
  let attributes = primitive.attributes;
  for (const semantic of ['POSITION', 'NORMAL'] as const) {
    const attribute = attributes[semantic];
    const values = semantic === 'POSITION' ? primitive.positions : primitive.normals;
    if (!attribute || attribute.componentType === 5126 || !values) continue;
    const supported = semantic === 'POSITION'
      ? [5120, 5121, 5122, 5123].includes(attribute.componentType)
      : [5120, 5122].includes(attribute.componentType) && attribute.normalized === true;
    if (!supported || !(attribute.values instanceof Float64Array) ||
        attribute.componentsPerElement !== 3 || attribute.count * 3 !== values.length ||
        attribute.values.length !== values.length) return primitive;
    for (let index = 0; index < values.length; index++) {
      if (!Number.isFinite(values[index]) || Math.fround(attribute.values[index]!) !== values[index]) return primitive;
    }
    if (attributes === primitive.attributes) attributes = { ...attributes };
    attributes[semantic] = { ...attribute, values: Float64Array.from(values), componentType: 5126, normalized: false };
  }
  const tangent = attributes.TANGENT;
  if (tangent && tangent.componentType !== 5126 && hasValidatedQuantizedTangent(primitive)) {
    if (![5120, 5122].includes(tangent.componentType) || !tangent.normalized ||
        tangent.componentsPerElement !== 4 || tangent.count !== primitive.positions.length / 3 ||
        !(tangent.values instanceof Float64Array) || tangent.values.length !== tangent.count * 4) return primitive;
    const values = new Float64Array(tangent.values.length);
    for (let index = 0; index < values.length; index++) {
      const value = tangent.values[index]!;
      if (!Number.isFinite(value) || Math.abs(value) > 1 || (index % 4 === 3 && Math.abs(value) !== 1)) return primitive;
      values[index] = Math.fround(value);
    }
    if (attributes === primitive.attributes) attributes = { ...attributes };
    attributes.TANGENT = { ...tangent, values, componentType: 5126, normalized: false };
  }
  return attributes === primitive.attributes ? primitive : { ...primitive, attributes };
}

/**
 * Build one atomic opt-in candidate. Callers keep direct rendering active until
 * ready, gate unsupported frame features separately, and await this promise
 * before destroying borrowed source buffers even if isCurrent becomes false.
 * Compatible primitives without a reduced level retain their source geometry;
 * if no primitive can be reduced, the whole candidate falls back to direct.
 */
export async function createTerraStaticRendererGpuLodScene(
  device: GPUDevice,
  input: TerraStaticGpuLodBuildInput,
  factories: TerraStaticGpuLodFactories = {
    createWorker: () => new ViewerAttributeAwareLodWorkerClient(),
    createCache: (value, maxBytes) => new ViewerAttributeAwareLodSceneCache(value, {
      maxTotalBytes: maxBytes, maxBytesPerPrimitive: maxBytes,
    }),
    createOwner: createViewerHiZLodSceneOwner,
  },
): Promise<TerraStaticGpuLodBuildResult> {
  const gpuLifetime = input?.gpuLifetime ?? createStaticRendererGpuLifetime(device);
  const maxDrawItems = input?.maxDrawItems ?? 2048;
  if (!!input?.compactModelRecord !== !!input?.compactModelLayout) return fallback('compact model factory and layout must be supplied together');
  if (!Number.isSafeInteger(maxDrawItems) || maxDrawItems < 1 || maxDrawItems > 4096 ||
      !input || !input.parsed || !input.materials || !Array.isArray(input.draws) ||
      input.draws.length < 1 || input.draws.length > maxDrawItems || typeof input.isCurrent !== 'function' ||
      !Number.isSafeInteger(input.maxGpuBytes) || input.maxGpuBytes <= 0) {
    return fallback('invalid or unsupported draw set');
  }
  const maxSnapshotBytes = input.maxGpuLodCpuSnapshotBytes ?? 2 * 1024 * 1024;
  if (!Number.isSafeInteger(maxSnapshotBytes) || maxSnapshotBytes <= 0 ||
      (input.compactModelRecord && terraLodModelSnapshotWorkspaceBytes(input.draws.length) > maxSnapshotBytes)) {
    return fallback('compact model snapshot exceeds CPU workspace budget');
  }
  // Snapshot descriptor fields before the first async step; GPU buffers stay borrowed.
  const draws = input.draws.map(draw => Object.freeze({ ...draw,
    effectiveWorldMatrix: draw.effectiveWorldMatrix === undefined ? undefined : Array.from(draw.effectiveWorldMatrix),
  }));
  const primitiveSet = new Set(input.parsed.primitives);
  const instances = new Set(input.parsed.scene.meshInstances);
  const primitiveCounts = new Map<number, number>();
  for (const primitive of input.parsed.primitives) {
    primitiveCounts.set(primitive.meshIndex, (primitiveCounts.get(primitive.meshIndex) ?? 0) + 1);
  }
  const expectedDrawCount = input.parsed.scene.meshInstances.reduce((count, instance) =>
    count + (primitiveCounts.get(instance.meshIndex) ?? 0), 0);
  if (draws.length !== expectedDrawCount) return fallback('incomplete scene draw set');
  const seenPairs = new Map<TerraStaticGpuLodSourceDraw['instanceIdentity'], Set<StaticPrimitive>>();
  const seen = new Set<object>();
  const byPrimitive = new Map<StaticPrimitive, TerraStaticGpuLodSourceDraw[]>();
  for (const draw of draws) {
    if (!draw || !draw.identity || seen.has(draw.identity) || !draw.instanceIdentity || !draw.materialIdentity ||
        !primitiveSet.has(draw.primitive) || !instances.has(draw.instanceIdentity) ||
        draw.instanceIdentity.node !== draw.node || draw.instanceIdentity.meshIndex !== draw.primitive.meshIndex ||
        !draw.vertexBuffer || !draw.indexBuffer || draw.indexCount !== draw.primitive.indices.length ||
        !Number.isSafeInteger(draw.indexCount) || draw.indexCount < 3 ||
        typeof draw.doubleSided !== 'boolean') return fallback('invalid source draw identity or geometry');
    const pair = seenPairs.get(draw.instanceIdentity) ?? new Set<StaticPrimitive>();
    if (pair.has(draw.primitive)) return fallback('duplicate instance and primitive draw');
    pair.add(draw.primitive);
    seenPairs.set(draw.instanceIdentity, pair);
    seen.add(draw.identity);
    if (input.giReducedLevels && draw.usesUv1) return fallback('GI reduced LOD does not support UV1');
    const list = byPrimitive.get(draw.primitive) ?? [];
    const source = list[0];
    if (source && (draw.vertexBuffer !== source.vertexBuffer || draw.indexBuffer !== source.indexBuffer ||
        draw.usesUv1 !== source.usesUv1 || draw.uv1VertexBuffer !== source.uv1VertexBuffer ||
        draw.uv1VertexCount !== source.uv1VertexCount)) {
      return fallback('shared primitive has inconsistent source buffers');
    }
    list.push(draw);
    byPrimitive.set(draw.primitive, list);
  }
  if ([...byPrimitive.keys()].every(primitive => primitive.indices.length === 3)) {
    return fallback('scene has no reduced LODs', 0);
  }
  const sourceBuffers = new Set<GPUBuffer>();
  for (const draw of draws) {
    sourceBuffers.add(draw.vertexBuffer); sourceBuffers.add(draw.indexBuffer);
    if (draw.usesUv1 && draw.uv1VertexBuffer) sourceBuffers.add(draw.uv1VertexBuffer);
  }
  let sourceBytes = 0;
  for (const buffer of sourceBuffers) {
    if (!Number.isSafeInteger(buffer.size) || buffer.size <= 0) return fallback('invalid source buffer size');
    sourceBytes += buffer.size;
  }
  if (!Number.isSafeInteger(sourceBytes) || !Number.isSafeInteger(sourceBytes + input.maxGpuBytes)) {
    return fallback('GPU budget exceeds safe integer limits');
  }
  let worker: ReturnType<TerraStaticGpuLodFactories['createWorker']> | undefined;
  let cache: ReturnType<TerraStaticGpuLodFactories['createCache']> | undefined;
  const leases: ViewerAttributeAwareLodSceneGeometry[] = [];
  const results: PreparedAndRepackedAttributeAwareLods[] = [];
  let owner: ViewerHiZLodSceneOwner | undefined;
  const compactModelBuffers: GPUBuffer[] = [];
  let committed = false;
  const cleanup = async (): Promise<void> => {
    try {
      if (owner) await owner.dispose();
    } finally {
      if (compactModelBuffers.length) {
        await gpuLifetime.waitForSafeGpuRetirement();
        for (const buffer of compactModelBuffers) { try { buffer.destroy(); } catch { /* Continue cleanup. */ } }
      }
      for (const lease of leases) { try { lease.release(); } catch { /* Continue cleanup. */ } }
      for (const result of results) { try { result.release(); } catch { /* Continue cleanup. */ } }
      try { worker?.dispose(); } finally { cache?.dispose(); }
    }
  };
  try {
    worker = factories.createWorker();
    cache = factories.createCache(device, input.maxGpuBytes);
    if (!input.isCurrent()) return fallback('stale scene');
    const prepared = prepareGltfClusterScene(input.parsed, { maxInstanceClusters: 65_536 });
    const clusterAdapter = createViewerHiZGltfClusterAdapter(prepared);
    const levelsByPrimitive = new Map<StaticPrimitive, readonly ViewerHiZLodSceneLevel[]>();
    const resultByPrimitive = new Map<StaticPrimitive, PreparedAndRepackedAttributeAwareLods>();
    // Candidate-local reuse only for detached programmatic geometry. Material
    // eligibility is still checked independently before consulting this map.
    const programmaticPrepared = new Map<Float32Array, {
      primitive: StaticPrimitive; source: TerraStaticGpuLodSourceDraw;
      result: PreparedAndRepackedAttributeAwareLods; levels: readonly ViewerHiZLodSceneLevel[];
    }>();
    let reducedPrimitiveCount = 0;
    let workBudgetSourceOnlyPrimitiveCount = 0;
    for (const [primitive, primitiveDraws] of byPrimitive) {
      const allTargets = viewerAttributeAwareLodTargets(primitive.indices.length / 3, 'public-coarse');
      const targets = input.giReducedLevels && allTargets.length ? [allTargets[allTargets.length - 1]!] : allTargets;
      const material = primitive.materialIndex === undefined ? input.materials.defaultMaterial :
        input.materials.materials[primitive.materialIndex];
      if (!material) return fallback('primitive lacks supported material');
      const usesUv1 = material.textures.baseColor?.texCoord === 1 || material.textures.normal?.texCoord === 1 ||
        material.textures.occlusion?.texCoord === 1;
      const source = primitiveDraws[0]!;
      if (primitiveDraws.some(draw => (draw.usesUv1 === true) !== usesUv1)) return fallback('LOD UV1 material metadata mismatch');
      if (usesUv1 && (!source.uv1VertexBuffer || !Number.isSafeInteger(source.uv1VertexCount) ||
          source.uv1VertexCount! <= 0 || source.vertexBuffer.size !== source.uv1VertexCount! * 64 ||
          source.uv1VertexBuffer.size !== source.uv1VertexCount! * 8 ||
          (source.uv1VertexBuffer.usage & GPUBufferUsage.VERTEX) === 0)) return fallback('LOD source UV1 buffer is invalid');
      const sourceUv1 = usesUv1 ? { uv1VertexBuffer: source.uv1VertexBuffer!, uv1VertexCount: source.uv1VertexCount! } : {};
      const decodedPrimitive = decodedQuantizedLodView(primitive);
      const { TEXCOORD_1: unusedUv1, ...lodAttributes } = decodedPrimitive.attributes;
      const lodPrimitive = usesUv1 || unusedUv1 === undefined ? decodedPrimitive : { ...decodedPrimitive, attributes: lodAttributes };
      const eligibility = assessViewerAttributeAwareLodEligibility({
        primitive: lodPrimitive, material, isStatic: true, hasAnimation: false, hasSkin: false, morphTargetCount: 0,
        sourceAttributesAreStable: true,
        ...(usesUv1 ? { allowBaseOcclusionUv1: true as const, allowNormalUv1: true as const } : {}),
        // Eligibility requires a nonempty target list; source triangle count
        // validates a one-triangle primitive without asking the worker to reduce it.
        requestedTargets: targets.length ? targets : [primitive.indices.length / 3],
        instanceCount: primitiveDraws.length, maxInstances: maxDrawItems,
      });
      if (!eligibility.eligible && eligibility.reasons.some(reason =>
        reason !== 'geometry-limit-exceeded' && reason !== 'missing-normal' &&
        reason !== 'normal-map-requires-tangent')) {
        return fallback('LOD eligibility: ' + eligibility.reasons.join(', '));
      }
      if (!eligibility.eligible || targets.length === 0) {
        // Keep large, flat-shaded or irreducible primitives on their original
        // source draw while the rest of the scene can still use reduced LODs.
        const source = primitiveDraws[0]!;
        levelsByPrimitive.set(primitive, Object.freeze([{
          geometryIdentity: primitive, sourceLevelIndex: 0, vertexBuffer: source.vertexBuffer, ...sourceUv1,
          indexBuffer: source.indexBuffer, indexFormat: 'uint32', indexCount: source.indexCount,
          triangleCount: source.indexCount / 3, objectSpaceErrorBound: 0,
        }]));
        continue;
      }
      const reusable = input.trustedProgrammaticGeometry && !usesUv1 ? programmaticPrepared.get(primitive.positions) : undefined;
      if (reusable && reusable.primitive.normals === primitive.normals &&
          reusable.primitive.indices === primitive.indices && reusable.primitive.attributes === primitive.attributes &&
          reusable.source.vertexBuffer === source.vertexBuffer && reusable.source.indexBuffer === source.indexBuffer &&
          reusable.source.indexCount === source.indexCount) {
        levelsByPrimitive.set(primitive, reusable.levels);
        resultByPrimitive.set(primitive, reusable.result);
        if (reusable.levels.length > 1) reducedPrimitiveCount++;
        continue;
      }
      let result: PreparedAndRepackedAttributeAwareLods;
      try {
        result = await worker.prepare(adaptStaticPrimitiveForAttributeAwareLod(lodPrimitive), {
          targetTriangleCounts: targets,
          ...(input.surfaceGiVertexMapping ? { retainSourceVertexMapping: true as const } : {}),
        });
      } catch (error) {
        if (!input.isCurrent()) return fallback('stale scene');
        if (!(error instanceof ViewerAttributeAwareLodWorkerUnsupportedTopologyError) &&
            !(error instanceof ViewerAttributeAwareLodWorkerWorkBudgetExceededError)) throw error;
        if (error instanceof ViewerAttributeAwareLodWorkerWorkBudgetExceededError) workBudgetSourceOnlyPrimitiveCount++;
        const source = primitiveDraws[0]!;
        levelsByPrimitive.set(primitive, Object.freeze([{
          geometryIdentity: primitive, sourceLevelIndex: 0, vertexBuffer: source.vertexBuffer, ...sourceUv1,
          indexBuffer: source.indexBuffer, indexFormat: 'uint32', indexCount: source.indexCount,
          triangleCount: source.indexCount / 3, objectSpaceErrorBound: 0,
        }]));
        continue;
      }
      results.push(result);
      if (!input.isCurrent()) return fallback('stale scene');
      if (input.giReducedLevels && (result.prepared.levels.length > 2 || result.repacked.length !== result.prepared.levels.length ||
          result.repacked.some((level, index) => level.sourceLevelIndex !== index || level.geometryIdentity !== result.prepared.levels[index]))) {
        return fallback('GI reduced LOD levels are inconsistent');
      }
      let lease: ViewerAttributeAwareLodSceneGeometry | undefined;
      if (result.prepared.status === 'prepared' && result.prepared.levels.length > 1) {
        lease = await cache.acquire(result.repacked.slice(1));
        leases.push(lease);
        reducedPrimitiveCount += 1;
        if (!input.isCurrent()) return fallback('stale scene');
      }
      const level0 = result.prepared.levels[0]!;
      const levels: ViewerHiZLodSceneLevel[] = [{
        geometryIdentity: level0, sourceLevelIndex: 0, vertexBuffer: source.vertexBuffer, ...sourceUv1,
        indexBuffer: source.indexBuffer, indexFormat: 'uint32', indexCount: source.indexCount,
        triangleCount: level0.triangleCount, objectSpaceErrorBound: level0.objectSpaceErrorBound,
      }];
      for (const level of lease?.levels ?? []) {
        if (!level.geometryIdentity) return fallback('missing trusted geometry identity');
        levels.push({ ...level, geometryIdentity: level.geometryIdentity, indexFormat: 'uint32' });
      }
      const frozenLevels = Object.freeze(levels);
      levelsByPrimitive.set(primitive, frozenLevels);
      resultByPrimitive.set(primitive, result);
      if (input.trustedProgrammaticGeometry && !usesUv1) {
        programmaticPrepared.set(primitive.positions, { primitive, source, result, levels: frozenLevels });
      }
    }
    if (reducedPrimitiveCount === 0) return fallback('scene has no reduced LODs', workBudgetSourceOnlyPrimitiveCount);
    let giReducedGeometry: readonly TerraStaticGpuLodGiReducedGeometry[] | undefined;
    if (input.giReducedLevels) {
      let bytes = draws.length * 64;
      for (const result of new Set(resultByPrimitive.values())) {
        const level = result.repacked[1];
        if (level) bytes += level.vertices.byteLength + level.indices.byteLength;
      }
      const compactWorkspace = input.compactModelRecord ? terraLodModelSnapshotWorkspaceBytes(draws.length) : 0;
      if (!Number.isSafeInteger(bytes + compactWorkspace) || bytes + compactWorkspace > maxSnapshotBytes) {
        return fallback('GI reduced geometry and compact model snapshots exceed CPU workspace budget');
      }
      const copies = new Map<StaticPrimitive, { vertices: Float32Array; indices: Uint32Array }>();
      const copiesByResult = new Map<PreparedAndRepackedAttributeAwareLods, { vertices: Float32Array; indices: Uint32Array }>();
      for (const [primitive, result] of resultByPrimitive) {
        const level = result.repacked[1];
        if (level) {
          let copy = copiesByResult.get(result);
          if (!copy) {
            copy = { vertices: level.vertices.slice(), indices: level.indices.slice() };
            copiesByResult.set(result, copy);
          }
          copies.set(primitive, copy);
        }
      }
      giReducedGeometry = Object.freeze(draws.flatMap(draw => {
        const geometry = copies.get(draw.primitive);
        if (!geometry) return [];
        return [Object.freeze({ drawIdentity: draw.identity, instanceIdentity: draw.instanceIdentity,
          primitiveIdentity: draw.primitive, materialIdentity: draw.materialIdentity, levelIndex: 1 as const,
          ...geometry, worldMatrix: Float32Array.from(draw.effectiveWorldMatrix ?? draw.node.worldMatrix) })];
      }));
    }
    const bounds = buildViewerHiZLodGltfDrawBounds({
      prepared, clusterAdapter, maxDrawItems,
      drawItems: draws.map(draw => ({
        drawItemIdentity: draw.identity, primitive: draw.primitive, node: draw.node,
        worldMatrix: draw.effectiveWorldMatrix ?? draw.node.worldMatrix,
        effectiveWorldOverride: draw.effectiveWorldMatrix !== undefined,
        ...(resultByPrimitive.has(draw.primitive)
          ? { preparedLodSet: resultByPrimitive.get(draw.primitive)!.prepared }
          : { sourceOnly: true }),
        levels: levelsByPrimitive.get(draw.primitive)!,
      })),
    });
    if (bounds.state !== 'ready') return fallback('bounds: ' + bounds.reason);
    // Imported geometry is shared by instances; derive its local sphere once per primitive.
    // Keep the cache scoped to this build so a later rebuild revalidates current data.
    const localSpheres = new Map<StaticPrimitive, ReturnType<typeof viewerAttributeAwareLodSphere>>();
    for (const primitive of byPrimitive.keys()) {
      localSpheres.set(primitive, viewerAttributeAwareLodSphere(primitive.positions));
    }
    const snapshots: ViewerHiZLodDrawItemSnapshot[] = draws.map((draw, index) => ({
      drawOrderIndex: index, drawItemIdentity: draw.identity, primitiveIdentity: draw.primitive,
      materialBindingIdentity: draw.materialIdentity, instanceIdentity: draw.instanceIdentity,
      alphaMode: 'OPAQUE', visible: true, directOpaquePipeline: true,
      animated: false, skinned: false, morphed: false,
      levels: levelsByPrimitive.get(draw.primitive)!, worldMatrix: draw.effectiveWorldMatrix ?? draw.node.worldMatrix,
      localSphere: localSpheres.get(draw.primitive)!,
      worldBounds: bounds.drawItems[index]!.worldBounds, doubleSided: draw.doubleSided,
      ...(draw.usesUv1 ? { usesUv1: true as const } : {}),
    }));
    // The owner accounts for borrowed source and cached reduced buffers once.
    // Reserve one complete asynchronous copy before allocating its GPU chain.
    const readbackBytes = snapshots.reduce((sum, draw) => sum + draw.levels.length * 20 * (input.compactModelRecord ? 2 : 1), 0);
    if (!Number.isSafeInteger(readbackBytes) || readbackBytes >= input.maxGpuBytes) {
      return fallback('GPU budget cannot fit diagnostics readback');
    }
    const modelBytes = input.compactModelRecord ? draws.length * 144 : 0;
    if (!Number.isSafeInteger(modelBytes) || modelBytes + readbackBytes >= input.maxGpuBytes) {
      return fallback('GPU budget cannot fit compact models and diagnostics readback');
    }
    const ownerBudget = sourceBytes + input.maxGpuBytes - readbackBytes - modelBytes;
    const adapter = adaptViewerHiZLodDrawItems({
      maxTotalBytes: ownerBudget,
      sceneIdentity: input.parsed, sceneGeneration: input.sceneGeneration,
      width: input.width, height: input.height, initialClipFromWorld: input.initialClipFromWorld,
      gate, drawItems: snapshots, maxDrawItems, isCurrent: input.isCurrent, chainOptions: { vertexStrideBytes: 64 },
    });
    if (adapter.state !== 'ready') return fallback('draw binding: ' + adapter.reason);
    owner = await factories.createOwner(device, {
      ...adapter.buildInput, selectionOnly: input.selectionOnly,
      waitForRetirement: gpuLifetime.waitForSafeGpuRetirement,
      ...(input.compactModelRecord ? { compaction: true as const } : {}),
    });
    if (!input.isCurrent()) return fallback('stale scene');
    const drawByIdentity = new Map(draws.map(draw => [draw.identity, draw]));
    const indexed: TerraStaticGpuLodSourceDraw[][] = [];
    for (const mapping of adapter.mapping) {
      const draw = drawByIdentity.get(mapping.drawItemIdentity);
      if (!draw) return fallback('draw mapping mismatch');
      (indexed[mapping.groupIndex] ??= [])[mapping.instanceIndex] = draw;
    }
    const drawsByGroup = Object.freeze(indexed.map(group => Object.freeze(group)));
    const compactBindings: GPUBindGroup[] = [];
    let compactModelSnapshot: TerraLodModelSnapshot | undefined;
    if (input.compactModelRecord) {
      compactModelSnapshot = createTerraLodModelSnapshot(drawsByGroup, input.compactModelRecord, maxSnapshotBytes);
      const certificate = compactModelSnapshot.copyWorldMatrices();
      const ownerMatrices = adapter.buildInput.groups.flatMap(group => group.instances.map(instance => instance.worldMatrix));
      if (certificate.length !== ownerMatrices.length || certificate.some((matrix, index) =>
        matrix.some((value, component) => !Object.is(value, Math.fround(ownerMatrices[index]![component]!))))) {
        return fallback('compact model snapshot differs from owner transforms');
      }
      let scopes = 0;
      try {
        device.pushErrorScope('out-of-memory'); scopes++;
        device.pushErrorScope('validation'); scopes++;
        for (const [groupIndex, group] of drawsByGroup.entries()) {
          const bytes = group.length * 144;
          if (!Number.isSafeInteger(bytes) || bytes < 144 || bytes > device.limits.maxBufferSize ||
              bytes > device.limits.maxStorageBufferBindingSize) throw new Error('compact model storage exceeds device limits');
          const packed = compactModelSnapshot.copyGroupBytes(groupIndex);
          const buffer = device.createBuffer({ label: 'Terra compact LOD model storage', size: bytes,
            usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          compactModelBuffers.push(buffer);
          device.queue.writeBuffer(buffer, 0, packed);
        }
        for (const bucket of owner.compactBuckets) {
          const model = compactModelBuffers[bucket.groupIndex];
          if (!model || bucket.mapByteOffset % device.limits.minStorageBufferOffsetAlignment !== 0 ||
              bucket.mapByteLength < 4 || bucket.mapByteLength > device.limits.maxStorageBufferBindingSize ||
              bucket.mapByteOffset + bucket.mapByteLength > bucket.mapBuffer.size) throw new Error('invalid compact map binding');
          compactBindings.push(device.createBindGroup({ label: 'Terra compact LOD model binding', layout: input.compactModelLayout!, entries: [
            { binding: 0, resource: { buffer: model, offset: 0, size: model.size } },
            { binding: 1, resource: { buffer: bucket.mapBuffer, offset: bucket.mapByteOffset, size: bucket.mapByteLength } },
          ] }));
        }
        while (scopes > 0) { scopes--; const error = await device.popErrorScope(); if (error) throw new Error('compact model setup: ' + error.message); }
      } finally {
        while (scopes > 0) { scopes--; await device.popErrorScope().catch(() => undefined); }
      }
      if (!input.isCurrent()) return fallback('stale scene');
    }
    const surfaceGiLevels = input.surfaceGiVertexMapping ? new Map<StaticPrimitive, readonly TerraStaticGpuLodSurfaceLevel[]>() : undefined;
    if (surfaceGiLevels) for (const [primitive, result] of resultByPrimitive) {
      const levels = levelsByPrimitive.get(primitive)!;
      if (levels.length < 2) continue;
      const reduced = result.prepared.levels.slice(1);
      if (reduced.length !== levels.length - 1 || reduced.some((level, i) =>
          !level.sourceVertexToOutputVertex || level !== levels[i + 1]!.geometryIdentity)) {
        return fallback('World Surface GI vertex mappings do not match the reduced geometry');
      }
      surfaceGiLevels.set(primitive, reduced.map(level => ({
        vertexCount: level.positions.length / 3, sourceVertexToOutputVertex: level.sourceVertexToOutputVertex!,
      })));
    }
    const owned = owner;
    let disposal: Promise<void> | undefined;
    const ready: TerraStaticGpuLodReady = Object.freeze({
      state: 'ready', owner: owned, adapter, drawsByGroup, workBudgetSourceOnlyPrimitiveCount,
      additionalGpuBytes: Math.max(0, owned.totalBytes - sourceBytes) + readbackBytes + modelBytes,
      ...(giReducedGeometry ? { giReducedGeometry } : {}),
      ...(surfaceGiLevels ? { surfaceGiLevels } : {}),
      ...(compactModelSnapshot ? { compactModelSnapshot, compactModelBuffers: Object.freeze([...compactModelBuffers]), compactBindings: Object.freeze(compactBindings) } : {}),
      validateCurrent(current: readonly TerraStaticGpuLodSourceDraw[]) {
        if (!input.isCurrent() || current.length !== draws.length) return 'stale scene';
        const next = current.map((draw, index) => {
          const original = draws[index]!;
          if (!draw || draw.identity !== original.identity || draw.primitive !== original.primitive ||
              draw.node !== original.node || draw.instanceIdentity !== original.instanceIdentity ||
              draw.materialIdentity !== original.materialIdentity || draw.vertexBuffer !== original.vertexBuffer ||
              draw.indexBuffer !== original.indexBuffer || draw.indexCount !== original.indexCount ||
              draw.usesUv1 !== original.usesUv1 || draw.uv1VertexBuffer !== original.uv1VertexBuffer ||
              draw.uv1VertexCount !== original.uv1VertexCount || draw.doubleSided !== original.doubleSided) return undefined;
          return { ...snapshots[index]!, worldMatrix: draw.effectiveWorldMatrix ?? draw.node.worldMatrix };
        });
        if (next.some(draw => !draw)) return 'source draw changed';
        return adapter.validateCurrent(next as ViewerHiZLodDrawItemSnapshot[]);
      },
      dispose() { return disposal ??= cleanup(); },
    });
    committed = true;
    return ready;
  } catch (error) {
    return fallback(error instanceof Error ? error.message : String(error));
  } finally {
    if (!committed) await cleanup();
  }
}

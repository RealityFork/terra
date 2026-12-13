import { adaptViewerHiZLodDrawItems, type ViewerHiZLodDrawItemAdapterReady, type ViewerHiZLodDrawItemSnapshot } from './viewer-hiz-lod-draw-item-adapter.ts';
import { buildViewerHiZLodGltfDrawBounds } from './viewer-hiz-lod-gltf-draw-bounds.ts';
import { createViewerHiZLodSceneOwner, type ViewerHiZLodSceneOwner, type ViewerHiZLodSceneLevel, type ViewerHiZLodSceneGate } from './viewer-hiz-lod-scene-owner.ts';
import type { PreparedAttributeAwareLodSet } from '../../geometry/attribute-aware-lod-preparation.ts';
import type { ViewerAttributeAwareLodSceneGeometry } from './viewer-attribute-aware-lod-scene-cache.ts';
import type { PreparedGltfClusterScene } from '../../gltf/gltf-cluster-scene.ts';
import type { ViewerHiZGltfClusterAdapter } from './viewer-hiz-gltf-cluster-adapter.ts';
import type { LocalBoundingSphere } from '../../geometry/instance-position-lod.ts';
import type { StaticPrimitive, StaticMaterial } from '../../gltf/gltf-static-mesh.ts';
import type { Node } from '../../scene/scene-graph.ts';

export interface ViewerHiZLodControllerDraw {
  readonly primitive: StaticPrimitive;
  readonly geometry: { readonly vertexBuffer: GPUBuffer; readonly indexBuffer: GPUBuffer; readonly indexCount: number };
  readonly material: { readonly alphaMode: StaticMaterial['alphaMode']; readonly doubleSided: boolean;
    readonly materialBindGroup: GPUBindGroup; readonly usesPbrUv1: boolean;
    readonly usesNormalOcclusionUv: boolean; readonly usesNormalOcclusionUv1: boolean };
  readonly instance: { readonly node: Node; readonly visible: boolean; readonly modelBindGroup: GPUBindGroup };
  readonly attributeAwareLod?: {
    readonly sourceGeometry: { readonly vertexBuffer: GPUBuffer; readonly indexBuffer: GPUBuffer; readonly indexCount: number };
    readonly primitiveLod: { readonly prepared: PreparedAttributeAwareLodSet;
      readonly gpuLevels: ViewerAttributeAwareLodSceneGeometry['levels']; readonly localSphere: LocalBoundingSphere };
  };
}
export interface ViewerHiZLodControllerState<T extends ViewerHiZLodControllerDraw> {
  readonly device?: GPUDevice;
  readonly deviceActive: boolean;
  readonly scene?: object;
  readonly cluster?: { readonly prepared: PreparedGltfClusterScene };
  readonly clusterAdapter?: ViewerHiZGltfClusterAdapter;
  readonly drawItems: readonly T[];
  readonly gate: ViewerHiZLodSceneGate;
  readonly width: number; readonly height: number;
  readonly view?: Float32Array; readonly projection?: Float32Array; readonly viewProjection?: Float32Array;
  readonly radius?: number; readonly postBlocked: boolean; readonly pixelTolerance: number;
  /** True only for audited opaque color pipelines whose coverage matches the depth prepass. */
  readonly selectedDepthEligible: boolean;
}
export interface ViewerHiZLodControllerContext<T extends ViewerHiZLodControllerDraw> {
  read(): ViewerHiZLodControllerState<T>;
  setStatus(message: string): void;
  setLodStatus(message: string): void;
  encodeColorAndPost(encoder: GPUCommandEncoder, draw: (pass: GPURenderPassEncoder) => void): void;
  pipelineForDrawItem(item: T): GPURenderPipeline;
  bindGeometry(pass: GPURenderPassEncoder, item: T): void;
}
export interface ViewerHiZLodControllerFactories {
  readonly adapt: typeof adaptViewerHiZLodDrawItems;
  readonly buildBounds: typeof buildViewerHiZLodGltfDrawBounds;
  readonly createOwner: typeof createViewerHiZLodSceneOwner;
}

/** Owns GPU LOD setup, frame transactions, diagnostics and retirement; input buffers are borrowed. */
export function createViewerHiZLodController<T extends ViewerHiZLodControllerDraw>(
  context: ViewerHiZLodControllerContext<T>,
  factories: ViewerHiZLodControllerFactories = {
    adapt: adaptViewerHiZLodDrawItems,
    buildBounds: buildViewerHiZLodGltfDrawBounds,
    createOwner: createViewerHiZLodSceneOwner,
  },
) {
  let activeHiZLodOwner: ViewerHiZLodSceneOwner | undefined;
  let activeHiZLodOwnerInitializing = false;
  let activeHiZLodBuildPromise: Promise<void> | undefined;
  let activeHiZLodAdapter: ViewerHiZLodDrawItemAdapterReady | undefined;
  let activeHiZLodMappedItems: readonly (readonly T[])[] | undefined;
  let failedHiZLodBuild: { scene: object; width: number; height: number } | undefined;
  let viewerHiZLodReadbackPending = false;
  let viewerHiZLodSampleText = '';
  let viewerHiZLodRetirement: Promise<void> = Promise.resolve();
  let viewerHiZLodOwnerGeneration = 0;
  let viewerHiZLodFrameId = 0;

function retireViewerHiZLodOwner(): Promise<void> {
  viewerHiZLodOwnerGeneration += 1;
  const owner = activeHiZLodOwner;
  const build = activeHiZLodBuildPromise;
  activeHiZLodOwner = undefined;
  activeHiZLodAdapter = undefined;
  activeHiZLodMappedItems = undefined;
  failedHiZLodBuild = undefined;
  activeHiZLodOwnerInitializing = false;
  activeHiZLodBuildPromise = undefined;
  viewerHiZLodSampleText = '';
  viewerHiZLodRetirement = Promise.allSettled([viewerHiZLodRetirement, owner?.dispose(), build]).then(() => undefined);
  return viewerHiZLodRetirement;
}

function viewerHiZLodSnapshots(cached?: readonly ViewerHiZLodDrawItemSnapshot[]): ViewerHiZLodDrawItemSnapshot[] | undefined {
  const { scene, cluster, clusterAdapter, drawItems } = context.read();
  if (!scene || !cluster || !clusterAdapter || drawItems.length === 0) return undefined;
  const inputs: Array<{
    drawItemIdentity: T; primitive: StaticPrimitive; node: Node; worldMatrix: ArrayLike<number>;
    preparedLodSet: PreparedAttributeAwareLodSet; levels: readonly ViewerHiZLodSceneLevel[];
  }> = [];
  for (const item of drawItems) {
    const lod = item.attributeAwareLod;
    if (!lod || item.material.usesPbrUv1 || item.material.usesNormalOcclusionUv ||
        item.material.usesNormalOcclusionUv1) return undefined;
    const source = lod.primitiveLod.prepared.levels[0];
    if (!source) return undefined;
    const levels: ViewerHiZLodSceneLevel[] = [{
      geometryIdentity: source, sourceLevelIndex: 0,
      vertexBuffer: lod.sourceGeometry.vertexBuffer, indexBuffer: lod.sourceGeometry.indexBuffer,
      indexFormat: 'uint32', indexCount: lod.sourceGeometry.indexCount,
      triangleCount: source.triangleCount, objectSpaceErrorBound: source.objectSpaceErrorBound,
    }];
    for (const level of lod.primitiveLod.gpuLevels) {
      if (!level.geometryIdentity) return undefined;
      levels.push({ ...level, geometryIdentity: level.geometryIdentity, indexFormat: 'uint32' });
    }
    inputs.push({ drawItemIdentity: item, primitive: item.primitive, node: item.instance.node,
      worldMatrix: item.instance.node.worldMatrix, preparedLodSet: lod.primitiveLod.prepared, levels });
  }
  if (cached && cached.length !== inputs.length) return undefined;
  const bounds = cached ? undefined : factories.buildBounds({
    prepared: cluster.prepared, clusterAdapter, drawItems: inputs,
  });
  if (bounds && bounds.state !== 'ready') return undefined;
  return inputs.map((input, index) => {
    const item = input.drawItemIdentity;
    return {
      drawOrderIndex: index, drawItemIdentity: item, primitiveIdentity: item.primitive,
      materialBindingIdentity: item.material, instanceIdentity: item.instance,
      alphaMode: item.material.alphaMode, visible: item.instance.visible, directOpaquePipeline: true,
      animated: false, skinned: false, morphed: false, levels: input.levels,
      worldMatrix: input.worldMatrix, localSphere: item.attributeAwareLod!.primitiveLod.localSphere,
      worldBounds: cached?.[index]?.worldBounds ?? (bounds?.state === 'ready' ? bounds.drawItems[index]!.worldBounds : undefined!),
      doubleSided: item.material.doubleSided,
    };
  });
}

function ensureViewerHiZLodOwner(): void {
  const state = context.read();
  const { scene, device, viewProjection, width, height } = state;
  if (activeHiZLodOwner || activeHiZLodOwnerInitializing || !device || !viewProjection) return;
  if (scene && failedHiZLodBuild?.scene === scene && failedHiZLodBuild.width === width &&
      failedHiZLodBuild.height === height) return;
  const snapshots = viewerHiZLodSnapshots();
  if (!scene || !snapshots) {
    context.setStatus('LOD + Hi-Z fallback · all draws must have compatible prepared LODs and conservative bounds.');
    if (scene) failedHiZLodBuild = { scene, width: width, height: height };
    return;
  }
  const generation = ++viewerHiZLodOwnerGeneration;
  const isCurrent = () => generation === viewerHiZLodOwnerGeneration && context.read().scene === scene &&
    context.read().gate.enabled && context.read().device === device && context.read().deviceActive &&
    context.read().width === width && context.read().height === height;
  const adapter = factories.adapt({
    sceneIdentity: scene, sceneGeneration: generation, width, height, initialClipFromWorld: viewProjection,
    gate: state.gate, drawItems: snapshots, isCurrent,
    chainOptions: { vertexStrideBytes: 64 },
  });
  if (adapter.state !== 'ready') {
    context.setStatus('LOD + Hi-Z fallback · ' + adapter.reason);
    failedHiZLodBuild = { scene, width, height };
    return;
  }
  activeHiZLodOwnerInitializing = true;
  context.setStatus('Preparing GPU LOD; occlusion disabled. Direct rendering continues.');
  const build = (async () => {
    try {
      const candidate = await factories.createOwner(device, adapter.buildInput);
      if (!isCurrent()) { await candidate.dispose(); return; }
      const mapped: T[][] = adapter.buildInput.groups.map(() => []);
      for (const entry of adapter.mapping) {
        const item = context.read().drawItems[entry.drawOrderIndex];
        if (!item || item !== entry.drawItemIdentity) { await candidate.dispose(); return; }
        mapped[entry.groupIndex]![entry.instanceIndex] = item;
      }
      activeHiZLodOwner = candidate;
      activeHiZLodAdapter = adapter;
      activeHiZLodMappedItems = mapped;
    } catch (error) {
      if (isCurrent()) {
        failedHiZLodBuild = { scene, width, height };
        context.setStatus('LOD + Hi-Z fallback · ' +
          (error instanceof Error ? error.message : String(error)));
      }
    } finally {
      if (generation === viewerHiZLodOwnerGeneration) {
        activeHiZLodOwnerInitializing = false;
        activeHiZLodBuildPromise = undefined;
      }
    }
  })();
  activeHiZLodBuildPromise = build;
}

async function tryRenderViewerHiZLodFrame(timestamp: number): Promise<boolean> {
  const state = context.read();
  const { device, view, projection, viewProjection, radius, width, height, drawItems } = state;
  if (!device || !view || !projection || !viewProjection || radius === undefined || state.postBlocked) {
    if (activeHiZLodOwner || activeHiZLodOwnerInitializing) void retireViewerHiZLodOwner();
    context.setStatus('LOD + Hi-Z fallback · camera unavailable or Bloom, edge smoothing, or specular IBL enabled.');
    return false;
  }
  const gate = state.gate;
  if (!gate.directPath || !gate.staticScene || !gate.opaqueMaterials || gate.skinActive || gate.morphActive ||
      gate.ssaoActive || gate.shadowsActive || gate.punctualLightsActive || !gate.sourceBuffersStable) {
    if (activeHiZLodOwner || activeHiZLodOwnerInitializing) void retireViewerHiZLodOwner();
    failedHiZLodBuild = undefined;
    context.setStatus('LOD + Hi-Z fallback · static opaque direct scene without shadows, SSAO, or punctual lights required.');
    return false;
  }
  ensureViewerHiZLodOwner();
  const owner = activeHiZLodOwner;
  const adapter = activeHiZLodAdapter;
  const mappedItems = activeHiZLodMappedItems;
  if (!owner || !adapter || !mappedItems) return false;
  const current = viewerHiZLodSnapshots(adapter.drawItems);
  if (!current) {
    void retireViewerHiZLodOwner();
    context.setStatus('LOD + Hi-Z fallback · geometry or bounds changed.');
    return false;
  }
  const changed = adapter.validateCurrent(current);
  if (changed || width !== adapter.buildInput.width || height !== adapter.buildInput.height) {
    void retireViewerHiZLodOwner();
    context.setStatus('LOD + Hi-Z fallback · scene or viewport changed; rebuilding.');
    return false;
  }
  const frameGeneration = viewerHiZLodOwnerGeneration;
  const frameId = ++viewerHiZLodFrameId;
  const capture = !viewerHiZLodReadbackPending && frameId % 30 === 0;
  const readbacks: GPUBuffer[] = [];
  const pixelTolerance = state.pixelTolerance;
  const result = await owner.renderFrame({
    frameId, viewportWidthPixels: width, viewportHeightPixels: height,
    sceneIdentity: owner.sceneIdentity, sceneGeneration: owner.sceneGeneration, gate,
    snapshot: { timestampSeconds: timestamp / 1000, projectionFromView: projection,
      viewFromWorld: view, verticalFovRadians: Math.PI * 50 / 180,
      viewportHeightPixels: height, nearPlane: Math.max(radius * 0.001, 0.001),
      pixelTolerance: Number.isFinite(pixelTolerance) && pixelTolerance > 0 ? pixelTolerance : 2 },
    depthDraws: adapter.buildInput.depthDraws,
    // A non-matching matrix tells the owner to omit every occluder for unaudited pipelines.
    selectedLodDepthClipFromWorld: state.selectedDepthEligible ? viewProjection : new Float32Array(16),
    recordIndirect: (encoder, groups) => {
      context.encodeColorAndPost(encoder, pass => {
        for (let groupIndex = 0; groupIndex < groups.length; groupIndex += 1) {
          const group = groups[groupIndex]!;
          for (let instanceIndex = 0; instanceIndex < group.instances.length; instanceIndex += 1) {
            const item = mappedItems[groupIndex]?.[instanceIndex];
            if (!item) throw new Error('LOD draw mapping changed');
            pass.setPipeline(context.pipelineForDrawItem(item));
            pass.setBindGroup(1, item.material.materialBindGroup);
            pass.setBindGroup(2, item.instance.modelBindGroup);
            for (let levelIndex = 0; levelIndex < group.levels.length; levelIndex += 1) {
              const level = group.levels[levelIndex]!;
              pass.setVertexBuffer(0, level.vertexBuffer);
              pass.setIndexBuffer(level.indexBuffer, level.indexFormat);
              pass.drawIndexedIndirect(group.commandsBuffer, group.getByteOffset(instanceIndex, levelIndex));
            }
          }
        }
      });
      if (capture) {
        for (const group of groups) {
          const size = group.instances.length * group.levels.length * 20;
          const buffer = device.createBuffer({ size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          readbacks.push(buffer);
          encoder.copyBufferToBuffer(group.commandsBuffer, group.commandByteOffset, buffer, 0, size);
        }
      }
    },
    recordDirect: encoder => {
      context.encodeColorAndPost(encoder, pass => {
        for (const item of drawItems) {
          if (!item.instance.visible) continue;
          pass.setPipeline(context.pipelineForDrawItem(item));
          pass.setBindGroup(1, item.material.materialBindGroup);
          pass.setBindGroup(2, item.instance.modelBindGroup);
          context.bindGeometry(pass, item);
          pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
          pass.drawIndexed(item.geometry.indexCount);
        }
      });
    },
  });
  const currentState = context.read();
  if (activeHiZLodOwner !== owner || frameGeneration !== viewerHiZLodOwnerGeneration ||
      !currentState.deviceActive || currentState.device !== device || currentState.scene !== state.scene ||
      !currentState.gate.enabled || currentState.width !== width || currentState.height !== height) {
    void Promise.resolve(result.completion).catch(() => {}).then(() => {
      for (const buffer of readbacks) buffer.destroy();
    });
    return false;
  }
  if (result.mode !== 'gpu-indirect') {
    for (const buffer of readbacks) buffer.destroy();
    context.setStatus('LOD + Hi-Z direct fallback · ' + result.reason);
    return result.mode === 'direct-fallback';
  }
  const depthMode = result.occluderDepthMode;
  context.setStatus(`GPU LOD active · occlusion ${depthMode === 'disabled' ? 'disabled' : `depth: ${depthMode}`}; ` +
    (viewerHiZLodSampleText || 'asynchronous level sample pending; performance unmeasured.'));
  context.setLodStatus('GPU LOD selection active; see Hi-Z status for the last sampled visible levels and triangles. Picking uses source geometry.');
  if (readbacks.length) {
    viewerHiZLodReadbackPending = true;
    void (async () => {
      try {
        await result.completion;
        const bytes = await Promise.all(readbacks.map(async buffer => {
          await buffer.mapAsync(GPUMapMode.READ);
          const copy = buffer.getMappedRange().slice(0);
          buffer.unmap();
          return copy;
        }));
        const sample = owner.publishReadback(frameId, owner.sceneGeneration, bytes);
        if (activeHiZLodOwner === owner && sample.state === 'available') {
          const levels = sample.visibleInstancesByLevel?.map((count, level) => `L${level}:${count}`).join(', ') || 'none';
          viewerHiZLodSampleText = `sample frame ${sample.frameId}: ${levels}, ${sample.submittedTriangleInstances} submitted triangles; performance unmeasured.`;
          context.setStatus(`GPU LOD · sample occlusion ${depthMode === 'disabled' ? 'disabled' : `depth: ${depthMode}`}; ${viewerHiZLodSampleText}`);
        }
      } catch { /* Diagnostics must not interrupt rendering. */ }
      finally {
        for (const buffer of readbacks) buffer.destroy();
        viewerHiZLodReadbackPending = false;
      }
    })();
  }
  return true;
}

  return {
    retire: retireViewerHiZLodOwner,
    render: tryRenderViewerHiZLodFrame,
    disable(): void {
      failedHiZLodBuild = undefined;
      if (activeHiZLodOwner || activeHiZLodOwnerInitializing) void retireViewerHiZLodOwner();
    },
    get retirement(): Promise<void> { return viewerHiZLodRetirement; },
  };
}

import { mat4 } from '../../../math.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { GltfMaterialDescriptors } from '../../gltf/materials/gltf-materials.ts';
import type { ViewerSceneGeometryResource, ViewerSceneInstanceResource } from '../viewer-scene-gpu-stage.ts';
import type { PreparedAttributeAwareLodSet } from '../../geometry/attribute-aware-lod-preparation.ts';
import { ViewerAttributeAwareLodWorkerClient, type PreparedAndRepackedAttributeAwareLods } from './viewer-attribute-aware-lod-worker.ts';
import { ViewerAttributeAwareLodSceneCache, type ViewerAttributeAwareLodSceneGeometry } from './viewer-attribute-aware-lod-scene-cache.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../../gltf/gltf-attribute-aware-lod-adapter.ts';
import { adaptAttributeAwareLodSet } from '../../geometry/attribute-aware-instance-lod.ts';
import { PerInstancePositionLodSelector, type LocalBoundingSphere } from '../../geometry/instance-position-lod.ts';
import { InstanceLodHysteresisSelector } from '../../geometry/instance-lod-hysteresis.ts';
import { assessViewerAttributeAwareLodEligibility } from './viewer-attribute-aware-lod-eligibility.ts';
import { ViewerAttributeAwareLodAttemptState, viewerAttributeAwareLodBlockReason,
  summarizeViewerAttributeAwareLodDraws, viewerAttributeAwareLodSphere, viewerAttributeAwareLodTargets,
  type ViewerAttributeAwareLodRuntimeGate } from './viewer-attribute-aware-lod-runtime.ts';

export interface ViewerAttributeAwarePrimitiveLod {
  readonly prepared: PreparedAttributeAwareLodSet;
  readonly selectorPrepared: ReturnType<typeof adaptAttributeAwareLodSet>;
  readonly levels: readonly ViewerSceneGeometryResource[];
  readonly gpuLevels: ViewerAttributeAwareLodSceneGeometry['levels'];
  readonly localSphere: LocalBoundingSphere;
}
export interface ViewerAttributeAwareLodScene {
  readonly byPrimitive: ReadonlyMap<StaticPrimitive, ViewerAttributeAwarePrimitiveLod>;
  readonly cache: ViewerAttributeAwareLodSceneCache;
  readonly leases: readonly ViewerAttributeAwareLodSceneGeometry[];
  readonly workerClient: ViewerAttributeAwareLodWorkerClient;
  readonly workerResults: readonly PreparedAndRepackedAttributeAwareLods[];
  readonly extraBytes: number;
}
export interface ViewerAttributeAwareDrawLod {
  readonly sourceGeometry: ViewerSceneGeometryResource;
  readonly primitiveLod: ViewerAttributeAwarePrimitiveLod;
  readonly selector: InstanceLodHysteresisSelector;
  levelIndex: number;
}
export interface ViewerAttributeAwareLodDraw {
  geometry: ViewerSceneGeometryResource;
  readonly primitive: StaticPrimitive;
  readonly instance: ViewerSceneInstanceResource;
  attributeAwareLod?: ViewerAttributeAwareDrawLod;
}
export interface ViewerAttributeAwareLodControllerSnapshot {
  readonly gate: ViewerAttributeAwareLodRuntimeGate;
  readonly sceneToken: number;
  readonly device?: GPUDevice;
  readonly deviceActive: boolean;
  readonly materials?: GltfMaterialDescriptors;
  readonly drawItems: readonly ViewerAttributeAwareLodDraw[];
  readonly view?: Float32Array;
  readonly boundsRadius?: number;
  readonly canvasWidth: number;
  readonly canvasHeight: number;
  readonly cameraIdentity: object;
  readonly pixelTolerance: number;
  readonly hysteresis: boolean;
}
export interface ViewerAttributeAwareLodControllerOptions {
  readonly read: () => ViewerAttributeAwareLodControllerSnapshot;
  readonly setStatus: (message: string) => void;
  /** Retires consumers of borrowed reduced buffers before leases are released. */
  readonly retireHiZ: () => Promise<unknown>;
  readonly acquireDeviceBuildQueue: (device: GPUDevice) => Promise<() => void>;
}
export interface ViewerAttributeAwareLodControllerFactories {
  readonly createCache: (device: GPUDevice) => ViewerAttributeAwareLodSceneCache;
  readonly createWorker: () => ViewerAttributeAwareLodWorkerClient;
}

/** Scene-bound GPU LOD state; the viewer continues to own source geometry and draws. */
export function createViewerAttributeAwareLodController(
  options: ViewerAttributeAwareLodControllerOptions,
  factories: ViewerAttributeAwareLodControllerFactories = {
    createCache: device => new ViewerAttributeAwareLodSceneCache(device),
    createWorker: () => new ViewerAttributeAwareLodWorkerClient(),
  },
) {
  let active: ViewerAttributeAwareLodScene | undefined;
  let attached: readonly ViewerAttributeAwareLodDraw[] = [];
  let request = 0, initializing = false, cameraGeneration = 0;
  let pendingWorker: ViewerAttributeAwareLodWorkerClient | undefined;
  let pendingAbort: AbortController | undefined;
  const attempt = new ViewerAttributeAwareLodAttemptState();

  const blockReason = (): string | undefined => viewerAttributeAwareLodBlockReason(options.read().gate);
  const resetHistory = (cameraDiscontinuity = false): void => {
    if (cameraDiscontinuity) cameraGeneration = cameraGeneration >= Number.MAX_SAFE_INTEGER - 1 ? 0 : cameraGeneration + 1;
    for (const item of options.read().drawItems) item.attributeAwareLod?.selector.reset();
  };
  const release = (): void => {
    request += 1;
    initializing = false;
    pendingAbort?.abort(); pendingAbort = undefined;
    pendingWorker?.dispose(); pendingWorker = undefined;
    attempt.reset();
    for (const item of attached) {
      const lod = item.attributeAwareLod;
      if (!lod) continue;
      item.geometry = lod.sourceGeometry;
      lod.selector.reset();
      item.attributeAwareLod = undefined;
    }
    attached = [];
    const previous = active;
    active = undefined;
    let retirement: Promise<unknown>;
    // If retirement cannot even start, retain the borrowed buffers rather than
    // destroying geometry that an outstanding Hi-Z frame may still use.
    try { retirement = options.retireHiZ(); } catch { return; }
    if (previous) {
      const dispose = () => {
        for (const lease of previous.leases) { try { lease.release(); } catch { /* continue */ } }
        for (const result of previous.workerResults) { try { result.release(); } catch { /* continue */ } }
        try { previous.workerClient.dispose(); } finally { previous.cache.dispose(); }
      };
      void retirement.then(dispose, dispose).catch(() => undefined);
    }
  };
  const cancelPending = (sceneToken: number): void => {
    if (!initializing) return;
    request += 1; initializing = false;
    pendingAbort?.abort(); pendingAbort = undefined;
    pendingWorker?.dispose(); pendingWorker = undefined;
    attempt.reset(sceneToken);
  };
  const ensure = async (): Promise<void> => {
    const snapshot = options.read();
    const blocked = viewerAttributeAwareLodBlockReason(snapshot.gate);
    if (blocked) { options.setStatus(blocked); return; }
    if (active || initializing || !snapshot.device || !snapshot.deviceActive || !snapshot.materials || !snapshot.drawItems.length) return;
    const device = snapshot.device, materials = snapshot.materials, sceneToken = snapshot.sceneToken;
    const ticket = ++request;
    if (!attempt.tryBegin(sceneToken)) return;
    initializing = true;
    options.setStatus('Preparing static OPAQUE LOD: bounded input arrays are copied on the main thread; simplification and repacking run in a Web Worker…');
    const abort = new AbortController();
    let cache: ViewerAttributeAwareLodSceneCache | undefined;
    let worker: ViewerAttributeAwareLodWorkerClient | undefined;
    const leases: ViewerAttributeAwareLodSceneGeometry[] = [];
    const results: PreparedAndRepackedAttributeAwareLods[] = [];
    const byPrimitive = new Map<StaticPrimitive, ViewerAttributeAwarePrimitiveLod>();
    const isCurrent = () => {
      const now = options.read();
      return ticket === request && sceneToken === now.sceneToken && !abort.signal.aborted &&
        !viewerAttributeAwareLodBlockReason(now.gate) && now.device === device && now.deviceActive;
    };
    try {
      cache = factories.createCache(device);
      worker = factories.createWorker();
      pendingWorker = worker; pendingAbort = abort;
      if (!isCurrent()) return;
      const itemsByPrimitive = new Map<StaticPrimitive, ViewerAttributeAwareLodDraw[]>();
      for (const item of snapshot.drawItems) {
        const list = itemsByPrimitive.get(item.primitive) ?? [];
        list.push(item); itemsByPrimitive.set(item.primitive, list);
      }
      for (const [primitive, items] of itemsByPrimitive) {
        if (!isCurrent()) return;
        const targets = viewerAttributeAwareLodTargets(primitive.indices.length / 3);
        if (!targets.length) continue;
        const material = primitive.materialIndex === undefined ? materials.defaultMaterial : materials.materials[primitive.materialIndex];
        if (!material) continue;
        const eligibility = assessViewerAttributeAwareLodEligibility({
          primitive, material, isStatic: true, hasAnimation: snapshot.gate.sceneHasAnimation,
          hasSkin: snapshot.gate.sceneHasSkin, morphTargetCount: snapshot.gate.sceneHasMorphTargets ? 1 : 0,
          sourceAttributesAreStable: true, requestedTargets: targets, instanceCount: items.length,
        });
        if (!eligibility.eligible) continue;
        const result = await worker.prepare(adaptStaticPrimitiveForAttributeAwareLod(primitive),
          { targetTriangleCounts: targets }, abort.signal);
        results.push(result);
        if (!isCurrent()) return;
        if (result.prepared.status !== 'prepared' || result.prepared.levels.length < 2) {
          result.release(); results.pop(); continue;
        }
        const releaseQueue = await options.acquireDeviceBuildQueue(device);
        let lease: ViewerAttributeAwareLodSceneGeometry;
        try {
          if (!isCurrent()) return;
          lease = await cache.acquire(result.repacked.slice(1));
        } finally { releaseQueue(); }
        leases.push(lease);
        if (!isCurrent()) return;
        const source = items[0]!.geometry;
        const levels: ViewerSceneGeometryResource[] = [source, ...lease.levels.map(level => ({
          vertexBuffer: level.vertexBuffer, indexBuffer: level.indexBuffer, indexCount: level.indexCount,
        }))];
        byPrimitive.set(primitive, { prepared: result.prepared, selectorPrepared: adaptAttributeAwareLodSet(result.prepared),
          levels: Object.freeze(levels), gpuLevels: lease.levels, localSphere: viewerAttributeAwareLodSphere(primitive.positions) });
      }
      if (!isCurrent()) return;
      if (!byPrimitive.size) { options.setStatus('No eligible reduced levels; source geometry remains active.'); return; }
      const scene: ViewerAttributeAwareLodScene = { byPrimitive, cache, leases: Object.freeze([...leases]),
        workerClient: worker, workerResults: Object.freeze([...results]), extraBytes: cache.usedBytes };
      active = scene;
      pendingWorker = undefined; pendingAbort = undefined;
      attached = snapshot.drawItems.slice();
      for (const item of attached) {
        const primitiveLod = byPrimitive.get(item.primitive);
        if (primitiveLod) item.attributeAwareLod = { sourceGeometry: item.geometry, primitiveLod,
          selector: new InstanceLodHysteresisSelector(), levelIndex: 0 };
      }
      options.setStatus(`Ready: ${byPrimitive.size} reduced primitives, ${cache.usedBytes} B scene-owned LOD buffers, ${worker.retainedBytes} B retained worker typed arrays (≤64 MiB reservation cap; excludes JS simplifier scratch). Static OPAQUE/direct only; bounded input copies run on the main thread, simplification/repacking in the worker; geometric displacement bound only; picking uses source geometry.`);
    } catch (error) {
      if (ticket === request && sceneToken === options.read().sceneToken) {
        options.setStatus('LOD worker setup failed; source geometry remains active: ' + (error instanceof Error ? error.message : String(error)));
      }
    } finally {
      if (pendingWorker === worker) pendingWorker = undefined;
      if (pendingAbort === abort) pendingAbort = undefined;
      if (!active || active.cache !== cache) {
        for (const lease of leases) { try { lease.release(); } catch { /* continue */ } }
        for (const result of results) { try { result.release(); } catch { /* continue */ } }
        try { worker?.dispose(); } finally { cache?.dispose(); }
      }
      if (ticket === request) initializing = false;
    }
  };
  const update = (): void => {
    const snapshot = options.read();
    if (!snapshot.gate.enabled) { options.setStatus('Disabled; source geometry.'); return; }
    const reason = viewerAttributeAwareLodBlockReason(snapshot.gate);
    if (reason) {
      cancelPending(snapshot.sceneToken);
      for (const item of snapshot.drawItems) if (item.attributeAwareLod) item.geometry = item.attributeAwareLod.sourceGeometry;
      options.setStatus(reason); return;
    }
    if (!active || !snapshot.view || snapshot.boundsRadius === undefined) {
      if (!initializing) void ensure();
      return;
    }
    const visible: { indexCount: number; levelIndex: number }[] = [];
    let coarsest = 0, requiredPixels = 0, nearLimited = 0;
    const pixelTolerance = Number.isFinite(snapshot.pixelTolerance) && snapshot.pixelTolerance > 0 ? snapshot.pixelTolerance : 2;
    for (const item of snapshot.drawItems) {
      if (!item.instance.visible) continue;
      const lod = item.attributeAwareLod;
      if (!lod) { visible.push({ indexCount: item.geometry.indexCount, levelIndex: 0 }); continue; }
      const modelView = mat4.create();
      mat4.multiply(modelView, snapshot.view, item.instance.node.worldMatrix);
      const camera = { verticalFovRadians: Math.PI * 50 / 180, viewportHeightPixels: Math.max(snapshot.canvasHeight, 1),
        nearPlane: Math.max(snapshot.boundsRadius * 0.001, 0.001) };
      const hysteresisPixels = snapshot.hysteresis ? Math.min(8, pixelTolerance * 0.1) : 0;
      const result = lod.selector.select(lod.primitiveLod.selectorPrepared, lod.primitiveLod.localSphere, modelView, camera,
        { sceneIdentity: active, cameraIdentity: snapshot.cameraIdentity, cameraDiscontinuityGeneration: cameraGeneration,
          viewportWidth: Math.max(snapshot.canvasWidth, 1), viewportHeight: Math.max(snapshot.canvasHeight, 1) },
        { pixelTolerance, hysteresisPixels });
      const diagnostic = new PerInstancePositionLodSelector().select(lod.primitiveLod.selectorPrepared,
        lod.primitiveLod.localSphere, modelView, camera, { pixelTolerance: Number.MAX_SAFE_INTEGER });
      coarsest = Math.max(coarsest, diagnostic.selection.levelIndex);
      requiredPixels = Math.max(requiredPixels, diagnostic.selection.screenSpaceErrorBound);
      if (diagnostic.selection.nearPlaneUnbounded) nearLimited += 1;
      lod.levelIndex = result.selection.levelIndex;
      item.geometry = lod.primitiveLod.levels[lod.levelIndex] ?? lod.sourceGeometry;
      visible.push({ indexCount: item.geometry.indexCount, levelIndex: lod.levelIndex });
    }
    const summary = summarizeViewerAttributeAwareLodDraws(visible);
    const distribution = [...summary.levelDrawCounts].map(([level, count]) => `L${level}:${count}`).join(', ');
    const diagnostic = coarsest > 0 ? `diagnostic coarsest L${coarsest} needs ≤${requiredPixels.toFixed(1)} px; near-plane restricted draws=${nearLimited}` :
      `diagnostic: no reduced candidate within finite projection; near-plane restricted draws=${nearLimited}`;
    const hysteresis = snapshot.hysteresis ? `coarsening margin up to ${Math.min(8, pixelTolerance * 0.1).toFixed(1)} px` : 'coarsening hysteresis off';
    options.setStatus(`Active in Direct draw mode: ${summary.reducedDrawCount}/${summary.drawCount} reduced draws at ≤${pixelTolerance} px (${hysteresis}), ${summary.submittedIndexCount} submitted indices (${summary.submittedTriangleCount} triangles; ${distribution || 'source only'}; ${diagnostic}). Picking remains source-based and may differ; geometric bound only.`);
  };
  return { blockReason, resetHistory, release, cancelPending, ensure, update,
    get scene() { return active; }, get initializing() { return initializing; } };
}

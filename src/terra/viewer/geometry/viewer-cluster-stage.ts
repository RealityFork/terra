import { createClusterCullGpuResources, type ClusterCullGpuResources, type FrustumPlane } from '../../geometry/cluster-cull-gpu.ts';
import { createClusterIndexWorkgroupCompactionResources, type ClusterIndexWorkgroupCompactionResources } from '../../geometry/cluster-index-compaction-workgroup.ts';
import { prepareGltfClusterScene, type PreparedGltfClusterScene, type PreparedGltfInstanceCluster } from '../../gltf/gltf-cluster-scene.ts';
import { canPrepareViewerClusterScene } from '../animation/viewer-skinning-render-gates.ts';
import { makeViewerBuffer } from '../viewer-buffer.ts';
import { materialFor } from '../materials/viewer-scene-material-stage.ts';
import type { StaticPrimitive } from '../../gltf/gltf-static-mesh.ts';
import type { ViewerSceneData } from '../viewer-scene-geometry.ts';
import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';

export interface ViewerClusterDrawItem<T extends ViewerPreparedDrawItem> {
  readonly cluster: PreparedGltfInstanceCluster;
  readonly drawItem: T;
  readonly indexBuffer: GPUBuffer;
}
export interface ViewerClusterRenderState<T extends ViewerPreparedDrawItem> {
  readonly prepared: PreparedGltfClusterScene;
  readonly culling: ClusterCullGpuResources;
  readonly draws: readonly ViewerClusterDrawItem<T>[];
  readonly indexBuffers: readonly GPUBuffer[];
}
export interface ViewerWorkgroupCompactRenderState<T extends ViewerPreparedDrawItem> {
  readonly resources: ClusterIndexWorkgroupCompactionResources;
  readonly drawItem: T;
  readonly additionalBufferBytes: number;
}
export function releaseViewerClusterState<T extends ViewerPreparedDrawItem>(state: ViewerClusterRenderState<T> | undefined): void {
  if (!state) return;
  state.culling.destroy();
  for (const buffer of state.indexBuffers) buffer.destroy();
}
export function releaseViewerWorkgroupCompactState<T extends ViewerPreparedDrawItem>(state: ViewerWorkgroupCompactRenderState<T> | undefined): void {
  state?.resources.destroy();
}
export interface ViewerClusterStageOptions<T extends ViewerPreparedDrawItem> {
  readonly device: GPUDevice;
  readonly parsed: ViewerSceneData;
  readonly usedPrimitives: ReadonlySet<StaticPrimitive>;
  readonly drawItems: readonly T[];
  readonly instanceCount: number;
  readonly hasSkin: boolean;
  readonly sceneHasMorphTargets: boolean;
  readonly sceneHasPbrUv1: boolean;
  readonly sceneHasNormalOcclusionUv: boolean;
  readonly getFrustumPlanes: () => readonly FrustumPlane[];
  readonly isCurrentRequest: () => boolean;
}
export interface ViewerClusterStageFactories {
  readonly prepareScene: typeof prepareGltfClusterScene;
  readonly makeBuffer: typeof makeViewerBuffer;
  readonly createCull: typeof createClusterCullGpuResources;
  readonly createCompact: typeof createClusterIndexWorkgroupCompactionResources;
}

/** Owns cluster and compact candidates until transfer or rollback. */
export function createViewerClusterStage<T extends ViewerPreparedDrawItem>(
  options: ViewerClusterStageOptions<T>,
  factories: ViewerClusterStageFactories = {
    prepareScene: prepareGltfClusterScene,
    makeBuffer: makeViewerBuffer,
    createCull: createClusterCullGpuResources,
    createCompact: createClusterIndexWorkgroupCompactionResources,
  },
) {
  const { device } = options;
  let state: 'staging' | 'ready' | 'transferred' | 'rolled-back' = 'staging';
  let started = false;
  let pendingClusterState: ViewerClusterRenderState<T> | undefined;
  let pendingWorkgroupCompactState: ViewerWorkgroupCompactRenderState<T> | undefined;
  let pendingClusterFailureReason = '';
  let pendingWorkgroupCompactFailureReason = '';
  let preparedClusterScene: PreparedGltfClusterScene | undefined;
  const isCurrent = () => state === 'staging' && options.isCurrentRequest();
  const assertCurrent = () => {
    if (!isCurrent()) throw new Error('Viewer cluster stage was cancelled or closed.');
  };
  async function prepare(): Promise<void> {
    if (started) throw new Error('Viewer cluster stage has already started.');
    started = true;
    assertCurrent();
      const clusterIndexBuffers: GPUBuffer[] = [];
      let clusterCulling: ClusterCullGpuResources | undefined;
      try {
        if (!canPrepareViewerClusterScene(options.hasSkin || options.sceneHasMorphTargets || options.sceneHasPbrUv1 || options.sceneHasNormalOcclusionUv)) {
          throw new Error(options.sceneHasPbrUv1 || options.sceneHasNormalOcclusionUv
            ? 'Cluster culling is unavailable for direct-only transformed PBR scenes.'
            : options.sceneHasMorphTargets
              ? 'Cluster culling is unavailable for GPU-morphed scenes; Direct submits one fail-closed deformed primitive at a time.'
              : 'Cluster culling is unavailable for GPU-skinned scenes; direct draws use the deformed vertex streams.');
        }
        const unsupportedPrimitive = [...options.usedPrimitives].find((primitive) =>
          materialFor(primitive, options.parsed.materials).alphaMode !== 'BLEND' && (
            primitive.normals === null ||
            primitive.attributes.NORMAL?.componentType !== 5126 ||
            primitive.attributes.NORMAL.componentsPerElement !== 3 ||
            primitive.attributes.NORMAL.count !== primitive.positions.length / 3
          ),
        );
        if (unsupportedPrimitive) {
          throw new Error(
            `mesh ${unsupportedPrimitive.meshIndex} / primitive ${unsupportedPrimitive.primitiveIndex} lacks explicit FLOAT VEC3 NORMAL; cluster indices cannot safely address the viewer's expanded flat-normal vertex stream.`,
          );
        }
        preparedClusterScene = factories.prepareScene(options.parsed, { maxTrianglesPerCluster: 128 });
        const preparedClusters = preparedClusterScene;
        const indexBufferByPrimitive = new Map<PreparedGltfClusterScene['primitives'][number], GPUBuffer>();
        for (const primitiveClusters of preparedClusters.primitives) {
          const indexBuffer = factories.makeBuffer(
            device,
            primitiveClusters.indices,
            GPUBufferUsage.INDEX,
            `GLB mesh ${primitiveClusters.meshIndex} packed cluster indices`,
          );
          clusterIndexBuffers.push(indexBuffer);
          indexBufferByPrimitive.set(primitiveClusters, indexBuffer);
        }
        clusterCulling = await factories.createCull(
          device,
          preparedClusters.cullInputs,
          options.getFrustumPlanes(),
        );
        assertCurrent();
        const drawByKey = new Map<string, T>();
        for (const item of options.drawItems) {
          drawByKey.set(`${item.instance.nodeIndex}:${item.primitive.meshIndex}:${item.primitive.primitiveIndex}`, item);
        }
        const clusterDraws: ViewerClusterDrawItem<T>[] = preparedClusters.clusters.map((cluster) => {
          const drawItem = drawByKey.get(`${cluster.nodeIndex}:${cluster.meshIndex}:${cluster.primitiveIndex}`);
          const indexBuffer = indexBufferByPrimitive.get(cluster.primitiveClusters);
          if (!drawItem || !indexBuffer) {
            throw new Error(`cluster command ${cluster.commandIndex} has no matching viewer draw item or packed index buffer`);
          }
          return { cluster, drawItem, indexBuffer };
        });
        pendingClusterState = {
          prepared: preparedClusters,
          culling: clusterCulling,
          draws: Object.freeze(clusterDraws),
          indexBuffers: Object.freeze([...clusterIndexBuffers]),
        };
      } catch (error) {
        clusterCulling?.destroy();
        for (const buffer of clusterIndexBuffers) buffer.destroy();
        assertCurrent();
        pendingClusterFailureReason = error instanceof Error ? error.message : String(error);
      }

      assertCurrent();
      const compactDrawItem = options.drawItems[0];
      if (options.sceneHasPbrUv1 || options.sceneHasNormalOcclusionUv) {
        pendingWorkgroupCompactFailureReason = 'Workgroup compaction is disabled for direct-only transformed PBR scenes.';
      } else if (options.hasSkin || options.sceneHasMorphTargets) {
        pendingWorkgroupCompactFailureReason = options.sceneHasMorphTargets
          ? 'Workgroup compaction is disabled for GPU-morphed scenes.'
          : 'Workgroup compaction is disabled for GPU-skinned scenes.';
      } else if (options.parsed.animations.length > 0) {
        pendingWorkgroupCompactFailureReason = 'Compaction requires a static scene with no animation clips.';
      } else if (options.instanceCount !== 1) {
        pendingWorkgroupCompactFailureReason = 'Compaction requires exactly one mesh instance in the selected scene.';
      } else if (options.drawItems.length !== 1 || !compactDrawItem) {
        pendingWorkgroupCompactFailureReason = 'Compaction requires exactly one used triangle primitive and material draw.';
      } else if (compactDrawItem.material.alphaMode !== 'OPAQUE') {
        pendingWorkgroupCompactFailureReason = 'Compaction supports only OPAQUE material draws; MASK/BLEND ordering is not enabled.';
      } else if (compactDrawItem.primitive.normals === null ||
          compactDrawItem.primitive.attributes.NORMAL?.componentType !== 5126 ||
          compactDrawItem.primitive.attributes.NORMAL.componentsPerElement !== 3 ||
          compactDrawItem.primitive.attributes.NORMAL.count !== compactDrawItem.primitive.positions.length / 3) {
        pendingWorkgroupCompactFailureReason = 'Compaction requires explicit FLOAT VEC3 NORMAL matching POSITION so cluster indices address the original vertex stream.';
      } else if (!compactDrawItem.instance.visible) {
        pendingWorkgroupCompactFailureReason = 'Compaction requires a non-singular visible instance transform.';
      } else if (!preparedClusterScene) {
        pendingWorkgroupCompactFailureReason = `Cluster preprocessing unavailable: ${pendingClusterFailureReason || 'unknown preparation failure'}`;
      } else {
        try {
          const primitiveClusters = preparedClusterScene.primitives[0];
          if (!primitiveClusters || preparedClusterScene.primitives.length !== 1 ||
              preparedClusterScene.clusters.length === 0 ||
              preparedClusterScene.clusters.some((cluster) => cluster.primitiveClusters !== primitiveClusters ||
                cluster.nodeIndex !== compactDrawItem.instance.nodeIndex)) {
            throw new Error('Prepared cluster mapping does not resolve to the single eligible primitive instance.');
          }
          const compaction = await factories.createCompact(
            device,
            primitiveClusters.indices,
            preparedClusterScene.cullInputs,
            options.getFrustumPlanes(),
          );
          if (!isCurrent()) {
            compaction.destroy();
            assertCurrent();
          }
          pendingWorkgroupCompactState = {
            resources: compaction,
            drawItem: compactDrawItem,
            additionalBufferBytes: preparedClusterScene.cullInputs.length * 32 + 96 +
              primitiveClusters.indices.byteLength * 2 + 4 + 4 + 20,
          };
        } catch (error) {
          assertCurrent();
          pendingWorkgroupCompactFailureReason = error instanceof Error ? error.message : String(error);
        }
      }

    assertCurrent();
    state = 'ready';
  }
  return {
    prepare,
    get state() { return state; },
    get clusterFailureReason() { return pendingClusterFailureReason; },
    get compactFailureReason() { return pendingWorkgroupCompactFailureReason; },
    transferOwnership() {
      if (state !== 'ready') throw new Error('Viewer cluster stage is not ready for transfer.');
      state = 'transferred';
      const cluster = pendingClusterState;
      const compact = pendingWorkgroupCompactState;
      pendingClusterState = undefined;
      pendingWorkgroupCompactState = undefined;
      return { cluster, compact };
    },
    rollback(): void {
      if (state === 'transferred' || state === 'rolled-back') return;
      state = 'rolled-back';
      releaseViewerClusterState(pendingClusterState);
      pendingClusterState = undefined;
      releaseViewerWorkgroupCompactState(pendingWorkgroupCompactState);
      pendingWorkgroupCompactState = undefined;
    },
  };
}

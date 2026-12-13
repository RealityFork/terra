import type { ViewerPreparedDrawItem } from '../viewer-scene-draw-stage.ts';
import type { ViewerClusterRenderState } from './viewer-cluster-stage.ts';
import type { ViewerHiZGltfClusterAdapter } from './viewer-hiz-gltf-cluster-adapter.ts';
import type { createViewerHiZActivationCoordinator } from './viewer-hiz-activation-coordinator.ts';
import { createViewerHiZStaticFrameChain } from './viewer-hiz-static-frame-chain.ts';
import { prepareViewerHiZRuntimeFrame } from './viewer-hiz-runtime-frame.ts';

export interface ViewerHiZStaticSnapshot<T extends ViewerPreparedDrawItem> {
  readonly device?: GPUDevice;
  readonly sceneIdentity?: object;
  readonly cluster?: ViewerClusterRenderState<T>;
  readonly clusterAdapter?: ViewerHiZGltfClusterAdapter;
  readonly packedIndexBuffers?: ReadonlyMap<number, GPUBuffer>;
  readonly drawItems: T[];
  readonly viewProjection?: Float32Array;
  readonly width: number;
  readonly height: number;
  readonly requested: boolean;
  readonly postprocessBlocked: boolean;
  readonly animated: boolean;
  readonly skinned: boolean;
  readonly morphed: boolean;
  readonly ssaoActive: boolean;
  readonly shadowsActive: boolean;
  readonly clusterActive: boolean;
  readonly compactActive: boolean;
  readonly lodActive: boolean;
}
export interface ViewerHiZStaticContext<T extends ViewerPreparedDrawItem> {
  readonly coordinator: ReturnType<typeof createViewerHiZActivationCoordinator>;
  read(): ViewerHiZStaticSnapshot<T>;
  pipelineFor(item: T): GPURenderPipeline;
  bindGeometry(pass: GPURenderPassEncoder, item: T): void;
  encodeColor(encoder: GPUCommandEncoder, draw: (pass: GPURenderPassEncoder) => void): void;
  setStatus(message: string): void;
  disableRequested(): void;
}

/** Owns the viewer callsite for static Hi-Z setup, indirect recording and direct fallback. */
export function createViewerHiZStaticController<T extends ViewerPreparedDrawItem>(ctx: ViewerHiZStaticContext<T>) {
  function gateSnapshot() {
    const s = ctx.read();
    if (!s.device) return undefined;
    const identity = s.sceneIdentity ?? s.drawItems;
    return ctx.coordinator.update({
      sceneIdentity: identity,
      device: s.device,
      gate: {
        requested: s.requested && !s.postprocessBlocked,
        sceneReady: s.cluster !== undefined && s.clusterAdapter !== undefined &&
          s.packedIndexBuffers !== undefined && s.drawItems.length > 0,
        canvasWidth: s.width, canvasHeight: s.height,
        hasAnimatedNodeTransforms: s.animated, hasSkinnedGeometry: s.skinned, hasMorphedGeometry: s.morphed,
        allVisibleMaterialsOpaque: s.drawItems.filter(item => item.instance.visible).every(item => item.material.alphaMode === 'OPAQUE'),
        ssaoActive: s.ssaoActive, shadowsActive: s.shadowsActive,
        drawMode: s.clusterActive || s.compactActive ? 'cluster' as const : 'direct' as const,
        clusterCullingActive: s.clusterActive, workgroupCompactionActive: s.compactActive,
        lodActive: s.lodActive, depthColorGeometryConsistent: true, cameraSnapshotConsistent: s.viewProjection !== undefined,
      },
      buildChain: async (device, width, height, signal) => {
        const current = ctx.read();
        const state = current.cluster, adapter = current.clusterAdapter;
        if (!state || !adapter || state.prepared !== identity) throw new Error('static cluster scene changed before Hi-Z setup');
        const update = adapter.updateWorldBounds();
        if (update.state !== 'ready' || update.commands.length === 0) throw new Error('static GLB cluster adapter is unavailable');
        const clusters = update.commands.map(command => ({ bounds: command.bounds, draw: command.draw }));
        const camera = current.viewProjection;
        if (!camera) throw new Error('viewer camera matrix is unavailable');
        const candidate = await createViewerHiZStaticFrameChain(device, clusters, camera, {
          width, height, maxDrawCount: current.drawItems.length, maxClusterCount: clusters.length,
          maxFramesInFlight: 2, maxTotalChainBytes: 128 * 1024 * 1024, vertexStrideBytes: 64,
        });
        if (signal.aborted || ctx.read().cluster?.prepared !== identity) {
          await candidate.dispose();
          throw new Error('Hi-Z setup was cancelled by scene change');
        }
        return candidate;
      },
    });
  }

  function render(): boolean {
    const s = ctx.read();
    if (!s.device || !s.cluster || !s.clusterAdapter || !s.packedIndexBuffers || !s.sceneIdentity || !s.viewProjection) return false;
    const runtime = prepareViewerHiZRuntimeFrame({
      prepared: s.cluster.prepared, clusterAdapter: s.clusterAdapter, drawItems: s.drawItems,
      packedIndexBuffers: s.packedIndexBuffers, clipFromWorld: s.viewProjection,
      pipelineForDrawItem: ctx.pipelineFor, vertexStrideBytes: 64,
    });
    if (runtime.state !== 'ready') {
      ctx.disableRequested();
      ctx.setStatus(`Direct fallback · Hi-Z frame validation rejected the scene (${runtime.reason}).`);
      return false;
    }
    const activation = ctx.coordinator.snapshot();
    if (activation.mode !== 'hiz') return false;
    const sceneIdentity = s.sceneIdentity, viewportWidth = s.width, viewportHeight = s.height, generation = activation.generation;
    const result = ctx.coordinator.encodeFrame({
      device: s.device, clipFromWorld: runtime.clipFromWorld, prepared: s.cluster.prepared,
      adapterUpdate: runtime.adapterUpdate, drawItems: s.drawItems, packedIndexBuffers: s.packedIndexBuffers,
      opaqueDepthDraws: runtime.depthDraws,
      recordHiZ: (encoder, bindings, indirectCommands) => ctx.encodeColor(encoder, pass => {
        for (const binding of bindings) {
          const item = binding.drawItem;
          if (!item.instance.visible) continue;
          pass.setPipeline(ctx.pipelineFor(item));
          pass.setBindGroup(1, item.material.materialBindGroup); pass.setBindGroup(2, item.instance.modelBindGroup);
          pass.setVertexBuffer(0, binding.vertexBuffer); pass.setIndexBuffer(binding.indexBuffer, 'uint32');
          pass.drawIndexedIndirect(indirectCommands, binding.indirectOffset);
        }
      }),
      recordDirect: encoder => ctx.encodeColor(encoder, pass => {
        for (const draw of runtime.colorDraws) {
          const item = draw.drawItem;
          if (!item.instance.visible) continue;
          pass.setPipeline(draw.pipeline);
          pass.setBindGroup(1, item.material.materialBindGroup); pass.setBindGroup(2, item.instance.modelBindGroup);
          ctx.bindGeometry(pass, item); pass.setIndexBuffer(item.geometry.indexBuffer, 'uint32');
          pass.drawIndexed(item.geometry.indexCount);
        }
      }),
    });
    const reportCurrentFrame = () => {
      const current = ctx.read();
      return current.requested && current.sceneIdentity === sceneIdentity &&
        current.width === viewportWidth && current.height === viewportHeight && ctx.coordinator.snapshot().generation === generation;
    };
    void result.then(frameResult => {
      if (!reportCurrentFrame()) return;
      if (frameResult.mode === 'hiz') {
        ctx.setStatus(`Hi-Z active · current depth, ${ctx.read().cluster?.prepared.clusters.length ?? 0} cluster commands. Extra prepass/pyramid work; performance is unmeasured.`);
      } else {
        ctx.disableRequested();
        ctx.setStatus(`Direct fallback · ${frameResult.reason}`);
      }
    }).catch((error: unknown) => {
      if (!reportCurrentFrame()) return;
      ctx.disableRequested();
      ctx.setStatus('Hi-Z submission failed; disabled Hi-Z and returned to direct rendering: ' +
        (error instanceof Error ? error.message : String(error)));
    });
    return true;
  }

  return { gateSnapshot, render };
}

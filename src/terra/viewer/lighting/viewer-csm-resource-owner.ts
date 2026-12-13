import { bootstrapViewerCsm, type ViewerCsmBootstrapInput, type ViewerCsmBootstrapResources, type ViewerCsmBootstrapResult } from './viewer-csm-bootstrap.ts';
import type { ViewerCsmController } from './viewer-cascaded-shadow-controller.ts';
import type { ViewerCsmMaskSceneLifecycle } from './viewer-csm-mask-scene-lifecycle.ts';
import type { ViewerCsmPipelineSet } from './viewer-csm-pipeline-bootstrap.ts';
import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';
import type { TerraViewerCsmSplitBlendLifecycle } from './viewer-csm-split-blend-lifecycle.ts';

export interface ViewerCsmResourceState {
  csmController?: ViewerCsmController;
  csmMaskSceneLifecycle?: ViewerCsmMaskSceneLifecycle;
  csmUniformBuffer?: GPUBuffer;
  csmSceneLayout?: GPUBindGroupLayout;
  csmSceneBindGroup?: GPUBindGroup;
  csmPipelineLayout?: GPUPipelineLayout;
  csmOpaquePipeline?: GPURenderPipeline;
  csmMirroredPipeline?: GPURenderPipeline;
  csmDoubleSidedPipeline?: GPURenderPipeline;
  csmMirroredDoubleSidedPipeline?: GPURenderPipeline;
  csmMorphPntPipelines?: ViewerCsmPipelineSet;
  csmMorphPntCasterPipeline?: GPURenderPipeline;
  csmCross5Pipelines?: ViewerCsmPipelineSet;
  csmOverlapPipelines: Partial<Record<TerraDirectionalShadowPcfPattern, ViewerCsmPipelineSet>>;
  csmSplitBlendLifecycle?: TerraViewerCsmSplitBlendLifecycle<ViewerCsmPipelineSet>;
  csmSplitBlendUnavailableReason: string;
  csmPcfUnavailableReason: string;
  csmShadowActiveForFrame: boolean;
  csmUnavailableReason: string;
  csmRendererUnavailableReason: string;
}
export interface ViewerCsmResourceOwnerContext {
  readonly device: GPUDevice;
  /** Releases scene-owned casters while current CSM resources are still attached. */
  releaseCasters(): Promise<unknown>;
  invalidateSelection(): void;
}
export interface ViewerCsmResourceOwnerDependencies {
  bootstrap?: (input: ViewerCsmBootstrapInput) => Promise<ViewerCsmBootstrapResult>;
}

/** Owns CSM renderer resources. Scene caster retirement remains separately available. */
export function createViewerCsmResourceOwner(context: ViewerCsmResourceOwnerContext, dependencies: ViewerCsmResourceOwnerDependencies = {}) {
  const state: ViewerCsmResourceState = {
    csmOverlapPipelines: {}, csmSplitBlendUnavailableReason: '', csmPcfUnavailableReason: '',
    csmShadowActiveForFrame: false,
    csmUnavailableReason: 'Load a static scene with supported OPAQUE geometry to prepare cascaded shadows.',
    csmRendererUnavailableReason: '',
  };
  let generation = 0;
  let disposed = false;
  let retirement = Promise.resolve();
  const pendingBuilds = new Set<Promise<unknown>>();

  function resetResources(): void {
    state.csmController = undefined; state.csmMaskSceneLifecycle = undefined;
    state.csmUniformBuffer = undefined; state.csmSceneLayout = undefined;
    state.csmSceneBindGroup = undefined; state.csmPipelineLayout = undefined;
    state.csmOpaquePipeline = undefined; state.csmMirroredPipeline = undefined;
    state.csmDoubleSidedPipeline = undefined; state.csmMirroredDoubleSidedPipeline = undefined;
    state.csmMorphPntPipelines = undefined; state.csmMorphPntCasterPipeline = undefined;
    state.csmCross5Pipelines = undefined; state.csmOverlapPipelines = {};
    state.csmSplitBlendLifecycle = undefined; state.csmShadowActiveForFrame = false;
  }
  function cleanup(resources: Pick<ViewerCsmBootstrapResources, 'controller' | 'maskLifecycle' | 'uniformBuffer'>,
    previous: Promise<unknown>): Promise<void> {
    let maskRetirement: Promise<unknown>;
    try { maskRetirement = Promise.resolve(resources.maskLifecycle.dispose()); } catch { maskRetirement = Promise.resolve(); }
    let fence: Promise<unknown>;
    try { fence = Promise.resolve(context.device.queue.onSubmittedWorkDone()); } catch { fence = Promise.resolve(); }
    return Promise.allSettled([previous, maskRetirement, fence]).then(() => {
      try { resources.controller.dispose(); } catch { /* continue cleanup on device loss */ }
      try { resources.uniformBuffer.destroy(); } catch { /* continue cleanup on device loss */ }
    });
  }
  function retire(): Promise<void> {
    ++generation;
    context.invalidateSelection();
    try { state.csmSplitBlendLifecycle?.dispose(); } catch { /* continue cleanup */ }
    let casterRetirement: Promise<unknown>;
    try { casterRetirement = Promise.resolve(context.releaseCasters()); } catch { casterRetirement = Promise.resolve(); }
    const { csmController: controller, csmMaskSceneLifecycle: maskLifecycle, csmUniformBuffer: uniformBuffer } = state;
    resetResources();
    const previous = Promise.allSettled([retirement, casterRetirement, ...pendingBuilds]);
    if (controller && maskLifecycle && uniformBuffer) {
      const pending = cleanup({ controller, maskLifecycle, uniformBuffer }, previous);
      retirement = pending;
    } else {
      retirement = previous.then(() => undefined);
    }
    return retirement;
  }
  async function performBootstrap(input: ViewerCsmBootstrapInput, epoch: number, previousRetirement: Promise<void>): Promise<ViewerCsmBootstrapResult> {
    await previousRetirement;
    if (disposed || epoch !== generation || !input.isCurrent()) return { status: 'stale' };
    const result = await (dependencies.bootstrap ?? bootstrapViewerCsm)({
      ...input, isCurrent: () => !disposed && epoch === generation && input.isCurrent(),
    });
    if (result.status !== 'ready') return result;
    if (disposed || epoch !== generation || !input.isCurrent()) {
      await cleanup(result.resources, previousRetirement);
      return { status: 'stale' };
    }
    if (state.csmController || state.csmUniformBuffer || state.csmMaskSceneLifecycle) {
      await cleanup(result.resources, previousRetirement);
      throw new Error('CSM resources are already active; retire them before bootstrap.');
    }
    const r = result.resources;
    state.csmController = r.controller; state.csmMaskSceneLifecycle = r.maskLifecycle;
    state.csmUniformBuffer = r.uniformBuffer; state.csmSceneLayout = r.sceneLayout;
    state.csmSceneBindGroup = r.sceneBindGroup; state.csmPipelineLayout = r.pipelineLayout;
    return result;
  }
  function bootstrap(input: ViewerCsmBootstrapInput): Promise<ViewerCsmBootstrapResult> {
    if (disposed) return Promise.resolve({ status: 'stale' });
    const epoch = ++generation;
    const operation = performBootstrap(input, epoch, retirement);
    pendingBuilds.add(operation);
    void operation.then(() => pendingBuilds.delete(operation), () => pendingBuilds.delete(operation));
    return operation;
  }
  function dispose(): Promise<void> { disposed = true; return retire(); }
  return { state, bootstrap, retire, dispose, get retirement() { return retirement; } };
}

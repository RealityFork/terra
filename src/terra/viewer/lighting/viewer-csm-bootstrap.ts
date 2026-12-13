import { createViewerCascadedShadowController, type ViewerCsmController } from './viewer-cascaded-shadow-controller.ts';
import { ViewerCsmMaskSceneLifecycle } from './viewer-csm-mask-scene-lifecycle.ts';
import { TERRA_VIEWER_CSM_UNIFORM_BYTES } from './viewer-csm-shader.ts';

export interface ViewerCsmBootstrapInput {
  readonly device: GPUDevice;
  readonly sceneUniformBuffer: GPUBuffer;
  readonly diffuseShUniformBuffer: GPUBuffer;
  readonly shadowUniformBuffer: GPUBuffer;
  readonly materialLayout: GPUBindGroupLayout;
  readonly modelLayout: GPUBindGroupLayout;
  readonly sceneUniformBytes: number;
  readonly diffuseShUniformBytes: number;
  readonly shadowUniformBytes: number;
  isCurrent(): boolean;
}
export interface ViewerCsmBootstrapResources {
  readonly uniformBuffer: GPUBuffer;
  readonly sceneLayout: GPUBindGroupLayout;
  readonly sceneBindGroup: GPUBindGroup;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly controller: ViewerCsmController;
  readonly maskLifecycle: ViewerCsmMaskSceneLifecycle;
}
export type ViewerCsmBootstrapResult =
  | { readonly status: 'ready'; readonly resources: ViewerCsmBootstrapResources }
  | { readonly status: 'stale' }
  | { readonly status: 'unavailable'; readonly reason: string };

export interface ViewerCsmBootstrapFactories {
  createController: typeof createViewerCascadedShadowController;
  createMaskLifecycle: (options: ConstructorParameters<typeof ViewerCsmMaskSceneLifecycle>[0]) => ViewerCsmMaskSceneLifecycle;
}

/** Builds the complete CSM scene resource set before transferring ownership to the viewer. */
export async function bootstrapViewerCsm(
  input: ViewerCsmBootstrapInput,
  factories: ViewerCsmBootstrapFactories = {
    createController: createViewerCascadedShadowController,
    createMaskLifecycle: options => new ViewerCsmMaskSceneLifecycle(options),
  },
): Promise<ViewerCsmBootstrapResult> {
  const { device } = input;
  let uniformBuffer: GPUBuffer | undefined;
  let controller: ViewerCsmController | undefined;
  let maskLifecycle: ViewerCsmMaskSceneLifecycle | undefined;
  const cleanup = async () => {
    try { await maskLifecycle?.dispose(); } catch { /* continue cleanup */ }
    try { controller?.dispose(); } catch { /* continue cleanup */ }
    try { uniformBuffer?.destroy(); } catch { /* device loss */ }
  };
  try {
    uniformBuffer = device.createBuffer({
      label: 'Terra viewer CSM receiver uniforms',
      size: TERRA_VIEWER_CSM_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const sceneLayout = device.createBindGroupLayout({
      label: 'Terra viewer CSM scene uniforms',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: input.sceneUniformBytes } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: input.diffuseShUniformBytes } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: input.shadowUniformBytes } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: TERRA_VIEWER_CSM_UNIFORM_BYTES } },
      ],
    });
    const sceneBindGroup = device.createBindGroup({
      label: 'Terra viewer CSM scene bindings', layout: sceneLayout,
      entries: [
        { binding: 0, resource: { buffer: input.sceneUniformBuffer } },
        { binding: 1, resource: { buffer: input.diffuseShUniformBuffer } },
        { binding: 2, resource: { buffer: input.shadowUniformBuffer } },
        { binding: 3, resource: { buffer: uniformBuffer } },
      ],
    });
    controller = await factories.createController(device, {
      width: 512, height: 512, cascadeCount: 3, depthBias: 2, depthBiasSlopeScale: 1.5,
      maxDepthBytes: 16 * 1024 * 1024, logarithmicBlend: 0.5, lightDepthPadding: 100, overlapFraction: 0,
    });
    if (!input.isCurrent()) { await cleanup(); return { status: 'stale' }; }
    const casterMatrixLayout = controller.casterMatrixBindGroupLayout;
    if (!casterMatrixLayout) throw new Error('CSM caster matrix bind-group layout is unavailable.');
    maskLifecycle = factories.createMaskLifecycle({
      device, lightMatrixBindGroupLayout: casterMatrixLayout,
      depthOptions: { depthBias: controller.config.depthBias ?? 0, depthBiasSlopeScale: controller.config.depthBiasSlopeScale ?? 0 },
    });
    const pipelineLayout = device.createPipelineLayout({
      label: 'Terra viewer CSM PBR pipeline layout',
      bindGroupLayouts: [sceneLayout, input.materialLayout, input.modelLayout, controller.receiverBindGroupLayout!],
    });
    if (!input.isCurrent()) { await cleanup(); return { status: 'stale' }; }
    return { status: 'ready', resources: { uniformBuffer, sceneLayout, sceneBindGroup, pipelineLayout, controller, maskLifecycle } };
  } catch (error) {
    await cleanup();
    if (!input.isCurrent()) return { status: 'stale' };
    return { status: 'unavailable', reason: error instanceof Error ? error.message : String(error) };
  }
}

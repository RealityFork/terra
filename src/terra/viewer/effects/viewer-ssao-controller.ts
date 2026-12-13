import { createTerraViewerSsaoSetup, type TerraViewerSsaoPrepass } from '../../postprocess/ssao-viewer-prepass.ts';

export const VIEWER_SSAO_OPTIONS = { radius: 0.75, bias: 0.015, sampleRadiusPixels: 2, intensity: 0.8 } as const;

export interface ViewerSsaoDraw {
  readonly instance: { readonly visible: boolean };
  readonly material: { readonly alphaMode: 'OPAQUE' | 'MASK' | 'BLEND'; readonly hasNormalMap: boolean };
}
export interface ViewerSsaoShadow {
  readonly map: { readonly depthView: GPUTextureView; readonly comparisonSampler: GPUSampler };
}
export interface ViewerSsaoContext<T extends ViewerSsaoDraw> {
  read(): {
    readonly device?: GPUDevice;
    readonly modelLayout?: GPUBindGroupLayout;
    readonly visibilityLayout?: GPUBindGroupLayout;
    readonly shadowVisibilityLayout?: GPUBindGroupLayout;
    readonly requested: boolean;
    readonly width: number;
    readonly height: number;
    readonly animationActive: boolean;
    readonly drawItems: readonly T[];
    readonly shadow?: ViewerSsaoShadow;
  };
  setStatus(message: string): void;
  disable(): void;
  pipelineForDrawItem(item: T): GPURenderPipeline;
}
export function isViewerSsaoDraw(item: ViewerSsaoDraw): boolean {
  return item.material.alphaMode === 'OPAQUE' && !item.material.hasNormalMap;
}

/** Owns one SSAO prepass and rejects stale asynchronous setup after release. */
export function createViewerSsaoController<T extends ViewerSsaoDraw>(
  context: ViewerSsaoContext<T>,
  createSetup: typeof createTerraViewerSsaoSetup = createTerraViewerSsaoSetup,
) {
  let prepass: TerraViewerSsaoPrepass | undefined;
  let visibilityBindGroup: GPUBindGroup | undefined;
  let shadowVisibilityBindGroup: GPUBindGroup | undefined;
  let shadowVisibilityOwner: ViewerSsaoShadow | undefined;
  let shadowVisibilityPrepass: TerraViewerSsaoPrepass | undefined;
  let request = 0;
  let initializing = false;
  let enabled = false;

  function release(): void {
    request += 1;
    initializing = false;
    enabled = false;
    visibilityBindGroup = undefined;
    shadowVisibilityBindGroup = undefined;
    shadowVisibilityOwner = undefined;
    shadowVisibilityPrepass = undefined;
    const previous = prepass;
    prepass = undefined;
    try { previous?.dispose(); } catch { /* best-effort during device loss */ }
  }

  function updateStatus(): void {
    const state = context.read();
    if (!state.requested) {
      context.setStatus('Disabled · direct and emissive lighting are unchanged.');
      return;
    }
    if (state.animationActive) {
      context.setStatus('Unavailable for scenes with animation clips; AO is not run.');
      return;
    }
    const eligible = state.drawItems.filter(item => item.instance.visible && isViewerSsaoDraw(item));
    if (eligible.length === 0) {
      context.setStatus('No supported OPAQUE draws without normal maps; AO is not run.');
      return;
    }
    const omitted = state.drawItems.some(item => item.material.alphaMode !== 'OPAQUE' || item.material.hasNormalMap);
    context.setStatus(enabled
      ? 'Enabled · diffuse SH only. MASK/BLEND and normal-mapped draws are omitted from AO occluders.'
      : omitted
        ? 'Preparing · MASK/BLEND and normal-mapped draws will be omitted from AO occluders.'
        : 'Preparing texture-backed SSAO.');
  }

  async function ensure(): Promise<void> {
    const state = context.read();
    const { device, modelLayout, visibilityLayout } = state;
    if (!device || !modelLayout || !visibilityLayout || !state.requested ||
        !state.width || !state.height || prepass || initializing) return;
    if (state.animationActive || !state.drawItems.some(item => item.instance.visible && isViewerSsaoDraw(item))) {
      updateStatus();
      return;
    }
    const currentRequest = ++request;
    initializing = true;
    try {
      const candidate = await createSetup(device, modelLayout, visibilityLayout, state.width, state.height);
      const current = context.read();
      if (currentRequest !== request || current.device !== device || !current.requested) {
        candidate.prepass.dispose();
        return;
      }
      prepass = candidate.prepass;
      visibilityBindGroup = candidate.visibilityBindGroup;
      initializing = false;
      enabled = true;
      updateStatus();
    } catch (error) {
      if (currentRequest !== request) return;
      prepass = undefined;
      visibilityBindGroup = undefined;
      initializing = false;
      context.disable();
      enabled = false;
      context.setStatus('SSAO disabled; baseline rendering continues: ' +
        (error instanceof Error ? error.message : String(error)));
    }
  }

  function bind(pass: GPURenderPassEncoder, item: T): void {
    if (!enabled || !visibilityBindGroup || !isViewerSsaoDraw(item)) return;
    const state = context.read();
    const shadow = state.shadow;
    if (!shadow) {
      pass.setBindGroup(3, visibilityBindGroup);
      return;
    }
    if (!prepass || !state.shadowVisibilityLayout) return;
    if (!shadowVisibilityBindGroup || shadowVisibilityOwner !== shadow || shadowVisibilityPrepass !== prepass) {
      try {
        shadowVisibilityBindGroup = state.device!.createBindGroup({
          label: 'Terra viewer combined directional shadow and SSAO inputs',
          layout: state.shadowVisibilityLayout,
          entries: [
            { binding: 0, resource: shadow.map.depthView },
            { binding: 1, resource: shadow.map.comparisonSampler },
            { binding: 2, resource: prepass.outputTexture.createView() },
          ],
        });
        shadowVisibilityOwner = shadow;
        shadowVisibilityPrepass = prepass;
      } catch (error) {
        release();
        context.disable();
        context.setStatus('SSAO disabled; baseline rendering continues: ' +
          (error instanceof Error ? error.message : String(error)));
        pass.setPipeline(context.pipelineForDrawItem(item));
        return;
      }
    }
    pass.setBindGroup(3, shadowVisibilityBindGroup);
  }

  return {
    release, updateStatus, ensure, bind,
    get prepass() { return prepass; },
    get enabled() { return enabled; },
    get initializing() { return initializing; },
  };
}

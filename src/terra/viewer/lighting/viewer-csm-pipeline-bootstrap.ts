import type { TerraDevice } from '../../gpu/device.ts';
import type { ViewerCsmResourceState } from './viewer-csm-resource-owner.ts';
import type { createViewerPipelineFactory } from '../viewer-pipeline-factory.ts';
import type { TerraDirectionalShadowPcfPattern } from '../../lighting/shadows/directional-shadow-filter.ts';
import { createViewerCsmMorphPntCasterPipeline } from './viewer-csm-morph-pnt-caster.ts';
import { createTerraViewerCsmPipelineGroup } from './viewer-csm-pipeline-builder.ts';
import { TerraViewerCsmSplitBlendLifecycle } from './viewer-csm-split-blend-lifecycle.ts';

export interface ViewerCsmPipelineSet {
  readonly opaque: GPURenderPipeline; readonly mirrored: GPURenderPipeline;
  readonly doubleSided: GPURenderPipeline; readonly mirroredDoubleSided: GPURenderPipeline;
}
export interface ViewerCsmPipelineBootstrapContext {
  readonly terra: TerraDevice | undefined;
  readonly state: ViewerCsmResourceState;
  readonly modelLayout: GPUBindGroupLayout | undefined;
  readonly csmToggle: HTMLInputElement;
  readonly csmStatus: HTMLSpanElement;
  readonly csmPcfCross5Toggle: HTMLInputElement;
  readonly csmSplitBlendToggle: HTMLInputElement;
  onLifecycleChanged(): void;
  syncViewerCsmPcfStatus(message?: string): void;
  viewerCsmHardSplitPipelineSet(): ViewerCsmPipelineSet | undefined;
}

/** Builds CSM pipeline variants while preserving static and hard-split fallback paths. */
export async function bootstrapViewerCsmPipelines(
  ctx: ViewerCsmPipelineBootstrapContext,
  device: GPUDevice,
  format: GPUTextureFormat,
  createPipeline: ReturnType<typeof createViewerPipelineFactory>['createPipeline'],
  splitBlendFraction: number,
): Promise<boolean> {
    const controller = ctx.state.csmController;
    const pipelineLayout = ctx.state.csmPipelineLayout;
    const isCurrent = () => ctx.terra?.device === device && ctx.terra.state === 'active' &&
      ctx.state.csmController === controller && ctx.state.csmPipelineLayout === pipelineLayout;
    if (controller && pipelineLayout) {
      try {
        const csmPipelines = await Promise.all([
          createPipeline(device, format, false, false, false, false, false, false, false, true),
          createPipeline(device, format, false, true, false, false, false, false, false, true),
          createPipeline(device, format, true, false, false, false, false, false, false, true),
          createPipeline(device, format, true, true, false, false, false, false, false, true),
        ]);
        if (!isCurrent()) return false;
        [ctx.state.csmOpaquePipeline, ctx.state.csmMirroredPipeline, ctx.state.csmDoubleSidedPipeline, ctx.state.csmMirroredDoubleSidedPipeline] = csmPipelines;
        ctx.state.csmRendererUnavailableReason = '';
        ctx.state.csmUnavailableReason = '';
        ctx.csmToggle.disabled = false;
        ctx.csmToggle.checked = false;
        ctx.csmStatus.textContent = ctx.state.csmUnavailableReason;
        try {
          const pntPipelines = await Promise.all([
            createPipeline(device, format, false, false, false, false, false, false, true, true, 'box9', true),
            createPipeline(device, format, false, true, false, false, false, false, true, true, 'box9', true),
            createPipeline(device, format, true, false, false, false, false, false, true, true, 'box9', true),
            createPipeline(device, format, true, true, false, false, false, false, true, true, 'box9', true),
          ]);
          if (!isCurrent()) return false;
          const matrixLayout = controller.casterMatrixBindGroupLayout;
          if (!matrixLayout || !ctx.modelLayout) {
            throw new Error('CSM cascade matrix or model bind-group layout is unavailable for PNT casters.');
          }
          const pntDepthPipeline = await createViewerCsmMorphPntCasterPipeline(
            device,
            matrixLayout,
            ctx.modelLayout,
            {
              depthBias: ctx.state.csmController?.config.depthBias ?? 0,
              depthBiasSlopeScale: ctx.state.csmController?.config.depthBiasSlopeScale ?? 0,
            },
          );
          if (!isCurrent()) return false;
          ctx.state.csmMorphPntPipelines = {
            opaque: pntPipelines[0]!,
            mirrored: pntPipelines[1]!,
            doubleSided: pntPipelines[2]!,
            mirroredDoubleSided: pntPipelines[3]!,
          };
          ctx.state.csmMorphPntCasterPipeline = pntDepthPipeline;
        } catch (error) {
          if (!isCurrent()) return false;
          ctx.state.csmMorphPntPipelines = undefined;
          ctx.state.csmMorphPntCasterPipeline = undefined;
          ctx.state.csmUnavailableReason = 'Morph+skin CSM caster pipelines unavailable; static CSM remains available: ' +
            (error instanceof Error ? error.message : String(error));
          ctx.csmStatus.textContent = ctx.state.csmUnavailableReason;
        }
      } catch (error) {
        if (!isCurrent()) return false;
        ctx.state.csmOpaquePipeline = undefined;
        ctx.state.csmMirroredPipeline = undefined;
        ctx.state.csmDoubleSidedPipeline = undefined;
        ctx.state.csmMirroredDoubleSidedPipeline = undefined;
        ctx.csmToggle.disabled = true;
        ctx.state.csmRendererUnavailableReason = 'CSM receiver pipeline unavailable; single-map directional shadows remain available: ' +
          (error instanceof Error ? error.message : String(error));
        ctx.state.csmUnavailableReason = ctx.state.csmRendererUnavailableReason;
        ctx.csmStatus.textContent = ctx.state.csmUnavailableReason;
      }

      if (ctx.state.csmOpaquePipeline && ctx.state.csmMirroredPipeline && ctx.state.csmDoubleSidedPipeline && ctx.state.csmMirroredDoubleSidedPipeline) {
        try {
          const cross5 = await Promise.all([
            createPipeline(device, format, false, false, false, false, false, false, false, true, 'cross5'),
            createPipeline(device, format, false, true, false, false, false, false, false, true, 'cross5'),
            createPipeline(device, format, true, false, false, false, false, false, false, true, 'cross5'),
            createPipeline(device, format, true, true, false, false, false, false, false, true, 'cross5'),
          ]);
          if (!isCurrent()) return false;
          ctx.state.csmCross5Pipelines = {
            opaque: cross5[0]!, mirrored: cross5[1]!,
            doubleSided: cross5[2]!, mirroredDoubleSided: cross5[3]!,
          };
          ctx.state.csmPcfUnavailableReason = '';
          ctx.csmPcfCross5Toggle.checked = false;
          ctx.csmPcfCross5Toggle.disabled = false;
          ctx.syncViewerCsmPcfStatus();
        } catch (error) {
          if (!isCurrent()) return false;
          ctx.state.csmCross5Pipelines = undefined;
          ctx.csmPcfCross5Toggle.checked = false;
          ctx.csmPcfCross5Toggle.disabled = true;
          ctx.state.csmPcfUnavailableReason = error instanceof Error ? error.message : String(error);
          ctx.syncViewerCsmPcfStatus();
        }
      } else {
        ctx.state.csmCross5Pipelines = undefined;
        ctx.csmPcfCross5Toggle.checked = false;
        ctx.csmPcfCross5Toggle.disabled = true;
        ctx.state.csmPcfUnavailableReason = 'box9 CSM receiver pipelines are unavailable';
        ctx.syncViewerCsmPcfStatus();
      }

      const hardBox9 = ctx.viewerCsmHardSplitPipelineSet();
      if (hardBox9 && ctx.state.csmController) {
        ctx.onLifecycleChanged();
        ctx.state.csmSplitBlendLifecycle = new TerraViewerCsmSplitBlendLifecycle(hardBox9);
        const buildOverlapGroup = (pattern: TerraDirectionalShadowPcfPattern) =>
          createTerraViewerCsmPipelineGroup(pattern, splitBlendFraction, (shaderSource, variant) => {
            const doubleSided = variant === 'doubleSided' || variant === 'mirroredDoubleSided';
            const mirrored = variant === 'mirrored' || variant === 'mirroredDoubleSided';
            return createPipeline(
              device,
              format,
              doubleSided,
              mirrored,
              false,
              false,
              false,
              false,
              false,
              true,
              pattern,
              false,
              shaderSource,
            );
          });
        const overlapResults = await Promise.allSettled([
          buildOverlapGroup('box9'),
          ...(ctx.state.csmCross5Pipelines ? [buildOverlapGroup('cross5')] : []),
        ]);
        if (!isCurrent()) return false;
        const box9Result = overlapResults[0];
        if (box9Result?.status === 'fulfilled') {
          ctx.state.csmOverlapPipelines.box9 = box9Result.value.pipelines;
          ctx.state.csmSplitBlendUnavailableReason = '';
          ctx.csmSplitBlendToggle.disabled = false;
        } else {
          ctx.csmSplitBlendToggle.checked = false;
          ctx.csmSplitBlendToggle.disabled = true;
          ctx.state.csmSplitBlendUnavailableReason = box9Result?.status === 'rejected'
            ? String(box9Result.reason)
            : 'box9 overlap candidate did not complete';
        }
        const cross5Result = overlapResults[1];
        if (cross5Result?.status === 'fulfilled') {
          ctx.state.csmOverlapPipelines.cross5 = cross5Result.value.pipelines;
        }
        ctx.syncViewerCsmPcfStatus();
      } else {
        ctx.csmSplitBlendToggle.disabled = true;
        ctx.state.csmSplitBlendUnavailableReason = 'box9 hard-split receiver pipelines are unavailable';
        ctx.syncViewerCsmPcfStatus();
      }
    }

return true;
}

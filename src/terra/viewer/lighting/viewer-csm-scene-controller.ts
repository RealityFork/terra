import type { TerraDevice } from '../../gpu/device.ts';
import type { ViewerSceneData } from '../viewer-scene-geometry.ts';
import type { StaticSceneGLB } from '../../gltf/gltf-static-scene.ts';
import type { GltfTextureTransformDocument } from '../../gltf/materials/gltf-texture-transform.ts';
import type { TerraTexture } from '../../materials/texture.ts';
import type { ViewerCsmController } from './viewer-cascaded-shadow-controller.ts';
import type { ViewerCsmMaskSceneLifecycle } from './viewer-csm-mask-scene-lifecycle.ts';
import type { ViewerCsmCasterBoundsLifecycle } from './viewer-csm-caster-bounds-lifecycle.ts';
import { prepareViewerCsmCasters, uploadViewerCsmCasters } from './viewer-csm-casters.ts';

export interface ViewerCsmSceneContext {
  readonly terra: TerraDevice | undefined;
  readonly csmController: ViewerCsmController | undefined;
  readonly csmMaskSceneLifecycle: ViewerCsmMaskSceneLifecycle | undefined;
  readonly csmCasterBoundsLifecycle: ViewerCsmCasterBoundsLifecycle;
  readonly csmOpaquePipeline: GPURenderPipeline | undefined;
  readonly csmSceneBindGroup: GPUBindGroup | undefined;
  readonly csmRendererUnavailableReason: string;
  readonly drawItems: readonly object[];
  readonly requestSequence: number;
  readonly csmToggle: HTMLInputElement;
  readonly csmStatus: HTMLSpanElement;
  csmShadowActiveForFrame: boolean;
  csmUnavailableReason: string;
  updateViewerShadowState(): void;
}
export interface ViewerCsmCasterBatch {
  readonly positions: GPUBuffer;
  readonly vertexCount: number;
  readonly casterCount: number;
  readonly omittedMaskCount: number;
  readonly omittedBlendCount: number;
}

/** Owns static CSM caster staging; mask textures remain borrowed from the viewer. */
export function createViewerCsmSceneController(
  ctx: ViewerCsmSceneContext,
  dependencies?: {
    prepareCasters?: typeof prepareViewerCsmCasters;
    uploadCasters?: typeof uploadViewerCsmCasters;
  },
) {
  let generation = 0;
  let csmCasterBoundsGeneration = 0;
  let csmCasterBuffer: GPUBuffer | undefined;
  let csmCasterBatch: ViewerCsmCasterBatch | undefined;

function releaseViewerCsmCasters(): Promise<void> {
  generation += 1;
  csmCasterBoundsGeneration = ctx.csmCasterBoundsLifecycle.beginScene();
  try { ctx.csmController?.setEnabled(false); } catch { /* preserve teardown */ }
  ctx.csmShadowActiveForFrame = false;
  const previous = csmCasterBuffer;
  csmCasterBuffer = undefined;
  csmCasterBatch = undefined;
  const maskRetirement = ctx.csmMaskSceneLifecycle?.clear() ?? Promise.resolve();
  void maskRetirement.catch(() => {});
  try { previous?.destroy(); } catch { /* device-loss cleanup */ }
  return maskRetirement;
}

async function prepareViewerCsmScene(
  scene: ViewerSceneData,
  maskScene: StaticSceneGLB,
  document: GltfTextureTransformDocument,
  maskTextures: ReadonlyMap<number, TerraTexture>,
  whiteFallback: TerraTexture,
  radius: number,
  requestId: number,
  allowEmptyOpaqueForDynamicMorphSkin = false,
): Promise<void> {
  releaseViewerCsmCasters();
  ctx.csmToggle.checked = false;
  ctx.csmToggle.disabled = true;
  if (!ctx.csmController || !ctx.csmOpaquePipeline || !ctx.csmSceneBindGroup) {
    ctx.csmUnavailableReason = ctx.csmRendererUnavailableReason || ctx.csmUnavailableReason ||
      'CSM unavailable; single-map directional shadows remain available.';
    ctx.csmStatus.textContent = ctx.csmUnavailableReason;
    return;
  }
  const sceneDrawItems = ctx.drawItems;
  const setupGeneration = generation;
  const setupController = ctx.csmController;
  const setupMaskLifecycle = ctx.csmMaskSceneLifecycle;
  const setupDevice = ctx.terra;
  const isCurrent = () => setupGeneration === generation && requestId === ctx.requestSequence &&
    sceneDrawItems === ctx.drawItems && ctx.csmController === setupController &&
    ctx.csmMaskSceneLifecycle === setupMaskLifecycle && ctx.terra === setupDevice && ctx.terra?.state === 'active';
  let candidateBuffer: GPUBuffer | undefined;
  try {
    const maskLifecycle = ctx.csmMaskSceneLifecycle;
    if (!maskLifecycle) throw new Error('MASK CSM scene lifecycle is unavailable');
    const maskReady = await maskLifecycle.selectScene(async (signal) => {
      if (signal.aborted) throw new Error('MASK CSM scene selection was cancelled');
      return {
        scene: maskScene,
        document,
        resolveTexture: (textureIndex) => {
          const texture = textureIndex === null ? whiteFallback : maskTextures.get(textureIndex);
          if (!texture) throw new Error(`MASK texture ${String(textureIndex)} is not available in the selected viewer scene.`);
          return { view: texture.view, sampler: texture.sampler };
        },
        // The viewer owns these shared uploads and releases them with activeTextures.
        dispose: () => {},
      };
    });
    if (!isCurrent()) return;
    if (!maskReady || !maskLifecycle.canSubmitCsmFrame) {
      throw maskLifecycle.error ?? new Error('MASK CSM resources are not ready for the selected scene');
    }
    const preparedBounds = allowEmptyOpaqueForDynamicMorphSkin
      ? { status: 'baseline-fallback' as const, reason: 'animated morph+skin caster bounds are not cached; using receiver slices and configured light-depth padding.' }
      : ctx.csmCasterBoundsLifecycle.prepare(csmCasterBoundsGeneration, scene);
    const prepared = (dependencies?.prepareCasters ?? prepareViewerCsmCasters)(scene);
    if (prepared.casterCount === 0 && !maskLifecycle.hasMaskDraws && !allowEmptyOpaqueForDynamicMorphSkin) {
      throw new Error('selected scene has no supported OPAQUE or MASK CSM casters');
    }
    const nextConfig = { ...ctx.csmController.config, lightDepthPadding: Math.max(radius * 8, 1) };
    if (!await ctx.csmController.reconfigure(nextConfig)) {
      throw ctx.csmController.error ?? new Error('CSM map configuration was not committed');
    }
    if (!isCurrent() || !ctx.terra) return;
    candidateBuffer = prepared.vertexCount === 0
      ? ctx.terra.device.createBuffer({
          label: 'empty OPAQUE CSM caster batch for MASK-only scene',
          size: 12,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
        })
      : await (dependencies?.uploadCasters ?? uploadViewerCsmCasters)(ctx.terra.device, prepared);
    if (!isCurrent()) {
      candidateBuffer.destroy();
      return;
    }
    csmCasterBuffer = candidateBuffer;
    csmCasterBatch = {
      positions: candidateBuffer,
      vertexCount: prepared.vertexCount,
      casterCount: prepared.casterCount,
      omittedMaskCount: prepared.omittedMaskCount,
      omittedBlendCount: prepared.omittedBlendCount,
    };
    candidateBuffer = undefined;
    ctx.csmUnavailableReason = '';
    ctx.csmToggle.disabled = false;
    const boundsNote = preparedBounds.status === 'ready'
      ? ' Static OPAQUE world bounds prepared; each cascade fit still performs Float32 representability checks.'
      : ` Off-camera caster bounds unavailable; baseline fitting does not guarantee off-camera shadow coverage. ${preparedBounds.reason}`;
    ctx.csmStatus.textContent = `Ready · 3 × 512² maps; ${prepared.casterCount} OPAQUE + ${maskLifecycle.hasMaskDraws ? 'alpha-tested MASK' : '0 MASK'} casters` +
      (prepared.omittedBlendCount ? `; omitted BLEND ${prepared.omittedBlendCount} casters.` : '.') +
      ' Static direct receivers only.' + boundsNote;
  } catch (error) {
    try { candidateBuffer?.destroy(); } catch { /* best effort */ }
    if (!isCurrent()) return;
    void ctx.csmMaskSceneLifecycle?.clear().catch(() => {});
    ctx.csmUnavailableReason = 'CSM unavailable; single-map directional shadows remain available: ' +
      (error instanceof Error ? error.message : String(error));
    ctx.csmStatus.textContent = ctx.csmUnavailableReason;
  }
  ctx.updateViewerShadowState();
}


return { release: releaseViewerCsmCasters, prepare: prepareViewerCsmScene, get batch() { return csmCasterBatch; }, get boundsGeneration() { return csmCasterBoundsGeneration; } };
}

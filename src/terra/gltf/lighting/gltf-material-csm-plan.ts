import type { GltfMaterialDrawPlan, GltfMaterialPipelineKind } from '../materials/gltf-material-pipeline.ts';

export type GltfMaterialCsmReceiver = 'pbr-shadow' | 'pbr-mask-shadow' | 'pbr-direct' | 'unlit';
export type GltfMaterialCsmCaster = 'opaque' | 'mask' | 'none';

export interface GltfMaterialCsmDrawPlan extends GltfMaterialDrawPlan {
  readonly receiver: GltfMaterialCsmReceiver;
  readonly caster: GltfMaterialCsmCaster;
  readonly cullMode: 'none' | 'back';
  readonly csmReceiverPipelineKey: string;
}

export interface GltfMaterialCsmPlan {
  readonly draws: readonly GltfMaterialCsmDrawPlan[];
  /** False disables whole-scene CSM to avoid silently omitting MASK silhouettes. */
  readonly canSubmitCsmFrame: boolean;
  readonly fallbackReason?: string;
}

export class GltfMaterialCsmPlanError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMaterialCsmPlanError';
  }
}

function isPipeline(value: unknown): value is GltfMaterialPipelineKind {
  return value === 'pbr' || value === 'unlit';
}

/**
 * Add explicit directional-shadow receive/cast policy to the generic material
 * draw plan. Unlit never receives lighting or shadows. OPAQUE and accepted MASK
 * coverage cast; BLEND is omitted from the depth map. Missing MASK encoding
 * disables the complete CSM frame rather than producing partial coverage.
 */
export function prepareGltfMaterialCsmPlan(
  draws: readonly GltfMaterialDrawPlan[],
  options: { readonly maskCasterReady: boolean },
): GltfMaterialCsmPlan {
  if (!Array.isArray(draws)) throw new GltfMaterialCsmPlanError('material draw plan must be an array');
  if (typeof options?.maskCasterReady !== 'boolean') {
    throw new GltfMaterialCsmPlanError('maskCasterReady must be an explicit boolean');
  }
  let hasMaskCasters = false;
  const planned: GltfMaterialCsmDrawPlan[] = [];

  for (let index = 0; index < draws.length; index += 1) {
    const draw = draws[index];
    if (!draw || !isPipeline(draw.pipeline) ||
        (draw.alphaMode !== 'OPAQUE' && draw.alphaMode !== 'MASK' && draw.alphaMode !== 'BLEND') ||
        typeof draw.doubleSided !== 'boolean' ||
        (draw.materialIndex !== null && (!Number.isSafeInteger(draw.materialIndex) || draw.materialIndex < 0))) {
      throw new GltfMaterialCsmPlanError('material draw ' + index + ' is malformed');
    }

    const receiver: GltfMaterialCsmReceiver = draw.pipeline === 'unlit'
      ? 'unlit'
      : draw.alphaMode === 'BLEND'
        ? 'pbr-direct'
        : draw.alphaMode === 'MASK'
          ? 'pbr-mask-shadow'
          : 'pbr-shadow';
    const caster: GltfMaterialCsmCaster = draw.alphaMode === 'OPAQUE'
      ? 'opaque'
      : draw.alphaMode === 'MASK'
        ? 'mask'
        : 'none';
    if (caster === 'mask') hasMaskCasters = true;
    const csmReceiverPipelineKey = receiver + ':' + draw.alphaMode + ':' + (draw.doubleSided ? 'double' : 'single');
    planned.push(Object.freeze({
      ...draw,
      receiver,
      caster,
      cullMode: draw.doubleSided ? 'none' : 'back',
      csmReceiverPipelineKey,
    }));
  }

  const canSubmitCsmFrame = !hasMaskCasters || options.maskCasterReady;
  return Object.freeze({
    draws: Object.freeze(planned),
    canSubmitCsmFrame,
    ...(canSubmitCsmFrame ? {} : {
      fallbackReason: 'CSM disabled: this scene has MASK casters but no ready alpha-tested MASK depth encoder',
    }),
  });
}

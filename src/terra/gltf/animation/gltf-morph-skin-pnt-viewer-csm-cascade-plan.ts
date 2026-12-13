import type { GltfMaterialCsmPlan } from '../lighting/gltf-material-csm-plan.ts';
import type { GltfMorphSkinDirectionalShadowPlan } from './gltf-morph-skin-pnt-directional-shadow.ts';
import {
  beginGltfMorphSkinPntDirectionalCascadeSceneFrame,
  type GltfMorphSkinPntDirectionalCascadeSceneFrame,
  type GltfMorphSkinPntDirectionalShadowFrameItem,
} from './gltf-morph-skin-pnt-directional-shadow.ts';
import type { GltfMorphSkinPntViewerScenePlan } from './gltf-morph-skin-pnt-viewer-plan.ts';
import type { ViewerCsmEligibilityInput } from '../../viewer/lighting/viewer-csm-eligibility.ts';

export class GltfMorphSkinPntViewerCsmCascadePlanError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphSkinPntViewerCsmCascadePlanError';
  }
}

export type GltfMorphSkinPntViewerCsmGateState = Omit<
  ViewerCsmEligibilityInput,
  'animated' | 'skinned' | 'morphed'
> & {
  /** The dedicated CSM mode toggle; distinct from the directional-shadow toggle. */
  readonly csmEnabled: boolean;
};

export interface GltfMorphSkinPntViewerCsmCascadeReadiness {
  /** Maps must be the active candidate set, not a retained prior-scene set. */
  readonly activeCascadeMapCount: number;
  /** The morph P/N/T depth path must have completed pipeline creation for every cascade role. */
  readonly morphDepthCascadePipelineCount: number;
  /** The viewer's exact morph P/N/T color pipeline must be ready. */
  readonly morphColorPipelineReady: boolean;
  /** The CSM receiver pipelines for the planned direct material routes must be ready. */
  readonly csmReceiverPipelineReady: boolean;
  /** Other planned OPAQUE static casters must be ready for the same candidate CSM set. */
  readonly staticCasterPathReady: boolean;
}

export interface GltfMorphSkinPntViewerCsmCascadeInput {
  readonly scenePlan: GltfMorphSkinPntViewerScenePlan;
  readonly directionalShadowPlan: GltfMorphSkinDirectionalShadowPlan;
  readonly materialCsmPlan: GltfMaterialCsmPlan;
  readonly gates: GltfMorphSkinPntViewerCsmGateState;
  readonly readiness: GltfMorphSkinPntViewerCsmCascadeReadiness;
  readonly cascadeCount: number;
}

export interface GltfMorphSkinPntViewerCsmCascadePlan {
  readonly enabled: boolean;
  readonly reason: string | null;
  readonly cascadeCount: number;
  readonly morphKeys: readonly string[];
  readonly staticKeys: readonly string[];
  readonly scenePlan: GltfMorphSkinPntViewerScenePlan;
  readonly directionalShadowPlan: GltfMorphSkinDirectionalShadowPlan;
}

function safeCount(value: unknown, label: string): number {
  if (typeof value !== 'number' || !Number.isSafeInteger(value) || value < 0) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError(label + ' must be a non-negative safe integer');
  }
  return value;
}

function entryKey(entry: GltfMorphSkinPntViewerScenePlan['entries'][number]): string {
  return entry.key.meshIndex + '/' + entry.key.primitiveIndex + '/' + entry.key.nodeIndex;
}

const BOOLEAN_GATE_FIELDS: readonly (keyof GltfMorphSkinPntViewerCsmGateState)[] = [
  'resourcesReady', 'shadowsEnabled', 'csmEnabled', 'hasSingularInstances', 'ssao',
  'specularIbl', 'cluster', 'compact', 'lod',
];

function csmBlockReason(gates: GltfMorphSkinPntViewerCsmGateState): string | undefined {
  for (const field of BOOLEAN_GATE_FIELDS) {
    if (typeof gates[field] !== 'boolean') {
      throw new GltfMorphSkinPntViewerCsmCascadePlanError(field + ' must be an explicit boolean CSM gate');
    }
  }
  if (!gates.resourcesReady) return 'CSM resources are not ready for the active scene.';
  if (!gates.csmEnabled) return 'Enable the CSM mode to use the morph+skin cascade path.';
  if (!gates.shadowsEnabled) return 'Enable directional shadows to use the morph+skin cascade path.';
  if (gates.hasSingularInstances) return 'The selected scene contains singular instances skipped by the viewer.';
  if (gates.ssao) return 'CSM morph+skin is unavailable while SSAO is enabled.';
  if (gates.specularIbl) return 'CSM morph+skin is unavailable while specular IBL is enabled.';
  if (gates.cluster || gates.compact) return 'CSM morph+skin requires the direct draw path; compact drawing is active.';
  if (gates.lod) return 'CSM morph+skin requires the direct geometry path; attribute-aware LOD is active.';
  return undefined;
}

/**
 * Viewer-only CSM admission for the narrow, already validated morph→skin P/N/T
 * scene plan. It deliberately bypasses the generic CSM blockers for animated,
 * skinned and morphed scenes because this path supplies a current-frame
 * per-instance deformation token. All other viewer CSM blockers remain active.
 *
 * A successful result requires an exact match between scene-plan keys,
 * directional caster-plan keys, OPAQUE PBR CSM material routes and ready
 * current-candidate cascade resources. A false result is a hard stop: callers
 * must suppress this scene's CSM integration rather than draw stale pose/maps
 * or substitute a different material/geometry path.
 *
 * This only plans eligibility and binds the existing shared-token API; it does
 * not create maps, pipelines, uniforms or GPU resources.
 */
export function planGltfMorphSkinPntViewerCsmCascades(
  input: GltfMorphSkinPntViewerCsmCascadeInput,
): GltfMorphSkinPntViewerCsmCascadePlan {
  if (!input || typeof input !== 'object') {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError('viewer CSM cascade input is required');
  }
  const cascadeCount = safeCount(input.cascadeCount, 'cascadeCount');
  if (cascadeCount < 1 || cascadeCount > 4) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError('cascadeCount must be between 1 and 4');
  }
  const scenePlan = input.scenePlan;
  const casterPlan = input.directionalShadowPlan;
  const materialPlan = input.materialCsmPlan;
  if (!scenePlan || !Array.isArray(scenePlan.entries) || scenePlan.entries.length === 0 ||
      !casterPlan || !Array.isArray(casterPlan.morphSkinKeys) || !Array.isArray(casterPlan.staticKeys) ||
      !materialPlan || !Array.isArray(materialPlan.draws) || !input.gates || !input.readiness) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError('scene, caster/material plans and gate state are required');
  }
  for (const field of ['morphColorPipelineReady', 'csmReceiverPipelineReady', 'staticCasterPathReady'] as const) {
    if (typeof input.readiness[field] !== 'boolean') {
      throw new GltfMorphSkinPntViewerCsmCascadePlanError(field + ' must be an explicit pipeline readiness boolean');
    }
  }

  const morphKeys = scenePlan.entries.map(entryKey);
  const duplicateMorphKeys = new Set<string>();
  for (const key of morphKeys) {
    if (duplicateMorphKeys.has(key)) {
      throw new GltfMorphSkinPntViewerCsmCascadePlanError('scene morph+skin plan contains a duplicate draw key');
    }
    duplicateMorphKeys.add(key);
  }
  const expected = [...morphKeys].sort();
  const actual = [...casterPlan.morphSkinKeys].sort();
  if (expected.length !== actual.length || expected.some((key, index) => key !== actual[index])) {
    return disabled(
      'Directional caster plan does not cover exactly the validated morph+skin scene entries.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }
  if (!casterPlan.enabled) {
    return disabled(
      casterPlan.reason ?? 'Directional caster plan is disabled.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }

  if (!materialPlan.canSubmitCsmFrame) {
    return disabled(
      materialPlan.fallbackReason ?? 'Material CSM plan is not ready.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }
  for (const entry of scenePlan.entries) {
    if (entry.primitive.material.parameters.alphaMode !== 'OPAQUE' ||
        entry.normalMap.normalTexture.texCoord !== 0) {
      return disabled(
        'Morph+skin CSM supports only the validated OPAQUE TEXCOORD_0 P/N/T material path.',
        cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
      );
    }
    const matchingDraws = materialPlan.draws.filter(candidate =>
      candidate.meshIndex === entry.key.meshIndex &&
      candidate.primitiveIndex === entry.key.primitiveIndex &&
      candidate.materialIndex === entry.primitive.materialIndex);
    const draw = matchingDraws[0];
    if (matchingDraws.length !== 1 || !draw || draw.pipeline !== 'pbr' || draw.alphaMode !== 'OPAQUE' ||
        draw.caster !== 'opaque' || draw.receiver !== 'pbr-shadow' ||
        draw.doubleSided !== entry.material.parameters.doubleSided ||
        draw.cullMode !== (entry.material.parameters.doubleSided ? 'none' : 'back')) {
      return disabled(
        'CSM material route does not match morph+skin draw ' + entryKey(entry) + '.',
        cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
      );
    }
  }

  const stateBlock = csmBlockReason(input.gates);
  if (stateBlock) {
    return disabled(stateBlock, cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan);
  }

  const activeMaps = safeCount(input.readiness.activeCascadeMapCount, 'activeCascadeMapCount');
  const depthPipelines = safeCount(input.readiness.morphDepthCascadePipelineCount, 'morphDepthCascadePipelineCount');
  if (activeMaps !== cascadeCount) {
    return disabled(
      'Active cascade maps do not match the requested cascade count; refusing retained or partial maps.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }
  if (depthPipelines !== cascadeCount) {
    return disabled(
      'Morph depth pipelines are not ready for every cascade role.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }
  if (!input.readiness.morphColorPipelineReady ||
      !input.readiness.csmReceiverPipelineReady ||
      !input.readiness.staticCasterPathReady) {
    return disabled(
      'The complete morph color, CSM receiver or static caster pipeline set is not ready.',
      cascadeCount, morphKeys, casterPlan.staticKeys, scenePlan, casterPlan,
    );
  }

  return Object.freeze({
    enabled: true,
    reason: null,
    cascadeCount,
    morphKeys: Object.freeze(morphKeys),
    staticKeys: Object.freeze([...casterPlan.staticKeys]),
    scenePlan,
    directionalShadowPlan: casterPlan,
  });
}

/** Begin a frame only from a fully admitted plan; same encoder and per-role token semantics apply. */
export function beginGltfMorphSkinPntViewerCsmCascadeFrame(
  plan: GltfMorphSkinPntViewerCsmCascadePlan,
  items: readonly GltfMorphSkinPntDirectionalShadowFrameItem[],
  timeSeconds: number,
  cascadeLightViewProjections: readonly ArrayLike<number>[],
): GltfMorphSkinPntDirectionalCascadeSceneFrame {
  if (!plan?.enabled) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError(
      plan?.reason ?? 'Morph+skin CSM plan is disabled; frame submission is suppressed.',
    );
  }
  if (!Array.isArray(cascadeLightViewProjections) ||
      cascadeLightViewProjections.length !== plan.cascadeCount) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError(
      'frame cascade matrix count does not match the admitted CSM plan.',
    );
  }
  const frameKeys = items.map(item => item.key).sort();
  const expectedKeys = [...plan.morphKeys].sort();
  if (frameKeys.length !== expectedKeys.length || frameKeys.some((key, index) => key !== expectedKeys[index])) {
    throw new GltfMorphSkinPntViewerCsmCascadePlanError(
      'frame caster items do not match the admitted morph+skin scene plan; suppressing stale draws.',
    );
  }
  return beginGltfMorphSkinPntDirectionalCascadeSceneFrame(
    plan.directionalShadowPlan, items, timeSeconds, cascadeLightViewProjections,
  );
}

function disabled(
  reason: string,
  cascadeCount: number,
  morphKeys: readonly string[],
  staticKeys: readonly string[],
  scenePlan: GltfMorphSkinPntViewerScenePlan,
  directionalShadowPlan: GltfMorphSkinDirectionalShadowPlan,
): GltfMorphSkinPntViewerCsmCascadePlan {
  return Object.freeze({
    enabled: false,
    reason,
    cascadeCount,
    morphKeys: Object.freeze([...morphKeys]),
    staticKeys: Object.freeze([...staticKeys]),
    scenePlan,
    directionalShadowPlan,
  });
}

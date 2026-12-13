import type { TerraPunctualViewerModeState } from './gltf-punctual-light-viewer-integration.ts';
import { terraPunctualViewerModeFallbackReason } from './gltf-punctual-light-viewer-integration.ts';
import {
  composeTerraGltfPunctualPbrSelectedShadowShader,
  type TerraPunctualShadowShaderVariant,
} from './gltf-punctual-shadow-selector.ts';
import type { TerraGltfPunctualLightGpuBuffer } from './gltf-punctual-light-gpu.ts';
import type {
  TerraPunctualShadowSceneFrame,
  TerraPunctualShadowSceneMap,
  TerraPunctualShadowSourceOption,
} from './gltf-punctual-shadow-scene-adapter.ts';

export interface TerraPunctualShadowViewerMainFrame {
  readonly lightingMode: 'punctual-direct' | 'fallback';
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  /** Must be the exact current buffer used by the main punctual-light direct pass. */
  readonly lightBuffer?: TerraGltfPunctualLightGpuBuffer;
  /** Current main-scene world matrix for the selected light node, in column-major order. */
  readonly selectedNodeWorldMatrix?: ArrayLike<number>;
}
export interface TerraPunctualShadowViewerPlanInput {
  readonly requested: boolean;
  readonly modes: TerraPunctualViewerModeState;
  readonly mainFrame: TerraPunctualShadowViewerMainFrame;
  readonly shadowFrame: TerraPunctualShadowSceneFrame;
  readonly selectedLightIndex?: number;
  readonly selectedNodeIndex?: number;
}
export interface TerraPunctualShadowViewerPlan {
  readonly mode: 'direct-baseline' | 'selected-shadow';
  readonly reason?: string;
  readonly selectedLightIndex?: number;
  readonly selectedNodeIndex?: number;
  readonly sceneGeneration: number;
  readonly frameVersion: number;
  readonly kind?: 'point' | 'spot';
  readonly shaderVariant?: TerraPunctualShadowShaderVariant;
  /** Borrowed target and frame data; enqueue draws before the next adapter update. */
  readonly shadowFrame?: TerraPunctualShadowSceneFrame;
  readonly map?: TerraPunctualShadowSceneMap;
}
export interface TerraPunctualShadowViewerUiState {
  readonly checked: boolean;
  readonly disabled: boolean;
  readonly status: string;
  readonly sources: readonly TerraPunctualShadowSourceOption[];
}
const U32_MAX = 0xffff_ffff;

/** Monotonic request invalidation for async viewer shadow setup. */
export interface TerraPunctualShadowRequestEpoch {
  capture(): number;
  invalidate(): number;
  isCurrent(stamp: number): boolean;
}
export function createTerraPunctualShadowRequestEpoch(): TerraPunctualShadowRequestEpoch {
  let revision = 0;
  return Object.freeze({
    capture: () => revision,
    invalidate: () => {
      revision = revision === U32_MAX ? 1 : revision + 1;
      return revision;
    },
    isCurrent: (stamp: number) => Number.isSafeInteger(stamp) && stamp === revision,
  });
}

/** Publish a completed async candidate only for a current request; stale candidates are retired. */
export function commitTerraPunctualShadowRequestCandidate<T>(
  isCurrent: boolean,
  candidate: T,
  publish: (candidate: T) => void,
  discard: (candidate: T) => void,
): boolean {
  if (!isCurrent) {
    discard(candidate);
    return false;
  }
  publish(candidate);
  return true;
}

function validKey(value: number): boolean {
  return Number.isSafeInteger(value) && value >= 0 && value <= U32_MAX;
}
function sameF32Matrix(a: ArrayLike<number> | undefined, b: readonly number[] | undefined): boolean {
  if (!a || !b || a.length !== 16 || b.length !== 16) return false;
  for (let i = 0; i < 16; i++) {
    const av = Math.fround(a[i]!);
    const bv = Math.fround(b[i]!);
    if (!Number.isFinite(av) || !Number.isFinite(bv) || av !== bv) return false;
  }
  return true;
}
function fallback(reason: string, generation = 0, version = 0): TerraPunctualShadowViewerPlan {
  return Object.freeze({ mode: 'direct-baseline', reason, sceneGeneration: generation, frameVersion: version });
}

/**
 * Pure policy layer for the viewer point/spot path. It allows one current source to
 * receive its matching shadow map only when the main direct frame and shadow frame share
 * exact scene/frame keys and the same light GPU buffer object. Unsupported render modes
 * and stale/mismatched frames fall back to the existing direct baseline.
 */
export function planTerraPunctualShadowViewerFrame(input: TerraPunctualShadowViewerPlanInput): TerraPunctualShadowViewerPlan {
  if (!input || typeof input !== 'object' || typeof input.requested !== 'boolean') {
    return fallback('punctual shadow planner input is malformed');
  }
  const main = input.mainFrame, frame = input.shadowFrame;
  if (!main || !frame || !validKey(main.sceneGeneration) || !validKey(main.frameVersion) ||
      !validKey(frame.sceneGeneration) || !validKey(frame.frameVersion)) {
    return fallback('main or shadow scene/frame key is invalid');
  }
  if (!input.requested) return fallback('punctual source shadows are disabled', main.sceneGeneration, main.frameVersion);
  const gateReason = terraPunctualViewerModeFallbackReason(input.modes);
  if (gateReason) return fallback(gateReason, main.sceneGeneration, main.frameVersion);
  if (main.lightingMode !== 'punctual-direct' || !main.lightBuffer || main.lightBuffer.status !== 'ready') {
    return fallback('main punctual direct-light frame is unavailable', main.sceneGeneration, main.frameVersion);
  }
  if (main.sceneGeneration !== frame.sceneGeneration || main.frameVersion !== frame.frameVersion) {
    return fallback('main depth/light scene or frame identity does not match', main.sceneGeneration, main.frameVersion);
  }
  if (frame.mode !== 'shadow-ready' || frame.selection.kind === 'none' || !frame.map ||
      !frame.lightBuffer || frame.lightBuffer !== main.lightBuffer || frame.lightBuffer.status !== 'ready') {
    return fallback(frame.reason ?? 'current selected shadow frame is unavailable', main.sceneGeneration, main.frameVersion);
  }
  const lightIndex = input.selectedLightIndex, nodeIndex = input.selectedNodeIndex;
  if (!Number.isSafeInteger(lightIndex) || lightIndex! < 0 || !Number.isSafeInteger(nodeIndex) || nodeIndex! < 0) {
    return fallback('exactly one selected punctual source node is required', main.sceneGeneration, main.frameVersion);
  }
  const selection = frame.selection;
  if (frame.selectedLightIndex !== lightIndex || frame.selectedNodeIndex !== nodeIndex ||
      selection.lightIndex !== lightIndex || selection.nodeIndex !== nodeIndex ||
      selection.sceneGeneration !== main.sceneGeneration || selection.frameVersion !== main.frameVersion) {
    return fallback('selected light/node identity does not match this main frame', main.sceneGeneration, main.frameVersion);
  }
  if (!sameF32Matrix(main.selectedNodeWorldMatrix, frame.selectedNodeWorldMatrix)) {
    return fallback('selected light node transform does not match the main scene frame', main.sceneGeneration, main.frameVersion);
  }
  const kind = selection.kind;
  if (kind !== 'point' && kind !== 'spot') return fallback('selected source is not a point or spot light', main.sceneGeneration, main.frameVersion);
  if (frame.map.kind !== kind || frame.map.owner.status !== 'ready' ||
      frame.map.owner.target !== frame.map.target) {
    return fallback('selected shadow map is stale or unavailable', main.sceneGeneration, main.frameVersion);
  }
  const selectedFrame = kind === 'point' ? frame.pointFrame : frame.spotFrame;
  if (!selectedFrame || !selectedFrame.enabled || !selectedFrame.validatedForCurrentFrame ||
      selectedFrame.identity.lightIndex !== lightIndex || selectedFrame.identity.nodeIndex !== nodeIndex ||
      selectedFrame.identity.sceneGeneration !== main.sceneGeneration || selectedFrame.identity.frameVersion !== main.frameVersion) {
    return fallback('selected depth frame is stale or belongs to a different light node', main.sceneGeneration, main.frameVersion);
  }
  if (frame.lights?.[lightIndex]?.type !== kind || lightIndex >= frame.lightBuffer.lightCount) {
    return fallback('selected source does not match the current packed punctual-light buffer', main.sceneGeneration, main.frameVersion);
  }
  let shaderVariant: TerraPunctualShadowShaderVariant;
  try { shaderVariant = composeTerraGltfPunctualPbrSelectedShadowShader(kind); }
  catch (error) { return fallback(error instanceof Error ? error.message : String(error), main.sceneGeneration, main.frameVersion); }
  return Object.freeze({
    mode: 'selected-shadow', selectedLightIndex: lightIndex, selectedNodeIndex: nodeIndex,
    sceneGeneration: main.sceneGeneration, frameVersion: main.frameVersion, kind,
    shaderVariant, shadowFrame: frame, map: frame.map,
  });
}

/** Compact UI policy: keep the control off unless the current frame is fully validated. */
export function resolveTerraPunctualShadowViewerUiState(
  requested: boolean,
  plan: TerraPunctualShadowViewerPlan,
  sources: readonly TerraPunctualShadowSourceOption[],
): TerraPunctualShadowViewerUiState {
  if (typeof requested !== 'boolean' || !plan || typeof plan !== 'object' || !Array.isArray(sources)) {
    throw new TypeError('punctual shadow UI state is malformed');
  }
  const available=Object.freeze(sources.filter(source=>source&&Number.isSafeInteger(source.lightIndex)&&source.lightIndex>=0&&
    Number.isSafeInteger(source.nodeIndex)&&source.nodeIndex>=0&&(source.kind==='point'||source.kind==='spot')&&typeof source.name==='string'));
  if(available.length!==sources.length)throw new TypeError('punctual shadow source list is malformed');
  if(available.length===0)return Object.freeze({checked:false,disabled:true,status:'Unavailable · selected scene has no point or spot light nodes.',sources:available});
  if (plan.mode === 'selected-shadow') {
    return Object.freeze({checked: requested, disabled: false, status: 'Ready · selected ' + plan.kind + ' source shadow is active.',sources:available});
  }
  return Object.freeze({
    checked: false,
    disabled: false,
    status: requested
      ? 'Fallback · ' + (plan.reason ?? 'selected source shadow is unavailable.')
      : 'Disabled · punctual source shadows are off.',
    sources:available,
  });
}

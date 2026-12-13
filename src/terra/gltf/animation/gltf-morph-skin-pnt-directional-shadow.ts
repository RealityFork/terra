import type {
  GltfGpuMorphSkinPntCascadePassRole,
  GltfGpuMorphSkinPntCascadedFrame,
  GltfGpuMorphSkinPntDrawBuffers,
  GltfGpuMorphSkinPntInstance,
  GltfGpuMorphSkinPntMultiPassFrame,
  GltfGpuMorphSkinPntPassRole,
} from './gltf-morph-skin-pnt.ts';
import type { GltfGpuMorphPntPassSetup } from './gltf-morph-pnt-fail-closed.ts';
import type { GltfMorphSkinPntScenePose } from './gltf-morph-skin-pnt-animation.ts';

export type GltfMorphSkinDirectionalShadowCandidateKind =
  | 'static-opaque'
  | 'morph-skin-pnt-opaque'
  | 'unsupported-dynamic';

export interface GltfMorphSkinDirectionalShadowCandidate {
  readonly key: string;
  readonly kind: GltfMorphSkinDirectionalShadowCandidateKind;
  readonly alphaMode: string;
  /** Required for unsupported-dynamic; surfaced verbatim in the disabled reason. */
  readonly unsupportedReason?: string;
}

export interface GltfMorphSkinDirectionalShadowPlan {
  readonly enabled: boolean;
  readonly reason: string | null;
  readonly staticKeys: readonly string[];
  readonly morphSkinKeys: readonly string[];
}

/**
 * Explicit opt-in caster gate. Any unsupported or non-OPAQUE candidate disables
 * the whole directional caster plan; callers must not silently substitute the
 * last static caster snapshot for a live animated pose.
 */
export function planGltfMorphSkinDirectionalShadow(
  optIn: boolean,
  candidates: readonly GltfMorphSkinDirectionalShadowCandidate[],
): GltfMorphSkinDirectionalShadowPlan {
  if (typeof optIn !== 'boolean' || !Array.isArray(candidates)) {
    throw new TypeError('shadow opt-in and candidate array are required');
  }
  const seen = new Set<string>();
  const staticKeys: string[] = [];
  const morphSkinKeys: string[] = [];
  for (const candidate of candidates) {
    if (!candidate || typeof candidate !== 'object' || typeof candidate.key !== 'string' || candidate.key.length === 0) {
      throw new TypeError('shadow candidate key must be a nonempty string');
    }
    if (seen.has(candidate.key)) throw new RangeError('duplicate shadow candidate key: ' + candidate.key);
    seen.add(candidate.key);
  }
  if (!optIn) return frozenPlan(false, 'Directional caster path is opted out.', [], []);
  if (candidates.length === 0) return frozenPlan(false, 'No supported caster candidates are available.', [], []);

  for (const candidate of candidates) {
    if (candidate.alphaMode !== 'OPAQUE') {
      return frozenPlan(false, 'Directional caster path disabled: ' + candidate.key + ' is not OPAQUE.', [], []);
    }
    if (candidate.kind === 'static-opaque') staticKeys.push(candidate.key);
    else if (candidate.kind === 'morph-skin-pnt-opaque') morphSkinKeys.push(candidate.key);
    else {
      const detail = candidate.unsupportedReason ?? 'no same-frame validity-gated caster path is available';
      return frozenPlan(false, 'Directional caster path disabled for ' + candidate.key + ': ' + detail + '.', [], []);
    }
  }
  if (staticKeys.length + morphSkinKeys.length !== candidates.length) {
    return frozenPlan(false, 'Directional caster path disabled: unknown caster kind.', [], []);
  }
  return frozenPlan(true, null, staticKeys, morphSkinKeys);
}

function frozenPlan(
  enabled: boolean,
  reason: string | null,
  staticKeys: readonly string[],
  morphSkinKeys: readonly string[],
): GltfMorphSkinDirectionalShadowPlan {
  return Object.freeze({
    enabled,
    reason,
    staticKeys: Object.freeze([...staticKeys]),
    morphSkinKeys: Object.freeze([...morphSkinKeys]),
  });
}

export class GltfMorphSkinPntDirectionalShadowFrameError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'GltfMorphSkinPntDirectionalShadowFrameError';
  }
}

export interface GltfMorphSkinPntDirectionalShadowFrameItem {
  readonly key: string;
  readonly instance: GltfGpuMorphSkinPntInstance;
  readonly controller: { sample(timeSeconds: number): GltfMorphSkinPntScenePose };
  /** Snapshot of the exact model transform used by the color pass for this pose. */
  readonly modelMatrix: ArrayLike<number>;
  readonly setupShadowDrawState: (
    pass: GltfGpuMorphPntPassSetup,
    buffers: GltfGpuMorphSkinPntDrawBuffers,
    pose: GltfMorphSkinPntScenePose,
    modelToLightClip: Float32Array,
    cascadeIndex?: number,
  ) => void;
  readonly setupColorDrawState: (
    pass: GltfGpuMorphPntPassSetup,
    buffers: GltfGpuMorphSkinPntDrawBuffers,
    pose: GltfMorphSkinPntScenePose,
    modelMatrix: Float32Array,
  ) => void;
}

export interface GltfMorphSkinPntDirectionalShadowSceneFrame {
  readonly timeSeconds: number;
  readonly animationIndex: number;
  readonly itemKeys: readonly string[];
  /** Encode every item's PNT producer and indirect gate once in the shared encoder. */
  encode(encoder: GPUCommandEncoder): void;
  /** Draw every morph+skin caster once in one shared shadow depth pass. */
  drawPass(
    role: GltfGpuMorphSkinPntPassRole,
    encoder: GPUCommandEncoder,
    renderPass: GPURenderPassEncoder,
  ): void;
  /** Commit only after the encoder containing both roles has been submitted. */
  commit(): void;
  /** Cancel only after discarding the encoder containing any partial work. */
  cancel(): void;
}

/**
 * Reserve one current-frame pose and model transform per planned morph+skin
 * caster. Encode once, then draw role 'shadow' in the directional depth pass
 * and role 'color' in the viewer's main pass. The same frame args gate both.
 *
 * Caller sequence: begin shadow frame → encode shared work → existing
 * DirectionalShadowMap.encodeCasters() clears/draws static OPAQUE casters →
 * drawPass('shadow', depth pass with loadOp:'load') → drawPass('color', main
 * pass) → submit once → commit. Shadow setup receives VP*model; color setup
 * receives the same model matrix snapshot. Each item must bind per-item uniform
 * resources (or use distinct dynamic offsets); queue.writeBuffer calls that
 * rewrite one shared uniform before submission do not snapshot per-draw values.
 * This helper does not alter viewer state or own render resources.
 */
export function beginGltfMorphSkinPntDirectionalShadowSceneFrame(
  plan: GltfMorphSkinDirectionalShadowPlan,
  items: readonly GltfMorphSkinPntDirectionalShadowFrameItem[],
  timeSeconds: number,
  lightViewProjection: ArrayLike<number>,
): GltfMorphSkinPntDirectionalShadowSceneFrame {
  if (!plan?.enabled) {
    throw new GltfMorphSkinPntDirectionalShadowFrameError(
      plan?.reason ?? 'Directional shadow plan is disabled; stale caster fallback is prohibited.',
    );
  }
  if (!Number.isFinite(timeSeconds)) throw new GltfMorphSkinPntDirectionalShadowFrameError('frame time must be finite');
  if (!Array.isArray(items) || items.length === 0 || items.length !== plan.morphSkinKeys.length) {
    throw new GltfMorphSkinPntDirectionalShadowFrameError('frame items must exactly cover planned morph+skin casters');
  }
  const vp = snapshotMat4(lightViewProjection, 'lightViewProjection');
  const seen = new Set<string>();
  const staged: Array<{
    readonly key: string;
    readonly pose: GltfMorphSkinPntScenePose;
    readonly model: Float32Array;
    readonly modelToLight: Float32Array;
    readonly frame: GltfGpuMorphSkinPntMultiPassFrame;
    readonly item: GltfMorphSkinPntDirectionalShadowFrameItem;
  }> = [];
  try {
    let animationIndex: number | undefined;
    for (const item of items) {
      if (!item || !plan.morphSkinKeys.includes(item.key) || seen.has(item.key)) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('frame item key is duplicate or not planned: ' + String(item?.key));
      }
      seen.add(item.key);
      const model = snapshotMat4(item.modelMatrix, 'modelMatrix for ' + item.key);
      const modelToLight = multiplyColumnMajorMat4(vp, model);
      const pose = item.controller.sample(timeSeconds);
      if (pose.timeSeconds !== timeSeconds) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('controller did not return exact requested time for ' + item.key);
      }
      if (animationIndex === undefined) animationIndex = pose.animationIndex;
      else if (pose.animationIndex !== animationIndex) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('planned casters selected different animation clips');
      }
      if (pose.weights.length !== item.instance.targetCount || pose.targetCount !== item.instance.targetCount) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('morph target count differs from PNT instance for ' + item.key);
      }
      const frame = item.instance.beginMultiPassFrame(pose.weights, pose.jointMatrices);
      staged.push({ key: item.key, pose, model, modelToLight, frame, item });
    }
    if (seen.size !== plan.morphSkinKeys.length ||
        plan.morphSkinKeys.some((key) => !seen.has(key))) {
      throw new GltfMorphSkinPntDirectionalShadowFrameError('frame items omit a planned morph+skin caster');
    }

    let encoderIdentity: GPUCommandEncoder | undefined;
    let encoded = false;
    let failed = false;
    let closed = false;
    const roles = new Set<GltfGpuMorphSkinPntPassRole>();
    const cancelAll = (): void => {
      if (closed) return;
      closed = true;
      for (const entry of [...staged].reverse()) entry.frame.cancel();
    };
    return Object.freeze({
      timeSeconds,
      animationIndex: animationIndex!,
      itemKeys: Object.freeze(staged.map((entry) => entry.key)),
      encode(encoder: GPUCommandEncoder): void {
        if (closed || failed || encoded) throw new GltfMorphSkinPntDirectionalShadowFrameError('scene frame is closed, failed, or already encoded');
        if (!encoder || typeof encoder !== 'object') throw new GltfMorphSkinPntDirectionalShadowFrameError('command encoder is required');
        encoderIdentity = encoder;
        encoded = true;
        try {
          for (const entry of staged) entry.frame.encode(encoder);
        } catch (error) {
          failed = true;
          throw new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
        }
      },
      drawPass(role: GltfGpuMorphSkinPntPassRole, encoder: GPUCommandEncoder, renderPass: GPURenderPassEncoder): void {
        if (closed || failed || !encoded || !encoderIdentity) {
          throw new GltfMorphSkinPntDirectionalShadowFrameError('draw requires a successful prior shared-encoder encode');
        }
        if (encoder !== encoderIdentity) throw new GltfMorphSkinPntDirectionalShadowFrameError('both roles must use the encoder that encoded the current pose');
        if (role !== 'shadow' && role !== 'color') throw new GltfMorphSkinPntDirectionalShadowFrameError('unknown pass role');
        if (roles.has(role)) throw new GltfMorphSkinPntDirectionalShadowFrameError('pass role ' + role + ' was already drawn');
        roles.add(role);
        try {
          for (const entry of staged) {
            const setup = role === 'shadow'
              ? (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                  entry.item.setupShadowDrawState(pass, buffers, entry.pose, entry.modelToLight)
              : (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                  entry.item.setupColorDrawState(pass, buffers, entry.pose, entry.model);
            entry.frame.drawPass(role, renderPass, setup);
          }
        } catch (error) {
          failed = true;
          throw new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
        }
      },
      commit(): void {
        if (closed || failed || !encoded || !roles.has('shadow') || !roles.has('color')) {
          throw new GltfMorphSkinPntDirectionalShadowFrameError('commit requires successful shadow and color passes');
        }
        for (const entry of staged) entry.frame.commit();
        closed = true;
      },
      cancel: cancelAll,
    });
  } catch (error) {
    for (const entry of [...staged].reverse()) entry.frame.cancel();
    throw error instanceof GltfMorphSkinPntDirectionalShadowFrameError
      ? error
      : new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
  }
}

export interface GltfMorphSkinPntDirectionalCascadeSceneFrame {
  readonly timeSeconds: number;
  readonly animationIndex: number;
  readonly cascadeCount: number;
  readonly itemKeys: readonly string[];
  encode(encoder: GPUCommandEncoder): void;
  drawPass(
    role: GltfGpuMorphSkinPntCascadePassRole,
    encoder: GPUCommandEncoder,
    renderPass: GPURenderPassEncoder,
  ): void;
  commit(): void;
  cancel(): void;
}

/**
 * Reserve one pose per caster for 1–4 cascade shadow passes plus one color pass.
 * The arrays of light matrices are snapshotted before any instance token is
 * opened. Every cascade and the color role use the same PNT pose/indirect gate.
 * Caller must clear each cascade target before these shadow passes, use
 * per-caster uniforms or dynamic offsets, submit all work once, then commit.
 */
export function beginGltfMorphSkinPntDirectionalCascadeSceneFrame(
  plan: GltfMorphSkinDirectionalShadowPlan,
  items: readonly GltfMorphSkinPntDirectionalShadowFrameItem[],
  timeSeconds: number,
  cascadeLightViewProjections: readonly ArrayLike<number>[],
): GltfMorphSkinPntDirectionalCascadeSceneFrame {
  if (!plan?.enabled) {
    throw new GltfMorphSkinPntDirectionalShadowFrameError(
      plan?.reason ?? 'Directional shadow plan is disabled; stale caster fallback is prohibited.',
    );
  }
  if (!Number.isFinite(timeSeconds)) throw new GltfMorphSkinPntDirectionalShadowFrameError('frame time must be finite');
  if (!Array.isArray(items) || items.length === 0 || items.length !== plan.morphSkinKeys.length) {
    throw new GltfMorphSkinPntDirectionalShadowFrameError('frame items must exactly cover planned morph+skin casters');
  }
  if (!Array.isArray(cascadeLightViewProjections) ||
      cascadeLightViewProjections.length < 1 || cascadeLightViewProjections.length > 4) {
    throw new GltfMorphSkinPntDirectionalShadowFrameError('cascade light matrices must contain 1 to 4 entries');
  }
  const lightMatrices = cascadeLightViewProjections.map((matrix, index) =>
    snapshotMat4(matrix, 'cascade lightViewProjection ' + index));
  const seen = new Set<string>();
  const staged: Array<{
    readonly key: string;
    readonly pose: GltfMorphSkinPntScenePose;
    readonly model: Float32Array;
    readonly modelToLight: readonly Float32Array[];
    readonly frame: GltfGpuMorphSkinPntCascadedFrame;
    readonly item: GltfMorphSkinPntDirectionalShadowFrameItem;
  }> = [];
  const expectedRoles = new Set<GltfGpuMorphSkinPntCascadePassRole>(['color']);
  for (let index = 0; index < lightMatrices.length; index += 1) {
    expectedRoles.add(('shadow-cascade-' + index) as GltfGpuMorphSkinPntCascadePassRole);
  }
  try {
    let animationIndex: number | undefined;
    for (const item of items) {
      if (!item || !plan.morphSkinKeys.includes(item.key) || seen.has(item.key)) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('frame item key is duplicate or not planned: ' + String(item?.key));
      }
      seen.add(item.key);
      const model = snapshotMat4(item.modelMatrix, 'modelMatrix for ' + item.key);
      const modelToLight = lightMatrices.map((light) => multiplyColumnMajorMat4(light, model));
      const pose = item.controller.sample(timeSeconds);
      if (pose.timeSeconds !== timeSeconds) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('controller did not return exact requested time for ' + item.key);
      }
      if (animationIndex === undefined) animationIndex = pose.animationIndex;
      else if (pose.animationIndex !== animationIndex) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('planned casters selected different animation clips');
      }
      if (pose.weights.length !== item.instance.targetCount || pose.targetCount !== item.instance.targetCount) {
        throw new GltfMorphSkinPntDirectionalShadowFrameError('morph target count differs from PNT instance for ' + item.key);
      }
      const frame = item.instance.beginCascadedFrame(pose.weights, pose.jointMatrices, lightMatrices.length);
      staged.push({ key: item.key, pose, model, modelToLight, frame, item });
    }
    if (seen.size !== plan.morphSkinKeys.length ||
        plan.morphSkinKeys.some((key) => !seen.has(key))) {
      throw new GltfMorphSkinPntDirectionalShadowFrameError('frame items omit a planned morph+skin caster');
    }

    let encoderIdentity: GPUCommandEncoder | undefined;
    let encoded = false;
    let failed = false;
    let closed = false;
    const roles = new Set<GltfGpuMorphSkinPntCascadePassRole>();
    const cancelAll = (): void => {
      if (closed) return;
      closed = true;
      for (const entry of [...staged].reverse()) entry.frame.cancel();
    };
    return Object.freeze({
      timeSeconds,
      animationIndex: animationIndex!,
      cascadeCount: lightMatrices.length,
      itemKeys: Object.freeze(staged.map((entry) => entry.key)),
      encode(encoder: GPUCommandEncoder): void {
        if (closed || failed || encoded) throw new GltfMorphSkinPntDirectionalShadowFrameError('cascade frame is closed, failed, or already encoded');
        if (!encoder || typeof encoder !== 'object') throw new GltfMorphSkinPntDirectionalShadowFrameError('command encoder is required');
        encoderIdentity = encoder;
        encoded = true;
        try {
          for (const entry of staged) entry.frame.encode(encoder);
        } catch (error) {
          failed = true;
          throw new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
        }
      },
      drawPass(role: GltfGpuMorphSkinPntCascadePassRole, encoder: GPUCommandEncoder, renderPass: GPURenderPassEncoder): void {
        if (closed || failed || !encoded || !encoderIdentity) {
          throw new GltfMorphSkinPntDirectionalShadowFrameError('draw requires a successful prior shared-encoder encode');
        }
        if (encoder !== encoderIdentity) throw new GltfMorphSkinPntDirectionalShadowFrameError('all cascade/color roles must use the pose encoder');
        if (!expectedRoles.has(role)) throw new GltfMorphSkinPntDirectionalShadowFrameError('undeclared cascade pass role ' + role);
        if (roles.has(role)) throw new GltfMorphSkinPntDirectionalShadowFrameError('pass role ' + role + ' was already drawn');
        roles.add(role);
        try {
          for (const entry of staged) {
            const isColor = role === 'color';
            const cascadeIndex = isColor ? -1 : Number(role.slice('shadow-cascade-'.length));
            const setup = isColor
              ? (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                  entry.item.setupColorDrawState(pass, buffers, entry.pose, entry.model)
              : (pass: GltfGpuMorphPntPassSetup, buffers: GltfGpuMorphSkinPntDrawBuffers) =>
                  entry.item.setupShadowDrawState(pass, buffers, entry.pose, entry.modelToLight[cascadeIndex]!, cascadeIndex);
            entry.frame.drawPass(role, renderPass, setup);
          }
        } catch (error) {
          failed = true;
          throw new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
        }
      },
      commit(): void {
        if (closed || failed || !encoded || roles.size !== expectedRoles.size ||
            [...expectedRoles].some((role) => !roles.has(role))) {
          throw new GltfMorphSkinPntDirectionalShadowFrameError('commit requires every cascade and the color pass');
        }
        for (const entry of staged) entry.frame.commit();
        closed = true;
      },
      cancel: cancelAll,
    });
  } catch (error) {
    for (const entry of [...staged].reverse()) entry.frame.cancel();
    throw error instanceof GltfMorphSkinPntDirectionalShadowFrameError
      ? error
      : new GltfMorphSkinPntDirectionalShadowFrameError(error instanceof Error ? error.message : String(error));
  }
}

function snapshotMat4(input: ArrayLike<number>, label: string): Float32Array {
  if (!input || input.length !== 16) throw new GltfMorphSkinPntDirectionalShadowFrameError(label + ' must contain 16 values');
  if (ArrayBuffer.isView(input)) {
    const buffer = (input as ArrayBufferView).buffer;
    try {
      Object.getOwnPropertyDescriptor(ArrayBuffer.prototype, 'byteLength')!.get!.call(buffer);
    } catch {
      throw new GltfMorphSkinPntDirectionalShadowFrameError(label + ' must not use shared or detached storage');
    }
  }
  const output = new Float32Array(16);
  for (let i = 0; i < 16; i += 1) {
    const value = Number(input[i]);
    const rounded = Math.fround(value);
    if (!Number.isFinite(value) || !Number.isFinite(rounded)) {
      throw new GltfMorphSkinPntDirectionalShadowFrameError(label + ' contains a non-Float32 value');
    }
    output[i] = rounded;
  }
  return output;
}

/** Column-major matrix product A*B, with Float32 representability checked at output. */
export function multiplyColumnMajorMat4(a: ArrayLike<number>, b: ArrayLike<number>): Float32Array {
  const left = snapshotMat4(a, 'left matrix');
  const right = snapshotMat4(b, 'right matrix');
  const result = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) {
    for (let row = 0; row < 4; row += 1) {
      let sum = 0;
      for (let k = 0; k < 4; k += 1) sum += left[k * 4 + row]! * right[column * 4 + k]!;
      const rounded = Math.fround(sum);
      if (!Number.isFinite(rounded)) throw new GltfMorphSkinPntDirectionalShadowFrameError('matrix product exceeds finite Float32 range');
      result[column * 4 + row] = rounded;
    }
  }
  return result;
}

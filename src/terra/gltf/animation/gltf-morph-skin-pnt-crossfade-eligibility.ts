import { parseGLB } from '../glb.ts';
import { readAccessor } from '../gltf-accessor.ts';
import type { PreparedGltfGpuMorphSkinPntPrimitive } from './gltf-morph-skin-pnt-gltf-adapter.ts';
import type { GltfMorphSkinPntCrossfadeController } from './gltf-morph-skin-pnt-crossfade.ts';

export interface GltfMorphSkinPntCrossfadeClipEligibility {
  readonly compatibleClipIndices: readonly number[];
  readonly rejected: readonly { readonly animationIndex: number; readonly reason: string }[];
}

function asRecord(value: unknown, label: string): Record<string, unknown> {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) {
    throw new Error(label + ' is malformed');
  }
  return value as Record<string, unknown>;
}

const MAX_CROSSFADE_TIME_ACCESSOR_BYTES = 16 * 1024 * 1024;

function clipElapsedRange(
  document: Record<string, unknown>,
  bin: Uint8Array,
  animation: Record<string, unknown>,
  decoded: Map<number, { readonly first: number; readonly last: number }>,
  budget: { bytes: number },
): number {
  if (!Array.isArray(animation.samplers) || !Array.isArray(animation.channels)) {
    throw new Error('clip samplers or channels are malformed');
  }
  const accessors = document.accessors;
  if (!Array.isArray(accessors)) throw new Error('GLB accessors are malformed');
  let first = Infinity;
  let last = -Infinity;
  for (const channelValue of animation.channels) {
    const channel = asRecord(channelValue, 'animation channel');
    const samplerIndex = channel.sampler;
    if (typeof samplerIndex !== 'number' || !Number.isSafeInteger(samplerIndex) || samplerIndex < 0 || samplerIndex >= animation.samplers.length) {
      throw new Error('animation channel sampler index is invalid');
    }
    const sampler = asRecord(animation.samplers[samplerIndex], 'animation sampler');
    const accessorIndex = sampler.input;
    if (typeof accessorIndex !== 'number' || !Number.isSafeInteger(accessorIndex) || accessorIndex < 0 || accessorIndex >= accessors.length) {
      throw new Error('animation sampler input accessor index is invalid');
    }
    let range = decoded.get(accessorIndex);
    if (!range) {
      const accessor = asRecord(accessors[accessorIndex], 'animation time accessor');
      const count = accessor.count;
      if (accessor.componentType !== 5126 || accessor.type !== 'SCALAR' ||
          typeof count !== 'number' || !Number.isSafeInteger(count) || count < 1 ||
          count * 8 > MAX_CROSSFADE_TIME_ACCESSOR_BYTES - budget.bytes) {
        throw new Error('animation time accessor is unsupported or exceeds the 16 MiB eligibility cap');
      }
      const times = readAccessor(document, [bin], accessorIndex, {
        maxDecodedBytes: MAX_CROSSFADE_TIME_ACCESSOR_BYTES - budget.bytes,
      });
      if (times.type !== 'SCALAR' || times.componentType !== 5126 || times.values.length !== count) {
        throw new Error('animation time accessor must be FLOAT SCALAR');
      }
      budget.bytes += times.values.byteLength;
      const firstTime = times.values[0]!;
      const lastTime = times.values[times.values.length - 1]!;
      if (!Number.isFinite(firstTime) || firstTime < 0 || !Number.isFinite(lastTime) || lastTime < firstTime) {
        throw new Error('animation key times are invalid');
      }
      for (let i = 1; i < times.values.length; i += 1) {
        if (!Number.isFinite(times.values[i]!) || times.values[i]! < times.values[i - 1]!) {
          throw new Error('animation key times are not finite and ordered');
        }
      }
      range = Object.freeze({ first: firstTime, last: lastTime });
      decoded.set(accessorIndex, range);
    }
    first = Math.min(first, range.first);
    last = Math.max(last, range.last);
  }
  if (!Number.isFinite(first) || !Number.isFinite(last) || last < first) {
    throw new Error('clip has no finite animation time range');
  }
  return last - first;
}

/**
 * Keep the viewer's ordinary node/world animator and the PNT cross-fade pose in
 * agreement: only weights and skin-joint TRS channels can be cross-faded here.
 * Each selected clip is sampled at its initial, midpoint and terminal key poses
 * by every per-instance controller, using the union of its actual sampler ranges.
 * These probes do not prove every interpolated pose valid; every frame is still
 * validated, and a bad blended pose stops/clears the scene rather than showing
 * bind pose.
 */
export function findGltfMorphSkinPntCrossfadeCompatibleClips(
  glb: Uint8Array,
  prepared: readonly PreparedGltfGpuMorphSkinPntPrimitive[],
  controllers: readonly GltfMorphSkinPntCrossfadeController[],
): GltfMorphSkinPntCrossfadeClipEligibility {
  if (!(glb instanceof Uint8Array) || prepared.length === 0 || controllers.length !== prepared.length) {
    throw new Error('cross-fade eligibility requires matching prepared primitives and controllers');
  }
  const parsed = parseGLB(glb);
  const document = asRecord(parsed.json, 'GLB JSON');
  const animationsValue = document.animations;
  if (!Array.isArray(animationsValue)) throw new Error('GLB animations are malformed');
  if (!parsed.bin) throw new Error('GLB has no embedded animation BIN chunk');
  const decodedTimeAccessors = new Map<number, { readonly first: number; readonly last: number }>();
  const timeDecodeBudget = { bytes: 0 };
  const jointNodes = new Set<number>();
  for (const primitive of prepared) {
    for (const nodeIndex of primitive.jointNodeIndices) jointNodes.add(nodeIndex);
  }
  const compatible: number[] = [];
  const rejected: Array<{ animationIndex: number; reason: string }> = [];
  for (let animationIndex = 0; animationIndex < animationsValue.length; animationIndex += 1) {
    try {
      const animation = asRecord(animationsValue[animationIndex], 'animation');
      if (!Array.isArray(animation.channels) || animation.channels.length === 0) {
        throw new Error('clip has no animation channels');
      }
      const elapsedRange = clipElapsedRange(document, parsed.bin, animation, decodedTimeAccessors, timeDecodeBudget);
      for (const channelValue of animation.channels) {
        const channel = asRecord(channelValue, 'animation channel');
        const target = asRecord(channel.target, 'animation target');
        if (target.path === 'weights') continue;
        if (target.path !== 'translation' && target.path !== 'rotation' && target.path !== 'scale') {
          throw new Error('clip contains an unsupported animation target path');
        }
        if (typeof target.node !== 'number' || !jointNodes.has(target.node)) {
          throw new Error('clip animates a non-joint node; cross-fade world transforms are unsupported');
        }
      }
      for (const controller of controllers) {
        if (controller.clipCount !== animationsValue.length) {
          throw new Error('cross-fade controllers disagree on clip count');
        }
        controller.selectClip(animationIndex, 0);
        controller.sample(elapsedRange * 0.5);
        controller.sample(elapsedRange);
      }
      compatible.push(animationIndex);
    } catch (error) {
      rejected.push({
        animationIndex,
        reason: error instanceof Error ? error.message : String(error),
      });
    }
  }
  for (const controller of controllers) controller.selectClip(0, 0);
  return Object.freeze({
    compatibleClipIndices: Object.freeze(compatible),
    rejected: Object.freeze(rejected.map((item) => Object.freeze(item))),
  });
}

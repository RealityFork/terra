import type { TerraStaticGlbRenderer } from '@realityfork/terra/render';

/** Set up again on scene replacement. Both TRS cycles must share a foot contact at phase zero. */
export function createGaitSampler(renderer: TerraStaticGlbRenderer, walkIndex: number, runIndex: number) {
  const clips = renderer.animations;
  function span(index: number) {
    const clip = clips.find(item => item.index === index);
    if (!clip || clip.duration <= clip.startTime) throw new RangeError('Expected a looping locomotion clip');
    // Terra reports the last source key in duration, including any nonzero start.
    return clip.duration - clip.startTime;
  }
  const walkSpan = span(walkIndex);
  const runSpan = span(runIndex);
  return (strideCycles: number, runWeight: number) => {
    if (!Number.isFinite(strideCycles) || strideCycles < 0 ||
        !Number.isFinite(runWeight) || runWeight < 0 || runWeight > 1) {
      throw new RangeError('Expected nonnegative cycles and a weight in [0, 1]');
    }
    const phase = strideCycles % 1;
    return renderer.mixAnimations([
      { clipIndex: walkIndex, elapsedSeconds: phase * walkSpan, weight: 1 - runWeight, loop: true },
      { clipIndex: runIndex, elapsedSeconds: phase * runSpan, weight: runWeight, loop: true },
    ]);
  };
}

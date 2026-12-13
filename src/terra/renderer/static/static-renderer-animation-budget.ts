/** Conservative preflight before animation accessor decoding; each channel is counted independently. */
export function estimateTerraTrsAnimationBytes(document: Record<string, unknown>): number {
  const animations = document.animations;
  if (!Array.isArray(animations) || animations.length === 0) return 0;
  if (animations.length > 64) throw new RangeError('TRS animation supports at most 64 clips');
  const accessors = Array.isArray(document.accessors) ? document.accessors as Record<string, unknown>[] : [];
  const nodeCount = Array.isArray(document.nodes) ? document.nodes.length : 0;
  if (nodeCount > 100_000) throw new RangeError('TRS animation supports at most 100000 nodes');
  let channels = 0, bytes = nodeCount * 256;
  for (const entry of animations) {
    if (!entry || typeof entry !== 'object') throw new RangeError('Invalid animation');
    const animation = entry as Record<string, unknown>;
    if (!Array.isArray(animation.channels) || !Array.isArray(animation.samplers)) throw new RangeError('Invalid animation channels or samplers');
    channels += animation.channels.length;
    if (channels > 512) throw new RangeError('TRS animation supports at most 512 channels');
    for (const value of animation.channels) {
      if (!value || typeof value !== 'object') throw new RangeError('Invalid animation channel');
      const index = (value as Record<string, unknown>).sampler;
      if (!Number.isSafeInteger(index) || (index as number) < 0) throw new RangeError('Invalid animation sampler');
      const sampler = animation.samplers[index as number] as Record<string, unknown> | undefined;
      if (!sampler) throw new RangeError('Invalid animation sampler');
      for (const key of ['input', 'output']) {
        const accessorIndex = sampler[key];
        if (!Number.isSafeInteger(accessorIndex) || (accessorIndex as number) < 0) throw new RangeError('Invalid animation accessor');
        const accessor = accessors[accessorIndex as number];
        if (!accessor || !Number.isSafeInteger(accessor.count) || (accessor.count as number) <= 0) throw new RangeError('Invalid animation accessor count');
        const components = accessor.type === 'SCALAR' ? 1 : accessor.type === 'VEC3' ? 3 : accessor.type === 'VEC4' ? 4 : 16;
        bytes += (accessor.count as number) * components * 32;
        if (!Number.isSafeInteger(bytes) || bytes > 64 * 1024 * 1024) throw new RangeError('TRS animation decoded estimate exceeds 64 MiB');
      }
    }
  }
  return bytes;
}

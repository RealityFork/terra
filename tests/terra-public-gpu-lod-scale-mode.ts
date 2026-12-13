export type ScaleLodMode = 'legacy' | 'compact';

export function scaleLodOptions(value: string): { mode: ScaleLodMode; options: { gpuLod: true; gpuLodCompaction?: true } } {
  if (value === 'legacy') return { mode: value, options: { gpuLod: true } };
  if (value === 'compact') return { mode: value, options: { gpuLod: true, gpuLodCompaction: true } };
  throw new RangeError('Unknown GPU LOD mode: ' + value);
}

export function requireScaleLodMode(mode: ScaleLodMode, result: {
  readonly mode: 'gpu-indirect' | 'direct-fallback'; readonly reason: string | null; readonly compacted?: true;
}): void {
  if (result.mode !== 'gpu-indirect' || (mode === 'compact' ? result.compacted !== true : result.compacted !== undefined)) {
    throw new Error('Unexpected GPU LOD mode for ' + mode + ': ' + JSON.stringify(result));
  }
}

/** Optional pass-level timestamps; callers own query lifetime and coverage accounting. */
export type ViewerHiZPassTiming = (stage: 'depth' | 'pyramid' | 'occlusion' | 'indirect') => GPURenderPassTimestampWrites | GPUComputePassTimestampWrites | undefined;

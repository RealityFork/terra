/** Describe the measured wall latencies without estimating a tail from five samples. */
export function summarizeScaleWallSamples(samples: readonly number[]) {
  if (samples.length === 0 || samples.some(value => !Number.isFinite(value) || value < 0)) {
    throw new RangeError('Wall samples must be a non-empty array of finite non-negative values');
  }
  const rawMs = [...samples];
  const sorted = [...samples].sort((a, b) => a - b);
  const middle = Math.floor(sorted.length / 2);
  const medianMs = sorted.length % 2
    ? sorted[middle]!
    : (sorted[middle - 1]! + sorted[middle]!) / 2;
  return { n: rawMs.length, rawMs, medianMs, minMs: sorted[0]!, maxMs: sorted[sorted.length - 1]! };
}

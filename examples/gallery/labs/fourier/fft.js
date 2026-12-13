// The audio file is fixed. Run node scripts/prepare-fourier.mjs when replacing it.
// Offline analysis lets every seek reconstruct the same trails without a live FFT warm-up.
export const sampleRate = 48000;
export const framesPerSecond = 30;
export const bands = 128;
export const windowSize = 4096;
export const frequency = band => 28 * (16000 / 28) ** (band / (bands - 1));

export function analyse(samples) {
  const size = windowSize, hop = sampleRate / framesPerSecond;
  const count = Math.ceil(samples.length / hop);
  const output = new Uint8Array(count * bands);
  const re = new Float64Array(size), im = new Float64Array(size);
  const cos = new Float64Array(size), sin = new Float64Array(size);
  const order = new Uint16Array(size);
  for (let i = 0; i < size; i++) {
    cos[i] = Math.cos(2 * Math.PI * i / size);
    sin[i] = -Math.sin(2 * Math.PI * i / size);
    order[i] = (order[i >>> 1] >>> 1) | ((i & 1) * (size >>> 1));
  }

  // Centre a Hann window on each playback timestamp. The zero padding at the
  // boundaries keeps the first kick and final decay aligned with the recording.
  const power = new Float64Array(size / 2);
  const bins = Array.from({ length: bands + 1 }, (_, i) => frequency(i - .5) * size / sampleRate);
  for (let row = 0; row < count; row++) {
    const start = row * hop - size / 2;
    for (let i = 0; i < size; i++) {
      re[order[i]] = (samples[start + i] ?? 0) * (.5 - .5 * cos[i]);
    }
    im.fill(0);
    for (let width = 2; width <= size; width *= 2) {
      const half = width / 2, stride = size / width;
      for (let base = 0; base < size; base += width) {
        for (let j = 0; j < half; j++) {
          const a = base + j, b = a + half, k = j * stride;
          const x = re[b] * cos[k] - im[b] * sin[k];
          const y = re[b] * sin[k] + im[b] * cos[k];
          re[b] = re[a] - x;
          im[b] = im[a] - y;
          re[a] += x;
          im[a] += y;
        }
      }
    }
    for (let i = 0; i < power.length; i++) power[i] = (re[i] ** 2 + im[i] ** 2) * (4 / size) ** 2;
    for (let band = 0; band < bands; band++) {
      // Integrate fractional bin overlaps, including bands narrower than one bin.
      const lo = bins[band], hi = bins[band + 1];
      let energy = 0;
      for (let i = Math.round(lo); i <= Math.round(hi); i++) {
        energy += power[i] * (Math.min(i + .5, hi) - Math.max(i - .5, lo));
      }
      const db = 10 * Math.log10(1e-12 + energy / (hi - lo));
      output[row * bands + band] = Math.round(255 * Math.max(0, Math.min(1, (db + 80) / 80)));
    }
  }
  return output;
}

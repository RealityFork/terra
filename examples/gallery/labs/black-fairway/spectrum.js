// Wave simulation from the original Black Fairway, shared by hull probes and GPU uploads.
export function smoothstep(x, lo, hi) {
  const t = Math.max(0, Math.min(1, (x - lo) / (hi - lo)));
  return t * t * (3 - 2 * t);
}
export function makeSample() { return { x: 0, y: 0, z: 0, w: 0 }; }

export const shipSpeed = 4.2;
const tau = 2 * Math.PI;
const gravity = 9.81;
const size = 64;
const count = size * size;
const mask = size - 1;

// Non-overlapping wave bands. The different tile lengths keep their crests
// from repeating together. Direction is measured from +Z, in radians.
const bands = [
  { length: 263, wavelengths: [29, 115], peak: 55, rms: .79, chop: 1.47, direction: -.56, spread: .21 },
  { length: 79, wavelengths: [7.6, 29], peak: 16, rms: .35, chop: 1.11, direction: -.40, spread: .30 },
  { length: 23, wavelengths: [1.7, 7.6], peak: 4.5, rms: .10, chop: .78, direction: -.24, spread: .46 },
  { length: 9.7, wavelengths: [.39, 1.7], peak: .96, rms: .039, chop: .84, direction: -.42, spread: .32 },
];
export const cascadeLengths = bands.map(band => band.length);
export const cascadeSize = size;

function seededRandom(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed + .5) / 4294967296;
  };
}

const reverse = Uint8Array.from({ length: size }, (_, i) => {
  let value = 0;
  for (let bit = 1; bit < size; bit <<= 1) value = (value << 1) | Number(Boolean(i & bit));
  return value;
});
const twiddle = Array.from({ length: size / 2 }, (_, i) => [
  Math.cos(tau * i / size), Math.sin(tau * i / size),
]);

// Unnormalized inverse transform. The Fourier coefficients already contain
// the physical amplitudes in metres.
function inverseLine(real, imag, offset, stride) {
  for (let i = 0; i < size; i++) {
    const j = reverse[i];
    if (j <= i) continue;
    const a = offset + i * stride;
    const b = offset + j * stride;
    const r = real[a];
    const v = imag[a];
    real[a] = real[b];
    imag[a] = imag[b];
    real[b] = r;
    imag[b] = v;
  }
  for (let width = 2; width <= size; width *= 2) {
    const half = width / 2;
    const step = size / width;
    for (let base = 0; base < size; base += width) {
      for (let j = 0; j < half; j++) {
        const a = offset + (base + j) * stride;
        const b = a + half * stride;
        const [c, s] = twiddle[j * step];
        const r = c * real[b] - s * imag[b];
        const v = s * real[b] + c * imag[b];
        real[b] = real[a] - r;
        imag[b] = imag[a] - v;
        real[a] += r;
        imag[a] += v;
      }
    }
  }
}

function inverse2D(real, imag) {
  for (let i = 0; i < size; i++) inverseLine(real, imag, i * size, 1);
  for (let i = 0; i < size; i++) inverseLine(real, imag, i, size);
}

function directionalLobe(x, z, direction, spread) {
  const cosine = Math.max(-1, Math.min(1, x * Math.sin(direction) + z * Math.cos(direction)));
  return Math.exp((cosine - 1) / (spread * spread));
}

function spectrum(band, seed) {
  const random = seededRandom(seed);
  const peakOmega = Math.sqrt(gravity * tau / band.peak);
  const modes = [];
  let variance = 0;
  for (let z = -size / 2 + 1; z < size / 2; z++) {
    for (let x = -size / 2 + 1; x < size / 2; x++) {
      const k = tau * Math.hypot(x, z) / band.length;
      const lambda = tau / k;
      if (lambda < band.wavelengths[0] || lambda >= band.wavelengths[1]) continue;
      const nx = x * tau / band.length / k;
      const nz = z * tau / band.length / k;
      const omega = Math.sqrt(gravity * k);
      const ratio = omega / peakOmega;
      const sigma = ratio < 1 ? .07 : .09;
      const peak = Math.exp(-.5 * ((ratio - 1) / sigma) ** 2);
      // JONSWAP frequency shape, converted to variance per cell on the k grid.
      const density = Math.exp(-1.25 / ratio ** 4) * 3.3 ** peak / ratio ** 5
        * (gravity / (2 * omega * k));
      // Short wind waves spread across the swell and break up long parallel ridges.
      const shortness = smoothstep(ratio, .85, 1.6);
      const heading = band.direction + .27 * shortness;
      const spread = band.spread * (1.18 + .85 * shortness);
      const direction = directionalLobe(nx, nz, heading, spread)
        + (.13 + .28 * shortness) * directionalLobe(nx, nz, heading + 1.21, spread);
      const weight = density * direction;
      if (weight < 1e-6) continue;
      const amplitude = Math.sqrt(-2 * Math.log(random()) * weight);
      const phase = tau * random();
      const at = (z & mask) * size + (x & mask);
      const opposite = (-z & mask) * size + (-x & mask);
      modes.push({ at, opposite, nx: nx * band.chop, nz: nz * band.chop,
        omega, real: amplitude * Math.cos(phase), imag: amplitude * Math.sin(phase) });
      variance += .5 * amplitude * amplitude;
    }
  }
  const normalize = .5 * band.rms / Math.sqrt(variance);
  for (const mode of modes) {
    mode.real *= normalize;
    mode.imag *= normalize;
  }
  return modes;
}

function createCascade(band, i) {
  const field = new Float32Array(count * 4);
  const [hr, hi, zr, zi] = Array.from({ length: 4 }, () => new Float32Array(count));
  const modes = spectrum(band, 6821 + i * 9017);
  const memory = [.72, .92, .65, .30][i];
  const threshold = [.55, .40, .32, .56][i];

  return {
    length: band.length, field,
    update(time, strength, dt) {
      hr.fill(0);
      hi.fill(0);
      zr.fill(0);
      zi.fill(0);
      for (const { at, opposite, nx, nz, omega, real, imag } of modes) {
        const c = Math.cos(omega * time) * strength;
        const s = Math.sin(omega * time) * strength;
        const r = real * c + imag * s;
        const v = imag * c - real * s;
        // Pack the height and X displacement into one complex inverse FFT.
        hr[at] += r * (1 - nx);
        hi[at] += v * (1 - nx);
        hr[opposite] += r * (1 + nx);
        hi[opposite] -= v * (1 + nx);
        zr[at] -= v * nz;
        zi[at] += r * nz;
        zr[opposite] -= v * nz;
        zi[opposite] -= r * nz;
      }
      inverse2D(hr, hi);
      inverse2D(zr, zi);
      const decay = Math.exp(-dt / memory);
      const derivative = size / (2 * band.length);
      for (let z = 0; z < size; z++) {
        for (let x = 0; x < size; x++) {
          const p = z * size + x;
          const l = z * size + ((x - 1) & mask);
          const r = z * size + ((x + 1) & mask);
          const b = ((z - 1) & mask) * size + x;
          const f = ((z + 1) & mask) * size + x;
          const xx = (hi[r] - hi[l]) * derivative;
          const xz = (hi[f] - hi[b]) * derivative;
          const zx = (zr[r] - zr[l]) * derivative;
          const zz = (zr[f] - zr[b]) * derivative;
          const compression = 1 - ((1 + xx) * (1 + zz) - xz * zx);
          const foam = smoothstep(compression, threshold, threshold + .37);
          const j = 4 * p;
          field[j] = hi[p];
          field[j + 1] = hr[p];
          field[j + 2] = zr[p];
          field[j + 3] = Math.max(field[j + 3] * decay, foam);
        }
      }
    },
  };
}

export function createSeaSpectrum() {
  const cascades = bands.map(createCascade);
  const probe = makeSample();
  let previousTime = NaN;
  let previousStrength = NaN;

  function sample(x, z, result) {
    result.x = result.y = result.z = result.w = 0;
    for (const { field, length } of cascades) {
      const fx = x * size / length;
      const fz = z * size / length;
      const ix = Math.floor(fx);
      const iz = Math.floor(fz);
      const u = fx - ix;
      const v = fz - iz;
      const a = 4 * ((iz & mask) * size + (ix & mask));
      const b = 4 * ((iz & mask) * size + ((ix + 1) & mask));
      const c = 4 * (((iz + 1) & mask) * size + (ix & mask));
      const d = 4 * (((iz + 1) & mask) * size + ((ix + 1) & mask));
      const mix = channel => (field[a + channel] * (1 - u) + field[b + channel] * u) * (1 - v)
        + (field[c + channel] * (1 - u) + field[d + channel] * u) * v;
      result.x += mix(0);
      result.y += mix(1);
      result.z += mix(2);
      result.w = Math.max(result.w, mix(3));
    }
    return result;
  }

  return {
    fields: cascades.map(cascade => cascade.field),
    sample,
    update(time, strength, dt) {
      if (previousTime === time && Math.abs(previousStrength - strength) < 1e-5) return false;
      for (const cascade of cascades) cascade.update(time, strength, dt);
      previousTime = time;
      previousStrength = strength;
      return true;
    },
    waterHeight(x, z) {
      let px = x;
      let pz = z;
      for (let i = 0; i < 5; i++) {
        sample(px, pz, probe);
        px = x - probe.x;
        pz = z - probe.z;
      }
      return sample(px, pz, probe).y;
    },
  };
}

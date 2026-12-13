import { bands, framesPerSecond } from './fft.js';

export const forms = ['Halo', 'Tide', 'Knot', 'Eclipse', 'Seraph', 'DNA', 'Bloom'] as const;
export type Weights = [number, number, number, number, number, number, number];
export type Energy = [number, number, number, number];
export const unit = (value: number) => Math.min(1, Math.max(0, value));

// Auto revisits the four chapters at accents in Neuroglitch Protocol.
// Each row holds the midpoint of Eclipse, DNA, Seraph and Bloom in seconds.
const cycles = [
  [0, 10.17, 20.33, 31.93],
  [44.73, 55.93, 66.33, 78.33],
  [91.13, 101.75, 112.73, 123.13],
  [135.93, 146.33, 155.37, 166.52],
] as const;
const order = [3, 5, 4, 6] as const;
const chapters = cycles.flatMap(row => row.map((at, i) => ({ at, form: order[i]! })));
const halfFade = 1.6;

// Replay butterfly arrivals and the full flowering sequence on each pass.
// Reset only after Bloom has faded. The spectrum and orbital motion always
// use the uninterrupted audio clock, as do the manually pinned presets.
export function gardenTime(time: number, selected: number) {
  if (selected >= 0) return time;
  for (let i = cycles.length - 1; i >= 0; i--) {
    const [, , wings, bloom] = cycles[i]!;
    if (time < wings) continue;
    const end = cycles[i + 1]?.[0] ?? 182.4;
    if (time > end + halfFade) return 0;
    if (time < bloom) return 74 + 47.5 * unit((time - wings) / (bloom - wings));
    return 121.5 + 60.9 * unit((time - bloom) / (end - bloom));
  }
  return 0;
}

const launches = chapters.slice(1).map(({ at }) => at - .78);
export function burstAt(time: number) {
  const cue = launches.find(at => time >= at && time < at + 5.2);
  return cue === undefined ? -1 : time - cue;
}

export function shapeAt(time: number, selected: number): Weights {
  const shape: Weights = [0, 0, 0, 0, 0, 0, 0];
  if (selected >= 0) {
    shape[selected] = 1;
    return shape;
  }
  let previous: number = order[0];
  for (const { at, form } of chapters) {
    if (time < at - halfFade) break;
    if (time < at + halfFade && previous !== form) {
      const t = unit((time - at + halfFade) / (2 * halfFade));
      const mix = t * t * (3 - 2 * t);
      shape[previous] = 1 - mix;
      shape[form] = mix;
      return shape;
    }
    previous = form;
  }
  shape[previous] = 1;
  return shape;
}

// Smooth forward and backward in track time. A seek gets exactly the same
// motion as uninterrupted playback, with no delay introduced by the filter.
function smooth(data: Float32Array, stride: number, seconds: number) {
  const ratio = Math.exp(-1 / (framesPerSecond * seconds));
  for (let i = stride; i < data.length; i++) {
    data[i] = data[i]! + ratio * (data[i - stride]! - data[i]!);
  }
  for (let i = data.length - stride - 1; i >= 0; i--) {
    data[i] = data[i]! + ratio * (data[i + stride]! - data[i]!);
  }
}

export function readSpectrum(bytes: Uint8Array) {
  const rows = bytes.length / bands;
  if (!Number.isInteger(rows) || rows < 2 || rows > 8192) throw Error('Invalid Fourier recording.');
  const levels = new Float32Array(rows * 4);
  const flux = new Float32Array(rows);
  const centroid = new Float32Array(rows);
  for (let row = 0; row < rows; row++) {
    let low = 0, mid = 0, high = 0, onset = 0, moment = 0;
    for (let i = 0; i < bands; i++) {
      const k = row * bands + i;
      const value = bytes[k]! / 255;
      if (i < 29) low += value * value;
      else if (i < 82) mid += value * value;
      else high += value * value;
      const rise = Math.max(0, value - (bytes[k - bands] ?? bytes[k]!) / 255);
      onset += rise;
      moment += i * rise;
    }
    const bass = unit((Math.sqrt(low / 29) - .24) * 1.86);
    const body = unit((Math.sqrt(mid / 53) - .23) * 2.53);
    const air = unit((Math.sqrt(high / 46) - .065) * 3.4);
    levels.set([bass, body, air, .44 * bass + .36 * body + .2 * air], row * 4);
    flux[row] = onset;
    centroid[row] = onset ? moment / (onset * (bands - 1)) : 0;
  }
  smooth(levels, 4, .36);
  const strands = Float32Array.from(bytes);
  smooth(strands, bands, .13);
  // Only local maxima can launch a wave. Reserve four slots for overlapping
  // fronts, with a minimum 400 ms separation and a 1.6 second lifetime.
  const attacks: number[] = [];
  const spacing = Math.ceil(.4 * framesPerSecond);
  for (let row = 1; row < rows; row++) {
    if (flux[row]! < 7 || row - (attacks.at(-1) ?? -spacing) < spacing) continue;
    const window = flux.subarray(Math.max(0, row - 6), Math.min(rows, row + 7));
    if (flux[row] === Math.max(...window)) attacks.push(row);
  }
  const waves = new Float32Array(16);
  function fronts(seconds: number) {
    waves.fill(0);
    for (const [i, row] of attacks.entries()) {
      const age = seconds - row / framesPerSecond;
      if (age < 0) break;
      if (age >= 1.6) continue;
      const head = unit(age / .21);
      const tail = unit((age - .21) / 1.39);
      const gain = head * head * (3 - 2 * head) * (1 - tail * tail * (3 - 2 * tail));
      // Measure the attack itself. A low onset bends a broad stretch of
      // material, while bright percussion travels as a tighter ripple.
      const brightness = unit((centroid[row]! - .34) / .4);
      const direction = i % 2 ? -1 : 1;
      const angle = i * 2.39996 + direction * ((2.65 + .35 * brightness) * age - .38 * age * age);
      const index = (i % 4) * 4;
      waves[index] = Math.cos(angle);
      waves[index + 1] = Math.sin(angle);
      waves[index + 2] = gain * unit((flux[row]! - 4) / 10);
      waves[index + 3] = direction * (2.65 + 1.65 * brightness);
    }
    return waves;
  }
  function at(seconds: number): Energy {
    const row = Math.min(rows - 1, Math.max(0, seconds * framesPerSecond));
    const i = Math.floor(row), j = Math.min(i + 1, rows - 1), f = row - i;
    const value = (k: number) => levels[i * 4 + k]! * (1 - f) + levels[j * 4 + k]! * f;
    return [value(0), value(1), value(2), value(3)];
  }
  return { rows, duration: rows / framesPerSecond, at, fronts, strands: Uint8Array.from(strands, Math.round) };
}

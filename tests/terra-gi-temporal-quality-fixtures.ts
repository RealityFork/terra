import type { TerraTemporalRadianceFrame } from '../src/terra/gi/temporal/gi-temporal-accumulation.ts';

export const TEMPORAL_QUALITY_WIDTH = 8;
export const TEMPORAL_QUALITY_HEIGHT = 4;
export const TEMPORAL_QUALITY_FRAMES = 24;
export const TEMPORAL_QUALITY_OPTIONS = Object.freeze({
  historyWeight: 0.85,
  depthThreshold: 0.04,
  normalDotThreshold: 0.8,
  neighborhoodClampExpansion: 2,
});

function noise(frameIndex: number, pixel: number, channel: number): number {
  let value = (Math.imul(frameIndex + 1, 0x9e3779b1) ^
    Math.imul(pixel + 7, 0x85ebca6b) ^
    Math.imul(channel + 13, 0xc2b2ae35) ^ 0x51ed270b) >>> 0;
  value ^= value >>> 16;
  value = Math.imul(value, 0x7feb352d) >>> 0;
  value ^= value >>> 15;
  value = Math.imul(value, 0x846ca68b) >>> 0;
  value ^= value >>> 16;
  return ((value >>> 8) / 0x01000000) * 2 - 1;
}

export function makeTemporalQualityFrame(
  width: number,
  height: number,
  rgb: readonly number[],
  depth: readonly number[],
): TerraTemporalRadianceFrame {
  const pixels = width * height;
  const radiance = new Float32Array(pixels * 4);
  const normals = new Float32Array(pixels * 3);
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    radiance.set([rgb[pixel * 3]!, rgb[pixel * 3 + 1]!, rgb[pixel * 3 + 2]!, 1], pixel * 4);
    normals[pixel * 3 + 2] = 1;
  }
  return { width, height, radiance, depth: new Float32Array(depth), normals };
}

export function makeTemporalQualityInitialHistory(): TerraTemporalRadianceFrame {
  const pixels = TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT;
  return makeTemporalQualityFrame(
    TEMPORAL_QUALITY_WIDTH,
    TEMPORAL_QUALITY_HEIGHT,
    Array.from({ length: pixels }, () => [10, 8, 6]).flat(),
    Array<number>(pixels).fill(0.5),
  );
}

export function makeTemporalQualityNoisyFrame(frameIndex: number): TerraTemporalRadianceFrame {
  const pixels = TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT;
  const rgb: number[] = [];
  for (let pixel = 0; pixel < pixels; pixel += 1) {
    rgb.push(
      10 + noise(frameIndex, pixel, 0),
      8 + noise(frameIndex, pixel, 1) * 0.8,
      6 + noise(frameIndex, pixel, 2) * 0.6,
    );
  }
  return makeTemporalQualityFrame(
    TEMPORAL_QUALITY_WIDTH,
    TEMPORAL_QUALITY_HEIGHT,
    rgb,
    Array<number>(pixels).fill(0.5),
  );
}

export function makeTemporalQualityMovingEdge(): {
  readonly current: TerraTemporalRadianceFrame;
  readonly history: TerraTemporalRadianceFrame;
} {
  const pixels = TEMPORAL_QUALITY_WIDTH * TEMPORAL_QUALITY_HEIGHT;
  const currentRgb: number[] = [];
  const historyRgb: number[] = [];
  const currentDepth: number[] = [];
  const historyDepth: number[] = [];
  for (let y = 0; y < TEMPORAL_QUALITY_HEIGHT; y += 1) {
    for (let x = 0; x < TEMPORAL_QUALITY_WIDTH; x += 1) {
      const currentForeground = x >= 2;
      const historyForeground = x >= 4;
      currentRgb.push(...(currentForeground ? [20, 18, 16] : [1, 1, 1]));
      historyRgb.push(...(historyForeground ? [20, 18, 16] : [1, 1, 1]));
      currentDepth.push(currentForeground ? 0.8 : 0.2);
      historyDepth.push(historyForeground ? 0.8 : 0.2);
    }
  }
  return {
    current: makeTemporalQualityFrame(TEMPORAL_QUALITY_WIDTH, TEMPORAL_QUALITY_HEIGHT, currentRgb, currentDepth),
    history: makeTemporalQualityFrame(TEMPORAL_QUALITY_WIDTH, TEMPORAL_QUALITY_HEIGHT, historyRgb, historyDepth),
  };
}

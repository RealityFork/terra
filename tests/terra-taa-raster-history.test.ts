import assert from 'node:assert/strict';
import test from 'node:test';
import {
  rasterizeTerraTaaGBufferReference,
  rasterizeTerraTaaMotionReference,
} from '../src/terra/postprocess/taa-raster-motion.ts';
import { resolveTerraTaaImage } from '../src/terra/postprocess/taa-resolve.ts';
import {
  createTerraTaaRasterHistoryInput,
  TERRA_TAA_RASTER_HISTORY_HEIGHT,
  TERRA_TAA_RASTER_HISTORY_WIDTH,
} from './support/terra/fixtures/taa-raster-history-fixture.ts';

const pixels = TERRA_TAA_RASTER_HISTORY_WIDTH * TERRA_TAA_RASTER_HISTORY_HEIGHT;

test('static indexed raster color/depth/motion compose into sequential TAA resolve with camera disocclusion and reset', () => {
  const shifts = [0, 0.25, 0.5, 0.5];
  let previousColor: Float32Array | undefined;
  let previousDepth: Float32Array | undefined;
  let previousShift = shifts[0]!;
  let disoccludedPixels = 0;
  let movedPixels = 0;
  let resetSeen = false;

  for (let frame = 0; frame < shifts.length; frame += 1) {
    const shift = shifts[frame]!;
    const reset = frame === 3;
    if (reset) {
      previousColor = undefined;
      previousDepth = undefined;
      resetSeen = true;
    }
    const input = createTerraTaaRasterHistoryInput(shift, frame === 0 || reset ? shift : previousShift);
    const gbuffer = rasterizeTerraTaaGBufferReference(input);
    const motion = rasterizeTerraTaaMotionReference(input);
    if (frame > 0 && !reset) {
      for (let i = 0; i < pixels; i += 1) {
        const offset = i * 2;
        if (Math.abs(motion[offset]!) < 1000) movedPixels += 1;
        const oldIndex = i * 4;
        if (gbuffer.viewDepth[i]! > 0 &&
            (previousDepth![i] === 0 || Math.abs(gbuffer.viewDepth[i]! - previousDepth![i]!) > 0.01)) {
          disoccludedPixels += 1;
          assert.ok(gbuffer.color[oldIndex]! > 0, 'new visible surface keeps current-frame color');
        }
      }
    }
    const resolved = resolveTerraTaaImage({
      width: TERRA_TAA_RASTER_HISTORY_WIDTH,
      height: TERRA_TAA_RASTER_HISTORY_HEIGHT,
      historyWidth: TERRA_TAA_RASTER_HISTORY_WIDTH,
      historyHeight: TERRA_TAA_RASTER_HISTORY_HEIGHT,
      historyValid: previousColor !== undefined && !reset,
      currentColor: gbuffer.color,
      currentDepth: gbuffer.viewDepth,
      motion,
      ...(previousColor ? { historyColor: previousColor } : {}),
      ...(previousDepth ? { historyDepth: previousDepth } : {}),
      historyWeight: 0.6,
      relativeDepthThreshold: 0.01,
      neighborhoodExpansion: 0.05,
    });
    assert.equal(resolved.length, pixels * 4);
    for (const value of resolved) assert.ok(Number.isFinite(value) && value >= 0 && value <= 65_504);
    if (frame === 0 || reset) {
      assert.deepEqual(resolved, gbuffer.color, 'invalidated history copies the current color exactly');
    }
    previousColor = resolved;
    previousDepth = gbuffer.viewDepth;
    previousShift = shift;
  }

  assert.ok(movedPixels > 0, 'camera movement must produce raster motion vectors');
  assert.ok(disoccludedPixels > 0, 'near/far visibility changes must exercise depth rejection');
  assert.ok(resetSeen);
});

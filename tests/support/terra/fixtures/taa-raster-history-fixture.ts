/**
 * Small fixture data shared by the standalone raster→TAA integration checks.
 * It is static indexed geometry with far/near overlap and distinct linear
 * colors; it has no skinning or morph targets.
 */
import type { TerraTaaRasterGBufferInput } from '../../../../src/terra/postprocess/taa-raster-motion.ts';

export const TERRA_TAA_RASTER_HISTORY_WIDTH = 8;
export const TERRA_TAA_RASTER_HISTORY_HEIGHT = 8;
export const TERRA_TAA_RASTER_HISTORY_POSITIONS = new Float32Array([
  -1, -1, 2,  1, -1, 2,  0, 1, 2,
  -0.5, -0.5, 1,  0.5, -0.5, 1,  0, 0.5, 1,
  -1.1, -0.5, 1, -1.1, -1, 2, -3, 1.6, 4,
]);
export const TERRA_TAA_RASTER_HISTORY_INDICES = new Uint16Array([0, 1, 2, 3, 4, 5, 6, 7, 8]);
export const TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS = new Float32Array([
  0.1, 0.2, 0.9, 1,  0.1, 0.2, 0.9, 1,  0.1, 0.2, 0.9, 1,
  0.9, 0.2, 0.1, 1,  0.9, 0.2, 0.1, 1,  0.9, 0.2, 0.1, 1,
  0.1, 0.9, 0.2, 1,  0.1, 0.9, 0.2, 1,  0.1, 0.9, 0.2, 1,
]);

function identity(): Float32Array {
  return new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);
}

/** Perspective-like projection: x,y,z are divided by positive view z. */
export function terraTaaRasterHistoryViewProjection(cameraShiftX: number): Float32Array {
  if (!Number.isFinite(cameraShiftX) || Math.abs(cameraShiftX) > 1) {
    throw new RangeError('cameraShiftX must be finite and in [-1, 1]');
  }
  const matrix = new Float32Array([
    1, 0, 0, 0,
    0, 1, 0, 0,
    cameraShiftX, 0, 1, 1,
    0, 0, -0.1, 0,
  ]);
  return matrix;
}

export function createTerraTaaRasterHistoryInput(
  currentCameraShiftX: number,
  previousCameraShiftX: number,
): TerraTaaRasterGBufferInput {
  return {
    width: TERRA_TAA_RASTER_HISTORY_WIDTH,
    height: TERRA_TAA_RASTER_HISTORY_HEIGHT,
    positions: TERRA_TAA_RASTER_HISTORY_POSITIONS,
    indices: TERRA_TAA_RASTER_HISTORY_INDICES,
    vertexColors: TERRA_TAA_RASTER_HISTORY_VERTEX_COLORS,
    currentModel: identity(),
    previousModel: identity(),
    currentViewProjection: terraTaaRasterHistoryViewProjection(currentCameraShiftX),
    previousViewProjection: terraTaaRasterHistoryViewProjection(previousCameraShiftX),
  };
}

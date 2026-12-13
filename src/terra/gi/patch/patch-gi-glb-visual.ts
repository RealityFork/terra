import type { TerraPatchGiGlbFrameSnapshot } from './patch-gi-glb-controller.ts';

export type TerraPatchGiGlbVisualMode = 'direct-plus-indirect' | 'indirect-only' | 'direct-only';

export interface TerraPatchGiGlbVisualVertices {
  /** Interleaved position.xyz + linear contribution.rgb, three vertices per OPAQUE patch triangle. */
  readonly vertices: Float32Array;
  readonly vertexCount: number;
  readonly patchCount: number;
  readonly mode: TerraPatchGiGlbVisualMode;
}

/**
 * Build flat per-triangle colors from one controller snapshot. Direct means the
 * patch's CPU-evaluated outgoing radiance (point-light Lambert + constant
 * emission); indirect is the controller's visibility/normal/distance weighted
 * one-bounce surface interpolation. Color is constant across each input
 * triangle, so this is a patch-centroid visualization, not per-fragment PBR.
 */
export function packTerraPatchGiGlbVisualVertices(
  frame: TerraPatchGiGlbFrameSnapshot,
  mode: TerraPatchGiGlbVisualMode,
): TerraPatchGiGlbVisualVertices {
  if (!frame || !Array.isArray(frame.patches) || !Array.isArray(frame.blockerTriangles) ||
      frame.patchCount !== frame.patches.length || frame.blockerCount !== frame.blockerTriangles.length ||
      frame.patchCount < 1 || frame.patchCount > 128 || frame.blockerCount > 256) {
    throw new Error('visual input must be a valid bounded controller frame snapshot');
  }
  if (mode !== 'direct-plus-indirect' && mode !== 'indirect-only' && mode !== 'direct-only') {
    throw new Error('unsupported GI visual mode');
  }
  if (frame.surfaceSampleCount !== frame.patchCount ||
      frame.sourcePatchRadiance.length !== frame.patchCount * 3 ||
      frame.surfaceIndirectRadiance.length !== frame.patchCount * 3) {
    throw new Error('visual frame must contain one direct and indirect RGB sample per patch');
  }
  const vertices = new Float32Array(frame.patchCount * 3 * 6);
  let cursor = 0;
  for (let patchIndex = 0; patchIndex < frame.patchCount; patchIndex += 1) {
    const triangle = frame.blockerTriangles[patchIndex]!;
    const colorOffset = patchIndex * 3;
    const color = [0, 0, 0];
    for (let channel = 0; channel < 3; channel += 1) {
      const direct = frame.sourcePatchRadiance[colorOffset + channel]!;
      const indirect = frame.surfaceIndirectRadiance[colorOffset + channel]!;
      if (!Number.isFinite(direct) || direct < 0 || !Number.isFinite(indirect) || indirect < 0) {
        throw new Error('visual direct and indirect values must be finite and nonnegative');
      }
      color[channel] = mode === 'direct-only' ? direct
        : mode === 'indirect-only' ? indirect
        : direct + indirect;
    }
    for (const point of [triangle.a, triangle.b, triangle.c]) {
      for (let axis = 0; axis < 3; axis += 1) {
        const value = point[axis]!;
        if (!Number.isFinite(value) || Math.abs(value) > 1e4) {
          throw new Error('visual world positions are outside the supported finite range');
        }
        vertices[cursor++] = Math.fround(value);
      }
      vertices[cursor++] = Math.fround(color[0]!);
      vertices[cursor++] = Math.fround(color[1]!);
      vertices[cursor++] = Math.fround(color[2]!);
    }
  }
  return Object.freeze({
    vertices,
    vertexCount: frame.patchCount * 3,
    patchCount: frame.patchCount,
    mode,
  });
}

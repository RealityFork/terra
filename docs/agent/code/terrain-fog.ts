import type { TerraTerrainDraw, TerraTerrainDrawFrame } from '@realityfork/terra/render';

/** This is a borrowed view. Keep the underlying terrain draw alive and dispose it at the owner. */
export function drawValleyFog(
  terrain: TerraTerrainDraw, pass: GPURenderPassEncoder, frame: TerraTerrainDrawFrame,
  cameraRelative: readonly [number, number, number], baseHeight: number, topHeight: number,
  extinctionDistance: number,
) {
  if (!Number.isFinite(extinctionDistance) || extinctionDistance <= 0) {
    throw new RangeError('Expected a positive fog attenuation distance in world units');
  }
  return terrain.encode(pass, {
    ...frame, cameraPosition: cameraRelative,
    fog: { color: [0.52, 0.62, 0.73], density: 1 / extinctionDistance, layer: { baseHeight, topHeight } },
  });
}

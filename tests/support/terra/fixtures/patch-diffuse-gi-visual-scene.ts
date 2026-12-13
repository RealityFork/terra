import {
  evaluateTerraPointLightAtPatch,
  type TerraDiffusePatch,
  type TerraGiTriangle,
} from '../../../../src/terra/gi/patch/patch-diffuse-gi.ts';
import {
  evaluateTerraDirectionalPatchLightCpu,
  type TerraDirectionalPatchLight,
} from '../../../../src/terra/gi/patch/patch-directional-light.ts';

export const PATCH_GI_VISUAL_BASE_PATCHES: readonly TerraDiffusePatch[] = [
  { center: [-1, 0, 0], area: 0.8, normal: [0, 0, 1], albedo: [0.82, 0.34, 0.16], radiance: [0, 0, 0] },
  { center: [1, 0, 2], area: 0.8, normal: [0, 0, -1], albedo: [0.2, 0.48, 0.9], radiance: [0, 0, 0] },
  { center: [-2, 0, 1.5], area: 0.65, normal: [1, 0, 0], albedo: [0.25, 0.8, 0.3], radiance: [0, 0, 0] },
  { center: [2, 0, 0.65], area: 0.65, normal: [-1, 0, 0], albedo: [0.9, 0.72, 0.18], radiance: [0, 0, 0] },
];

export const PATCH_GI_VISUAL_BLOCKERS: readonly TerraGiTriangle[] = [{
  a: [-0.8, -0.5, 1],
  b: [0.8, -0.5, 1],
  c: [0, 0.7, 1],
}];

export const PATCH_GI_VISUAL_LIGHT_INTENSITY = [16, 13, 10] as const;
export const PATCH_GI_VISUAL_DIRECTIONAL_LIGHT: TerraDirectionalPatchLight = Object.freeze({
  directionToLight: Object.freeze([0.55, 0, 0.83]) as readonly [number, number, number],
  irradiance: Object.freeze([12, 9, 7]) as readonly [number, number, number],
});

export type PatchGiVisualLightSource = 'point' | 'directional';

/** Prepare outgoing direct radiance for this frame using the same patches and blocker toggle as the visual demo. */
export function makePatchGiVisualFramePatches(
  x: number,
  z: number,
  blockerEnabled: boolean,
): TerraDiffusePatch[] {
  if (!Number.isFinite(x) || !Number.isFinite(z)) throw new Error('Point-light coordinates must be finite');
  const triangles = blockerEnabled ? PATCH_GI_VISUAL_BLOCKERS : [];
  return PATCH_GI_VISUAL_BASE_PATCHES.map((patch) => ({
    ...patch,
    radiance: evaluateTerraPointLightAtPatch(
      patch,
      { position: [x, 0, z], intensity: PATCH_GI_VISUAL_LIGHT_INTENSITY },
      triangles,
    ),
  }));
}

/**
 * Prepare CPU direct radiance for the demo's source selector. The resulting
 * patches feed the existing GPU one-bounce pass; temporal history then filters
 * that GPU result. This keeps point-light behavior unchanged.
 */
export function makePatchGiVisualFramePatchesForSource(
  source: PatchGiVisualLightSource,
  pointX: number,
  pointZ: number,
  blockerEnabled: boolean,
): TerraDiffusePatch[] {
  if (source === 'point') return makePatchGiVisualFramePatches(pointX, pointZ, blockerEnabled);
  if (source !== 'directional') throw new Error('Unsupported patch GI visual light source');
  const triangles = blockerEnabled ? PATCH_GI_VISUAL_BLOCKERS : [];
  const direct = evaluateTerraDirectionalPatchLightCpu(
    PATCH_GI_VISUAL_BASE_PATCHES,
    triangles,
    PATCH_GI_VISUAL_DIRECTIONAL_LIGHT,
  );
  return PATCH_GI_VISUAL_BASE_PATCHES.map((patch, index) => ({
    ...patch,
    radiance: [direct[index * 3]!, direct[index * 3 + 1]!, direct[index * 3 + 2]!] as const,
  }));
}

import { createTerraVfxPlayer, type TerraVfxFrame, type TerraVfxRecipe } from '@realityfork/terra/vfx';

const impact = {
  version: 1,
  layers: [
    {
      shape: 'ground', frames: ['impact-ring'], size: [1.5, 1.5, 1.5], offset: [0, 0.02, 0],
      duration: 0.28, tint: [0.28, 0.75, 1, 1],
      scale: [[0, 0.35], [0.42, 1], [1, 1.4]],
      opacity: [[0, 0], [0.1, 0.9], [1, 0]],
    },
    {
      shape: 'billboard', frames: ['impact-spark'], size: [0.16, 0.16, 0.16],
      delay: 0.05, duration: 0.32, velocity: [0.3, 1.25, 0],
      tint: [0.45, 0.82, 1, 1], opacity: [[0, 0], [0.22, 0.8], [1, 0]],
    },
  ],
} satisfies TerraVfxRecipe;

export function createGroundImpact(textures: ReadonlyMap<string, GPUTexture>) {
  const player = createTerraVfxPlayer({ textures, recipes: { impact }, capacity: 16, maxDraws: 32 });
  return {
    hit(position: readonly [number, number, number]) {
      return player.spawn('impact', { position });
    },
    extract(seconds: number, frame: TerraVfxFrame) {
      player.advance(seconds);
      return { worldEffects: player.extract(frame) };
    },
    clear() { player.clear(); },
  };
}

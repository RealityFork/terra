import type { TerraVfxRecipe } from '@realityfork/terra/vfx';

/** Supply an asymmetric branching rune and a wrap-safe column texture with transparent gaps. */
export const runeAura = {
  version: 1,
  layers: [
    {
      shape: 'ground', frames: ['branch-rune'], size: [3.2, 3.2, 1], offset: [0, 0.02, 0],
      duration: 0.82, tint: [0.18, 0.62, 1, 1],
      mask: { space: 'angular', end: [[0, 0], [0.48, 1.25], [1, 1.25]],
        feather: 0.2, irregularity: 0.32 },
      opacity: [[0, 0], [0.13, 1], [0.62, 0.8], [1, 0]],
    },
    {
      shape: 'cylinder', frames: ['spiral-streaks'], size: [1.05, 2.4, 1.05],
      offset: [0, 1.2, 0], delay: 0.12, duration: 0.74, tint: [0.33, 0.78, 1, 1],
      mask: { space: 'vertical', end: [[0, 0], [0.62, 1.2], [1, 1.2]],
        start: [[0, 0], [0.52, 0], [1, 1.05]], feather: 0.18, irregularity: 0.17 },
      opacity: [[0, 0], [0.2, 0.92], [0.7, 0.65], [1, 0]],
    },
  ],
} satisfies TerraVfxRecipe;

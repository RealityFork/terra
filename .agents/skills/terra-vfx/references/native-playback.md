# Native playback

Import `createTerraVfxPlayer` from `@realityfork/terra/vfx` or the engine's `src/terra/vfx/index.ts` entry during local development. This player is useful for short effects that can be evaluated directly from age. It is independent of the app scheduler, input, ECS, and renderer lifetime.

Resolve a recipe's frame IDs to owned `GPUTexture` objects when initializing the app's VFX scope. The player borrows them and validates that each ID resolves, once when constructed. Use full textures for individual sprite frames. For `fireball.impact#0` through `fireball.impact#8`, cut the 3 × 3 [impact sheet](../assets/effect-textures.json) into 256 × 256 textures in top-to-bottom row-major order. For single frames, use the [sprite extraction workflow](original-assets.md). Keep textures alive through rendering and retire them with the owning scope.

```ts
import { createTerraVfxPlayer, type TerraVfxRecipe } from '@realityfork/terra/vfx';

function createFeedback(recipe: TerraVfxRecipe, textures: ReadonlyMap<string, GPUTexture>) {
  return createTerraVfxPlayer({ recipes: { upgrade: recipe }, textures, capacity: 3, maxDraws: 45 });
}

// At a confirmed purchase:
feedback.spawn('upgrade', { position: towerBase, tint: upgradeColor });

// Each visual frame:
feedback.advance(frameDt);
const worldEffects = feedback.extract({ cameraRight, cameraUp, worldOrigin });
renderer.render(frame, { sprites: { worldEffects } });
```

Pass camera basis vectors from the camera's world rotation. Set `worldOrigin` to the same origin used by the renderer frame. Append to the app's existing world effect layer if it already submits other effects. Use `move` to reanchor an active effect and `cancel` to remove a handle immediately. Use `clear` when leaving a session. Each call to `extract` returns its own snapshot. Pausing can be implemented by skipping `advance` while continuing to extract.

Recipe time fields use seconds. Curve keys run from 0 to 1 within each layer. The curve interpolates linearly between keys. Ground quads use the first two size components for their horizontal dimensions. Billboards use width and height, and cylinder size specifies radius, height, radius. Instance and layer tint multiply in linear RGB. Layer velocity and position offset follow world axes. Orbit radius is in world units and angular velocity uses radians per second.

For a directional reveal, set `mask: { space, start, end, feather }` on the layer. `radial` measures distance from the texture center, with 1 at the midpoint of an edge. `angular` sweeps around the texture center from 0 to 1. `vertical` goes from bottom (0) to top (1). `start` and `end` are curves over normalized age, with values in [-1, 2] for overscan. The trailing edge defaults to 0. The feather is a positive width in the same coordinate system. To break up the outline, set `irregularity` between 0 and 0.95. Stable noise in texture space varies when individual parts enter and leave the window. A mask clips the existing texture's opacity in the same draw.

The budget favors earlier instances and earlier layers within a recipe. Author the important visual cue first. An instance that cannot enter at full capacity returns `undefined`. An effect lasts until the latest layer end. The v1 player emits only depth-tested additive world effects. Use the app's alpha sprite path for smoke that needs alpha blending, and the GPU particle path for larger stateful emitters.

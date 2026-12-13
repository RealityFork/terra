# Build a game effect or a GPU particle layer

For an aura, fragments, trail, weather or telegraph, go directly to the [worked recipes](effect-patterns.md).

Start with the [VFX skill](../../../.agents/skills/terra-vfx/SKILL.md). It contains authoring guidance on sprite preparation, timing, composition and reusable recipes. [ground-impact.ts](../code/ground-impact.ts) shows a typed native recipe, one spawn function and one visual-frame extraction.

Choose the visual anchor first. An impact on the ground starts with a surface-aligned layer. A suspended spark can use a billboard. Use a short contact cue, an overlapping body and a tail with independently shaped curves. For an organic reveal, stagger the layers and feather and break up mask edges. Check the first frame from the actual camera to catch a flash in the wrong plane.

| Need | Public path |
| --- | --- |
| Short additive effect from reusable texture frames | `createTerraVfxPlayer` from `/vfx`; render its extracted layers in `sprites.worldEffects`. |
| Small camera-facing alpha sprite set | Renderer `sprites.world`; use depth test and check ordering in the target scene. |
| Many history-dependent particles | `createTerraParticleSimulation` and `createTerraParticleCompactor`; choose a compatible billboard or custom draw path from `/render`. |

Initialize texture IDs once and keep textures alive while the player borrows them. Pass the render frame's origin and camera basis at extraction. For example, use `effect.hit(worldHit)` on the confirmed gameplay event, then call `renderer.render(renderFrame, { sprites: effect.extract(frameDt, vfxFrame) })` in the visual path. The caller supplies `impact-ring` and `impact-spark` as textures on the renderer's device. Call `effect.clear()` before releasing the owning textures. Define capacity and draws with the expected concurrency in mind. Keep damage decisions in gameplay and spawn visuals from the confirmed event.

**Verify** — Preview onset, peak and tail at production scale and against bright and dark surfaces. Check occlusion behind a large object and near the ground. Burst at the expected concurrency, pause and resume, then verify expiry and release on restart.

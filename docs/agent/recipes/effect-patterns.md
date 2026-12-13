# Game and environmental effects

## Reveal a rune in two phases

Use [rune-aura.ts](../code/rune-aura.ts) with `createTerraVfxPlayer`. Borrow two textures under the IDs in the recipe. Give the ground texture separate branches, transparent gaps and an asymmetric footprint. Put the first cue on the ground. Reveal the cylinder after the rune begins, using a wrapping texture with slanted streaks to suggest a rising spiral. The recipe moves its leading and trailing vertical edges independently. Start with two draws per overlapping aura.

**Check** — At normal play distance, scrub 0, 0.12, 0.4 and 0.86 seconds. The first readable shape should stay on the floor at a grazing view. The column should emerge through it and dissolve by its own timing. Inspect the wrap seam on the cylinder.

## Turn a knockout into fragments

Capture the victim's position and palette on the confirmed knockout. Choose a handful of irregular chip frames. Define different layer velocities, sizes and delays once, then spawn one recipe at that position. A single layer with `count` and identical velocity gives overlapping copies unless their positions differ, for example via `orbit`. Use the age-based VFX player for short stylized drift. If shards need gravity, bounces or opaque depth-writing faces, use a particle simulation/custom draw or a bounded pool of opaque instanced chips.

**Check** — Remove the victim immediately and freeze on the next frame. Fragments should start at its last world position and retain its palette. At peak overlap, keep the defeat readable before adding secondary sparks.

## Leave a trail at constant spacing

Store the last emitter point and distance still needed to reach the next sample. For each movement segment, emit at every spacing interval along the segment and carry the remainder forward. Apply a per-update cap and reset the previous point on teleport. Use `player.spawn` for marks that stay behind. Use `player.move` for an active effect that follows an object. For footprints alternate left/right perpendicular offsets and rotate the authored footprint in your terrain/mark draw path.

**Check** — Walk the same path at 30 and 120 visual frames per second, stop and teleport. Compare mark count and spacing. Neither a stationary stack of effects nor a streak across the teleport should appear.

## Simulate dense weather on the GPU

Create `createTerraParticleSimulation(device, capacity, seed)` and bind its state buffer to a compatible compactor. For directed rain or snow choose `createTerraParticleEmitterSimulation` with an explicit emitter configuration. Accumulate fractional emissions from rate × fixed seconds. Bound the submitted count to the emitter and ring budget. On the same device submit the simulation update, call `compactor.compact()`, then draw active particles indirectly. Keep GPU state resident. Dispose compactor and drawing consumers before the owner of the state buffer.

**Check** — Replay a fixed seed and tick sequence, then stop emission long enough for expiry. Inspect live counts via a sampled diagnostic away from the hot path. If cost rises sharply as flakes fill the screen, reduce sprite screen area at equal count to test fill rate.

## Keep critical cues visible at capacity

For a recipe player choose `capacity` from simultaneous live effects and `maxDraws` from their overlapping active layers and copies. Place the essential cue first within a recipe. Extraction visits effects in insertion order, so a new critical effect can still lose out to older cosmetic effects. Give combat telegraphs a small reserved player if they must survive saturation. Advance each player once per frame and reuse the age for every camera extraction. Make cosmetic overflow a handled result of `spawn` returning `undefined`.

**Check** — Fill ambient capacity before triggering a hazard. Its telegraph should appear and expire at the same time as the unsaturated run. Decide whether world effects freeze in pause and pass zero elapsed time when they should.

## Float an object on animated water

For an analytical ocean, keep one application-owned wave definition and clock for water displacement and CPU buoyancy. Sample the surface at the hull center, bow/stern and port/starboard. Estimate pitch and roll from the opposite height pairs. Smooth the resulting flotation target in fixed steps and interpolate the hull for the visual frame. The water material and wave evaluation are application shaders. Feed the boat's final world transform to its Terra placement. Emit spray from speed and crest crossings at hull sockets.

**Check** — Start with one travelling sine wave and a stationary hull. Verify crest direction and phase on both sides of the CPU/GPU boundary. Then anchor the boat, pause time and orbit the camera. Its waterline should stay attached.

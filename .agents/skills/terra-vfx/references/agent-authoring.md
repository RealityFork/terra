# Agent authoring

The authoring CLI and preview below run from a Terra source checkout with dependencies installed. In an application using the archive, use the compiled recipe data and the [native playback guide](native-playback.md).

## Write the brief

Translate the request into a visual brief the agent can execute in one pass. Specify the gameplay cue, camera scale, one distinct silhouette, dominant and secondary colors, motion direction, and the expected concurrency. Describe the beats in order. For a short burst, make the first beat establish where it happens, the next beat show its characteristic motion, and the tail settle while gameplay stays readable. For a charge-release cue, reserve the highest contrast for the release. When both beats depict the same source, keep their anchor, orientation, and pivot aligned. For a flash that belongs to the ground, choose a ground block for the cue itself. Let camera-facing layers represent separate airborne particles or light.

Use this prompt structure when turning a request into candidate briefs:

> Design a Terra effect for [confirmed event] at [anchor], seen from [camera scale]. The player must read [cue], even at low quality. Establish it with [silhouette and color], then change [motion or scale] and resolve into [tail]. Compose the effect from catalog blocks for [expected concurrency] within [layer and texture budgets]. Give each layer a visual job and choose which details disappear first.

Read the block catalog from the Terra repository root. The same command lists available [Terra templates](template-library.md) and grouped projectile stages.

```sh
node --import tsx .agents/skills/terra-vfx/scripts/author.mts catalog
```

Choose blocks by role. A cue survives both qualities. A body gives the action its silhouette or motion. An accent adds detail inside the silhouette or moving away from it. A tail can outlive the cue at lower intensity. Blocks come with coherent default size, duration, texture, and envelopes. Override only what the effect needs. Sort order inside the quality groups follows the brief, so put the most important layer first in each group.

### Assemble and compile

Use [the phase break brief](../assets/recipes/phase-break.brief.json) as the schema reference. The [fractal aura brief](../assets/recipes/fractal-aura.brief.json) shows how to combine custom ImageGen textures with existing blocks in a ground-and-volume effect. The authored inputs are:

- `version` is 1. Give the effect an `id` and a short `intent` the agent can compare to the render.
- `budget` sets expected `simultaneous` effects and maximum `layersPerFrame`. Use optional `textureBatches` when the caller has set a texture-bind budget. These numbers are application inputs.
- Each layer names a `block` and a start time `at` in seconds. Add an optional `id` for review. `with` overrides a layer's frames, duration, size, offset, velocity, scale, opacity, tint, count, orbit or mask. Times, units and camera orientation follow [native playback](native-playback.md).
- The default priority comes from the block role. Override with `cue`, `essential`, or `detail`. `lowCount` can keep fewer instances of a layer. Details drop out by default. A cue must retain at least one instance.
- Use existing texture IDs first. To use new ImageGen sprites, set `customTextures` to a map from new IDs to PNG paths relative to the brief (or absolute paths). A custom flipbook is an ordered list of PNG IDs in `with.frames`. Check original art and alpha using the [asset workflow](original-assets.md).

```sh
node --import tsx .agents/skills/terra-vfx/scripts/author.mts compile .agents/skills/terra-vfx/assets/recipes/phase-break.brief.json
```

Save the JSON output as the authoring artifact and feed `full.recipe` or `low.recipe` directly to `createTerraVfxPlayer`. Each report maps texture IDs to actual PNG files, including exact cell rectangles when the texture comes from an atlas. Cut those cells into separate textures at build or load time for the current player. Asset paths are resolved on the author's machine. The recipe itself contains semantic IDs.

### Phase the layers

Use a mask when the reveal should move over a surface of fixed size. Animate a radial front along a ground texture, follow it with an angular sweep through the runes, and time a vertical front to start with the release flash. Move the trailing edge after the leading edge so the light dies behind the sweep. For branching textures, widen the feather and add mask `irregularity` so branches reveal and fade at different times. At low quality retain the same timing and essential masks. Drop secondary highlights first.

### Review and tune

Build Terra once with `npm run build`, then launch a loopback WebGPU preview of the same brief.

```sh
node --import tsx .agents/skills/terra-vfx/scripts/preview.mts .agents/skills/terra-vfx/assets/recipes/phase-break.brief.json
```

Open the printed address to compare both qualities in a synchronized live WebGPU loop. Pause, replay, or slow the loop to inspect fast cues. Choose **Review frames** for onset, busiest, and tail. Add `?bg=light` for the bright background or `?zoom=2` to inspect fine details. Use the production camera for the final acceptance pass and close the preview process when done.

The compiler validates the recipes with Terra's own player, including curve shapes, timed layers, texture IDs and expected peak layer cost. It estimates a conservative texture batch bound across overlapping instances. It reports sampled layer and texture counts and suggests onset, busiest and tail times for capture. These are scheduling and draw-submission estimates. Measure fill rate and GPU time under the actual camera with the expected concurrency.

Compare a focused and a more stylized candidate by compiling two briefs with the same cue, camera, and budget. Adjust the silhouette, contrasts and timing before increasing count. Preview both quality variants against representative backgrounds. Keep decorative layers small on screen and move them to the tail or low-quality omission before reducing the primary cue. Keep screenshots and performance measurements distinct from the compiler estimate.

The compiler generates analytic additive one-shots for native playback. For alpha smoke, persistent ribbons, collision or mesh particles, use an app adapter that actually exposes the capability, and keep its layer outside this v1 recipe until there is a native path. Check the existing render capabilities in [engine support](engine-support.md).

# Light and surface recipes

## Change a material without rebuilding geometry

In a programmatic scene capture `sceneGeneration` from `getProgrammaticSceneState()`. Await `updateProgrammaticMaterials({ sceneGeneration, materials: [{ materialIndex, roughnessFactor: 0.65 }] })` before drawing the new appearance. A texture slot omitted from the patch retains its texture. Use `null` to clear a slot. Coalesce inspector slider edits to one latest pending update. After a scene swap, resolve the material index again.

**Check** — Patch roughness on one material shared by two meshes. Both should respond, an unrelated material should stay unchanged, and a patch holding the old scene generation should fail. Give independently editable surfaces separate material entries.

## Make wet stone look like stone

Use a dielectric base with metallic factor zero. Start with rough rock and add a lower-roughness wet band around the waterline. In a UV0 programmatic material pack roughness in green and metallic in blue of the linear metallic-roughness texture. Use a compatible tangent basis for normals. Reserve deep crevices for the occlusion map. Supply a light or environment with a visible shape for the material to reflect. Put large-scale relief in the silhouette where it must survive grazing angles.

**Check** — Under a moving side light, dry and wet patches should retain their underlying rock color, with a tighter highlight on the wet patches. Turn direct and environment lighting down independently and check for accidental emissive contribution.

## Fit a shadow to the playable area

For moving mixed-scene props enable `directionalShadow` at renderer creation. On `render`, supply the sun via the frame option `directionalShadow: { direction, radiance, coverage: { center, radius } }`. Include blockers and receiving ground in the coverage volume. A large decorative ground mesh can waste shadow texels when used to fit the entire scene. Keep the same sun out of the explicit fill-light list. For an imported shadowed spot use the [mode matrix](../../architecture/static-renderer-passes.md).

**Check** — Slide an opaque cube across a matte floor, then move the camera while the cube stays still. The shadow should stay attached. Widen the coverage until any missing caster is present, then compare edge resolution. Record the shadow diagnostics before changing resolution or bias.

## Separate environment fill from bounced light

For a static diffuse environment project a supported equirectangular Radiance HDR file with `projectTerraRgbeDiffuseEnvironment`. Pass its coefficients to `setDiffuseEnvironmentSH` once when the environment changes. Run costly decode/projection during loading or in a worker. For a colored wall bouncing light onto a neutral receiver, use an eligible Patch GI scene and `renderWithPatchGi` with the same direct source as the control. Check `patchGiStatus`. Static world surface bakes also expose direct, indirect and combined views when their visible cut has coverage.

**Check** — Lock exposure. Disable the environment with `await renderer.setDiffuseEnvironmentSH(null)` and capture direct-only and GI from the same camera. Change the bounce wall color. Inspect both a nearby receiver and one outside the illuminated area. Static diffuse environment coefficients alone cannot respond to that wall edit.

## Expose a bright emitter without bleaching the room

For `createTerraPbrMaterial`, each `emissiveFactor` component must be finite and in [0, 1]. A lamp can use `emissiveFactor: [1, 0.54, 0.09]` for its glass and a separate point light for the pool of light below it. On a bounded renderer include `{ kind: 'point', light: { position: [0, 2.5, 0], intensity: [9, 3.8, 0.56] } }` in `directLights`. Move the point while keeping the glass fixed to verify the two contributions independently.

For HDR highlights create a compatible renderer with `outputColor: 'hdr-reinhard'`. First tune the source and exposure with bloom off. Keep a lit gray surface, a deep shadow and the emitter in the same frame. Then evaluate `hdrBloom` with identical exposure and backing dimensions. Bloom spreads an existing image highlight. For light reaching a nearby object supply a direct source or supported GI. Coalesce repeated resize events and await `prepareHdrTarget()` before the next render.

**Check** — Halve exposure and verify gradients survive across the bright surface. Toggle bloom and inspect a receiver outside the halo. Resize twice, including portrait aspect, and verify a sharp image and stable target memory.

## Fill a valley with height fog

Use [terrain-fog.ts](../code/terrain-fog.ts) in the terrain draw pass. Supply absolute base and top elevations, with top greater than base, and the camera in the same relative coordinates as the frame matrix. Below the base the density is uniform. It tapers to zero at the top. Choose an extinction distance in terrain units. A fully submerged sightline one such distance long transmits roughly 37% of the terrain light. Apply the same fog evaluation to separately drawn actors so they blend into the terrain.

**Check** — Compare two ridges at similar distance on opposite sides of the layer top. Descend into the valley, look horizontally, then rebase the frame origin. The fog ceiling must stay at the same world elevation.

## Change the time of day

Compute one world-space sun direction from the application's time and world axes. Use its elevation to drive sun radiance, twilight sky and ambient fill together. Keep color grading and exposure fixed while validating shadows. On the world renderer pass the sun through `worldDirectionalShadow` after preparing the world shadow path. A baked Surface GI snapshot describes a specific light setup. When the light changes, choose a matching bake or show direct light while the replacement is prepared. Photogrammetry can already contain shadows in its imagery.

**Check** — Keep the camera fixed at morning, solar noon, evening and night. A known vertical post should cast in opposite horizontal directions at morning and evening. At night its solar contribution should be zero. Inspect a matte test post separately from photographed facades.

## Reflect a small exhibit in a framed mirror

For a fixed planar opening with a handful of objects, place mirrored instances of their existing mixed-scene assets behind the opening. For a mirror at world Z = p, premultiply each object's world transform by a transform that flips Z and translates by 2p. Keep the frame and surrounding opaque wall in real geometry to mask the outside. Update both placements in the same change batch. Restrict this trick to a layout where side views cannot expose the copies. A freely moving mirror needs a separate reflected view, clipping and application-owned surface composition.

**Check** — Mark the model's left hand and turn the actor. Compare the marker in the reflection and direct view, verify negative-determinant winding, and walk to the most oblique allowed camera angle.

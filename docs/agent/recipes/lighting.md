# Set materials, light a scene and diagnose shadows

For a material change, a shadow, GI, HDR or terrain fog, go directly to the [worked recipes](light-and-surface.md).

Start with one known direct light, one opaque matte receiver and one opaque caster. Use [first-frame.ts](../code/first-frame.ts) for a known fixture. Pass the shadow option to exercise the explicit directional shadow path. Check `firstResult.mode` for `'shadow'` or `'direct-fallback'` and inspect `reason` before changing the light or bias.

## Material and light choices

- Use `createTerraPbrMaterial` for procedural assets. Control shape with geometry and normals, then tune roughness, metallic response and color. Base color and emissive texture pixels are sRGB. Normal, occlusion and metallic-roughness texture pixels are linear. Provide UVs and tangents compatible with the chosen material path.
- For daylight, establish the directional shadow, then add environment illumination. The shadow direction points toward the light. Authored directional and spot nodes emit along local −Z. Keep those conventions distinct.
- For an interior, place emitters where the light should originate. Put the reference receiver inside and outside the light cone. For a shadowed spot, check the public mixed shadow mode and supported glTF light/material combination in the [mode matrix](../../architecture/static-renderer-passes.md).
- For polished material, use an environment with visible dark and bright regions. Choose specular IBL for environment reflection or a dedicated planar target for a mirror. Choose HDR transmission only when the scene and material meet its documented requirements.
- For indirect diffuse lighting, establish a direct-only frame first. Choose Patch GI for its eligible static subset, or baked Surface GI for supported static receivers. Use actual GI status and returned fallback. Compare direct-only and combined at the same exposure. Ambient/environment terms can hide bounce.

## Move a spotlight over static geometry

Load the GLB and select the active spot node once. Pass `{ spotNodeIndex, spotWorldMatrix }` to `renderWithMixedShadows` for each moving frame. Supply an affine, non-sheared column-major world matrix with the light aimed down local −Z. Terra snapshots the matrix for both direct illumination and shadow projection. Meshes stay fixed and the imported transform returns when the override is omitted. Check `mode` and `reason` on every frame. The gallery checkout has a working example in `examples/gallery/labs/shadow-sculpture.ts`.

## Troubleshooting

| Symptom | Test |
| --- | --- |
| Light appears through a cube | Confirm the renderer took the shadow pass. Keep the receiver lit, move the caster, and check that its shadow moves. Inspect caster eligibility, light position, shadow-map fit and producer/receiver coordinates before tuning bias. |
| A dark room is uniformly bright | Pin exposure and disable fill/environment temporarily. Compare lit receivers and known occluded areas. Restore only the terms that the scene calls for. |
| Rock looks like plastic | Start with dielectric factors and compare a roughness ramp under the same light. Check linear/sRGB interpretation, tangent space and the scale of roughness and normal texture detail. |
| HDR breaks after resize | Prepare the new HDR target before drawing its new size. Validate that tone mapping occurs once. |

**Verify** — Capture a fixed camera with direct light, shadowed direct light and the selected indirect mode. A caster-off control should change its receiver and preserve an outside control. Check the same scene with one imported material and a resize before composing additional passes.

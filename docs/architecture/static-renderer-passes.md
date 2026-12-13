# Static renderer passes

Use this matrix when selecting a path on `createTerraStaticGlbRenderer`. Check the returned fallback reason before relying on an optional path.

| Path | Geometry and lighting | Constraints |
| --- | --- | --- |
| `render` | Indexed geometry, OPAQUE, MASK and BLEND materials, direct lighting and optional diffuse SH. Enable supported material extensions at renderer creation. | BLEND uses primitive-center depth sorting. Intersecting surfaces can sort incorrectly. |
| `renderWithDirectionalShadow` | One depth map. Static glTF uses prepared opaque casters and an alpha test for MASK. Mutable instances use original indices and model buffers. BLEND can receive shadows when a caster exists. | Animation, morph with skinning, active world-matrix overrides, quantized scenes and some material extensions can return `direct-fallback`. Use mixed shadows for supported glass. |
| `renderWithMixedShadows` | A directional source and an imported `KHR_lights_punctual` spot. The color pass reads both shadow maps. Supported glass samples a copy of opaque HDR color. | Enable `spotShadow`, `directionalShadow`, punctual light import and bounded lighting. Check eligibility of both spot and material. |
| GPU LOD and `renderWithGpuLodAndDirectionalShadow` | The GPU selects color levels. Compaction can merge compatible instances. Shadows use original geometry, so silhouettes can differ. | Hi-Z culling is disabled. `gpuLodSelectedDepth` is incompatible with combined shadows and does not enable culling. `shadow-fallback` can use original geometry for both passes. |
| HDR and transmission | Render into linear RGBA16F before optional bloom and tone mapping. Screen-space transmission copies opaque color and preserves depth. | Call `prepareHdrTarget()` again after resize. Transmission requires static HDR rendering and compatible UV0 materials. |
| Patch GI | `renderWithPatchGi` consumes patch transport. `renderWithGpuLodAndPatchGi` accepts optional `directionalShadow` with original casters and supports regular and compact indirect commands. | Static OPAQUE subset. LOD fallback retains GI and available shadows on original geometry. Selected depth is incompatible. |
| Baked Surface GI | Local scenes receive coefficients in `setSceneFromGltf`. `bakeWorldSurfaceGi` captures resident tiles for the chosen sun. `renderWorldWithGpuLod` reads per-level SH streams and uses original shadow casters. | Simplified levels average signed coefficients over collapsed vertex groups. Missing streams or insufficient budget fall back to original geometry with GI. With an active snapshot, `indirect` requires full coverage of the visible set. |

## Frame ownership

- `static-glb-renderer.ts` coordinates the API. `static-renderer-scene-preparation.ts` builds candidates from glTF or programmatic data. The scene owner checks generation and budget before publishing a replacement and retiring old resources.
- `static-renderer-color-frame.ts` handles regular and streamed frames. `static-renderer-lod-frame.ts` coordinates local LOD, Patch GI, shadows and fallbacks. Both share camera and light preparation.
- Each GPU resource owner waits for all referencing submissions or device loss. A transient queue query failure triggers a retry. Repeated failure keeps resources alive until a later confirmation or device loss. Late preparation results cannot become active.
- The active scene owns geometry, materials and model buffers. The mutable pool uploads only changed slots. Passes sharing transforms and origin in one submission can reuse per-draw model and winding preparation. The next frame reads current state again. Preserve BLEND order and per-pass geometry.
- Directional shadow resources own the depth map and light uniform. The scene owns any static caster stream. Pool bounds are cached and invalidated by instance insertion, removal, transform changes and node-pose publication. Light direction changes refit the projection to the cached bounds.
- Streamed tiles retain local bounds at load. Fitting includes visible and independent caster sets. Color and shadows subtract the same `worldOrigin`. Encode the shadow map before sampling it.
- GPU LOD owners hold levels, selection outputs and indirect commands. Run selection and command generation before color. GI owners publish completed buffers separately. Color reads a compatible snapshot.
- The renderer owns canvas depth, the HDR target, transmission copy and bloom scratch textures. A supplied `TerraRenderTarget` owns its own depth. Color and screen passes read resources in encoder order.

## Validate a change

`cpuTimingStatus.sample.phases.shadowFit` reports CPU fitting time in milliseconds for regular and streamed directional shadows. Caster encoding is counted in `shadow`. Pair separate GPU `timestamp-query` measurements by `frameId`.

Move one instance, then repeat the frame with the same pose. Check refitting after removal and source-node changes. Compare overlapping and independent caster sets. Verify model upload counts and image stability when tile and world origin are translated by the same large offset.

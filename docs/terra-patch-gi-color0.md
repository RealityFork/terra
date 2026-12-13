# Patch GI COLOR_0 planner

prepareViewerPatchGiSceneWithColor0 is a standalone planner. It prepares selected-scene patch data using the existing bounded one-bounce GI adapter, without changing the public static renderer.

## Supported subset

- Selected static OPAQUE triangle geometry.
- COLOR_0 as FLOAT VEC3/VEC4, normalized UNSIGNED_BYTE VEC3/VEC4, or normalized UNSIGNED_SHORT VEC3/VEC4.
- Finite linear vertex color values in [0, 1].
- A per-triangle color equal to the arithmetic mean of the three vertex colors. For linearly interpolated color over a triangle, this is its area mean. The RGB mean is multiplied once into the material's linear baseColorFactor before the existing GI adapter builds patches and direct/emissive outgoing radiance.
- The generated preparedScene splits colored primitives into bounded triangle primitives with COLOR_0 baked into per-triangle material factors. Its traversal follows selected instance, source primitive, then triangle order.

For OPAQUE, alpha does not change diffuse reflectance. VEC4 alpha is validated and folded into the cloned base-color alpha, but the one-bounce diffuse solver does not use alpha as opacity. MASK and BLEND primitive instances remain omitted under the existing adapter policy; MASK coverage can therefore leave holes in blocker visibility.

## Limits and unsupported data

The planner bounds source primitives and selected instances using the existing adapter limits. It emits at most the caller's maxPatches and maxBlockerTriangles (both bounded by 128 and 256 respectively); the default effective selected triangle cap is 128. It rejects the whole plan before creating per-triangle copies if selected OPAQUE triangles exceed the cap.

Textures and UV sampling are not implemented. Any textured OPAQUE material remains unsupported and fails closed. Double-sided OPAQUE materials also fail closed. The planner does not add specular transport, and it is not integrated into the public renderer. This CPU-only fixture checks GLB parsing and patch-factor arithmetic; it is not a GPU or visual-quality result.

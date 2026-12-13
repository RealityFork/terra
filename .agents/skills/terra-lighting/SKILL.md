---
name: terra-lighting
description: Set up Terra PBR materials, environment light, spotlights, shadows, HDR exposure, reflections, or global illumination. Diagnose unwanted light and missing occlusion.
---

# Terra Lighting

Follow [materials and lighting](../../../docs/agent/recipes/lighting.md). Establish a fixed-exposure direct baseline with a known opaque caster and receiver. Check the actual shadow or GI branch before tuning light intensity or bias. Isolate environment, specular reflection and diffuse bounce with controls.

Use the [mode matrix](../../../docs/architecture/static-renderer-passes.md) when combining shadows, texture layouts, GI, LOD, and transmission. Keep color textures in sRGB and data maps linear. Confirm that resize prepares HDR targets when the chosen mode requires it.

# Surface radiance cache proposal

**Design only.** This is a proposed interface between world-ray queries and a future lighting producer. Standalone triangle tests and CPU BLAS/TLAS construction do not establish end-to-end GI support. Before implementing, verify current traversal, reconstruction and visibility capabilities.

## Surface identity

- Carry `sceneGeneration`, `instanceId`, `geometryId`, `primitiveId`, original local `triangleId` and barycentric coordinates with each hit. Resolve reordered triangles through `triangleOrder`. Keep the instance transform, primitive and material binding from the same snapshot.
- Freeze or isolate the builder outputs. Detached typed arrays still permit mutation. Use the same ID space and revision scheme throughout the builder and renderer. The original CPU prototype targeted 32,768 triangles, 65,536 vertices, 2,048 instances, 4,096 geometries and a 128 MiB logical budget. Check limits before admission.
- Store coverage within a triangle. One centroid cannot represent shadow boundaries, textures or large surfaces. Registration and updates must work off screen. Track uncovered regions explicitly.
- Return `ready` with linear outgoing diffuse radiance and coverage metadata, or `unavailable` with the reason. Distinguish a missing page, unsupported material, stale snapshot and exhausted budget. A miss carries no radiance value. The consumer must choose a fallback explicitly.

## Producer and consumer

CPU code owns snapshot identity, revisions, admission, scheduling and budget accounting. Start with static OPAQUE geometry. Reject MASK and count excluded BLEND geometry separately. A job references immutable scene, material, light and pose revisions plus a bounded list of pages. Each page identifies the original triangle instance, barycentric cell, surface side and coverage.

Reconstruct world position, geometric and shading normals, UVs and material values on the GPU. Account for the original vertex layout, texture sampling, color space and coordinate transforms. Specify units, surface side and BRDF conventions so diffuse albedo is applied once. Compute linear HDR outgoing diffuse radiance from visible direct light and emissive terms. Keep ambient probes and previous GI out of the direct-light input.

For each supported light, compute direction and attenuation, then trace a bounded visibility ray in the same world snapshot. Use a finite scene distance for directional lights and the light distance for local sources. Specify self-intersection bias, double-sided rules, mirrored transforms and unsupported occluders. Missing required visibility invalidates the result. A directional shadow pass alone cannot establish visibility across all surfaces.

The consumer accepts only matching revisions and supported coverage. Define its BRDF and sampling weights separately. The initial result contains summed diffuse radiance. Directional transport, specular reflection, temporal reuse and multiple bounces require separate designs.

## GPU integration constraints

- The raster layout uses interleaved 64-byte vertices and 32-bit indices. Check buffer usage before storage access. Either opt into storage usage while preserving the raster ABI or allocate bounded GPU copies. Validate alignment, binding counts, `maxStorageBufferBindingSize`, segmented ranges, transient copies and persistent memory. Preserve original triangle identity across segments.
- A sampler and five material texture slots alone cannot support arbitrary material indexing. Specify the geometry, material lookup and texture reconstruction interface before adding a standalone producer. Position and index buffers alone lack normals, UVs and material textures.
- Avoid runtime CPU readback for lighting. Account for CPU metadata, staging, padding, active pages, candidates and all retired resources still in flight. Define explicit page formats, caps and a registration cost. The entire scene may exceed the budget.

## Invalidation and retirement

Invalidate snapshots on scene replacement and topology changes. Invalidate affected geometry, materials and lighting on surface changes. Until dependencies can be tracked more precisely, invalidate lighting globally on any light or potential occluder movement. Never mix revisions.

Bound work per update and ensure progress for admitted pages. Report coverage, stale pages and unavailable results. Publish the candidate atlas and page table only after successful computation, revision checks and GPU ordering. Cancelled jobs, lost devices, submission failures, failed fences and traversal overflow cannot publish ready entries. A rejected fence alone cannot justify releasing in-flight resources.

## Acceptance checks

Test emissive textures, self-shadowing, occluder and light movement, off-screen surfaces, mirroring, page seams, stale jobs, budget limits and device loss. Validate multiple dynamic scenes. Resolve parameterization, resolution, filtering, scheduling and coverage before making quality or speed claims.

## Design references

[Epic’s Lumen technical details](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-technical-details-in-unreal-engine) discuss cards, coverage gaps and incremental lighting updates. [Lumen World Cache](https://dev.epicgames.com/documentation/en-us/unreal-engine/lumen-world-cache-in-unreal-engine) describes world-space cells. The choice of representation for Terra remains open.

# Terra source map

Rendering, scheduling and integrations have separate entry points. Use the renderer on its own for a scene and frame data. Add the runtime for modules, fixed steps and scoped tasks. Add ECS when the application needs it.

| Source | Responsibility |
| --- | --- |
| [`render.ts`](render.ts) | Public renderer, camera, materials and sprites. |
| [`renderer/static/static-glb-renderer.ts`](renderer/static/static-glb-renderer.ts) | Canvas and device ownership, scene and tile management. See the [change guide](#changing-the-static-renderer). |
| [`gltf/`](gltf/), [`geometry/`](geometry/) and [`scene/`](scene/) | glTF import, deformations, geometry, LOD, scene graphs, cameras and procedural objects. |
| [`gpu/`](gpu/), [`materials/`](materials/) and [`lighting/`](lighting/) | WebGPU, textures, materials, lights, shadows and environment maps. |
| [`postprocess/`](postprocess/), [`particles/`](particles/) and [`viewer/`](viewer/) | Post-processing, particles and reusable viewer components. |
| [`renderer/static/static-renderer-scene-preparation.ts`](renderer/static/static-renderer-scene-preparation.ts) and [`renderer/static/static-renderer-scene-owner.ts`](renderer/static/static-renderer-scene-owner.ts) | glTF and procedural scene candidates, admission budgets, replacement and retirement. |
| [`renderer/static/static-renderer-color-frame.ts`](renderer/static/static-renderer-color-frame.ts) and [`renderer/static/static-renderer-lod-frame.ts`](renderer/static/static-renderer-lod-frame.ts) | Regular and streamed frame encoding, local GPU LOD, GI and shadows. |
| [`renderer/static/static-renderer-gpu-lifetime.ts`](renderer/static/static-renderer-gpu-lifetime.ts) | GPU submission completion and device loss for retiring buffers and textures. |
| [`gi/`](gi/) | Baked Surface GI and the patch, world, screen, surfel and temporal implementations. |
| [`world/terrain/terrain-clipmap.ts`](world/terrain/terrain-clipmap.ts), [`world/terrain/terrain-draw.ts`](world/terrain/terrain-draw.ts) and [`modules/terrain.ts`](modules/terrain.ts) | Camera-relative terrain grids, drawing, heightmap streaming and collision. |
| [`world/world-streaming-hierarchy.ts`](world/world-streaming-hierarchy.ts), [`world/world-residency.ts`](world/world-residency.ts), [`world/world-pack.ts`](world/world-pack.ts) | HLOD selection, residency and world block loading per consumer. |
| [`runtime/`](runtime/) | Scheduling, clocks, scopes and background tasks. Supports manual stepping without a GPU. |
| [`ecs/ecs-world.ts`](ecs/ecs-world.ts) and [`modules/`](modules/) | ECS and adapters connecting the runtime, renderer, input and world. |
| [`index.ts`](index.ts) | Root package exports and integrations. |

See [test support](../../tests/support/terra/) for reference calculations, diagnostic passes and the test GLB loader.

## Changing the static renderer

Keep applications on package exports. Inside Terra, follow a change from input validation through resource retirement.

| Task | Start here | Verify |
| --- | --- | --- |
| Add an option | [Type](renderer/static/static-glb-renderer.ts) and [validation](renderer/static/static-renderer-options.ts). Preflight checks compatibility and budgets before acquiring the canvas. Resolution applies device limits. | [Options tests](../../tests/terra-static-renderer-options.test.ts) exercise early rejection and fallback when buffers are scarce. |
| Add a pipeline | [Setup](renderer/static/static-renderer-setup.ts) owns startup resources. Keep [layouts](renderer/static/static-renderer-layouts.ts) consistent with the [material packer](renderer/static/static-renderer-material-rows.ts). | [Lifecycle tests](../../tests/terra-static-glb-renderer-lifecycle-review.test.ts) cover canvas and HDR rollback. Release every buffer once and leave application-owned devices intact. |
| Change GLB import | The [scene loader](gltf/gltf-static-scene.ts) passes a parsed container to the [mesh decoder](gltf/gltf-static-mesh.ts). Repeated imports need independent arrays. | [Import tests](../../tests/terra-gltf-static-scene.test.ts) check one JSON parse per call across four loaders. |
| Estimate memory | [Scene inspection](renderer/static/static-renderer-scene-budget.ts) counts geometry and draws during index validation. `estimateInspectedSceneBytes` adds selected material costs. | [Budget tests](../../tests/terra-static-glb-renderer.test.ts) distinguish shared geometry, instances and expansion of triangles without normals. Scene selection narrows UV checks. Import cost includes unselected meshes. |
| Load local glTF | [Local inputs](renderer/static/static-renderer-local-gltf.ts) capture paths and Blob references before queueing. Read after admission. The [scene owner](renderer/static/static-renderer-scene-owner.ts) takes the World GI reservation when enabled. | [Load tests](../../tests/terra-static-renderer-local-gltf.test.ts) cover rejection before Blob reads, device loss and reservations held through completion. |

See the [pass matrix](../../docs/architecture/static-renderer-passes.md), [runtime contract](../../docs/terra-runtime.md) and [package build instructions](../../packages/terra-experimental/README.md).

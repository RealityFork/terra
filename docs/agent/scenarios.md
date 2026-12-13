# From a request to a working scene

Start with the closest row. Follow its first link for the implementation, then check the last column. When [extending an existing app](#extend-an-existing-application), check ownership before copying a standalone entry. For a change across systems, use the [project skill](../../.agents/skills/terra-project/SKILL.md).

| User intent | Start with | What to verify |
| --- | --- | --- |
| Port a Three.js or React Three Fiber scene | [Migration skill](../../.agents/skills/terra-migration/SKILL.md) → [Three.js route](recipes/migrate-three.md). Preserve camera, hierarchy and instance IDs. | Compare fixed camera landmarks, a selection and a remount. Check the original LOD and exposure. |
| Migrate PixiJS or @pixi/3d | [Migration skill](../../.agents/skills/terra-migration/SKILL.md) → [Pixi route](recipes/migrate-pixi.md). Separate the 2D stage from View3D. | Check one update per frame, HUD input isolation and picking in a resized view. |
| Show a model, orbit it and select a part | [Model inspector](code/inspect-model.ts) → [viewer setup](plans/viewer.md#orbit-and-select-parts). Reuse the host's render loop and preserve the last drawn projection. | Resize to portrait, tap the same part, then tap empty space. A failed replacement leaves a usable view or an explicit retry. |
| Load an artist's glTF that has missing textures | [External files](recipes/assets-and-motion.md#load-a-gltf-with-external-buffers-and-images). Resolve buffers and images against the asset URL. | Test a nested URL and a missing image. Identify the specific failed resource. |
| Move a nested GLB as one object or attach a prop | [Placement or part](recipes/assets-and-motion.md#move-a-nested-model) → [authored socket](recipes/assets-and-motion.md#attach-a-prop-at-an-authored-socket). | Rotate a non-origin parent. Check child offsets and a second independent placement. |
| Build a rotating belt of thousands of rocks | [Rigid groups](#animate-repeated-geometry). Share each rock variant. Animate the parent for common motion. | Compare near and far silhouettes. Check actual batches, membership and teardown. |
| Sync camera and flashes to a song | [Music clock](recipes/views-and-interaction.md#fly-a-camera-to-a-soundtrack) → [effect budgets](recipes/effect-patterns.md#keep-critical-cues-visible-at-capacity). Let playback time drive cues. | Pause, seek across a cue, resume. No duplicate burst or camera drift. |
| Walk, jump and collect objects | [Pickup game](code/pickup-game.ts) + [rigid group](code/rigid-group.ts) → [game setup](plans/small-game.md#play-a-round). Step the capsule and check pickups together. | Hold D at two display rates. Check one event per orb, a fall, restart and removal of old listeners. |
| Play a hit effect once when an enemy falls | [Confirmed hit](code/confirmed-hit.ts) → [fragments](recipes/effect-patterns.md#turn-a-knockout-into-fragments). Give simulation ownership of defeat. | Deliver a duplicate event. Score changes once even when the particle budget is full. |
| Animate a stadium or a crowd | [Crowd plan](plans/crowd-game.md) → [crowd draw](code/crowd-draw.ts). Share pose samples, reserve individual evaluation for close actors. | Inspect foot contact during a speed change and confirm the pose budget at maximum density. |
| Make a wet scene readable at dusk | [Wet stone](recipes/light-and-surface.md#make-wet-stone-look-like-stone) → [environment fill](recipes/light-and-surface.md#separate-environment-fill-from-bounced-light). Lock the camera before adjusting lighting. | Compare dry and wet patches at grazing angles. Check detail in bright and shaded regions. |
| Fly over a world without loading gaps | [Streamed world](plans/streamed-world.md) → [flight prefetch](recipes/world-and-frame-time.md#prefetch-a-camera-flight-without-starving-the-present). Keep a covering level resident. | Reverse direction while a tile request is delayed. Check coverage and eviction after leaving. |
| Support a machine without WebGPU | [Backend choice](#choose-a-browser-backend). Define a minimum scene for each allowed backend. | Exercise WebGPU, WebGL 2 only, and neither available. Label the actual result. |
| Make a lighthouse change from day to night | [Emitter and point light](recipes/light-and-surface.md#expose-a-bright-emitter-without-bleaching-the-room) → [daylight](recipes/light-and-surface.md#change-the-time-of-day). Separate the lamp material and direct light. | Freeze animation and change the time of day. Check the receiver independently of the glowing glass. |
| Visualize a local music file | [Local audio](code/local-audio.ts) → [music clock](recipes/views-and-interaction.md#fly-a-camera-to-a-soundtrack). Use the file picker gesture for playback. Map frequency bins to existing nodes. | Replace a playing track, open a modal and close the scene. Check that the old track is silent and its context closed. |
| Show live FPS and frame time | [Frame monitor](code/frame-monitor.ts) → [capture definitions](recipes/performance.md#capture-fps-and-cpu-work). Wrap the existing scheduler. | Exclude hidden time and distinguish CPU work from the full frame interval. |
| Recover a blank viewer | [Empty viewport](troubleshooting.md#the-viewport-is-empty). Start with a new canvas and the procedural first frame. | Check the actual image, dimensions after resize and repeated mounting. |
| The game stutters even with a good average FPS | [Stutter diagnosis](recipes/performance.md#diagnose-stutter). Compare frame gaps and fixed ticks before reducing detail. | Replay the same input at two refresh rates. Identify the longest gap, any discarded simulation time and whether camera and player use the same pose. |
| Fix a slow scene | [Capture](recipes/performance.md#capture-fps-and-cpu-work) → [repeatable frame](recipes/performance.md#measure-a-repeatable-frame). Keep camera, detail, visible count, resolution and warmup identical. | Record frame intervals and CPU work separately. Include GPU spans only when supported. Compare images and report fallback. |

## Extend an existing application

- **Host owns the loop.** Run drawing in the existing callback. If adding a Terra runtime, leave the App stopped and call `app.step(deltaSeconds)` once per display frame. Convert animation timestamps from milliseconds and reset the previous timestamp on resume. A zero step still runs collect, frame, extract, render and retire.
- **Terra owns the loop.** Install a module under a child scope. Keep its systems synchronous. For changes requested inside a system, use `app.command` for world edits or `app.defer` to change modules. See [runtime ownership](../terra-runtime.md#composition-and-ownership).
- **Existing renderer.** `setScene` and `setProgrammaticScene` replace a standalone scene. A mixed renderer adds assets through `loadSceneAsset` and `applySceneInstanceChanges`. Check creation options before choosing a sample. On unmount release only the feature's own listeners, handles and assets.

## Animate repeated geometry

1. Count placements × primitive draws per asset and sum across groups. Set both `maxDrawCount` and `mixedScene.drawCapacity` accordingly. For example, 5,000 placements of two primitive draws need 10,000 slots even when they batch into two calls. Check the [instancing constraints](recipes/assets-and-motion.md#place-a-forest-or-street-of-repeated-props).
2. For procedural geometry, call [attachRigidGroup](code/rigid-group.ts) once per shared mesh and material. For a GLB with matrix placements use [placeStaticProps](code/place-props.ts). For poses already on the GPU, consider the [GPU pose stream](recipes/assets-and-motion.md#feed-rigid-instance-poses-from-a-gpu-simulation).
3. For a rigid hierarchy, parent the nodes before attaching. Change local transforms with `setLocalTRS` before rendering. Keep unchanged channels stable. Terra can upload rotations separately and merge sparse edits. Eligible groups can use GPU composition or split work between CPU and GPU. Leave that decision to the renderer.
4. For detailed geometry test instancing, GPU frustum culling and `mixedScene.gpuLod` together. Use `renderer.render(frame)` for this path. Top-level `gpuLod: true` and `renderWithGpuLod` belong to standalone scenes. Inspect `lastFrameDiagnostics.instancedBatchCount` and `mixedFrustumCulling`. Neither proves that a reduced mesh was selected. A null submitted triangle count means unknown. Check the [mode matrix](../architecture/static-renderer-passes.md) before adding shadows.
5. Stop updates, await group disposal, then dispose the renderer if owned here. Remount with the same IDs to catch retained handles.

## Choose a browser backend

For the WebGPU renderer, use [first-frame.ts](code/first-frame.ts) directly. Catch initialization errors and keep a preview, message or retry available. A browser exposing `navigator.gpu` can still refuse an adapter.

For a custom dual-backend application, [browser graphics](index.md#public-entry-points) acquires the actual canvas context. Branch on its returned `backend`. Supply a separate WebGL 2 mesh path with its own supported features and teardown. A canvas already bound to one context type needs replacement before switching types. Verify fit, material groups and disposal on each backend.

## When the request has no exact match

Separate the required result from optional features. Use [API lookup](index.md#find-a-public-api) to locate the closest exported types in the installed version, then check the [task map](index.md#task-map) and mode compatibility. Try a minimal reproduction with one asset. If a necessary operation is missing, identify the unavailable combination, show the smallest working alternative and describe the observable difference. Keep application imports on the public surface.

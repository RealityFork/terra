# Render a scene and control the camera

For a click, split screen, minimap, flare or terrain pin, go directly to the [worked recipes](views-and-interaction.md).

## First frame

Use [first-frame.ts](../code/first-frame.ts) in a browser app. It draws a lit cube and floor from primitives or loads a self-contained GLB when given a URL. Supply a visible canvas with two explicit CSS dimensions and call the returned `dispose` function on unmount. Call once with no asset URL to separate GPU setup from loading and import errors.

For a first host, put `first-frame.ts` beside your browser entry in the application and load the entry from a `<script type="module">` in a TypeScript dev server. Give the page a `<canvas>` with an explicit CSS width and height.

```ts
import { startFirstFrame } from './first-frame.js';

const canvas = document.querySelector('canvas');
if (!canvas) throw new Error('Missing canvas');
const scene = await startFirstFrame(canvas, { onError: console.error });
window.addEventListener('pagehide', () => void scene.dispose(), { once: true });
```

Wire pointer and wheel input to `scene.orbit(deltaRadians)` and `scene.zoom(scale)` as appropriate for the app.

Start with an orbit frame when the asset has known bounds. Feed the current backing aspect into `terraOrbitPerspectiveFrame`. Fit to a valid bounding sphere and keep near/far planes tight enough for the scene. With a custom projection, use column-major matrices and WebGPU depth in [0, 1]. Update the camera as the canvas changes size.

## Camera and interaction choices

| Need | Public solution |
| --- | --- |
| Perspective orbit or pan | `TerraOrbitCamera`, `terraFitCameraBounds`, `terraOrbitPerspectiveFrame`, `terraPanCameraTarget`. |
| Orthographic comparison | Supply an orthographic projection and compose it with the view. Set the vertical world span deliberately and derive horizontal span from aspect. |
| Minimap, mirror or portrait | Own a `renderer.createRenderTarget` target. Draw the secondary camera into it, then sample it in the main frame on the same device. Rebuild and retire targets on a size change. |
| Select an opaque object | Use the renderer's picking methods or `createCursorWorldRay` plus a triangle BVH. Supply the inverse of the projection/view used to render and consistent pointer and viewport units. |
| Select through a masked sprite or mesh | Check bounds and alpha-picking eligibility separately. CPU alpha-aware picking supports a bounded static subset. |

If a reflected view is used as a planar mirror, first validate the reflection plane, reflected camera and clipping against a known marker. Avoid sampling from the target the current pass is writing. See the [mode matrix](../../architecture/static-renderer-passes.md) for specialized paths and target limits.

**Verify** — Show the model at two aspect ratios. Pick a known vertex or object at the center and near each edge. Move an occluder between the camera and the target. Keep exactly one frame owner and make teardown cancel outstanding UI work and release owned targets.

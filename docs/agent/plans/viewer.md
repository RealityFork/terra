# Build a standalone 3D viewer

**Outcome** — A browser app displaying one GLB, with a movable camera and a clean teardown. Start here for product previews and asset viewers.

1. Install Terra using the [agent map](../index.md). Set an explicit CSS size on the canvas and supply an accessible error/status element for loading and GPU initialization.
2. For a minimal viewer, use the [first-frame recipe](../recipes/rendering.md). It starts its own loop. For part selection or an existing frame loop, use the [model inspector](#orbit-and-select-parts) instead.
3. Load a GLB through the same renderer. Frame it from known bounds or a known authoring scale. Add orbit, zoom and reset. Match projection to the requested view. Use the [asset recipe](../recipes/animation.md) if the GLB moves.
4. Add a known key light and environment as needed. Use [lighting](../recipes/lighting.md) for PBR, reflections or shadow eligibility. Drive one frame loop. On exit, cancel it and dispose the renderer.

A product viewer can use [external glTF loading](../recipes/assets-and-motion.md#load-a-gltf-with-external-buffers-and-images), then [tap selection](../recipes/views-and-interaction.md#select-an-object-on-tap) and [material editing](../recipes/light-and-surface.md#change-a-material-without-rebuilding-geometry) for programmatic exhibits.

**Done when** — The initial frame displays geometry. At two canvas sizes a drag and zoom keep it in view. Missing assets surface a useful loading error. Mount, unmount and mount again without duplicated input handlers or render loops.

## Orbit and select parts

Copy [inspect-model.ts](../code/inspect-model.ts) beside the app entry. Use a static, opaque scene. Give the canvas explicit CSS dimensions, zero padding and border, and `touch-action: none` for direct touch drags. For a file input, pass its self-contained GLB as `file`.

```ts
import { openModel } from './inspect-model.js';

const view = await openModel(canvas, file,
  hit => { label.textContent = hit ? 'Node ' + hit.nodeIndex : 'No selection'; },
  error => { label.textContent = String(error); });
```

Call `view.draw()` from the host loop. If the app already owns a populated renderer, call `attachModelInspector` directly and retain ownership of that renderer. Drag to orbit, wheel to zoom, tap to pick and invoke `reset()` to restore the fit. Stop drawing before awaiting `view.dispose()`. Remount the inspector after replacing the model. A node index identifies a part within one static scene. The geometric picker can reject an unsupported scene, including a single non-OPAQUE material in a draw. Keep this failure distinct from an empty tap. See [tap dispatch](../recipes/views-and-interaction.md#select-an-object-on-tap) for bubbling through a node hierarchy.

# Port PixiJS or @pixi/3d to Terra

Begin with the [migration skill](../../../.agents/skills/terra-migration/SKILL.md). Inspect the resolved packages and imports. Identify stage order, renderer, canvas, ticker subscriptions, asset ownership and the coordinate space used by hit tests.

## Decide which layers move

| Source | Migration boundary |
| --- | --- |
| `pixi.js` sprites, containers, Graphics, text or Spine | Inventory anchors, pivots, masks, blend modes, atlas trim, layout and accessibility. For a requested 3D addition, keep the 2D layer. For a full replacement, map each required UI and animation capability to a verified Terra feature or an approved alternative. Report retained dependencies explicitly. |
| `@pixi/3d` View3D inside a Pixi stage | Move the world rooted at `view.root`, its camera, models, lights, animation and effects. Preserve the Pixi stage's placement of the view and the surrounding UI. |
| Older `pixi3d` or custom rendering plugin | Read that version's declarations and loaders. Locate the real scene root and transform storage. Use the common data mapping below only after checking conventions. |

For a background world and foreground HUD, a separate Terra canvas beneath a transparent Pixi canvas can preserve UI work. Match bounds, device pixel ratio, resize and visibility. Two stacked canvases cannot reproduce arbitrary interleaving, stage masks, group filters, shared depth or blend operations across both layers. If the scene needs those, prototype the actual compositing path first. Keep the affected source layer available until it passes. Never assume a shared GPU device or transferable renderer-owned textures.

## Move a View3D

1. **Time.** Trace `app.ticker`, the shared ticker, animation callbacks and manual render calls. Keep one simulation update per logical frame. For a PixiJS v8 ticker callback receiving a Ticker, feed `ticker.deltaMS / 1000` to a seconds-based step when preserving scaled time. `deltaTime` is frame-relative. Preserve original clamping, playback speed, pause and ordering. Remove callbacks by the same function and context on teardown.
2. **Content.** Resolve asset aliases, bundles and loaders back to model URLs or bytes. Reuse the source GLB or [glTF and buffers](assets-and-motion.md#load-a-gltf-with-external-buffers-and-images). Preserve animations and material assignments. Route generated Mesh3D geometry through a [programmatic scene](../code/first-frame.ts). Keep the source cache alive for other consumers.
3. **Transforms.** With matching coordinate bases and parent chains, call [copyPixi3dLocal](../code/migrate-transforms.ts) for a current `@pixi/3d` Container3D with the documented 4×4 transform API. This includes origin and nonuniform scale. A 2D Pixi Container has a different matrix. Preserve its placement at the viewport boundary. When flattening, resolve the upstream world transform and apply it once.
4. **Camera.** Match the active view's bounds, camera world position, vertical field or orthographic extent, viewport crop and near/far range. Capture the effective view-projection after Pixi updates the view. Verify clip depth before using `copyForwardClip`. Compare projection of the corners and the center after a resize. Recreate orbit controls only when the old view stops owning them.
5. **Appearance.** Match base color, texture sampling, alpha, sky/ground contributions, shadow receiver, exposure and post-processing separately. Record unsupported toon, Phong, custom shader or group-filter behavior. A PBR approximation needs a visual comparison. Map repeated compatible meshes to [shared nodes](../code/rigid-group.ts) or [GLB placements](../code/place-props.ts). Measure batching after preserving geometry, materials, transforms and visible counts.
6. **Interaction.** Let the HUD consume its own events. Forward only uncaptured world gestures. For a full DOM canvas use client coordinates and its CSS rectangle. For a transformed sub-view, invert the stage transform once, account for the local origin, clipping and letterbox, then use coordinates and viewport dimensions in the same space. Use the [last rendered matrix](../code/inspect-model.ts) when casting a ray. Preserve stable object IDs and drag thresholds. Check transparency and skinned picking limitations before replacing Pixi events.

## Verify the handoff

Replay an animation at a known playhead. Tap a HUD control above a selectable mesh, then tap the exposed mesh and an empty corner. Only the intended handler should run. Repeat with a translated or scaled view and two pixel ratios. Pause, resume, hide and remount. Confirm one tick per frame, no stale callbacks and no shared texture destroyed by unloading the 3D layer. When WebGPU is unavailable, exercise the agreed fallback and identify what still uses Pixi.

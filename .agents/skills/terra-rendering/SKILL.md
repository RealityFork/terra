---
name: terra-rendering
description: Build and debug Terra WebGPU scenes, cameras, render targets, model viewers, and object picking.
---

# Terra Rendering

Use the standalone render entry for a viewer and establish a working frame before importing assets. Follow [rendering](../../../docs/agent/recipes/rendering.md) for canvas sizing, clip conventions, and public render paths. For an opaque GLB that needs orbit, zoom and tap selection, use the [model inspector](../../../docs/agent/plans/viewer.md#orbit-and-select-parts) with the app's existing frame loop.

Keep one frame owner. Validate the actual camera at two aspect ratios. Match the picking projection, pointer coordinates, and viewport to the drawn frame. For a secondary view, own a render target on the same device and draw it before using it as a texture.

# Morph targets in the GLB viewer: integration plan

This is the proposed wiring for the existing experimental GPU morph instance helper. It does not change the viewer. The separate planner at `src/terra/gltf/animation/gltf-morph-viewer-plan.ts` validates node/mesh/primitive mapping, matching counts, skin exclusion, and aggregate deformer-buffer limits before GPU resource creation.

## Data path and instance identity

1. Parse the selected GLB and scene. For each selected scene mesh instance and each primitive with morph targets, retain the exact tuple `(meshIndex, primitiveIndex, nodeIndex)`. A mesh may be instanced by several nodes, so mesh/primitive alone is not a sufficient key.
2. Prepare one source per tuple with `prepareGltfGpuMorphPrimitive(document, buffers, { meshIndex, primitiveIndex, nodeIndex })`. Passing `nodeIndex` makes the adapter select node weights over mesh defaults and verifies that the node refers to that mesh.
3. Build `GltfMorphViewerSlot[]` from the selected scene's expected target-bearing draw slots. Set `skinned: true` for slots that also use a skin. Call `planGltfMorphViewerInstances(slots, prepared, limits)` before creating GPU morph resources. It rejects missing, duplicate, extra, or mismatched mappings and rejects every morph+skin slot.
4. Create one `GltfGpuMorphInstance` for each plan entry using its `primitive`. Each instance owns its deformer and reusable output buffers. The planner's aggregate byte count covers the helper's fixed GPU buffers only; it excludes caller geometry/material resources, CPU accessor arrays, temporary packing arrays, and driver overhead. Keep adapter `maxDecodedBytes`/`maxPreparedBytes` caps separate and aggregate them at the model-loading layer if a model-wide CPU budget is needed.

A prepared animation weights channel is also node-specific. Prepare/sample it for the same `animationIndex, meshIndex, nodeIndex` as the instance, then call `instance.submitAnimationFrame(channel, time, encodeDraw)`. The helper checks channel node, mesh, and target count. If multiple scene nodes share one mesh, each node needs its own morph instance and matching channel.

## Render and animation ordering

`GltfGpuMorphInstance.drawBuffers.positions` and `.normals` are packed `float32x4` vertex buffers. Keep the source primitive's index buffer and material association, and bind these outputs as the position/normal vertex streams. In `encodeDraw`, record the draw after the helper's morph compute pass in the same command encoder. The instance submits that command buffer once; do not finish or submit the callback encoder yourself. Its output buffers are reused, so consume them in that callback or queue later work before a subsequent frame overwrites them.

For animation, sample each node's channel and submit its own instance once per frame. `reset()` submits the instance's node/mesh initial weights. These helpers do not perform clip blending or choose a playback policy. Update model transforms from the scene node as usual; morph outputs remain in primitive-local coordinates.

## Failures and visibility gate

Keep a candidate model hidden and out of the active draw list until its complete morph plan and all required instances are ready. If parsing, mapping, budget preflight, instance creation, or initial submission fails, dispose every candidate instance already created and discard the candidate. Do not fall back to drawing the undeformed base primitive after a morph failure: that would make a broken animated asset look like a successful load. On replacement/unload, dispose instances before destroying the device; on device loss, stop submissions, remove the candidate from visibility, and dispose its instances.

The planner provides a fail-closed setup gate for metadata/mapping/budget errors. The current morph shader also guards arithmetic failures by writing zero position/normal for affected vertices and setting a validation status word, but `GltfGpuMorphInstance` does not currently expose that status. Therefore this proposal cannot claim fail-closed visibility for GPU-side arithmetic divergence at runtime. A viewer integration that needs that guarantee must add an explicit setup/pose diagnostics seam and keep the candidate hidden until a setup-only status readback is zero; it must not read back status every frame. Until that seam exists, CPU-validated finite Float32 input/weights and the shader's zero-output behavior are the available protections, not a whole-model visibility guarantee.

## Skinning and bounds limits

Morph plus skin is explicitly unsupported. The morph compute reads base positions/normals and morph deltas; the current skin path separately reads static positions/normals and joints/weights. There is no composed morph-then-skin pass or ownership/order contract, so the planner rejects overlap instead of silently choosing one deformer. The current skinned-scene parser also rejects glTF morph `weights`/`targets` features.

Base accessor bounds do not bound animated morph output. Viewer LOD/culling must either use conservative bounds expanded across supported target weights or update a bound from the deformed positions; reusing the undeformed primitive bound can cull visible morphed geometry. The instance helper does not provide a bounds reducer.

The prototype is limited to POSITION and NORMAL morph deltas, finite Float32 weights, one deformer per node/mesh/primitive instance, and the existing per-instance GPU limits (1,000,000 vertices, 64 targets, 64 MiB fixed-buffer budget by default). The planner's default aggregate morph-buffer cap is 128 MiB. It does not add tangent morphing, clip blending, morph+skin, or viewer integration.

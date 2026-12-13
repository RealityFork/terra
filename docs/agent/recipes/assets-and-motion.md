# Assets and motion

## Load a glTF with external buffers and images

Choose by source before fetching. On a standalone renderer, keep the current scene until replacement succeeds.

- For a hosted `.gltf` **or** a `.glb` with companions, call `await renderer.setScene(await loadGltfUrlToGlb(url, { signal }))`. Relative URIs use the final HTTP(S) model URL, including redirects. Supply `baseUrl` for a relative model URL. Budget the model and companions with `maxGltfFileBytes`, `maxResourceFileBytes`, `maxTotalResourceBytes` and `maxResourceFiles`.
- For one self-contained local GLB use `await renderer.setScene(await file.arrayBuffer())`. A blob URL cannot locate sibling files.
- For a selected folder use `const { glb } = await resolveGltfFileListPackage(files, { selectedGltfPath: 'kit/model.gltf' })`, then `await renderer.setScene(glb)`. This resolver selects a JSON `.gltf`. Preserve the directory paths or provide `explicitPaths` in FileList order. A URI of `images/paint.png` needs `kit/images/paint.png`. Local paths reject `..` segments. With separate Blobs use `setSceneFromGltf` and pass `gltfPath` with the limits.

**Check** — Use a model in a subdirectory referencing a sibling texture. Try a missing texture and a deliberately small byte budget. The existing scene should still draw.

## Move a nested model

- **Whole asset.** Load once in a mixed renderer. Give each placement a `node` or `worldMatrix`. Terra applies that placement to the authored hierarchy. Use [place-props.ts](../code/place-props.ts) for matrices. Apply a placement once, without baking the same offset into every child.
- **One part.** On a standalone static scene find the hit in `renderer.getInstances()` by `instanceIndex`. Its `worldMatrix` is a copy. `await renderer.setInstanceWorldTransform(index, matrix)` overrides only that mesh instance. Descendants stay in place. Pass `undefined` to restore the authored pose. Rebuild any index map on replacement.
- **Programmatic edits.** `setProgrammaticScene` snapshots nodes. Use `await renderer.updateProgrammaticScene(...)` with the current scene generation for pose edits. For live nodes use the [mixed group](../code/rigid-group.ts) instead.

## Place a forest or street of repeated props

Use [place-props.ts](../code/place-props.ts) with a mixed renderer. Set `mixedScene: { drawCapacity, instancing: true, gpuFrustumCulling: true, gpuLod: { pixelTolerance: 2 } }` for repeated eligible static assets. Start with instancing alone if diagnosing eligibility. `drawCapacity` counts primitive draws and defaults to `min(maxDrawCount, 1024)`. The instanced path accepts up to 262,144 slots and needs two vertex storage buffers. Set `maxDrawCount` to cover the requested capacity and allow enough CPU memory, GPU memory and storage-buffer binding space for the pool. With fewer vertex storage buffers the direct path accepts up to 4,096 slots and mixed GPU LOD is unavailable. Larger requested pools can fail initialization. A three-primitive prop placed 100 times needs space for 300. Load one asset, submit placements together, then send updates only for changed handles. For many changes in one frame, use `moveMany([{ index, worldMatrix }, ...])` to submit one `updates` array. The owner removes the instances before releasing the asset.

**Check** — Move one prop, remove the group, then recreate it with the same IDs. Verify stale handles cannot move replacements. Check `lastFrameDiagnostics.instancedBatchCount` and `mixedFrustumCulling` at a view where compatible geometry is present. GPU-selected triangle counts may be unknown.

Rigid mixed placements support `getInstances()`, `getSceneWorldBounds()` and `pickRay()`. The snapshot and hit include `sceneInstanceHandle` for updates or removal. With GPU-driven poses, supply the stream's conservative `worldBounds` for camera fitting. CPU instance snapshots and ray picking require CPU-authored rigid transforms.

For an animated scene graph, [attach a rigid group](../code/rigid-group.ts) to a mixed renderer. Give each placement its own node. The same geometry and PBR material are shared throughout the group. Use `parent.add(node)` to build the hierarchy and `node.setLocalTRS(x, y, z, qx, qy, qz, qw, uniformScale)` for local motion. The renderer follows the node at render time. Picking and CPU snapshots also follow the current graph. For nonuniform scale or shear use `setLocalMatrix`. Remove the placement through its handle.

For groups of at least 64 node placements the instanced renderer can compose transforms on the GPU. It stores parent indices, local translations and scales separately from rotations. Terra merges sparse updates and can divide an eligible group between CPU and GPU composition. Keep the node hierarchy stable and update only changed poses. The path accepts positive uniform scales within its numeric range, up to eight nodes per chain, and one identity-local draw per placement. A matrix-authored placement can share the scene with a GPU-composed group. It and its descendants use CPU composition. Directional-shadow scenes also use CPU composition.

## Feed rigid instance poses from a GPU simulation

The producer submits its simulation on the renderer's device before the frame. Bind ordinary live instance handles once, in source-record order. Each record starts at `byteOffset + index * byteStride` and contains four float32 values, translation XYZ in world units followed by positive uniform scale. The default stride is 16 bytes. The buffer must have `GPUBufferUsage.STORAGE` and stay alive and unmapped while bound.

```ts
const poses = await renderer.bindSceneInstanceGpuPoses(handles, {
  buffer: simulationBuffer,
  byteStride: 32, // The producer also stores four velocity/padding values.
});
// In the frame loop: submit simulation, then call renderer.render(frame).
// When CPU-authored poses should resume:
poses.dispose();
```

The renderer applies translation × scale × the primitive's existing world transform, including authored rotation, nonuniform scale and local node transforms. Supply finite poses whose composed matrices are representable as float32. An invalid translation or scale falls back to the base pose. With mixed directional shadows, pass `worldBounds: { min, max }` enclosing the full motion of the driven primitives. Removing an instance frees its slot for reuse. Disposing the binding restores the CPU base poses of survivors. Skin animation uses its own pose stream.

## Attach a prop at an authored socket

Give the socket a unique node name in the source asset. On a resident mixed asset call `getSceneAssetNodeTransform(asset, name)`. Handle a missing or ambiguous name before creating the attachment. Multiply actor world × authored socket × prop offset in that order. Cache the socket per asset generation. This query returns the authored pose. A moving hand needs the sampled joint/node pose from the animation owner.

**Check** — Put the actor off origin, rotate it by a quarter turn and place a marker on the socket. Both translation and orientation should follow once. Scrub an arm clip to verify a moving attachment uses a live pose.

## Blend walk and run at matching foot contacts

Inspect both clips at heel strike. For aligned in-place TRS clips, accumulate stride cycles from travelled distance divided by stride length. Use [gait-blend.ts](../code/gait-blend.ts) to sample each clip at the same fraction of its own time span and blend by a continuous run weight. Offset a cycle in the host if the authored contacts differ. Await the pose update before drawing in a serialized viewer loop. In a runtime system keep the callback synchronous and use a prepared pose or the native synchronous simulation/animation integration.

**Check** — Freeze at a foot contact, sweep the blend weight, then cross the loop seam at full speed. Watch the feet and root at zero speed too. Test skinned character transitions on their eligible animation path.

## Choose an animation budget for a crowd

Start with one correct rig and two distances. Share phase slots per rig/clip in the GPU crowd path. Assign each actor a stable slot at spawn and reuse packed instance arrays. Move full-detail rows before the distant rows, then send both counts. Put a small band between enter/exit distances if actors oscillate at a threshold. Use a separate live pose for a hero requiring arbitrary blend or exact contact. See [crowd-draw.ts](../code/crowd-draw.ts).

**Check** — Hold population and camera fixed while changing phase diversity, then change geometry detail separately. Compare CPU staging, GPU time and visual repetition. Test seams on the far index set with the original vertex/skin layout.

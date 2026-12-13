# Port a Three.js scene to Terra

Use the [migration skill](../../../.agents/skills/terra-migration/SKILL.md) for the comparison and cutover. Locate `three`, `three/webgpu`, any loader or shader extensions and, for React, `@react-three/fiber` and Drei. Check the installed revision and the active backend. A renderer name alone does not establish the projection convention or the features in use.

## Start with the camera and one mesh

| Source | Terra route | First check |
| --- | --- | --- |
| Scene, Group, Object3D | Rebuild the relevant hierarchy with `Node` and `parent.add(child)`. Preserve IDs separately from display names. | Rotate a non-origin parent and check a child with unequal scale on each axis. |
| GLTFLoader, Mesh, BufferGeometry | Reuse the original model bytes where possible. Use `renderer.setScene` for a single self-contained GLB, [external glTF](assets-and-motion.md#load-a-gltf-with-external-buffers-and-images) for companion files or the [programmatic scene](../code/first-frame.ts) for generated meshes. | Check primitive groups, indices, normals, texture coordinates, winding and missing textures. |
| PerspectiveCamera, OrthographicCamera, OrbitControls | Start with the last drawn projection × view and world eye position. For orbit and fit see the [inspector](../code/inspect-model.ts). | Compare three world landmarks and near/far clipping after a portrait resize. Preserve pan target, orthographic zoom and off-center frusta. |
| MeshStandardMaterial, lights, environment | Start with `createTerraPbrMaterial` and [lighting](light-and-surface.md). Match texture color space, UV sets, metallic/roughness channels, alpha and light direction. | Compare neutral gray, highlights and cutout edges at fixed exposure. Treat physical extensions, shadows and tone mapping separately. |
| AnimationMixer, skeletons, morph weights | Map clips, playhead, loop and blend state using [animation](animation.md). Keep a single owner of animation time. | Compare the first frame, half a cycle, a seek and the loop seam. |
| Raycaster, layers, selection | Use [viewport rays and picking](views-and-interaction.md#select-an-object-on-tap) and map hits back to application IDs. | Compare a foreground hit, a miss and an occluded object. Verify the target path supports the hit geometry and alpha mode. |

The [matrix helpers](../code/migrate-transforms.ts) are optional during transition. For matching coordinate bases use `copyThreeLocal(object, node)` on corresponding nodes. It preserves manually assigned matrices and nonuniform scales. `Node.setLocalTRS` takes a unit xyzw quaternion and a **uniform** scale. When flattening, update world matrices first, then use each world matrix once at the destination root. Applying it under the same transformed parent doubles the parent motion.

For an ordinary forward-depth camera, update controls and the camera's ancestors first. Derive `sourceDepth` from the actual projection. Here `clip` is a reusable 16-float output.

```ts
camera.updateWorldMatrix(true, false);
projectionView.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
copyForwardClip(projectionView.elements, sourceDepth, clip);
camera.getWorldPosition(eye);
renderer.render({ viewProjectionMatrix: clip, cameraPosition: [eye.x, eye.y, eye.z] });
```

Choose `minus-one-to-one` for the standard WebGL clip range or `zero-to-one` for an already compatible projection. For reverse depth, logarithmic depth, custom view offsets or a basis change, reconstruct a compatible forward projection and verify near/far points. Use the resulting matrix for drawing and picking.

## Preserve behavior before optimizing

- For `InstancedMesh`, snapshot active slots, local instance matrices, per-instance attributes and stable IDs. Include the mesh's world transform once. For `BatchedMesh`, preserve geometry IDs, visibility and material boundaries. Use [shared rigid groups](../code/rigid-group.ts) or [model placements](../code/place-props.ts) where compatible. A Three batch can contain different geometry. Preserve source LODs and capture actual Terra draw and LOD counters before changing the quality target.
- Inventory ShaderMaterial, onBeforeCompile, TSL, post-processing, render targets and custom depth. Record inputs, outputs, color space and pass order. Check [Terra paths](../../architecture/static-renderer-passes.md). Port each required effect explicitly or keep the source path and state the gap. A material name alone never proves fidelity.
- In React, trace Canvas, useFrame, controls and resource caches. Keep React state and event callbacks. Use a dedicated canvas for a renderer switch, cancel stale async mounts, and verify mount → cleanup → mount. Do not start a second requestAnimationFrame loop under an existing frame owner. Dispose only resources owned by the removed subtree.

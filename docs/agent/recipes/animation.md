# Load assets, play clips and animate a crowd

For import, repeated props, sockets or locomotion, go directly to the [worked recipes](assets-and-motion.md).

## Import and play

Use [first-frame.ts](../code/first-frame.ts) for a static GLB baseline. Check HTTP status, scene bounds and unsupported required extensions first. Use `loadGltfUrlToGlb` for a URL with external glTF resources, or `setSceneFromGltf` with explicit local files. Keep paths relative to the asset and resolve dependencies before replacing a working scene.

Use [animate-glb.ts](../code/animate-glb.ts) for the renderer's opt-in TRS animation. Read available clips, choose an index explicitly, and sample elapsed seconds. Use the engine's TRS mix or crossfade with independently advancing clip times where supported. The helper draws at time zero and fits the initial pose. For a clip with large root motion, frame the full movement arc deliberately. When scrubbing rapidly, coalesce slider input to the latest requested time and wait for the current scrub before submitting another. A morph+skin asset uses a separate bounded path, with `selectMorphSkinClip` and `setMorphSkinTime`. Mixed-scene skinned assets can drive one live placement per loaded handle. Inspect the clips and eligibility before relying on that path for independently posed actors.

For gameplay locomotion, keep entity displacement in simulation. Prefer in-place clips, or extract intentional root motion and apply it once to the simulation owner. If a run clip bobs or jumps at its loop, inspect the root channel, foot contacts, loop endpoints and model scale. Check the same animation in isolation before changing movement logic.

## Animate many actors with shared poses

Use [crowd-draw.ts](../code/crowd-draw.ts) when the asset fits the public GPU crowd path and the app can own a custom draw pass. Normalize actor scale and clip names at load. Choose independent animation when each actor needs arbitrary clip blend or unique skeletal timing. Choose shared phases when many actors can reuse representative poses.

`createTerraGpuCrowd` takes GLB bytes, ordered locomotion/contact clips, per-group capacity and optional distant indices. Reuse a packed array per group. Put full-detail rows before distant rows, and pass the two live counts to `updateGroup`. Use a color attachment matching the supplied format and a `depth24plus` depth attachment. Encode animation before the color pass with the same device and encoder. Use the frame's origin in both drawing and placement. Keep any GPU command ordering and submission ownership in the host render loop.

**Verify** — Sample the beginning, contact and seam of each clip. Validate packed stride, counts and the distant index buffer against the same source mesh. Inspect `stats` as count rises, and compare CPU and GPU times at the same camera and active population.

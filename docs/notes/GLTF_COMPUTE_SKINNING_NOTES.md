# Experimental WebGPU compute skinning

`createGltfComputeSkinningContext(device)` builds a reusable compute pipeline. `context.skin(input, jointMatrices)` accepts flat decoded Float32 xyz positions, optional xyz normals, numeric VEC4 JOINTS_0, normalized Float32 VEC4 WEIGHTS_0, and packed affine joint matrices. It dispatches one compute invocation per vertex, reads the result buffers back, and returns CPU arrays. The browser readback harness is `tests/terra-gltf-compute-skinning.browser.html`.

The shader computes the same weighted matrix as the CPU reference. Positions use the weighted matrix; normals use its inverse-transpose 3x3 and are normalized. Before dispatch, CPU validation checks index/weight ranges and rejects blended normal transforms whose determinant is too small for a conservative f32 threshold. The shader also writes an error flag for singular or non-finite results, which is checked after readback. This trades away much of the compute performance benefit in favor of explicit failure behavior.

The input arrays are decoded values, not raw glTF accessors; callers should use the CPU reference's accessor validation contract before passing data here. Only JOINTS_0/WEIGHTS_0 are supported. There is no viewer integration, animation system, morphing, or production throughput claim. The readback path is for verification, not rendering.

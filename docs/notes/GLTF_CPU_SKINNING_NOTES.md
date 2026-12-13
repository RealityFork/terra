# CPU reference skinning subset

`skinVertexAttributesCpu(document, buffers, accessors, jointMatrices)` is a CPU reference for one glTF primitive using only POSITION, optional NORMAL, JOINTS_0, and WEIGHTS_0. The caller supplies packed mesh-local joint matrices, such as the output of `computeSkinJointMatrices`. Inputs are decoded through the existing glTF accessor reader. No input arrays are mutated.

## Position formula

For vertex position p, four joint indices j_k, weights w_k, and mesh-local joint matrices J_j:

`p' = (sum_k w_k J_jk) * [p, 1]`

The vertex weights must be finite, non-negative, and sum to approximately one. Zero-weight slots are ignored, but their joint indices are still range-checked as required by glTF. A vertex with total weight zero is rejected. Float weights use a small tolerance matching the glTF validator threshold; normalized unsigned byte/short weights are checked after accessor normalization.

## Normal semantics

This implementation first forms the same weighted matrix used for positions. It transforms the input normal with the inverse-transpose of the blended matrix's upper-left 3x3, then normalizes it. This handles a single affine nonuniform scale consistently with the transformed surface tangent plane. It also provides a defined local approximation for blended transforms.

Skin weights vary over a surface, so the true differential of a continuously varying skinning field also depends on spatial derivatives of those weights. This vertex-based reference does not estimate those derivatives. It is not a claim that all renderer conventions produce identical normals under blended nonuniform scales. Singular blended linear transforms are rejected when normals are requested.

## Supported subset and limits

- POSITION and NORMAL: unnormalized FLOAT VEC3.
- JOINTS_0: unnormalized UNSIGNED_BYTE or UNSIGNED_SHORT VEC4.
- WEIGHTS_0: FLOAT VEC4 or normalized UNSIGNED_BYTE/UNSIGNED_SHORT VEC4.
- One attribute set only; JOINTS_1/WEIGHTS_1 and additional sets are not processed.
- No morph targets, tangents, GPU upload, or viewer integration.
- Joint matrices must be finite affine matrices packed as 16 column-major values per joint.
- The module does not prove mesh topology, correct bind pose, or compatibility between the supplied joint matrices and an asset.

glTF 2.0 defines the VEC4/component-type constraints, non-negative weights, and joint-index range requirements in [Skinned Mesh Attributes](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skinned-mesh-attributes). The Khronos specification describes joint transforms combined as a weighted linear sum; the inverse-transpose normal rule above is this module's explicit CPU convention for that effective affine transform.

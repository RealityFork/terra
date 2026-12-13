# Terra glTF skin transform subset

This is a CPU foundation for reading skin metadata and producing one joint transform per entry in `skin.joints`. It does not make the current static scene/GLB importer accept skinned meshes.

## API

- `readGltfSkins(document, buffers, resolveNode)` validates skin and node skin-binding indices, resolves each referenced source node index to a Terra `Node`, and reads inverse-bind matrices with the existing accessor reader.
- `ImportedGltfSkins.getSkinForNode(nodeIndex)` returns the skin bound to a mesh node, if any.
- `computeSkinJointMatrices(skin, meshNode)` computes a packed Float32Array of column-major matrices in the skin joint order:
  `inverse(meshNode.worldMatrix) * joint.worldMatrix * inverseBindMatrix`.
  Call it after updating the node hierarchy to the desired animation pose. It uses current Node world matrices, so it does not cache stale transforms.

The resolver must provide every joint, optional skeleton, and skinned mesh node referenced by the document. References outside its scene are rejected. The optional skeleton is checked to be an ancestor of all resolved joints. A singular or numerically unstable mesh-node world transform is an explicit error.

Absent inverseBindMatrices produces one identity matrix per joint. When present, the accessor must be unnormalized FLOAT MAT4 and contain at least as many matrices as joints; matrices are paired by their order in the joints list. The implementation uses the existing decoded accessor buffer path and does not fetch external files.

## Limits

This module does not decode JOINTS_n or WEIGHTS_n vertex attributes, deform positions or normals, handle GPU buffers/shaders, or integrate with the viewer. It does not validate that the mesh attributes are compatible with the skin. Extensions on skin objects are rejected. It is a transform-math subset, not a complete glTF skinning implementation.

The matrix order follows glTF 2.0 skinning: joint transforms use the inverse mesh-node global transform, joint global transform, then the corresponding inverse-bind matrix. See the [Khronos glTF 2.0 specification, Skins](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#skins).

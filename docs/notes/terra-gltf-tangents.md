# Terra glTF tangent generation notes

`generateGltfTangents({ positions, normals, texcoords, indices })` returns one packed FLOAT VEC4 tangent per source vertex. It accepts indexed triangle lists, derives each triangle's tangent and bitangent from the POSITION and TEXCOORD_0 edge derivatives, accumulates triangle tangents with geometric-area weights, projects the result onto each normalized source normal's tangent plane, and normalizes it. The fourth component is +1 or -1 from the local frame orientation; mirrored UV charts therefore retain negative handedness.

The implementation is deterministic and intentionally does not claim MikkTSpace compatibility. It does not split or weld vertices. Existing indexed seams are preserved when represented as distinct source vertex indices. If a vertex index is shared across incident charts with opposite handedness, generation throws and asks the caller to split the vertex at the seam. Distinct UV/normal values that have already been collapsed into one shared index cannot be recovered here.

Degenerate geometry, degenerate UV triangles, invalid/missing normals, out-of-range indices, unused vertices, an undefined tangent after projection/accumulation, and indeterminate/conflicting handedness are rejected with `GltfTangentGenerationError`. This strict behavior avoids returning an arbitrary fallback basis.

This helper is data-only. It is not wired into the viewer and does not assert visual compatibility with assets authored using MikkTSpace or another tangent-generation convention. For production interoperability, prefer authored glTF TANGENT data or a verified matching tangent-space generator.

# Experimental representative-displacement bound

## Result

The existing simplifier continues to return its conservative accumulated
per-collapse bound unchanged. This experiment adds provenance
`sourceVertexToOutputVertex` to `MeshSimplifyResult` and computes an
alternative upper bound in `../../src/terra/geometry/mesh-simplify-representative-bound.ts`.

For each source vertex that is referenced by an input triangle, let q(i) be the
final output representative recorded by that map and p(i) its source position.
Define

```
E = max_i ||p(i) - q(i)||
```

The helper uses `sqrt(3) * max absolute coordinate displacement`, with a small
floating-point expansion, so it does not depend on a nearest-point query.

## Why this bounds both surface directions

Each simplification step changes only vertex representatives and removes faces;
it creates no new faces. A source face whose three representatives remain
distinct maps affinely, with the same barycentric weights, to a surviving
output triangle. For a point with weights (a,b,c), its displacement is the
weighted sum of its vertices' source-to-final-representative displacements,
and therefore is at most E.

When a face is removed, its collapsed-edge endpoints have become the same
representative. The face's affine image is then a segment from that
representative to its opposite vertex. The simplifier explicitly verifies that
the new midpoint-to-opposite segment is covered by a surviving face. That
segment remains part of the current surface under later collapses: an untouched
edge remains; an edge incident to one collapsed endpoint is remapped to a
surviving edge (the special opposite-vertex case is explicitly checked); and a
collapsed edge becomes a vertex on a surviving face. Inductively, the source
face's final affine image is contained in the output surface, so every source
point has an output point within E.

Conversely, every output triangle is a surviving input face with its vertices
mapped to final representatives. Mapping any output point back with the same
barycentric weights gives a point on that input face within E. Thus E bounds
both directed distances and hence the symmetric Hausdorff distance between the
two triangle surfaces. This is a set-distance argument; it does not produce a
stable vertex bijection, preserve attributes, prevent global self-intersections,
or imply a screen-space bound.

The proof depends on the existing simplifier subset: validated manifold vertex
fans and winding, interior two-face collapses, the link condition, explicit
surviving opposite edges, nonzero/unflipped affected faces, and provenance that
has not been altered. It concerns the geometric triangle surfaces, even if
those surfaces self-intersect.

## Reproducible comparison

The focused test uses an 8x8 sinusoidal heightfield (98 source triangles) and
targets 73 and 49 triangles. It compares the alternative bound against the
existing accumulated sum and independently samples points from source and output
triangles in both directions.

Current deterministic results:

| Requested target | Actual triangles | Existing accumulated bound | Representative bound |
| ---: | ---: | ---: | ---: |
| 73 | 72 | 11.691343 | 2.165064 |
| 49 | 48 | 24.898231 | 3.680608 |

These values show a substantial reduction for this mesh. Sampled distances are
only a test check, not the proof; the bound follows from the representative and
surface-lineage argument above. The bound is consumed by the separate
experimental position-only LOD preparation as min(accumulated, representative)
when both are valid; the accumulated value is the fallback. It is not used by
production rendering or a production LOD path.

## Provenance overhead

Tracking adds one temporary Int32 parent entry and one returned Uint32 mapping
entry per source vertex: about 8 bytes per source vertex at peak, with the
returned map retaining about 4 bytes per source vertex after simplification.
The existing compaction remap is reused. Initialization, representative
flattening, and output mapping each scan vertices once; each successful collapse
adds one constant-time parent assignment. Thus the added work is linear in
source vertices plus collapse count, apart from parent-chain flattening, which
uses path compression. For the demo's 64-vertex mesh this is 512 bytes of
additional vertex-map storage at peak; a 1024-vertex mesh uses about 8 KiB.
Property tests exercise six deterministic grids, three target requests each,
face-image lineage for every source triangle, and bidirectional sampled surface
distances. They also cover no-collapse, unused vertices, and scales 1e-15 and
1e15.

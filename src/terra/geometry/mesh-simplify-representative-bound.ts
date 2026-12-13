const UNUSED_OUTPUT_VERTEX = 0xffff_ffff;

export interface RepresentativeMappedMesh {
  readonly positions: Float32Array;
  readonly sourceVertexToOutputVertex: Uint32Array;
}

/**
 * Experimental tighter alternative to the sum of per-collapse displacements.
 *
 * Uses the simplifier's source-vertex → final representative map. Let E be the
 * largest source-vertex to final-representative displacement. Barycentric
 * interpolation cannot exceed E on surviving triangles. A deleted face maps
 * to the segment between its merged representative and opposite vertex; the
 * simplifier's checked surviving-edge condition keeps that segment on the
 * output surface, and the same displacement bound applies. The symmetric
 * surface bound is therefore E (with a small numeric expansion).
 *
 * This depends on an unmodified result from a legal midpoint edge-collapse
 * simplifier whose collapse checks preserve the face-image property: every
 * source face maps onto an output face/edge/vertex, and every output face has
 * a source-face preimage. The position-only and attribute-aware simplifiers
 * both enforce that condition. It is experimental and does not alter either
 * simplifier's existing accumulated objectSpaceErrorBound.
 */
export function representativeDisplacementBound(
  sourcePositions: Float32Array,
  sourceIndices: Uint32Array,
  simplified: RepresentativeMappedMesh,
): number | null {
  if (!(sourcePositions instanceof Float32Array) || sourcePositions.length % 3 !== 0) {
    throw new RangeError('sourcePositions must be a Float32Array of xyz vertices');
  }
  if (!(sourceIndices instanceof Uint32Array) || sourceIndices.length % 3 !== 0) {
    throw new RangeError('sourceIndices must be a Uint32Array of triangle indices');
  }
  if (sourceIndices.length === 0) return null;
  if (simplified.sourceVertexToOutputVertex.length !== sourcePositions.length / 3 ||
      simplified.positions.length % 3 !== 0) {
    throw new RangeError('simplifier provenance does not match source/output vertex arrays');
  }

  const referenced = new Set<number>();
  for (const sourceVertex of sourceIndices) {
    if (sourceVertex >= sourcePositions.length / 3) {
      throw new RangeError('source index references a missing vertex');
    }
    referenced.add(sourceVertex);
  }

  let maxSquaredDistance = 0;
  const outputVertexCount = simplified.positions.length / 3;
  for (const sourceVertex of referenced) {
    const outputVertex = simplified.sourceVertexToOutputVertex[sourceVertex]!;
    if (outputVertex === UNUSED_OUTPUT_VERTEX || outputVertex >= outputVertexCount) {
      throw new RangeError('referenced source vertex has no valid output representative');
    }
    const sourceOffset = sourceVertex * 3;
    const outputOffset = outputVertex * 3;
    let squaredDistance = 0;
    for (let axis = 0; axis < 3; axis += 1) {
      const source = sourcePositions[sourceOffset + axis]!;
      const output = simplified.positions[outputOffset + axis]!;
      if (!Number.isFinite(source) || !Number.isFinite(output)) {
        return null;
      }
      const delta = source - output;
      squaredDistance += delta * delta;
    }
    maxSquaredDistance = Math.max(maxSquaredDistance, squaredDistance);
  }

  if (maxSquaredDistance === 0) return 0;
  const bound = Math.sqrt(maxSquaredDistance) * (1 + Number.EPSILON * 32) + Number.MIN_VALUE;
  return Number.isFinite(bound) ? bound : null;
}

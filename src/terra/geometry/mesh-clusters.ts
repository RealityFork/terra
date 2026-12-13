/**
 * Deterministic CPU partitioning of one indexed triangle primitive into
 * spatially ordered clusters. This module only reorders source triangle indices:
 * it does not simplify geometry, generate LODs, or perform GPU culling.
 *
 * Each call handles exactly one primitive and therefore one material assignment.
 * Call separately per primitive/material; this function does not cross that boundary.
 */

export interface MeshClusterOptions {
  /** Maximum number of source triangles in any cluster. */
  readonly maxTriangles: number;
}

export interface MeshClusterBounds {
  /** Sphere center enclosing every referenced source vertex in this cluster. */
  readonly center: readonly [number, number, number];
  /** Conservative radius for the sphere, in the source position coordinate space. */
  readonly radius: number;
  /** Conservative axis-aligned minimum in source position coordinates. */
  readonly min: readonly [number, number, number];
  /** Conservative axis-aligned maximum in source position coordinates. */
  readonly max: readonly [number, number, number];
}

export interface MeshClusterDescriptor {
  /** First index in the returned packed source-index array. */
  readonly firstIndex: number;
  /** Number of packed indices; always triangleCount * 3. */
  readonly indexCount: number;
  readonly triangleCount: number;
  readonly bounds: MeshClusterBounds;
}

export interface MeshClusterResult {
  /** Original vertex indices, packed by spatial cluster; vertices are not duplicated or remapped. */
  readonly indices: Uint32Array;
  readonly clusters: readonly MeshClusterDescriptor[];
  readonly sourceTriangleCount: number;
  readonly maxTrianglesPerCluster: number;
  /** One call partitions one source primitive/material assignment. */
  readonly partitionScope: 'single-primitive-material';
}

export class MeshClusterError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'MeshClusterError';
  }
}

function validateInputs(
  positions: Float32Array,
  indices: Uint32Array,
  options: MeshClusterOptions,
): number {
  if (!(positions instanceof Float32Array)) {
    throw new MeshClusterError('positions must be a Float32Array of xyz vertices');
  }
  if (positions.length % 3 !== 0) {
    throw new MeshClusterError('positions length must be divisible by three');
  }
  if (!(indices instanceof Uint32Array)) {
    throw new MeshClusterError('indices must be a Uint32Array');
  }
  if (indices.length % 3 !== 0) {
    throw new MeshClusterError('indices length must be divisible by three');
  }
  if (options === null || typeof options !== 'object' || Array.isArray(options)) {
    throw new MeshClusterError('cluster options must be an object');
  }
  const maxTriangles = options.maxTriangles;
  if (!Number.isSafeInteger(maxTriangles) || maxTriangles < 1) {
    throw new MeshClusterError('maxTriangles must be a positive safe integer');
  }

  const vertexCount = positions.length / 3;
  for (let vertex = 0; vertex < vertexCount; vertex += 1) {
    for (let component = 0; component < 3; component += 1) {
      if (!Number.isFinite(positions[vertex * 3 + component])) {
        throw new MeshClusterError(`vertex ${vertex} component ${component} must be finite`);
      }
    }
  }
  for (let index = 0; index < indices.length; index += 1) {
    if (indices[index]! >= vertexCount) {
      throw new MeshClusterError(`index ${index} references missing vertex ${indices[index]}`);
    }
  }
  return maxTriangles;
}

/** Expand a normalized [0,1] coordinate into ten deterministic quantization bits. */
function quantizeMortonAxis(value: number, minimum: number, maximum: number): number {
  if (maximum === minimum) return 0;
  const normalized = Math.max(0, Math.min(1, (value - minimum) / (maximum - minimum)));
  return Math.min(1023, Math.floor(normalized * 1023));
}

/** Interleave ten x/y/z bits into a 30-bit Morton key. */
function mortonCode(x: number, y: number, z: number): number {
  let code = 0;
  for (let bit = 0; bit < 10; bit += 1) {
    code |= ((x >>> bit) & 1) << (bit * 3);
    code |= ((y >>> bit) & 1) << (bit * 3 + 1);
    code |= ((z >>> bit) & 1) << (bit * 3 + 2);
  }
  return code >>> 0;
}

/**
 * Stable four-pass radix sort of source triangle indices by Morton key.
 * Initial indices are ascending, so stability also breaks equal-key ties by
 * source triangle index without storing a second key or allocating objects.
 */
function stableSortByMorton(mortonKeys: Uint32Array): Uint32Array {
  const triangleCount = mortonKeys.length;
  let order = new Uint32Array(triangleCount);
  let scratch = new Uint32Array(triangleCount);
  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    order[triangle] = triangle;
  }

  const counts = new Uint32Array(256);
  for (let shift = 0; shift < 32; shift += 8) {
    counts.fill(0);
    for (let offset = 0; offset < triangleCount; offset += 1) {
      const digit = (mortonKeys[order[offset]!]! >>> shift) & 0xff;
      counts[digit] += 1;
    }

    let prefix = 0;
    for (let digit = 0; digit < 256; digit += 1) {
      const count = counts[digit]!;
      counts[digit] = prefix;
      prefix += count;
    }

    for (let offset = 0; offset < triangleCount; offset += 1) {
      const triangle = order[offset]!;
      const digit = (mortonKeys[triangle]! >>> shift) & 0xff;
      scratch[counts[digit]!] = triangle;
      counts[digit] += 1;
    }

    const previousOrder = order;
    order = scratch;
    scratch = previousOrder;
  }
  return order;
}

/** Build only the compact Morton-key and source-index tables for all triangles. */
function makeSortedTriangleIndices(positions: Float32Array, indices: Uint32Array): Uint32Array {
  const triangleCount = indices.length / 3;
  const mortonKeys = new Uint32Array(triangleCount);
  if (triangleCount === 0) return new Uint32Array(0);

  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    const base = triangle * 3;
    const a = indices[base]! * 3;
    const b = indices[base + 1]! * 3;
    const c = indices[base + 2]! * 3;
    const centroidX = (positions[a]! + positions[b]! + positions[c]!) / 3;
    const centroidY = (positions[a + 1]! + positions[b + 1]! + positions[c + 1]!) / 3;
    const centroidZ = (positions[a + 2]! + positions[b + 2]! + positions[c + 2]!) / 3;
    minX = Math.min(minX, centroidX);
    minY = Math.min(minY, centroidY);
    minZ = Math.min(minZ, centroidZ);
    maxX = Math.max(maxX, centroidX);
    maxY = Math.max(maxY, centroidY);
    maxZ = Math.max(maxZ, centroidZ);
  }

  for (let triangle = 0; triangle < triangleCount; triangle += 1) {
    const base = triangle * 3;
    const a = indices[base]! * 3;
    const b = indices[base + 1]! * 3;
    const c = indices[base + 2]! * 3;
    const centroidX = (positions[a]! + positions[b]! + positions[c]!) / 3;
    const centroidY = (positions[a + 1]! + positions[b + 1]! + positions[c + 1]!) / 3;
    const centroidZ = (positions[a + 2]! + positions[b + 2]! + positions[c + 2]!) / 3;
    mortonKeys[triangle] = mortonCode(
      quantizeMortonAxis(centroidX, minX, maxX),
      quantizeMortonAxis(centroidY, minY, maxY),
      quantizeMortonAxis(centroidZ, minZ, maxZ),
    );
  }

  return stableSortByMorton(mortonKeys);
}

function clusterBounds(
  orderedTriangles: Uint32Array,
  firstTriangle: number,
  endTriangle: number,
  positions: Float32Array,
  indices: Uint32Array,
): MeshClusterBounds {
  let minX = Infinity;
  let minY = Infinity;
  let minZ = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  let maxZ = -Infinity;

  for (let position = firstTriangle; position < endTriangle; position += 1) {
    const sourceBase = orderedTriangles[position]! * 3;
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = indices[sourceBase + corner]! * 3;
      const x = positions[vertex]!;
      const y = positions[vertex + 1]!;
      const z = positions[vertex + 2]!;
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      maxZ = Math.max(maxZ, z);
    }
  }

  const centerX = minX + (maxX - minX) / 2;
  const centerY = minY + (maxY - minY) / 2;
  const centerZ = minZ + (maxZ - minZ) / 2;
  let radius = 0;
  for (let position = firstTriangle; position < endTriangle; position += 1) {
    const sourceBase = orderedTriangles[position]! * 3;
    for (let corner = 0; corner < 3; corner += 1) {
      const vertex = indices[sourceBase + corner]! * 3;
      const dx = positions[vertex]! - centerX;
      const dy = positions[vertex + 1]! - centerY;
      const dz = positions[vertex + 2]! - centerZ;
      radius = Math.max(radius, Math.hypot(dx, dy, dz));
    }
  }
  // Round the calculated radius outward to absorb floating-point distance error.
  radius += Math.max(1, radius) * Number.EPSILON * 4;

  return {
    center: [centerX, centerY, centerZ],
    radius,
    min: [minX, minY, minZ],
    max: [maxX, maxY, maxZ],
  };
}

/**
 * Partition one indexed primitive's triangles into deterministic spatial clusters.
 *
 * Triangle centroids are quantized into 10-bit coordinates and sorted by a
 * 30-bit Morton key using compact typed arrays and stable radix passes. Clusters
 * are consecutive runs in that order, capped at options.maxTriangles.
 */
export function clusterTriangleMesh(
  positions: Float32Array,
  indices: Uint32Array,
  options: MeshClusterOptions,
): MeshClusterResult {
  const maxTriangles = validateInputs(positions, indices, options);
  const sourceTriangleCount = indices.length / 3;
  const orderedTriangles = makeSortedTriangleIndices(positions, indices);
  const packedIndices = new Uint32Array(indices.length);
  const clusters: MeshClusterDescriptor[] = [];

  for (let firstTriangle = 0; firstTriangle < sourceTriangleCount; firstTriangle += maxTriangles) {
    const endTriangle = Math.min(firstTriangle + maxTriangles, sourceTriangleCount);
    const firstIndex = firstTriangle * 3;
    let writeIndex = firstIndex;
    for (let position = firstTriangle; position < endTriangle; position += 1) {
      const sourceBase = orderedTriangles[position]! * 3;
      packedIndices[writeIndex++] = indices[sourceBase]!;
      packedIndices[writeIndex++] = indices[sourceBase + 1]!;
      packedIndices[writeIndex++] = indices[sourceBase + 2]!;
    }
    clusters.push({
      firstIndex,
      indexCount: (endTriangle - firstTriangle) * 3,
      triangleCount: endTriangle - firstTriangle,
      bounds: clusterBounds(orderedTriangles, firstTriangle, endTriangle, positions, indices),
    });
  }

  return {
    indices: packedIndices,
    clusters,
    sourceTriangleCount,
    maxTrianglesPerCluster: maxTriangles,
    partitionScope: 'single-primitive-material',
  };
}

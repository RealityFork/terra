/** Valid embedded 1x1 RGBA normal-map PNG: +X in tangent space. */
export const PNT_NORMAL_MAP_PNG_BYTES = new Uint8Array([
  137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82,
  0, 0, 0, 1, 0, 0, 0, 1, 8, 6, 0, 0, 0, 31, 21, 196, 137,
  0, 0, 0, 13, 73, 68, 65, 84, 120, 156, 99, 248, 223, 208, 240, 31, 0, 7,
  128, 2, 255, 57, 243, 206, 143, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130,
]);

export interface PntGlbFixtureOptions {
  readonly tangent?: boolean;
  readonly texcoord?: boolean;
  readonly normalMap?: boolean;
  readonly jointCount?: 1 | 2;
  readonly mixedWeights?: boolean;
  /** Assign vertices to different single joints; requires jointCount: 2. */
  readonly varyingVertexInfluences?: boolean;
}

/** Builds a tiny valid indexed GLB with POSITION/NORMAL/TANGENT and one skin. */
export function buildPntSkinningGlb(options: PntGlbFixtureOptions = {}): Uint8Array {
  const jointCount = options.jointCount ?? 1;
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let binLength = 0;
  const append = (view: ArrayBufferView, componentType: number, type: string, count: number): number => {
    const padding = (4 - binLength % 4) % 4;
    if (padding) { chunks.push(new Uint8Array(padding)); binLength += padding; }
    const byteOffset = binLength;
    const bytes = new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength).slice();
    chunks.push(bytes);
    binLength += bytes.byteLength;
    const bufferViewIndex = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    const accessorIndex = accessors.length;
    accessors.push({ bufferView: bufferViewIndex, componentType, count, type });
    return accessorIndex;
  };
  const positions = append(new Float32Array([
    -0.25, -0.25, 0,
     0.25, -0.25, 0,
     0, 0.25, 0,
  ]), 5126, 'VEC3', 3);
  accessors[positions]!.min = [-0.25, -0.25, 0];
  accessors[positions]!.max = [0.25, 0.25, 0];
  const normals = append(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 5126, 'VEC3', 3);
  const texcoords = options.texcoord === false ? undefined : append(
    new Float32Array([0, 0, 1, 0, 0.5, 1]),
    5126,
    'VEC2',
    3,
  );
  const tangents = options.tangent === false ? undefined : append(
    new Float32Array([1, 0, 0, -1, 1, 0, 0, -1, 1, 0, 0, -1]),
    5126,
    'VEC4',
    3,
  );
  if (options.varyingVertexInfluences && jointCount !== 2) {
    throw new Error('varyingVertexInfluences requires jointCount: 2');
  }
  const jointValues = options.varyingVertexInfluences
    ? [0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    : Array.from({ length: 3 }, () => [0, jointCount > 1 ? 1 : 0, 0, 0]).flat();
  const joints = append(new Uint8Array(jointValues), 5121, 'VEC4', 3);
  const weights = options.mixedWeights
    ? append(new Float32Array([0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0, 0.5, 0.5, 0, 0]), 5126, 'VEC4', 3)
    : append(new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0]), 5126, 'VEC4', 3);
  const indices = append(new Uint16Array([0, 1, 2]), 5123, 'SCALAR', 3);
  const identity = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  const inverseBindMatrices = append(
    new Float32Array(Array.from({ length: jointCount }, () => identity).flat()),
    5126,
    'MAT4',
    jointCount,
  );
  const imageAccessor = options.normalMap
    ? append(PNT_NORMAL_MAP_PNG_BYTES, 5121, 'SCALAR', PNT_NORMAL_MAP_PNG_BYTES.length)
    : undefined;
  const imageBufferView = imageAccessor === undefined
    ? undefined
    : accessors[imageAccessor]!.bufferView as number;
  const bin = new Uint8Array(binLength);
  let offset = 0;
  for (const chunk of chunks) { bin.set(chunk, offset); offset += chunk.byteLength; }
  const attributes: Record<string, number> = {
    POSITION: positions,
    NORMAL: normals,
    JOINTS_0: joints,
    WEIGHTS_0: weights,
  };
  if (texcoords !== undefined) attributes.TEXCOORD_0 = texcoords;
  if (tangents !== undefined) attributes.TANGENT = tangents;
  const primitive: Record<string, unknown> = { attributes, indices, mode: 4 };
  if (options.normalMap) primitive.material = 0;

  const json = {
    asset: { version: '2.0', generator: 'Terra PNT skinning fixture' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews,
    accessors,
    ...(options.normalMap ? {
      images: [{ bufferView: imageBufferView, mimeType: 'image/png' }],
      textures: [{ source: 0 }],
      materials: [{ normalTexture: { index: 0, scale: 0.65 } }],
    } : {}),
    meshes: [{ primitives: [primitive] }],
    nodes: [
      { mesh: 0, skin: 0 },
      ...(jointCount === 2 ? [{ children: [2] }, {}] : [{}]),
    ],
    skins: [{ joints: Array.from({ length: jointCount }, (_, i) => i + 1), inverseBindMatrices }],
    scenes: [{ nodes: [0, 1] }],
    scene: 0,
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonChunk = new Uint8Array((jsonBytes.byteLength + 3) & ~3);
  jsonChunk.fill(0x20);
  jsonChunk.set(jsonBytes);
  const binChunk = new Uint8Array((bin.byteLength + 3) & ~3);
  binChunk.set(bin);
  const total = 12 + 8 + jsonChunk.byteLength + 8 + binChunk.byteLength;
  const glb = new Uint8Array(total);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true);
  header.setUint32(4, 2, true);
  header.setUint32(8, total, true);
  header.setUint32(12, jsonChunk.byteLength, true);
  header.setUint32(16, 0x4e4f534a, true);
  glb.set(jsonChunk, 20);
  const binHeader = 20 + jsonChunk.byteLength;
  header.setUint32(binHeader, binChunk.byteLength, true);
  header.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(binChunk, binHeader + 8);
  return glb;
}

/** Reproducible standalone sample: indexed skinned triangle with UV, TANGENT VEC4, and embedded +X normal map. */
export function buildPntNormalMapGlbSample(): Uint8Array {
  return buildPntSkinningGlb({ normalMap: true });
}

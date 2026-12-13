import { PNT_NORMAL_MAP_PNG_BYTES } from './viewer-skinning-pnt-normal-map-fixture.ts';

export interface MorphSkinPntGlbFixtureOptions {
  readonly alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly normalMap?: boolean;
  readonly tangentMorph?: boolean;
  readonly twoJointBlend?: boolean;
  readonly overflowMorph?: boolean;
  readonly tangentFailureMorph?: boolean;
  readonly invalidJointNode?: boolean;
}

/** Generated self-contained OPAQUE skinned GLB with two POSITION/NORMAL morph targets. */
export function buildMorphSkinPntGlb(options: MorphSkinPntGlbFixtureOptions = {}): Uint8Array {
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<Record<string, number>> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let binLength = 0;
  const append = (view: ArrayBufferView, componentType: number, type: string, count: number): number => {
    const padding = (4 - binLength % 4) % 4;
    if (padding) { chunks.push(new Uint8Array(padding)); binLength += padding; }
    const bytes = new Uint8Array(view.buffer as ArrayBuffer, view.byteOffset, view.byteLength).slice();
    const byteOffset = binLength;
    chunks.push(bytes);
    binLength += bytes.byteLength;
    const bufferView = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset, byteLength: bytes.byteLength });
    const accessor = accessors.length;
    accessors.push({ bufferView, componentType, type, count });
    return accessor;
  };

  const position = append(new Float32Array([
    -0.35, -0.3, 0,
     0.35, -0.3, 0,
     0, 0.35, 0,
  ]), 5126, 'VEC3', 3);
  accessors[position]!.min = [-0.35, -0.3, 0];
  accessors[position]!.max = [0.35, 0.35, 0];
  const normal = append(new Float32Array([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]), 5126, 'VEC3', 3);
  const tangent = append(new Float32Array([
    1, 0, 0, 1,
    1, 0, 0, 1,
    1, 0, 0, 1,
  ]), 5126, 'VEC4', 3);
  const texcoords = options.normalMap
    ? append(new Float32Array([0, 0, 1, 0, 0.5, 1]), 5126, 'VEC2', 3)
    : undefined;
  const joints = append(new Uint8Array(options.twoJointBlend ? [
    0, 1, 0, 0,
    0, 1, 0, 0,
    0, 1, 0, 0,
  ] : [
    0, 0, 0, 0,
    0, 0, 0, 0,
    0, 0, 0, 0,
  ]), 5121, 'VEC4', 3);
  const weights = append(new Float32Array(options.twoJointBlend ? [
    0.25, 0.75, 0, 0,
    0.25, 0.75, 0, 0,
    0.25, 0.75, 0, 0,
  ] : [
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]), 5126, 'VEC4', 3);
  const indices = append(new Uint16Array([0, 1, 2]), 5123, 'SCALAR', 3);
  const identity = [
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1,
  ];
  const inverseBind = append(new Float32Array(options.twoJointBlend ? [...identity, ...identity] : identity), 5126, 'MAT4', options.twoJointBlend ? 2 : 1);
  const normalImageAccessor = options.normalMap
    ? append(PNT_NORMAL_MAP_PNG_BYTES, 5121, 'SCALAR', PNT_NORMAL_MAP_PNG_BYTES.byteLength)
    : undefined;
  const target0Position = append(new Float32Array(options.overflowMorph ? [
    2.0e38, 0.2, 0,
    0, 0.2, 0,
    0, 0.2, 0,
  ] : [
    0, 0.2, 0,
    0, 0.2, 0,
    0, 0.2, 0,
  ]), 5126, 'VEC3', 3);
  const target0Normal = append(new Float32Array(options.tangentFailureMorph ? [
    1, 0, -1,
    1, 0, -1,
    1, 0, -1,
  ] : [
    0.15, 0, 0,
    0.15, 0, 0,
    0.15, 0, 0,
  ]), 5126, 'VEC3', 3);
  const target1Position = append(new Float32Array([
    0.1, 0, 0,
    -0.1, 0, 0,
    0, 0, 0.1,
  ]), 5126, 'VEC3', 3);
  const target1Normal = append(new Float32Array([
    0, 0.1, 0,
    0, 0.1, 0,
    0, 0.1, 0,
  ]), 5126, 'VEC3', 3);
  const target1Tangent = options.tangentMorph
    ? append(new Float32Array([
        0, 0.1, 0,
        0, 0.1, 0,
        0, 0.1, 0,
      ]), 5126, 'VEC3', 3)
    : undefined;

  const bin = new Uint8Array(binLength);
  let cursor = 0;
  for (const chunk of chunks) { bin.set(chunk, cursor); cursor += chunk.byteLength; }
  const attributes: Record<string, number> = {
    POSITION: position, NORMAL: normal, TANGENT: tangent, JOINTS_0: joints, WEIGHTS_0: weights,
  };
  if (texcoords !== undefined) attributes.TEXCOORD_0 = texcoords;
  const primitive: Record<string, unknown> = {
    attributes,
    indices,
    mode: 4,
    material: 0,
    targets: [
      { POSITION: target0Position, NORMAL: target0Normal },
      { POSITION: target1Position, NORMAL: target1Normal, ...(target1Tangent === undefined ? {} : { TANGENT: target1Tangent }) },
    ],
  };
  const json = {
    asset: { version: '2.0', generator: 'Terra morph-skin PNT generated fixture' },
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews,
    accessors,
    meshes: [{ primitives: [primitive], weights: [0, 0] }],
    nodes: [{ mesh: 0, skin: 0, weights: [0, 0] }, {}, ...(options.twoJointBlend ? [{}] : [])],
    skins: [{ joints: options.invalidJointNode ? [999] : options.twoJointBlend ? [1, 2] : [1], inverseBindMatrices: inverseBind }],
    materials: [{
      alphaMode: options.alphaMode ?? 'OPAQUE',
      ...(options.normalMap ? { normalTexture: { index: 0 } } : {}),
    }],
    ...(normalImageAccessor === undefined ? {} : {
      images: [{ bufferView: accessors[normalImageAccessor]!.bufferView, mimeType: 'image/png' }],
      textures: [{ source: 0 }],
    }),
    scenes: [{ nodes: options.twoJointBlend ? [0, 1, 2] : [0, 1] }],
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

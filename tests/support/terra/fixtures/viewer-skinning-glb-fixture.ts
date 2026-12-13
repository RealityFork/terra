/**
 * Small self-authored GLB used to exercise future viewer skinning integrations.
 * It has two joints, distinct inverse-bind matrices, one animated joint, a
 * four-vertex quad, one indexed primitive, and material factors. No external
 * assets or extensions are referenced.
 */
export function createViewerSkinningGlbFixture(): Uint8Array {
  const chunks: Uint8Array[] = [];
  const bufferViews: Array<{ buffer: number; byteOffset: number; byteLength: number }> = [];
  const accessors: Array<Record<string, unknown>> = [];
  let binLength = 0;

  const append = (bytes: Uint8Array): number => {
    const padding = (4 - binLength % 4) % 4;
    if (padding > 0) {
      chunks.push(new Uint8Array(padding));
      binLength += padding;
    }
    const index = bufferViews.length;
    bufferViews.push({ buffer: 0, byteOffset: binLength, byteLength: bytes.byteLength });
    chunks.push(bytes);
    binLength += bytes.byteLength;
    return index;
  };

  const appendFloats = (values: readonly number[]): number => {
    const bytes = new Uint8Array(values.length * 4);
    const data = new DataView(bytes.buffer);
    values.forEach((value, index) => data.setFloat32(index * 4, value, true));
    return append(bytes);
  };

  const positionsView = appendFloats([
    0, 0, 0,
    1, 0, 0,
    0, 1, 0,
    1, 1, 0,
  ]);
  const normalsView = appendFloats([
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
    0, 0, 1,
  ]);
  const jointsView = append(new Uint8Array([
    0, 0, 0, 0,
    0, 1, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]));
  const weightsView = appendFloats([
    1, 0, 0, 0,
    0.5, 0.5, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]);
  const indexBytes = new Uint8Array(12);
  const indexData = new DataView(indexBytes.buffer);
  [0, 1, 2, 2, 1, 3].forEach((value, index) => indexData.setUint16(index * 2, value, true));
  const indicesView = append(indexBytes);
  const inverseBindView = appendFloats([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -1, 0, 1,
  ]);
  const animationTimesView = appendFloats([0, 1]);
  const animatedTranslationView = appendFloats([
    10, 1, 0,
    10, 2, 0,
  ]);

  accessors.push(
    {
      bufferView: positionsView,
      componentType: 5126,
      count: 4,
      type: 'VEC3',
      min: [0, 0, 0],
      max: [1, 1, 0],
    },
    { bufferView: normalsView, componentType: 5126, count: 4, type: 'VEC3' },
    { bufferView: jointsView, componentType: 5121, count: 4, type: 'VEC4' },
    { bufferView: weightsView, componentType: 5126, count: 4, type: 'VEC4' },
    { bufferView: indicesView, componentType: 5123, count: 6, type: 'SCALAR' },
    { bufferView: inverseBindView, componentType: 5126, count: 2, type: 'MAT4' },
    { bufferView: animationTimesView, componentType: 5126, count: 2, type: 'SCALAR', min: [0], max: [1] },
    { bufferView: animatedTranslationView, componentType: 5126, count: 2, type: 'VEC3' },
  );

  const bin = new Uint8Array(binLength);
  let destinationOffset = 0;
  for (const chunk of chunks) {
    bin.set(chunk, destinationOffset);
    destinationOffset += chunk.byteLength;
  }

  const document = {
    asset: { version: '2.0', generator: 'Terra self-authored viewer skin fixture' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [
      { name: 'skeleton root', children: [1, 2, 3, 4] },
      { name: 'joint 0', translation: [10, 0, 0] },
      { name: 'joint 1', translation: [10, 1, 0] },
      { name: 'animated mesh near', mesh: 0, skin: 0, translation: [10, 0, 0] },
      { name: 'animated mesh far', mesh: 0, skin: 0, translation: [20, 0, 0] },
    ],
    skins: [{ name: 'two-joint test skin', joints: [1, 2], skeleton: 0, inverseBindMatrices: 5 }],
    meshes: [{
      name: 'four-vertex skinned quad',
      primitives: [{
        attributes: { POSITION: 0, NORMAL: 1, JOINTS_0: 2, WEIGHTS_0: 3 },
        indices: 4,
        material: 0,
        mode: 4,
      }],
    }],
    materials: [{
      name: 'fixture material',
      alphaMode: 'OPAQUE',
      pbrMetallicRoughness: {
        baseColorFactor: [0.25, 0.5, 0.75, 1],
        metallicFactor: 0.2,
        roughnessFactor: 0.8,
      },
    }],
    animations: [{
      name: 'lift joint 1',
      samplers: [{ input: 6, output: 7, interpolation: 'LINEAR' }],
      channels: [{ sampler: 0, target: { node: 2, path: 'translation' } }],
    }],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews,
    accessors,
  };

  const encoder = new TextEncoder();
  const jsonRaw = encoder.encode(JSON.stringify(document));
  const jsonPaddedLength = (jsonRaw.byteLength + 3) & ~3;
  const binPaddedLength = (bin.byteLength + 3) & ~3;
  const totalLength = 12 + 8 + jsonPaddedLength + 8 + binPaddedLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonPaddedLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonPaddedLength);
  glb.set(jsonRaw, 20);
  const binHeaderOffset = 20 + jsonPaddedLength;
  view.setUint32(binHeaderOffset, binPaddedLength, true);
  view.setUint32(binHeaderOffset + 4, 0x004e4942, true);
  glb.set(bin, binHeaderOffset + 8);
  return glb;
}

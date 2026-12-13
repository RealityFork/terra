/**
 * Self-authored, self-contained GLB for visually checking multiple independent
 * GPU-skinned instances. The two opaque meshes share no skin or primitive:
 * the left top edge rises, while the right top edge shifts right over one
 * second. All accessors use the viewer's initial supported skinning subset.
 */
export function createViewerSkinningShowcaseGlbFixture(): Uint8Array {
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
    const bytes = new Uint8Array(values.length * Float32Array.BYTES_PER_ELEMENT);
    const data = new DataView(bytes.buffer);
    values.forEach((value, index) => data.setFloat32(index * 4, value, true));
    return append(bytes);
  };

  const appendIndices = (): number => {
    const bytes = new Uint8Array(12);
    const data = new DataView(bytes.buffer);
    [0, 1, 2, 2, 1, 3].forEach((value, index) => data.setUint16(index * 2, value, true));
    return append(bytes);
  };

  const leftPositions = appendFloats([
    -0.55, 0, 0,
     0.55, 0, 0,
    -0.55, 1, 0,
     0.55, 1, 0,
  ]);
  const leftNormals = appendFloats([
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]);
  const leftJoints = append(new Uint8Array([
    0, 0, 0, 0,
    0, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]));
  const leftWeights = appendFloats([
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]);
  const leftIndices = appendIndices();

  const rightPositions = appendFloats([
    -0.42, 0, 0,
     0.42, 0, 0,
    -0.42, 1.2, 0,
     0.42, 1.2, 0,
  ]);
  const rightNormals = appendFloats([
    0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1,
  ]);
  const rightJoints = append(new Uint8Array([
    0, 0, 0, 0,
    0, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]));
  const rightWeights = appendFloats([
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
    1, 0, 0, 0,
  ]);
  const rightIndices = appendIndices();

  const leftInverseBinds = appendFloats([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -0.5, 0, 1,
  ]);
  const rightInverseBinds = appendFloats([
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1,
    1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, -0.25, 0, 1,
  ]);
  const animationTimes = appendFloats([0, 1]);
  const leftJointTranslation = appendFloats([
    0, 0.5, 0,
    0, 1.0, 0,
  ]);
  const rightJointTranslation = appendFloats([
    0, 0.25, 0,
    0.4, 0.25, 0,
  ]);

  const addAccessor = (
    bufferView: number,
    componentType: number,
    count: number,
    type: string,
    extras: Record<string, unknown> = {},
  ): number => {
    const index = accessors.length;
    accessors.push({ bufferView, componentType, count, type, ...extras });
    return index;
  };

  addAccessor(leftPositions, 5126, 4, 'VEC3', { min: [-0.55, 0, 0], max: [0.55, 1, 0] });
  addAccessor(leftNormals, 5126, 4, 'VEC3');
  addAccessor(leftJoints, 5121, 4, 'VEC4');
  addAccessor(leftWeights, 5126, 4, 'VEC4');
  addAccessor(leftIndices, 5123, 6, 'SCALAR');
  addAccessor(rightPositions, 5126, 4, 'VEC3', { min: [-0.42, 0, 0], max: [0.42, 1.2, 0] });
  addAccessor(rightNormals, 5126, 4, 'VEC3');
  addAccessor(rightJoints, 5121, 4, 'VEC4');
  addAccessor(rightWeights, 5126, 4, 'VEC4');
  addAccessor(rightIndices, 5123, 6, 'SCALAR');
  addAccessor(leftInverseBinds, 5126, 2, 'MAT4');
  addAccessor(rightInverseBinds, 5126, 2, 'MAT4');
  addAccessor(animationTimes, 5126, 2, 'SCALAR', { min: [0], max: [1] });
  addAccessor(leftJointTranslation, 5126, 2, 'VEC3');
  addAccessor(rightJointTranslation, 5126, 2, 'VEC3');

  const bin = new Uint8Array(binLength);
  let destinationOffset = 0;
  for (const chunk of chunks) {
    bin.set(chunk, destinationOffset);
    destinationOffset += chunk.byteLength;
  }

  const document = {
    asset: { version: '2.0', generator: 'Terra self-authored two-object skinning showcase' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [
      { name: 'showcase root', children: [1, 2, 4, 5] },
      { name: 'left skinned mesh', mesh: 0, skin: 0, translation: [-1.5, 0, 0] },
      { name: 'left skeleton root', children: [3], translation: [-1.5, 0, 0] },
      { name: 'left animated upper joint', translation: [0, 0.5, 0] },
      { name: 'right skinned mesh', mesh: 1, skin: 1, translation: [1.5, 0, 0] },
      { name: 'right skeleton root', children: [6], translation: [1.5, 0, 0] },
      { name: 'right animated upper joint', translation: [0, 0.25, 0] },
    ],
    skins: [
      { name: 'left two-joint skin', joints: [2, 3], skeleton: 2, inverseBindMatrices: 10 },
      { name: 'right two-joint skin', joints: [5, 6], skeleton: 5, inverseBindMatrices: 11 },
    ],
    meshes: [
      {
        name: 'left rising quad',
        primitives: [{
          attributes: { POSITION: 0, NORMAL: 1, JOINTS_0: 2, WEIGHTS_0: 3 },
          indices: 4, material: 0, mode: 4,
        }],
      },
      {
        name: 'right sliding quad',
        primitives: [{
          attributes: { POSITION: 5, NORMAL: 6, JOINTS_0: 7, WEIGHTS_0: 8 },
          indices: 9, material: 1, mode: 4,
        }],
      },
    ],
    materials: [
      { name: 'left warm opaque', alphaMode: 'OPAQUE', pbrMetallicRoughness: {
        baseColorFactor: [0.95, 0.22, 0.12, 1], metallicFactor: 0, roughnessFactor: 0.8,
      } },
      { name: 'right cool opaque', alphaMode: 'OPAQUE', pbrMetallicRoughness: {
        baseColorFactor: [0.12, 0.38, 0.95, 1], metallicFactor: 0, roughnessFactor: 0.8,
      } },
    ],
    animations: [{
      name: 'left rises while right slides',
      samplers: [
        { input: 12, output: 13, interpolation: 'LINEAR' },
        { input: 12, output: 14, interpolation: 'LINEAR' },
      ],
      channels: [
        { sampler: 0, target: { node: 3, path: 'translation' } },
        { sampler: 1, target: { node: 6, path: 'translation' } },
      ],
    }],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews,
    accessors,
  };

  const jsonRaw = new TextEncoder().encode(JSON.stringify(document));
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

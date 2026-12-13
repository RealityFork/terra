function pad4(value: number): number {
  return (value + 3) & ~3;
}

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc ^= byte;
    for (let bit = 0; bit < 8; bit += 1) crc = (crc >>> 1) ^ ((crc & 1) ? 0xedb88320 : 0);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Uint8Array {
  const typeBytes = new TextEncoder().encode(type);
  const chunk = new Uint8Array(12 + data.byteLength);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.byteLength, false);
  chunk.set(typeBytes, 4);
  chunk.set(data, 8);
  const checksum = new Uint8Array(typeBytes.length + data.length);
  checksum.set(typeBytes);
  checksum.set(data, typeBytes.length);
  view.setUint32(8 + data.byteLength, crc32(checksum), false);
  return chunk;
}

export function encodePbrFixturePng(color: readonly [number, number, number, number]): Uint8Array {
  const raw = new Uint8Array([0, ...color]);
  const a = raw.reduce((sum, value) => (sum + value) % 65521, 1);
  const b = raw.reduce((sum, value, index) => (sum + (raw.length - index) * value) % 65521, raw.length % 65521);
  const zlib = new Uint8Array(2 + 5 + raw.length + 4);
  zlib.set([0x78, 0x01, 0x01, raw.length, 0, (~raw.length) & 0xff, 0xff], 0);
  zlib.set(raw, 7);
  new DataView(zlib.buffer).setUint32(zlib.length - 4, ((b << 16) | a) >>> 0, false);

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, 1, false);
  ihdrView.setUint32(4, 1, false);
  ihdr.set([8, 6, 0, 0, 0], 8);
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array())];
  const png = new Uint8Array(signature.length + chunks.reduce((sum, chunk) => sum + chunk.length, 0));
  let offset = 0;
  png.set(signature, offset);
  offset += signature.length;
  for (const chunk of chunks) {
    png.set(chunk, offset);
    offset += chunk.length;
  }
  return png;
}

/** A minimal self-contained GLB with switchable core PBR texture slots for browser fixtures. */
export function buildGltfPbrTextureGlb(options: {
  readonly baseColorSharesMrTexture?: boolean;
  readonly includeMetallicRoughness?: boolean;
  readonly includeNormal?: boolean;
  readonly includeOcclusion?: boolean;
} = {}): Uint8Array {
  const positions = new Float32Array([-0.8, -0.8, 0, 0.8, -0.8, 0, 0, 0.8, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uvs = new Float32Array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
  const indices = new Uint16Array([0, 1, 2]);
  const imageBytes = [
    encodePbrFixturePng([51, 102, 179, 255]),
    encodePbrFixturePng([128, 191, 255, 255]),
    encodePbrFixturePng([51, 255, 255, 255]),
  ];
  const geometryChunks = [
    new Uint8Array(positions.buffer),
    new Uint8Array(normals.buffer),
    new Uint8Array(uvs.buffer),
    new Uint8Array(indices.buffer),
  ];
  const imageOffsets: number[] = [];
  let binSize = geometryChunks.reduce((sum, bytes) => sum + bytes.length, 0);
  binSize = pad4(binSize);
  for (const image of imageBytes) {
    imageOffsets.push(binSize);
    binSize = pad4(binSize + image.length);
  }
  const bin = new Uint8Array(binSize);
  let offset = 0;
  const bufferViews: Array<Record<string, number>> = [];
  for (const bytes of geometryChunks) {
    bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: bytes.length });
    bin.set(bytes, offset);
    offset += bytes.length;
  }
  for (let i = 0; i < imageBytes.length; i += 1) {
    const image = imageBytes[i]!;
    const imageOffset = imageOffsets[i]!;
    bufferViews.push({ buffer: 0, byteOffset: imageOffset, byteLength: image.length });
    bin.set(image, imageOffset);
  }

  const json = {
    asset: { version: '2.0', generator: 'Terra PBR texture adapter fixture' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ mesh: 0 }],
    meshes: [{ primitives: [{
      attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 },
      indices: 3,
      material: 0,
      mode: 4,
    }] }],
    materials: [{
      pbrMetallicRoughness: {
        metallicFactor: 0.8,
        roughnessFactor: 0.5,
        ...(options.baseColorSharesMrTexture ? { baseColorTexture: { index: 0 } } : {}),
        ...(options.includeMetallicRoughness === false ? {} : { metallicRoughnessTexture: { index: 0 } }),
      },
      ...(options.includeNormal === false ? {} : { normalTexture: { index: 1, scale: 0.5 } }),
      ...(options.includeOcclusion === false ? {} : { occlusionTexture: { index: 2, strength: 0.25 } }),
      alphaMode: 'OPAQUE',
    }],
    textures: [{ source: 0, sampler: 0 }, { source: 1, sampler: 1 }, { source: 2, sampler: 2 }],
    samplers: [
      { magFilter: 9728, minFilter: 9728, wrapS: 33071, wrapT: 33071 },
      { magFilter: 9729, minFilter: 9729, wrapS: 33648, wrapT: 33071 },
      { magFilter: 9728, minFilter: 9729, wrapS: 10497, wrapT: 10497 },
    ],
    images: [
      { bufferView: 4, mimeType: 'image/png' },
      { bufferView: 5, mimeType: 'image/png' },
      { bufferView: 6, mimeType: 'image/png' },
    ],
    buffers: [{ byteLength: bin.length }],
    bufferViews,
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-0.8, -0.8, 0], max: [0.8, 0.8, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(json));
  const jsonLength = pad4(jsonBytes.length);
  const binLength = pad4(bin.length);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(jsonBytes, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(bin, binHeader + 8);
  return glb;
}

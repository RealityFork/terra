export interface StaticRendererGlbOptions {
  readonly baseColor?: readonly [number, number, number, number];
  readonly alphaMode?: 'OPAQUE' | 'MASK' | 'BLEND';
  readonly doubleSided?: boolean;
  readonly animation?: boolean;
  readonly texture?: boolean;
  readonly textureColor?: readonly [number, number, number, number];
  readonly textureSlot?: 'baseColor' | 'metallicRoughness' | 'normal' | 'emissive';
  readonly texCoord?: number;
  readonly minFilter?: number;
}

function pad4(length: number): number {
  return (length + 3) & ~3;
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
  const crcInput = new Uint8Array(typeBytes.byteLength + data.byteLength);
  crcInput.set(typeBytes);
  crcInput.set(data, typeBytes.byteLength);
  view.setUint32(8 + data.byteLength, crc32(crcInput), false);
  return chunk;
}

function png2x2(color: readonly [number, number, number, number]): Uint8Array {
  const raw = new Uint8Array(18);
  for (let y = 0; y < 2; y += 1) {
    const row = y * 9;
    raw[row] = 0;
    for (let x = 0; x < 2; x += 1) raw.set(color, row + 1 + x * 4);
  }
  const adlerA = raw.reduce((sum, value) => (sum + value) % 65521, 1);
  const adlerB = raw.reduce((sum, value, index) => (sum + (raw.length - index) * value) % 65521, raw.length % 65521);
  const zlib = new Uint8Array(2 + 5 + raw.length + 4);
  zlib.set([0x78, 0x01, 0x01, raw.length, 0, (~raw.length) & 0xff, 0xff], 0);
  zlib.set(raw, 7);
  const zlibView = new DataView(zlib.buffer);
  zlibView.setUint32(zlib.byteLength - 4, ((adlerB << 16) | adlerA) >>> 0, false);

  const ihdr = new Uint8Array(13);
  const ihdrView = new DataView(ihdr.buffer);
  ihdrView.setUint32(0, 2, false);
  ihdrView.setUint32(4, 2, false);
  ihdr.set([8, 6, 0, 0, 0], 8);
  const signature = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10]);
  const chunks = [pngChunk('IHDR', ihdr), pngChunk('IDAT', zlib), pngChunk('IEND', new Uint8Array())];
  const result = new Uint8Array(signature.byteLength + chunks.reduce((sum, chunk) => sum + chunk.byteLength, 0));
  let offset = 0;
  result.set(signature, offset); offset += signature.byteLength;
  for (const chunk of chunks) { result.set(chunk, offset); offset += chunk.byteLength; }
  return result;
}

/** Two transformed nodes share one indexed mesh; useful for renderer A/B tests. */
export function buildStaticRendererGlb(options: StaticRendererGlbOptions = {}): Uint8Array {
  const positions = new Float32Array([-0.8, -0.7, 0, 0.8, -0.7, 0, 0, 0.8, 0]);
  const normals = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const uvs = new Float32Array([0, 0, 1, 0, 0.5, 1]);
  const indices = new Uint16Array([0, 1, 2]);
  const image = options.texture ? png2x2(options.textureColor ?? [255, 255, 255, 255]) : undefined;
  const imageOffset = pad4(positions.byteLength + normals.byteLength + uvs.byteLength + indices.byteLength);
  const geometryBytes = positions.byteLength + normals.byteLength + uvs.byteLength + indices.byteLength;
  const bin = new Uint8Array(image ? imageOffset + image.byteLength : geometryBytes);
  bin.set(new Uint8Array(positions.buffer), 0);
  bin.set(new Uint8Array(normals.buffer), positions.byteLength);
  bin.set(new Uint8Array(uvs.buffer), positions.byteLength + normals.byteLength);
  bin.set(new Uint8Array(indices.buffer), positions.byteLength + normals.byteLength + uvs.byteLength);
  if (image) bin.set(image, imageOffset);

  const attributes: Record<string, number> = { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 };
  const pbr: Record<string, unknown> = {
    baseColorFactor: options.baseColor ?? [0.8, 0.25, 0.12, 1],
    metallicFactor: 0.05,
    roughnessFactor: 0.7,
  };
  const material: Record<string, unknown> = {
    pbrMetallicRoughness: pbr,
    alphaMode: options.alphaMode ?? 'OPAQUE',
    doubleSided: options.doubleSided ?? false,
  };
  const textureInfo = { index: 0, ...(options.texCoord === undefined ? {} : { texCoord: options.texCoord }) };
  if (image) {
    const textureSlot = options.textureSlot ?? 'baseColor';
    if (textureSlot === 'baseColor') pbr.baseColorTexture = textureInfo;
    else if (textureSlot === 'metallicRoughness') pbr.metallicRoughnessTexture = textureInfo;
    else material[textureSlot === 'normal' ? 'normalTexture' : 'emissiveTexture'] = textureInfo;
  }

  const document: Record<string, unknown> = {
    asset: { version: '2.0', generator: 'Terra static renderer fixture' },
    scene: 0,
    scenes: [{ nodes: [0, 1] }],
    nodes: [
      { mesh: 0, translation: [-0.35, 0, 0] },
      { mesh: 0, translation: [0.35, 0, 0], scale: [-1, 1, 1] },
    ],
    meshes: [{
      primitives: [{
        attributes,
        indices: 3,
        material: 0,
        mode: 4,
      }],
    }],
    materials: [material],
    buffers: [{ byteLength: bin.byteLength }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positions.byteLength },
      { buffer: 0, byteOffset: positions.byteLength, byteLength: normals.byteLength },
      { buffer: 0, byteOffset: positions.byteLength + normals.byteLength, byteLength: uvs.byteLength },
      { buffer: 0, byteOffset: positions.byteLength + normals.byteLength + uvs.byteLength, byteLength: indices.byteLength },
      ...(image ? [{ buffer: 0, byteOffset: imageOffset, byteLength: image.byteLength }] : []),
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: 3, type: 'VEC3', min: [-0.8, -0.7, 0], max: [0.8, 0.8, 0] },
      { bufferView: 1, componentType: 5126, count: 3, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: 3, type: 'VEC2' },
      { bufferView: 3, componentType: 5123, count: 3, type: 'SCALAR' },
    ],
  };
  if (image) {
    document.images = [{ bufferView: 4, mimeType: 'image/png' }];
    document.textures = [{ source: 0, ...(options.minFilter === undefined ? {} : { sampler: 0 }) }];
    if (options.minFilter !== undefined) document.samplers = [{ minFilter: options.minFilter }];
  }
  if (options.animation) document.animations = [{}];

  const json = new TextEncoder().encode(JSON.stringify(document));
  const jsonLength = pad4(json.byteLength);
  const binLength = pad4(bin.byteLength);
  const totalLength = 12 + 8 + jsonLength + 8 + binLength;
  const glb = new Uint8Array(totalLength);
  const view = new DataView(glb.buffer);
  view.setUint32(0, 0x46546c67, true);
  view.setUint32(4, 2, true);
  view.setUint32(8, totalLength, true);
  view.setUint32(12, jsonLength, true);
  view.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + jsonLength);
  glb.set(json, 20);
  const binHeader = 20 + jsonLength;
  view.setUint32(binHeader, binLength, true);
  view.setUint32(binHeader + 4, 0x004e4942, true);
  glb.set(bin, binHeader + 8);
  return glb;
}

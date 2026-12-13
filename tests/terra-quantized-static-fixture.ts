/** Self-authored quantized triangle with padded VEC3 attributes and a dequantizing node. */
export function quantizedStaticFixture(options: { required?: boolean; wrongBounds?: boolean; tangent?: boolean; morph?: boolean; normalUnsigned?: boolean; missingStride?: boolean; quantUv?: boolean; unnormalized?: boolean; positionType?: 5120 | 5121 | 5122 | 5123 } = {}): Uint8Array {
  const bin = new Uint8Array(36);
  const view = new DataView(bin.buffer);
  const type = options.positionType ?? 5122;
  const minimum = type === 5120 ? -128 : type === 5122 ? -32768 : 0;
  const maximum = type === 5120 ? 127 : type === 5121 ? 255 : type === 5122 ? 32767 : 65535;
  const positions = [[minimum, 0, 0], [maximum, 0, 0], [0, maximum, 0]];
  positions.forEach((vertex, i) => vertex.forEach((value, c) => {
    if (type === 5120) view.setInt8(i * 8 + c, value);
    else if (type === 5121) view.setUint8(i * 8 + c, value);
    else if (type === 5122) view.setInt16(i * 8 + c * 2, value, true);
    else view.setUint16(i * 8 + c * 2, value, true);
  }));
  for (let i = 0; i < 3; i++) bin.set([0, 64, 127, 0], 24 + i * 4);
  const doc: any = {
    asset: { version: '2.0' }, extensionsUsed: ['KHR_mesh_quantization'],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [{ buffer: 0, byteOffset: 0, byteLength: 24, byteStride: 8 },
      { buffer: 0, byteOffset: 24, byteLength: 12, byteStride: 4 }],
    accessors: [{ bufferView: 0, componentType: type, normalized: !options.unnormalized, count: 3, type: 'VEC3',
      min: [options.wrongBounds ? minimum + 1 : minimum, 0, 0], max: [maximum, maximum, 0] },
      { bufferView: 1, componentType: options.normalUnsigned ? 5121 : 5120, normalized: true, count: 3, type: 'VEC3' }],
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1 }, ...(options.morph ? { targets: [{ POSITION: 0 }] } : {}) }] }],
    nodes: [{ mesh: 0, translation: [10, 0, 0], scale: [2, 3, 1] }], scenes: [{ nodes: [0] }], scene: 0,
  };
  if (options.required !== false) doc.extensionsRequired = ['KHR_mesh_quantization'];
  if (options.missingStride) delete doc.bufferViews[0].byteStride;
  if (options.quantUv) {
    doc.accessors.push({ bufferView: 1, componentType: 5120, normalized: true, count: 3, type: 'VEC2' });
    doc.meshes[0].primitives[0].attributes.TEXCOORD_0 = 2;
  }
  if (options.tangent) {
    doc.accessors.push({ bufferView: 1, componentType: 5120, normalized: true, count: 3, type: 'VEC4' });
    doc.meshes[0].primitives[0].attributes.TANGENT = 2;
  }
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const jsonLength = (json.length + 3) & ~3;
  const bytes = new Uint8Array(12 + 8 + jsonLength + 8 + bin.length);
  const header = new DataView(bytes.buffer);
  header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true); header.setUint32(8, bytes.length, true);
  header.setUint32(12, jsonLength, true); header.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + jsonLength); bytes.set(json, 20);
  header.setUint32(20 + jsonLength, bin.length, true); header.setUint32(24 + jsonLength, 0x004e4942, true);
  bytes.set(bin, 28 + jsonLength);
  return bytes;
}

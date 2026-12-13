/** Deterministic shared grid: 5,000 triangles × 1,024 instances = 5,120,000 triangle-instances. */
export function buildPublicGpuLodScaleGlb(): Uint8Array {
  const side = 51, instancesPerSide = 32;
  const vertexCount = side * side;
  const indexCount = (side - 1) * (side - 1) * 6;
  const positionBytes = vertexCount * 12;
  const normalOffset = positionBytes;
  const uvOffset = normalOffset + positionBytes;
  const indexOffset = uvOffset + vertexCount * 8;
  const binary = new Uint8Array(indexOffset + indexCount * 4);
  const view = new DataView(binary.buffer);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) {
    const vertex = y * side + x;
    view.setFloat32(vertex * 12, (x - 25) / 5, true);
    view.setFloat32(vertex * 12 + 4, (y - 25) / 5, true);
    view.setFloat32(vertex * 12 + 8, 0, true);
    view.setFloat32(normalOffset + vertex * 12 + 8, 1, true);
    view.setFloat32(uvOffset + vertex * 8, x / 50, true);
    view.setFloat32(uvOffset + vertex * 8 + 4, y / 50, true);
  }
  let offset = indexOffset;
  const put = (value: number) => { view.setUint32(offset, value, true); offset += 4; };
  for (let y = 0; y < side - 1; y++) for (let x = 0; x < side - 1; x++) {
    const a = y * side + x, b = a + 1, d = a + side, c = d + 1;
    for (const index of [a, b, c, a, c, d]) put(index);
  }
  const nodes = Array.from({ length: instancesPerSide ** 2 }, (_, index) => ({
    mesh: 0, translation: [((index % instancesPerSide) - 15.5) * 12,
      (Math.floor(index / instancesPerSide) - 15.5) * 12, -500],
  }));
  const document = {
    asset: { version: '2.0', generator: 'Terra public LOD scale fixture' },
    scene: 0, scenes: [{ nodes: nodes.map((_, index) => index) }], nodes,
    meshes: [{ primitives: [{ attributes: { POSITION: 0, NORMAL: 1, TEXCOORD_0: 2 }, indices: 3, material: 0 }] }],
    materials: [{ pbrMetallicRoughness: { baseColorFactor: [0.7, 0.45, 0.25, 1], metallicFactor: 0, roughnessFactor: 0.7 } }],
    buffers: [{ byteLength: binary.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: positionBytes },
      { buffer: 0, byteOffset: normalOffset, byteLength: positionBytes },
      { buffer: 0, byteOffset: uvOffset, byteLength: vertexCount * 8 },
      { buffer: 0, byteOffset: indexOffset, byteLength: indexCount * 4 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: vertexCount, type: 'VEC3', min: [-5, -5, 0], max: [5, 5, 0] },
      { bufferView: 1, componentType: 5126, count: vertexCount, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: vertexCount, type: 'VEC2' },
      { bufferView: 3, componentType: 5125, count: indexCount, type: 'SCALAR' },
    ],
  };
  const json = new TextEncoder().encode(JSON.stringify(document));
  const padded = Math.ceil(json.length / 4) * 4;
  const glb = new Uint8Array(28 + padded + binary.length);
  const header = new DataView(glb.buffer);
  header.setUint32(0, 0x46546c67, true); header.setUint32(4, 2, true); header.setUint32(8, glb.length, true);
  header.setUint32(12, padded, true); header.setUint32(16, 0x4e4f534a, true);
  glb.fill(0x20, 20, 20 + padded); glb.set(json, 20);
  header.setUint32(20 + padded, binary.length, true); header.setUint32(24 + padded, 0x004e4942, true);
  glb.set(binary, 28 + padded);
  return glb;
}

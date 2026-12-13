import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildPbrUv0LodFixtureGlb } from './terra-pbr-uv0-lod-fixture.ts';

/** Two planar receiver instances and raised casters, one mirrored; receiver admits reduced LOD. */
export function lodShadowFixture(): Uint8Array {
  const source = parseGLB(buildPbrUv0LodFixtureGlb());
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  const sourceBytes = new Uint8Array(source.bin.slice(0));
  const sourceView = new DataView(sourceBytes.buffer);
  const receiver = doc.meshes[0].primitives[0];
  const attr = receiver.attributes;
  for (const [name, width, values] of [
    ['POSITION', 3, null], ['NORMAL', 3, [0, 0, 1]], ['TANGENT', 4, [1, 0, 0, 1]],
  ] as const) {
    const accessor = doc.accessors[attr[name]], view = doc.bufferViews[accessor.bufferView];
    const start = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0), stride = view.byteStride ?? width * 4;
    for (let i = 0; i < accessor.count; i++) {
      if (name === 'POSITION') sourceView.setFloat32(start + i * stride + 8, 0, true);
      else for (let c = 0; c < width; c++) sourceView.setFloat32(start + i * stride + c * 4, values![c]!, true);
    }
    if (name === 'POSITION') { accessor.min[2] = 0; accessor.max[2] = 0; }
  }
  const positions = new Float32Array([-1,-1,2, 1,-1,2, 1,1,2, -1,1,2]);
  const normals = new Float32Array(12), tangents = new Float32Array(16), uvs = new Float32Array(8);
  for (let i = 0; i < 4; i++) { normals.set([0,0,1], i*3); tangents.set([1,0,0,1], i*4); uvs.set([(positions[i*3]!+1)/2,(positions[i*3+1]!+1)/2], i*2); }
  const parts: Uint8Array[] = [sourceBytes]; let length = sourceBytes.length;
  const attribute = (data: Float32Array, type: string) => {
    const offset = Math.ceil(length / 4) * 4;
    if (offset > length) parts.push(new Uint8Array(offset - length));
    parts.push(new Uint8Array(data.buffer)); length = offset + data.byteLength;
    doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: data.byteLength, target: 34962 });
    doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: 4, type });
    return doc.accessors.length - 1;
  };
  const caster = { POSITION: attribute(positions, 'VEC3'), NORMAL: attribute(normals, 'VEC3'),
    TANGENT: attribute(tangents, 'VEC4'), TEXCOORD_0: attribute(uvs, 'VEC2') };
  doc.accessors[caster.POSITION].min = [-1,-1,2]; doc.accessors[caster.POSITION].max = [1,1,2];
  const indices = new Uint32Array([0, 1, 2, 0, 2, 3]);
  const indexOffset = Math.ceil(length / 4) * 4;
  if (indexOffset > length) parts.push(new Uint8Array(indexOffset - length));
  parts.push(new Uint8Array(indices.buffer)); length = indexOffset + indices.byteLength;
  doc.bufferViews.push({ buffer: 0, byteOffset: indexOffset, byteLength: indices.byteLength, target: 34963 });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5125, count: 6, type: 'SCALAR' });
  doc.meshes[0].primitives[1] = { attributes: caster, indices: doc.accessors.length - 1, material: 1, mode: 4 };
  const ao = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNkYGD4/5+BgQEACQkCAPNTu5AAAAAASUVORK5CYII='), c => c.charCodeAt(0));
  const aoOffset = Math.ceil(length / 4) * 4;
  if (aoOffset > length) parts.push(new Uint8Array(aoOffset - length));
  parts.push(ao); length = aoOffset + ao.byteLength;
  doc.bufferViews.push({ buffer: 0, byteOffset: aoOffset, byteLength: ao.byteLength });
  doc.images[0] = { bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' };
  // Two physically usable +Z tangent-space normals, so direct light is measurable.
  const normalMap = Uint8Array.from(atob('iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNsaPj/P43hLAMAFbkEM64skEUAAAAASUVORK5CYII='), c => c.charCodeAt(0));
  const normalOffset = Math.ceil(length / 4) * 4;
  if (normalOffset > length) parts.push(new Uint8Array(normalOffset - length));
  parts.push(normalMap); length = normalOffset + normalMap.byteLength;
  doc.bufferViews.push({ buffer: 0, byteOffset: normalOffset, byteLength: normalMap.byteLength });
  doc.images[1] = { bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' };
  doc.samplers = [{ minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  for (const texture of doc.textures) texture.sampler = 0;
  doc.materials[0].pbrMetallicRoughness.metallicFactor = 0;
  doc.materials[0].pbrMetallicRoughness.roughnessFactor = 0.8;
  doc.nodes[0].translation = [-3, 0, -18];
  doc.nodes[1].translation = [7, 0, -60]; doc.nodes[1].scale = [-1, 1, 1];
  const binary = new Uint8Array(Math.ceil(length / 4) * 4);
  let cursor = 0; for (const part of parts) { binary.set(part, cursor); cursor += part.byteLength; }
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const out = new Uint8Array(28 + padded + binary.length), view = new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true); view.setUint32(4,2,true); view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true); view.setUint32(16,0x4e4f534a,true);
  out.fill(32,20,20+padded); out.set(json,20);
  view.setUint32(20+padded,binary.length,true); view.setUint32(24+padded,0x004e4942,true);
  out.set(binary,28+padded);
  return out;
}

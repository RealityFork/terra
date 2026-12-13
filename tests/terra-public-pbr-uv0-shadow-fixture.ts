import { parseGLB } from '../src/terra/gltf/glb.ts';
import { normalUv1Fixture } from './terra-public-normal-uv1-fixture.ts';

export type ShadowUvVariant = 'transformed' | 'normal-identity' | 'ao-identity' | 'ao-zero';
const NORMAL_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNsaPj/P43hLAMAFbkEM64skEUAAAAASUVORK5CYII=';
const AO_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNkYGD4/5+BgQEACQkCAPNTu5AAAAAASUVORK5CYII=';

/** Large receiver and a smaller raised caster; light from +X/+Z casts a visible offset shadow. */
export function shadowUvFixture(variant: ShadowUvVariant): Uint8Array {
  const source = parseGLB(normalUv1Fixture('uv1'));
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  const positions = new Float32Array([-0.2,-0.3,0.5, 0.2,-0.3,0.5, 0.2,0.3,0.5,
    -0.2,-0.3,0.5, 0.2,0.3,0.5, -0.2,0.3,0.5]);
  const normals = new Float32Array(18), tangents = new Float32Array(24), uv = new Float32Array(12);
  for (let i = 0; i < 6; i++) { normals.set([0,0,1], i*3); tangents.set([1,0,0,1], i*4); uv.set([(positions[i*3]!+1)/2,(positions[i*3+1]!+1)/2], i*2); }
  const normalPng = Uint8Array.from(atob(NORMAL_PNG), c => c.charCodeAt(0));
  const aoPng = Uint8Array.from(atob(AO_PNG), c => c.charCodeAt(0));
  const parts = [new Uint8Array(source.bin)]; let length = source.bin.byteLength;
  const append = (data: Uint8Array) => {
    const aligned = Math.ceil(length / 4) * 4;
    if (aligned > length) parts.push(new Uint8Array(aligned - length));
    parts.push(new Uint8Array(data)); length = aligned + data.byteLength; return aligned;
  };
  const attribute = (array: Float32Array, type: string) => {
    const offset = append(new Uint8Array(array.buffer));
    doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: array.byteLength, target: 34962 });
    doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: 6, type });
    return doc.accessors.length - 1;
  };
  const attributes = { POSITION: attribute(positions, 'VEC3'), NORMAL: attribute(normals, 'VEC3'),
    TANGENT: attribute(tangents, 'VEC4'), TEXCOORD_0: attribute(uv, 'VEC2') };
  doc.accessors[attributes.POSITION].min = [Math.fround(-0.2), Math.fround(-0.3), 0.5];
  doc.accessors[attributes.POSITION].max = [Math.fround(0.2), Math.fround(0.3), 0.5];
  doc.meshes[0].primitives.push({ attributes, material: 0, mode: 4 });
  const appendImage = (png: Uint8Array) => {
    const offset = append(png);
    doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: png.byteLength });
    return { bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' };
  };
  doc.images = [appendImage(normalPng), appendImage(aoPng)];
  doc.samplers = [{ minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  doc.textures = [{ source: 0, sampler: 0 }, { source: 1, sampler: 0 }];
  const transform = (off: boolean) => ({ KHR_texture_transform: { offset: [off ? 0 : 0.5, 0] } });
  doc.materials[0] = {
    pbrMetallicRoughness: { baseColorFactor: [0.5,0.5,0.5,1], metallicFactor: 0, roughnessFactor: 1 },
    emissiveFactor: [0.02,0.02,0.02],
    normalTexture: { index: 0, texCoord: 0, extensions: transform(variant === 'normal-identity') },
    occlusionTexture: { index: 1, texCoord: 0, strength: variant === 'ao-zero' ? 0 : 1,
      extensions: transform(variant === 'ao-identity') },
  };
  const binary = new Uint8Array(Math.ceil(length / 4) * 4);
  let cursor = 0;
  for (const part of parts) { binary.set(part, cursor); cursor += part.byteLength; }
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const out = new Uint8Array(28 + padded + binary.length), view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, out.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  out.fill(32, 20, 20 + padded); out.set(json, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  out.set(binary, 28 + padded);
  return out;
}

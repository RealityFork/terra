import { parseGLB } from '../src/terra/gltf/glb.ts';
import { normalUv1Fixture } from './terra-public-normal-uv1-fixture.ts';

export type AoUv1Variant = 'uv1' | 'reference' | 'wrong-uv' | 'no-transform' | 'white';
const AO_PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAEUlEQVR4nGNkYGD4/5+BgQEACQkCAPNTu5AAAAAASUVORK5CYII=';

/** 2x1 linear AO texture: RGBA black and red=255; UV0/UV1 differ by half a wrap. */
export function aoUv1Fixture(variant: AoUv1Variant): Uint8Array {
  const source = parseGLB(normalUv1Fixture('uv1'));
  if (!source.bin) throw new Error('Fixture binary missing');
  const doc = structuredClone(source.json) as Record<string, any>;
  const attrs = doc.meshes[0].primitives[0].attributes;
  if (variant === 'reference') attrs.TEXCOORD_0 = attrs.TEXCOORD_1;
  const coordinateSet = variant === 'reference' || variant === 'wrong-uv' ? 0 : 1;
  const png = Uint8Array.from(atob(AO_PNG), char => char.charCodeAt(0));
  const offset = Math.ceil(source.bin.byteLength / 4) * 4;
  const binary = new Uint8Array(Math.ceil((offset + png.length) / 4) * 4);
  binary.set(new Uint8Array(source.bin)); binary.set(png, offset);
  doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: png.length });
  doc.images = [{ bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' }];
  doc.samplers = [{ minFilter: 9728, magFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  doc.textures = [{ source: 0, sampler: 0 }];
  doc.materials[0] = {
    pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 1 },
    emissiveFactor: [0.02, 0.02, 0.02],
    occlusionTexture: {
      index: 0, texCoord: 0, strength: variant === 'white' ? 0 : 1,
      extensions: { KHR_texture_transform: { texCoord: coordinateSet, ...(variant === 'no-transform' ? {} : { offset: [0.125, 0] }) } },
    },
  };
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

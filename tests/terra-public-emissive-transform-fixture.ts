import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';

export type EmissiveTransformVariant = 'transformed' | 'reference' | 'untransformed';

/** Same embedded PNG and geometry; the reference bakes the offset into UV0. */
export function emissiveTransformFixture(variant: EmissiveTransformVariant): Uint8Array {
  const source = parseGLB(buildViewerPbrTextureUvFixtureGlb());
  if (!source.bin) throw new Error('Fixture binary is missing');
  const doc = structuredClone(source.json) as Record<string, any>;
  const binary = new Uint8Array(source.bin.slice(0));
  const attributes = doc.meshes[0].primitives[0].attributes;
  const accessor = doc.accessors[attributes.TEXCOORD_0];
  const uvView = doc.bufferViews[accessor.bufferView];
  if (variant === 'reference') {
    const data = new DataView(binary.buffer, binary.byteOffset, binary.byteLength);
    const offset = (uvView.byteOffset ?? 0) + (accessor.byteOffset ?? 0);
    for (let vertex = 0; vertex < accessor.count; vertex++) {
      const x = offset + vertex * 8;
      data.setFloat32(x, data.getFloat32(x, true) + 0.5, true);
    }
  }
  doc.materials[0] = {
    pbrMetallicRoughness: { baseColorFactor: [0, 0, 0, 1], metallicFactor: 0, roughnessFactor: 1 },
    emissiveFactor: [1, 1, 1],
    emissiveTexture: { index: 1, texCoord: 0, ...(variant === 'transformed'
      ? { extensions: { KHR_texture_transform: { offset: [0.5, 0] } } } : {}) },
  };
  doc.samplers = [{ magFilter: 9728, minFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  for (const texture of doc.textures) texture.sampler = 0;
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.byteLength / 4) * 4;
  const output = new Uint8Array(28 + padded + binary.byteLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, output.byteLength, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(32, 20, 20 + padded); output.set(json, 20);
  view.setUint32(20 + padded, binary.byteLength, true); view.setUint32(24 + padded, 0x004e4942, true);
  output.set(binary, 28 + padded);
  return output;
}

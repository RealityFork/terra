import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';

const AO_PNG = {
  0: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAX+XDSwAAAABJRU5ErkJggg==',
 128: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNoYGD4DwADBAGAC4PIFAAAAABJRU5ErkJggg==',
 255: 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==',
} as const;

/** Static OPAQUE triangle with an embedded 1x1 linear AO R texel. */
export function diffuseIblFixture(red: 0 | 128 | 255, strength: 0 | 1): Uint8Array {
  const source = parseGLB(buildViewerPbrTextureUvFixtureGlb());
  if (!source.bin) throw new Error('Fixture binary missing');
  const doc = structuredClone(source.json) as Record<string, any>;
  const png = Uint8Array.from(atob(AO_PNG[red]), char => char.charCodeAt(0));
  const align = (n: number) => Math.ceil(n / 4) * 4;
  const offset = align(source.bin.byteLength);
  const binary = new Uint8Array(align(offset + png.byteLength));
  binary.set(new Uint8Array(source.bin)); binary.set(png, offset);
  doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: png.byteLength });
  doc.images = [{ bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' }];
  doc.samplers = [{ minFilter: 9728, magFilter: 9728 }];
  doc.textures = [{ source: 0, sampler: 0 }];
  doc.materials = [{
    pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 1 },
    emissiveFactor: [0.02, 0.02, 0.02],
    occlusionTexture: { index: 0, texCoord: 0, strength },
  }];
  delete doc.extensionsUsed;
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = align(json.length);
  const output = new Uint8Array(28 + padded + binary.length), view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, output.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(32, 20, 20 + padded); output.set(json, 20);
  view.setUint32(20 + padded, binary.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  output.set(binary, 28 + padded);
  return output;
}

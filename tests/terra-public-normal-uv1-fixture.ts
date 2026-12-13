import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';

export type NormalUv1Variant = 'uv1' | 'reference' | 'wrong-uv' | 'no-transform' | 'occlusion-uv0';

/** The reference sources the same normal coordinates through UV0, without changing geometry or texture. */
export function normalUv1Fixture(variant: NormalUv1Variant): Uint8Array {
  const source = parseGLB(buildViewerPbrTextureUvFixtureGlb());
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  const primitive = doc.meshes[0].primitives[0];
  const normalValues = new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]);
  const tangentValues = new Float32Array([1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1]);
  const offset = Math.ceil(source.bin.byteLength / 4) * 4;
  const binary = new Uint8Array(offset + normalValues.byteLength + tangentValues.byteLength);
  binary.set(new Uint8Array(source.bin));
  binary.set(new Uint8Array(normalValues.buffer), offset);
  binary.set(new Uint8Array(tangentValues.buffer), offset + normalValues.byteLength);
  const normalView = doc.bufferViews.length;
  doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: normalValues.byteLength, target: 34962 });
  const tangentView = doc.bufferViews.length;
  doc.bufferViews.push({ buffer: 0, byteOffset: offset + normalValues.byteLength, byteLength: tangentValues.byteLength, target: 34962 });
  primitive.attributes.NORMAL = doc.accessors.length;
  doc.accessors.push({ bufferView: normalView, componentType: 5126, count: 3, type: 'VEC3' });
  primitive.attributes.TANGENT = doc.accessors.length;
  doc.accessors.push({ bufferView: tangentView, componentType: 5126, count: 3, type: 'VEC4' });

  // Reuse the fixture's 2x2 image: UV0 and UV1 differ by half a texture.
  const normalCoord = variant === 'reference' || variant === 'wrong-uv' ? 0 : 1;
  if (variant === 'reference') primitive.attributes.TEXCOORD_0 = primitive.attributes.TEXCOORD_1;
  const transform = variant === 'no-transform' ? undefined : { offset: [0.125, 0], scale: [1, 1] };
  doc.materials[0] = {
    pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 1 },
    normalTexture: { index: 1, texCoord: normalCoord, ...(transform ? { extensions: { KHR_texture_transform: transform } } : {}) },
    occlusionTexture: { index: 0, texCoord: variant === 'occlusion-uv0' ? 0 : 1, strength: 1 },
  };
  doc.samplers = [{ magFilter: 9728, minFilter: 9728, wrapS: 10497, wrapT: 10497 }];
  for (const texture of doc.textures) texture.sampler = 0;
  doc.buffers[0].byteLength = binary.byteLength;
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const jsonLength = Math.ceil(json.byteLength / 4) * 4;
  const output = new Uint8Array(28 + jsonLength + binary.byteLength);
  const view = new DataView(output.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, output.length, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  output.fill(0x20, 20, 20 + jsonLength); output.set(json, 20);
  view.setUint32(20 + jsonLength, binary.length, true); view.setUint32(24 + jsonLength, 0x004e4942, true);
  output.set(binary, 28 + jsonLength);
  return output;
}

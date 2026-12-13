import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerTextureTransformFixtureGlb } from './support/terra/fixtures/viewer-texture-transform-fixture.ts';
import { quantizedStaticFixture } from './terra-quantized-static-fixture.ts';

/** Combine the quantized triangle with a real embedded image and FLOAT UV0. */
export function quantizedTexturedFixture(): Uint8Array {
  const geometry = parseGLB(quantizedStaticFixture());
  const texture = parseGLB(buildViewerTextureTransformFixtureGlb());
  if (!geometry.bin || !texture.bin) throw new Error('Fixture binary missing');
  const doc = structuredClone(geometry.json) as any;
  const textureDoc = texture.json as any;
  const imageView = textureDoc.bufferViews[textureDoc.images[0].bufferView];
  const imageBytes = texture.bin.subarray(imageView.byteOffset ?? 0, (imageView.byteOffset ?? 0) + imageView.byteLength);
  const uv = new Float32Array([0, 0, 1, 0, 0, 1]);
  const uvOffset = (geometry.bin.length + 3) & ~3;
  const imageOffset = (uvOffset + uv.byteLength + 3) & ~3;
  const bin = new Uint8Array((imageOffset + imageBytes.length + 3) & ~3);
  bin.set(geometry.bin); bin.set(new Uint8Array(uv.buffer), uvOffset); bin.set(imageBytes, imageOffset);
  doc.buffers[0].byteLength = bin.length;
  doc.bufferViews.push({ buffer: 0, byteOffset: uvOffset, byteLength: uv.byteLength });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: 3, type: 'VEC2' });
  doc.meshes[0].primitives[0].attributes.TEXCOORD_0 = doc.accessors.length - 1;
  doc.meshes[0].primitives[0].material = 0;
  doc.bufferViews.push({ buffer: 0, byteOffset: imageOffset, byteLength: imageBytes.length });
  doc.images = [{ bufferView: doc.bufferViews.length - 1, mimeType: 'image/png' }];
  doc.samplers = textureDoc.samplers; doc.textures = textureDoc.textures; doc.materials = textureDoc.materials;
  doc.extensionsUsed = ['KHR_mesh_quantization', 'KHR_texture_transform'];
  doc.extensionsRequired = ['KHR_mesh_quantization', 'KHR_texture_transform'];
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

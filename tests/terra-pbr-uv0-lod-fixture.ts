import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerNormalOcclusionTextureUvFixtureGlb } from './support/terra/fixtures/viewer-normal-occlusion-texture-uv-fixture.ts';
import { buildMixedSmallPrimitiveGlb } from './terra-attribute-aware-lod-multi-primitive-fixture.ts';

/** Two instances and materials: one reducible charted mesh, one single source triangle. */
export function buildPbrUv0LodFixtureGlb(): Uint8Array {
  const geometry = parseGLB(buildMixedSmallPrimitiveGlb());
  const textures = parseGLB(buildViewerNormalOcclusionTextureUvFixtureGlb());
  if (!geometry.bin || !textures.bin) throw new Error('missing fixture BIN');
  const doc = structuredClone(geometry.json) as Record<string, any>;
  const tex = textures.json as Record<string, any>;
  const normalAccessor = doc.accessors[doc.meshes[0].primitives[0].attributes.NORMAL];
  const normalView = doc.bufferViews[normalAccessor.bufferView];
  const source = new DataView(geometry.bin.buffer, geometry.bin.byteOffset, geometry.bin.byteLength);
  const tangents = new Float32Array(normalAccessor.count * 4);
  for (let i = 0; i < normalAccessor.count; i++) {
    const offset = (normalView.byteOffset ?? 0) + (normalAccessor.byteOffset ?? 0) + i * (normalView.byteStride ?? 12);
    const nx = source.getFloat32(offset, true), nz = source.getFloat32(offset + 8, true);
    const len = Math.hypot(nx, nz);
    if (!(len > 0)) throw new Error('fixture normal has no valid tangent');
    tangents.set([nz / len, 0, -nx / len, 1], i * 4);
  }
  const parts: Uint8Array[] = [geometry.bin];
  let length = geometry.bin.length;
  const append = (value: Uint8Array): number => {
    const aligned = Math.ceil(length / 4) * 4;
    if (aligned !== length) parts.push(new Uint8Array(aligned - length));
    parts.push(value); length = aligned + value.length;
    return aligned;
  };
  const tangentOffset = append(new Uint8Array(tangents.buffer));
  doc.bufferViews.push({ buffer: 0, byteOffset: tangentOffset, byteLength: tangents.byteLength, target: 34962 });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: normalAccessor.count, type: 'VEC4' });
  for (const primitive of doc.meshes[0].primitives) primitive.attributes.TANGENT = doc.accessors.length - 1;
  doc.images = tex.images.map((image: any) => {
    const view = tex.bufferViews[image.bufferView];
    const start = view.byteOffset ?? 0;
    const offset = append(textures.bin!.subarray(start, start + view.byteLength));
    doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: view.byteLength });
    return { bufferView: doc.bufferViews.length - 1, mimeType: image.mimeType };
  });
  doc.textures = structuredClone(tex.textures);
  doc.extensionsUsed = ['KHR_texture_transform'];
  const material = tex.materials[0];
  doc.materials[0].normalTexture = structuredClone(material.normalTexture);
  doc.materials[0].occlusionTexture = structuredClone(material.occlusionTexture);
  doc.nodes[1].scale = [-1, 1, 1];
  const binary = new Uint8Array(Math.ceil(length / 4) * 4);
  let cursor = 0;
  for (const part of parts) { binary.set(part, cursor); cursor += part.length; }
  doc.buffers[0].byteLength = binary.length;
  const encoded = new TextEncoder().encode(JSON.stringify(doc));
  const jsonLength = Math.ceil(encoded.length / 4) * 4;
  const out = new Uint8Array(28 + jsonLength + binary.length), view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, out.length, true);
  view.setUint32(12, jsonLength, true); view.setUint32(16, 0x4e4f534a, true);
  out.fill(0x20, 20, 20 + jsonLength); out.set(encoded, 20);
  view.setUint32(20 + jsonLength, binary.length, true); view.setUint32(24 + jsonLength, 0x004e4942, true);
  out.set(binary, 28 + jsonLength);
  return out;
}

import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildPbrUv0LodFixtureGlb } from './terra-pbr-uv0-lod-fixture.ts';

export type Uv0UnderUv1Slot = 'baseColor' | 'metallicRoughness' | 'emissive' | 'normal' | 'occlusion';
export interface Uv0UnderUv1FixtureOptions {
  readonly slot?: Uv0UnderUv1Slot;
  readonly coreTexCoord?: 0 | 1;
  /** Undefined leaves the extension without a texCoord override. */
  readonly overrideTexCoord?: 0 | 1;
}

/** Five transformed texture slots and a distinct UV1 stream, with one selectable effective UV set. */
export function uv0UnderUv1LodFixture(options: Uv0UnderUv1FixtureOptions = {}): Uint8Array {
  const source = parseGLB(buildPbrUv0LodFixtureGlb());
  if (!source.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(source.json) as Record<string, any>;
  const primitive = doc.meshes[0].primitives[0];
  const accessor = doc.accessors[primitive.attributes.TEXCOORD_0];
  const view = doc.bufferViews[accessor.bufferView];
  if (accessor.componentType !== 5126 || accessor.type !== 'VEC2') throw new Error('Expected Float32 UV0');
  const input = new DataView(source.bin.buffer, source.bin.byteOffset, source.bin.byteLength);
  const uv1 = new Float32Array(accessor.count * 2);
  for (let i = 0; i < accessor.count; i++) {
    const offset = (view.byteOffset ?? 0) + (accessor.byteOffset ?? 0) + i * (view.byteStride ?? 8);
    uv1[i * 2] = input.getFloat32(offset, true) + .31;
    uv1[i * 2 + 1] = input.getFloat32(offset + 4, true) + .23;
  }
  const offset = Math.ceil(source.bin.length / 4) * 4;
  const bin = new Uint8Array(offset + uv1.byteLength);
  bin.set(source.bin); bin.set(new Uint8Array(uv1.buffer), offset);
  doc.bufferViews.push({ buffer: 0, byteOffset: offset, byteLength: uv1.byteLength, target: 34962 });
  doc.accessors.push({ bufferView: doc.bufferViews.length - 1, componentType: 5126, count: accessor.count, type: 'VEC2' });
  for (const item of doc.meshes[0].primitives) item.attributes.TEXCOORD_1 = doc.accessors.length - 1;
  doc.buffers[0].byteLength = bin.length;
  const info = (index: number, x: number, y: number) => ({
    index, texCoord: 0, extensions: { KHR_texture_transform: { offset: [x, y], scale: [1, 1] } },
  });
  const material = doc.materials[0];
  const pbr = material.pbrMetallicRoughness;
  pbr.baseColorTexture = info(0, .11, .03);
  pbr.metallicRoughnessTexture = info(0, .22, .06);
  pbr.metallicFactor = .6; pbr.roughnessFactor = .8;
  material.emissiveTexture = info(1, .33, .09);
  material.emissiveFactor = [.08, .08, .08];
  material.normalTexture = { ...info(1, .44, .12), scale: .8 };
  material.occlusionTexture = { ...info(1, .55, .15), strength: 1 };
  const slots: Record<Uv0UnderUv1Slot, any> = {
    baseColor: pbr.baseColorTexture, metallicRoughness: pbr.metallicRoughnessTexture,
    emissive: material.emissiveTexture, normal: material.normalTexture, occlusion: material.occlusionTexture,
  };
  if (options.slot) {
    const selected = slots[options.slot];
    selected.texCoord = options.coreTexCoord ?? 0;
    if (options.overrideTexCoord !== undefined) selected.extensions.KHR_texture_transform.texCoord = options.overrideTexCoord;
  }
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const result = new Uint8Array(28 + padded + bin.length), output = new DataView(result.buffer);
  output.setUint32(0, 0x46546c67, true); output.setUint32(4, 2, true); output.setUint32(8, result.length, true);
  output.setUint32(12, padded, true); output.setUint32(16, 0x4e4f534a, true);
  result.fill(32, 20, 20 + padded); result.set(json, 20);
  output.setUint32(20 + padded, bin.length, true); output.setUint32(24 + padded, 0x004e4942, true);
  result.set(bin, 28 + padded);
  return result;
}

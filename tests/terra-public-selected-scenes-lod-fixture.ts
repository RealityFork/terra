import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

/** One shared blue instance and one red/green instance, selected by glTF scene. */
export function selectedScenesLodFixture(): Uint8Array {
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  if (!source.bin) throw new Error('Missing fixture binary');
  const doc = structuredClone(source.json) as Record<string, any>;
  const primitive = doc.meshes[0].primitives[0];
  doc.materials = [
    { pbrMetallicRoughness: { baseColorFactor: [.05, .08, 1, 1], metallicFactor: 0, roughnessFactor: 1 } },
    { pbrMetallicRoughness: { baseColorFactor: [1, .04, .03, 1], metallicFactor: 0, roughnessFactor: 1 } },
    { pbrMetallicRoughness: { baseColorFactor: [.03, 1, .04, 1], metallicFactor: 0, roughnessFactor: 1 } },
  ];
  doc.meshes = [0, 1, 2].map(material => ({ primitives: [{ ...primitive, material }] }));
  doc.nodes = [
    { mesh: 0, translation: [0, -5, -14], scale: [.5, .5, 1] },
    { mesh: 1, translation: [-4, 2, -14], scale: [.5, .5, 1] },
    { mesh: 2, translation: [4, 2, -14], scale: [.5, .5, 1] },
  ];
  doc.scenes = [{ nodes: [0, 1] }, { nodes: [0, 2] }];
  doc.scene = 0;
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + source.bin.length), view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  view.setUint32(20 + padded, source.bin.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(source.bin, 28 + padded);
  return bytes;
}

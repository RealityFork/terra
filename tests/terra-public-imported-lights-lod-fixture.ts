import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildSharedAttributeAwareLodGlb } from './terra-attribute-aware-lod-import-fixture.ts';

/** Same geometry and scene in each case; only the imported point light changes. */
export function importedLightsLodFixture(lightX: number, intensity: number): Uint8Array {
  const source = parseGLB(buildSharedAttributeAwareLodGlb());
  if (!source.bin) throw new Error('Missing fixture binary');
  const doc = structuredClone(source.json) as Record<string, any>;
  doc.nodes[0].translation = [-4, 0, -18];
  doc.nodes[1].translation = [4, 0, -18];
  // The local grid spans [-5.5,5.5]; these instances must not overlap at equal depth.
  doc.nodes[0].scale = [.65, .65, 1];
  doc.nodes[1].scale = [.65, .65, 1];
  doc.extensionsUsed = ['KHR_lights_punctual'];
  doc.extensionsRequired = ['KHR_lights_punctual'];
  doc.extensions = { KHR_lights_punctual: { lights: [{ type: 'point', intensity }] } };
  doc.nodes.push({ translation: [lightX, 1, -12], extensions: { KHR_lights_punctual: { light: 0 } } });
  doc.scenes[0].nodes.push(doc.nodes.length - 1);
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + source.bin.length), view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  view.setUint32(20 + padded, source.bin.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(source.bin, 28 + padded);
  return bytes;
}

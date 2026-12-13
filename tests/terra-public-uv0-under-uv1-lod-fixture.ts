import { parseGLB } from '../src/terra/gltf/glb.ts';
import { uv0UnderUv1LodFixture, type Uv0UnderUv1Slot } from './terra-uv0-under-uv1-lod-fixture.ts';

export type UvLodControl = 'baseline' | 'no-base-texture' | 'flat-normal' | 'base-uv1' | 'normal-uv1' | 'occlusion-uv1';

/** The same geometry, environment and imported point light for each independent material control. */
export function uv0UnderUv1LodGpuFixture(control: UvLodControl = 'baseline'): Uint8Array {
  const slot: Uv0UnderUv1Slot | undefined = control === 'base-uv1' ? 'baseColor'
    : control === 'normal-uv1' ? 'normal' : control === 'occlusion-uv1' ? 'occlusion' : undefined;
  const parsed = parseGLB(uv0UnderUv1LodFixture(slot ? { slot, coreTexCoord: 0, overrideTexCoord: 1 } : {}));
  if (!parsed.bin) throw new Error('Missing fixture BIN');
  const doc = structuredClone(parsed.json) as Record<string, any>;
  doc.nodes[0].translation = [-4,0,-18]; doc.nodes[1].translation = [4,0,-18];
  doc.nodes[0].scale = [.65,.65,1]; doc.nodes[1].scale = [.65,.65,1];
  if (control === 'no-base-texture') delete doc.materials[0].pbrMetallicRoughness.baseColorTexture;
  if (control === 'flat-normal') doc.materials[0].normalTexture.scale = 0;
  doc.extensionsUsed = [...new Set([...(doc.extensionsUsed ?? []), 'KHR_lights_punctual'])];
  doc.extensions = { ...doc.extensions, KHR_lights_punctual: { lights: [{ type:'point', intensity:150 }] } };
  doc.nodes.push({ translation:[0,1,-12], extensions:{ KHR_lights_punctual:{ light:0 } } });
  doc.scenes[0].nodes.push(doc.nodes.length - 1);
  const json = new TextEncoder().encode(JSON.stringify(doc)), padded = Math.ceil(json.length / 4) * 4;
  const bytes = new Uint8Array(28 + padded + parsed.bin.length), view = new DataView(bytes.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, bytes.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true);
  bytes.fill(32, 20, 20 + padded); bytes.set(json, 20);
  view.setUint32(20 + padded, parsed.bin.length, true); view.setUint32(24 + padded, 0x004e4942, true);
  bytes.set(parsed.bin, 28 + padded);
  return bytes;
}

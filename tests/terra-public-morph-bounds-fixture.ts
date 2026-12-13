import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildMorphSkinPntAnimatedGlb } from './support/terra/fixtures/gltf-morph-skin-pnt-animation-fixture.ts';

/** Existing animated triangle, with a translated parent shared by mesh and joint. */
export function morphBoundsFixture(): Uint8Array {
  const source = parseGLB(buildMorphSkinPntAnimatedGlb({ normalMap: true }));
  if (!source.bin) throw new Error('Missing fixture buffer');
  const doc = structuredClone(source.json) as Record<string, any>;
  const parent = doc.nodes.length;
  doc.nodes.push({ translation: [2, 1, 0], children: [0, 1] });
  doc.scenes = [{ nodes: [parent] }]; doc.scene = 0;
  const json = new TextEncoder().encode(JSON.stringify(doc));
  const padded = Math.ceil(json.length / 4) * 4, bin = new Uint8Array(source.bin);
  const out = new Uint8Array(28 + padded + bin.length), view = new DataView(out.buffer);
  view.setUint32(0, 0x46546c67, true); view.setUint32(4, 2, true); view.setUint32(8, out.length, true);
  view.setUint32(12, padded, true); view.setUint32(16, 0x4e4f534a, true); out.fill(32, 20, 20 + padded); out.set(json, 20);
  view.setUint32(20 + padded, bin.length, true); view.setUint32(24 + padded, 0x004e4942, true); out.set(bin, 28 + padded);
  return out;
}

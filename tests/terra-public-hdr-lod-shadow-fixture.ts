import { parseGLB } from '../src/terra/gltf/glb.ts';
import { compactReceiverPlaneFixture } from './terra-receiver-plane-fixture.ts';

/** Same scene and source-shadow bounds; numeric variant isolates emissive radiance. */
export function hdrLodShadowFixture(options: { numeric: boolean; back: boolean }): Uint8Array {
  const parsed=parseGLB(compactReceiverPlaneFixture(options.back));
  if(!parsed.bin)throw new Error('Missing fixture binary');
  const doc=structuredClone(parsed.json) as Record<string,any>;
  if(options.numeric) {
    const material=doc.materials[0];
    material.emissiveFactor=[0.25,0.5,1];
    material.extensions={...(material.extensions??{}),KHR_materials_emissive_strength:{emissiveStrength:4}};
    delete material.emissiveTexture;
    delete material.normalTexture;
    delete material.occlusionTexture;
    delete material.pbrMetallicRoughness.baseColorTexture;
    delete material.pbrMetallicRoughness.metallicRoughnessTexture;
    material.pbrMetallicRoughness.baseColorFactor=[0,0,0,1];
    material.pbrMetallicRoughness.metallicFactor=1;
    doc.extensionsUsed=[...new Set([...(doc.extensionsUsed??[]),'KHR_materials_emissive_strength'])];
    doc.extensionsRequired=[...new Set([...(doc.extensionsRequired??[]),'KHR_materials_emissive_strength'])];
  }
  const json=new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(json.length/4)*4, bin=new Uint8Array(parsed.bin);
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);
  return out;
}

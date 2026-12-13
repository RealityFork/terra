import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

export type FactorFamily = 'ior-clearcoat' | 'ior-specular' | 'ior-specular-clearcoat';
export interface FactorSettings { ior: number; specular: number; clearcoat: number; }

/** Identical geometry, factors vary while each selected extension route stays active. */
export function hdrFactorFixture(family: FactorFamily, factors: FactorSettings): Uint8Array {
  const source=parseGLB(buildStaticRendererGlb({baseColor:[.15,.15,.15,1]}));
  if(!source.bin)throw new Error('Missing geometry');
  const doc=structuredClone(source.json) as Record<string,any>;
  doc.scenes=[{nodes:[0]}];doc.nodes=[{mesh:0}];
  const material=doc.materials[0];material.pbrMetallicRoughness.metallicFactor=0;
  material.pbrMetallicRoughness.roughnessFactor=.55;
  const ext:Record<string,unknown>={KHR_materials_ior:{ior:factors.ior}};
  if(family!=='ior-clearcoat')ext.KHR_materials_specular={specularFactor:factors.specular};
  if(family!=='ior-specular')ext.KHR_materials_clearcoat={clearcoatFactor:factors.clearcoat,clearcoatRoughnessFactor:.55};
  material.extensions=ext;doc.extensionsUsed=Object.keys(ext);doc.extensionsRequired=Object.keys(ext);
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=(json.length+3)&~3,bin=new Uint8Array(source.bin);
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

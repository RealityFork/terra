import { parseGLB } from '../src/terra/gltf/glb.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';

export type Uv1Control = 'baseline' | 'wrong-base' | 'wrong-ao' | 'no-transform' | 'ao-off';
/** One reducible UV1 material and a separate UV0 source-only primitive. */
export function uv1LodFixture(control:Uv1Control = 'baseline'):Uint8Array {
  const parsed=parseGLB(uv0UnderUv1LodGpuFixture());
  if(!parsed.bin)throw new Error('Missing BIN');
  const doc=structuredClone(parsed.json) as Record<string,any>;
  const mat=doc.materials[0], base=mat.pbrMetallicRoughness.baseColorTexture, ao=mat.occlusionTexture;
  base.texCoord=0; ao.texCoord=0;
  base.extensions.KHR_texture_transform.texCoord=control==='wrong-base'?0:1;
  ao.extensions.KHR_texture_transform.texCoord=control==='wrong-ao'?0:1;
  if(control==='no-transform'){ base.extensions.KHR_texture_transform.offset=[0,0]; ao.extensions.KHR_texture_transform.offset=[0,0]; }
  if(control==='ao-off')ao.strength=0;
  const json=new TextEncoder().encode(JSON.stringify(doc)), padded=Math.ceil(json.length/4)*4;
  const bytes=new Uint8Array(28+padded+parsed.bin.length), view=new DataView(bytes.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);
  bytes.fill(32,20,20+padded);bytes.set(json,20);
  view.setUint32(20+padded,parsed.bin.length,true);view.setUint32(24+padded,0x004e4942,true);bytes.set(parsed.bin,28+padded);
  return bytes;
}

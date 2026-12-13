import { parseGLB } from '../src/terra/gltf/glb.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';

/** Four separated instances: double/front, double/back, mirrored double/back, single/back. */
export function normalUv1LodFixture(options:{disableNormal?:boolean;wrongUv?:boolean;noTransform?:boolean}={}):Uint8Array {
  const source=parseGLB(uv0UnderUv1LodGpuFixture('normal-uv1'));if(!source.bin)throw new Error('Missing BIN');
  const doc=structuredClone(source.json) as Record<string,any>;
  const material=structuredClone(doc.materials[0]);material.doubleSided=true;
  if(options.disableNormal)material.normalTexture.scale=0;
  if(options.wrongUv)material.normalTexture.extensions.KHR_texture_transform.texCoord=0;
  if(options.noTransform)material.normalTexture.extensions.KHR_texture_transform.offset=[0,0];
  const single=structuredClone(material);single.doubleSided=false;
  doc.materials=[material,single];
  const prim=doc.meshes[0].primitives[0];
  doc.meshes=[{primitives:[{...structuredClone(prim),material:0}]},{primitives:[{...structuredClone(prim),material:1}]}];
  doc.nodes=[
    {mesh:0,translation:[-5,5,-30],scale:[.5,.5,.5]},
    {mesh:0,translation:[5,5,-30],scale:[.5,.5,.5],rotation:[0,1,0,0]},
    {mesh:0,translation:[-5,-5,-30],scale:[-.5,.5,.5],rotation:[0,1,0,0]},
    {mesh:1,translation:[5,-5,-30],scale:[.5,.5,.5],rotation:[0,1,0,0]}
  ];
  doc.nodes.push({translation:[0,1,-24],extensions:{KHR_lights_punctual:{light:0}}});
  doc.scenes=[{nodes:[0,1,2,3,4]}];doc.scene=0;
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=(json.length+3)&~3,bin=new Uint8Array(source.bin);
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

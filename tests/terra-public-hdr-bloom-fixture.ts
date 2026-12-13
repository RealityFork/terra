import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildStaticRendererGlb } from './terra-static-glb-renderer-fixture.ts';

/** Two opaque emissive triangles: a dark full-frame receiver and a small foreground marker. */
export function hdrBloomFixture(bright:boolean):Uint8Array {
  const source=parseGLB(buildStaticRendererGlb());
  if(!source.bin)throw new Error('Missing fixture BIN');
  const doc=structuredClone(source.json) as Record<string,any>;
  const background={pbrMetallicRoughness:{baseColorFactor:[0,0,0,1],metallicFactor:0,roughnessFactor:1},
    emissiveFactor:[.03,.03,.03],alphaMode:'OPAQUE',doubleSided:false};
  const marker={pbrMetallicRoughness:{baseColorFactor:[0,0,0,1],metallicFactor:0,roughnessFactor:1},
    emissiveFactor:bright?[1,.25,.125]:[.03,.03,.03],alphaMode:'OPAQUE',doubleSided:false,
    ...(bright?{extensions:{KHR_materials_emissive_strength:{emissiveStrength:4}}}:{})};
  doc.materials=[background,marker];
  const p=doc.meshes[0].primitives[0];
  doc.meshes=[{primitives:[{...structuredClone(p),material:0}]},{primitives:[{...structuredClone(p),material:1}]}];
  doc.nodes=[{mesh:0,translation:[0,0,.1],scale:[8,8,1]},{mesh:1,translation:[0,0,-.1],scale:[.1,.1,1]}];
  doc.scenes=[{nodes:[0,1]}];doc.scene=0;
  if(bright){doc.extensionsUsed=['KHR_materials_emissive_strength'];doc.extensionsRequired=['KHR_materials_emissive_strength'];}
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=(json.length+3)&~3,bin=new Uint8Array(source.bin);
  const out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

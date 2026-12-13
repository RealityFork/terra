import { parseGLB } from '../src/terra/gltf/glb.ts';
import { lodShadowFixture } from './terra-public-lod-shadow-fixture.ts';

/** Existing planar source-shadow scene plus spatially separated sidedness panels. */
export function mixedSidedShadowFixture(options:{reverseCaster?:boolean}={}): Uint8Array {
 const source=parseGLB(lodShadowFixture());if(!source.bin)throw new Error('Missing BIN');
 const doc=structuredClone(source.json) as Record<string,any>;
 const single=doc.materials[0], double=structuredClone(single);double.doubleSided=true;
 doc.materials.push(double);const doubleIndex=doc.materials.length-1;
 const primitive=doc.meshes[0].primitives[0];
 doc.meshes.push({primitives:[{...structuredClone(primitive),material:doubleIndex}]});
 const doubleMesh=doc.meshes.length-1;
 doc.meshes.push({primitives:[{...structuredClone(primitive),material:0}]});
 const singleMesh=doc.meshes.length-1;
 const panels=[
  {mesh:doubleMesh,translation:[5,7,-30],scale:[.22,.22,.22]},
  {mesh:doubleMesh,translation:[10,7,-30],rotation:[0,1,0,0],scale:[.22,.22,.22]},
  {mesh:doubleMesh,translation:[5,-7,-30],rotation:[0,1,0,0],scale:[-.22,.22,.22]},
  {mesh:singleMesh,translation:[10,-7,-30],rotation:[0,1,0,0],scale:[.22,.22,.22]},
 ];
 for(const panel of panels){doc.scenes[0].nodes.push(doc.nodes.length);doc.nodes.push(panel);}
 const bin=new Uint8Array(source.bin);
 if(options.reverseCaster){
  const accessor=doc.accessors[doc.meshes[0].primitives[1].indices],bufferView=doc.bufferViews[accessor.bufferView];
  if(accessor.componentType!==5125||accessor.count!==6)throw new Error('Unexpected caster indices');
  const data=new DataView(bin.buffer),start=(bufferView.byteOffset??0)+(accessor.byteOffset??0);
  for(let i=0;i<6;i+=3){const a=data.getUint32(start+(i+1)*4,true),b=data.getUint32(start+(i+2)*4,true);data.setUint32(start+(i+1)*4,b,true);data.setUint32(start+(i+2)*4,a,true);}
 }
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4;
 const out=new Uint8Array(28+padded+source.bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
 view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
 view.setUint32(20+padded,source.bin.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

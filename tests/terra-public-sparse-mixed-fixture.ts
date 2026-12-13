import {parseGLB} from '../src/terra/gltf/glb.ts';
import {publicSparseMultiMrFixture} from './terra-public-sparse-multi-mr-fixture.ts';

/** Synthetic separate double-sided opaque and alpha-blended draws, outside receiver ROI. */
export function publicSparseMixedFixture(base:Uint8Array,mr:Uint8Array,blendAlpha=.65):Uint8Array{
 const input=parseGLB(publicSparseMultiMrFixture(base,mr,{receiverMetallic:1,donorMetallic:1}));if(!input.bin)throw Error('missing BIN');
 const doc=structuredClone(input.json) as Record<string,any>;
 const data=new Float32Array([
  -.55,1.3,.2, .55,1.3,.2, 0,2.1,.2,
  -.55,-1.9,.3, .55,-1.9,.3, 0,-1.05,.3,
  0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,0,1,
  .125,.5, .125,.5, .125,.5, .125,.5, .125,.5, .125,.5]);
 const idx=new Uint16Array([0,1,2,3,4,5]),offset=input.bin.length,idxOffset=offset+data.byteLength;
 const length=Math.ceil((idxOffset+idx.byteLength)/4)*4,bin=new Uint8Array(length);bin.set(input.bin);bin.set(new Uint8Array(data.buffer),offset);bin.set(new Uint8Array(idx.buffer),idxOffset);
 function accessor(byteOffset:number,byteLength:number,componentType:number,count:number,type:string,extra:Record<string,unknown>={}){doc.bufferViews.push({buffer:0,byteOffset,byteLength});doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType,count,type,...extra});return doc.accessors.length-1;}
 const pos=accessor(offset,72,5126,6,'VEC3',{min:[-.55,-1.9,.2],max:[.55,2.1,.3]}),normal=accessor(offset+72,72,5126,6,'VEC3'),uv=accessor(offset+144,48,5126,6,'VEC2');
 const opaqueIdx=accessor(idxOffset,6,5123,3,'SCALAR'),blendIdx=accessor(idxOffset+6,6,5123,3,'SCALAR');
 const opaque=structuredClone(doc.materials[0]);opaque.doubleSided=true;doc.materials.push(opaque);const opaqueMaterial=doc.materials.length-1;
 const blend=structuredClone(doc.materials[0]);blend.alphaMode='BLEND';blend.pbrMetallicRoughness.baseColorFactor=[.8,.7,.6,blendAlpha];doc.materials.push(blend);const blendMaterial=doc.materials.length-1;
 doc.meshes[0].primitives.push({attributes:{POSITION:pos,NORMAL:normal,TEXCOORD_0:uv},indices:opaqueIdx,material:opaqueMaterial},{attributes:{POSITION:pos,NORMAL:normal,TEXCOORD_0:uv},indices:blendIdx,material:blendMaterial});
 doc.buffers[0].byteLength=bin.length;const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+size+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,bin.length,true);view.setUint32(24+size,0x004e4942,true);bytes.set(bin,28+size);return bytes;
}

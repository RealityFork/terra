import {parseGLB} from '../src/terra/gltf/glb.ts';
import {publicSparseMultiTexturedFixture} from './terra-public-sparse-multi-textured-fixture.ts';

/** Same synthetic 131 triangles and two base-color materials. One real linear
 * metallic-roughness image is shared; factors separately control receiver and
 * donor. Blue belongs to the supplied PNG; G is kept constant across cases. */
export function publicSparseMultiMrFixture(basePng:Uint8Array,mrPng:Uint8Array,options:{
 readonly receiverMetallic:number;readonly donorMetallic:number;readonly blocked?:boolean;readonly normalPng?:Uint8Array;
}):Uint8Array{
 if(!mrPng.length)throw Error('missing MR PNG');
 const input=parseGLB(publicSparseMultiTexturedFixture(basePng,{blocked:options.blocked}));if(!input.bin)throw Error('missing BIN');
 const doc=structuredClone(input.json) as Record<string,any>,offset=input.bin.length,padded=Math.ceil(mrPng.length/4)*4,normal=options.normalPng;
 if(normal&&!normal.length)throw Error('missing normal PNG');
 const bin=new Uint8Array(offset+padded+(normal?Math.ceil(normal.length/4)*4:0));
 bin.set(input.bin);bin.set(mrPng,offset);doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:mrPng.length});
 doc.images.push({bufferView:doc.bufferViews.length-1,mimeType:'image/png'});doc.textures.push({source:doc.images.length-1,sampler:0});
 if(normal){bin.set(normal,offset+padded);doc.bufferViews.push({buffer:0,byteOffset:offset+padded,byteLength:normal.length});
  doc.images.push({bufferView:doc.bufferViews.length-1,mimeType:'image/png'});doc.textures.push({source:doc.images.length-1,sampler:0});doc.materials[0].normalTexture={index:2};}
 for(const [i,factor] of [options.receiverMetallic,options.donorMetallic].entries()){
  if(!Number.isFinite(factor)||factor<0||factor>1)throw Error('invalid metallic factor');
  doc.materials[i].pbrMetallicRoughness.metallicFactor=factor;doc.materials[i].pbrMetallicRoughness.metallicRoughnessTexture={index:1};
 }
 doc.buffers[0].byteLength=bin.length;const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+size+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,bin.length,true);view.setUint32(24+size,0x004e4942,true);bytes.set(bin,28+size);return bytes;
}

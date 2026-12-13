import {parseGLB} from '../src/terra/gltf/glb.ts';
import {publicSparseMultiMrFixture} from './terra-public-sparse-multi-mr-fixture.ts';

/** Real glTF COLOR_0, emissive factor, and optional factor-only donor. */
export function publicSparseColorEmissionFixture(base:Uint8Array,mr:Uint8Array,options:{
 readonly emission:number;readonly colorSwap?:boolean;readonly blocked?:boolean;readonly texturedDonor?:boolean;readonly missingDonorUv?:boolean;readonly missingDonorColor?:boolean;
}):Uint8Array{
 const input=parseGLB(publicSparseMultiMrFixture(base,mr,{receiverMetallic:1,donorMetallic:1,blocked:options.blocked}));if(!input.bin)throw Error('missing BIN');
 const doc=structuredClone(input.json) as Record<string,any>,colors=new Float32Array(393*4);
 for(let i=0;i<393;i++)colors.set([1,1,1,1],i*4);
 for(let i=65*3;i<66*3;i++)colors.set([.5,1,.25,1],i*4);
 const a=options.colorSwap?[[1,0,0,1],[1,0,0,1],[1,0,0,1]]:[[1,0,0,1],[0,1,0,1],[0,0,1,1]];
 for(let i=0;i<3;i++)colors.set(a[i]!, (129*3+i)*4);
 const offset=input.bin.length,bin=new Uint8Array(offset+colors.byteLength);bin.set(input.bin);bin.set(new Uint8Array(colors.buffer),offset);
 doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:colors.byteLength});doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:5126,count:393,type:'VEC4'});
 for(const primitive of doc.meshes[0].primitives)primitive.attributes.COLOR_0=doc.accessors.length-1;
 if(options.missingDonorColor)delete doc.meshes[0].primitives[1].attributes.COLOR_0;
 doc.materials[1].emissiveFactor=[options.emission,options.emission*.5,options.emission*.25];
 if(!options.texturedDonor)delete doc.materials[1].pbrMetallicRoughness.baseColorTexture;
 if(options.missingDonorUv){delete doc.meshes[0].primitives[1].attributes.TEXCOORD_0;delete doc.materials[1].pbrMetallicRoughness.metallicRoughnessTexture;}
 doc.buffers[0].byteLength=bin.length;const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+size+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,bin.length,true);view.setUint32(24+size,0x004e4942,true);bytes.set(bin,28+size);return bytes;
}

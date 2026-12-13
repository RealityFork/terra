import {parseGLB} from '../src/terra/gltf/glb.ts';
import {publicSparseMultiFixture} from './terra-public-sparse-fixture.ts';

/** Two real textured glTF materials, shared image with distinct donor UV.
 * Receiver original triangle 65 is in primitive 0, donor triangle 0 and
 * blocker triangle 1 are in primitive 1; no scene asset is modified. */
export function publicSparseMultiTexturedFixture(png:Uint8Array,options:{blocked?:boolean;wrongDonor?:boolean}={}):Uint8Array {
 if(!png.length)throw Error('missing PNG');
 const input=parseGLB(publicSparseMultiFixture(options.blocked??false));if(!input.bin)throw Error('missing BIN');
 const doc=structuredClone(input.json) as Record<string,any>,uv=new Float32Array(393*2);
 for(let vertex=0;vertex<393;vertex++){uv[vertex*2]=vertex<129*3?.125:options.wrongDonor?.625:.375;uv[vertex*2+1]=.5;}
 const imageOffset=input.bin.length+uv.byteLength,padded=Math.ceil(png.length/4)*4,bin=new Uint8Array(imageOffset+padded);
 bin.set(input.bin);bin.set(new Uint8Array(uv.buffer),input.bin.length);bin.set(png,imageOffset);
 doc.bufferViews.push({buffer:0,byteOffset:input.bin.length,byteLength:uv.byteLength});const uvView=doc.bufferViews.length-1;
 doc.bufferViews.push({buffer:0,byteOffset:imageOffset,byteLength:png.length});const imageView=doc.bufferViews.length-1;
 doc.accessors.push({bufferView:uvView,componentType:5126,count:393,type:'VEC2'});const uvAccessor=doc.accessors.length-1;
 doc.accessors[2].count=129*3;
 doc.accessors.push({bufferView:2,byteOffset:129*3*2,componentType:5123,count:6,type:'SCALAR'});const secondIndices=doc.accessors.length-1;
 doc.samplers=[{magFilter:9728,minFilter:9728,wrapS:10497,wrapT:10497}];doc.images=[{bufferView:imageView,mimeType:'image/png'}];doc.textures=[{source:0,sampler:0}];
 doc.materials[0].pbrMetallicRoughness.baseColorTexture={index:0};
 const donor=structuredClone(doc.materials[0]);donor.pbrMetallicRoughness.baseColorFactor=[.2,.9,.3,1];doc.materials.push(donor);
 doc.meshes[0].primitives=[{attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:uvAccessor},indices:2,material:0},
  {attributes:{POSITION:0,NORMAL:1,TEXCOORD_0:uvAccessor},indices:secondIndices,material:1}];
 doc.buffers[0].byteLength=bin.length;
 const json=new TextEncoder().encode(JSON.stringify(doc)),size=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+size+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,size,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+size);bytes.set(json,20);view.setUint32(20+size,bin.length,true);view.setUint32(24+size,0x004e4942,true);bytes.set(bin,28+size);return bytes;
}

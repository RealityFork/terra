import {parseGLB} from '../src/terra/gltf/glb.ts';
import {publicWorldGiBounceFixture} from './terra-public-world-gi-bounce-fixture.ts';
/** Same physically checked two triangles with deliberately different UV0s. */
export function worldGiTexturedFixture(pngBytes?:Uint8Array,control:{offset?:number;donorUv?:number;donorMaterial?:boolean}={}):Uint8Array {
 const parsed=parseGLB(publicWorldGiBounceFixture());if(!parsed.bin)throw Error('missing BIN');
 const doc=structuredClone(parsed.json) as Record<string,any>;
 const uvs=[new Float32Array([.125,.5,.125,.5,.125,.5]),new Float32Array([control.donorUv??.375,.5,control.donorUv??.375,.5,control.donorUv??.375,.5])];
 const baseLength=parsed.bin.length+uvs.reduce((sum,u)=>sum+u.byteLength,0),imageOffset=Math.ceil(baseLength/4)*4;
 const bin=new Uint8Array(imageOffset+(pngBytes?Math.ceil(pngBytes.length/4)*4:0));bin.set(parsed.bin);
 let offset=parsed.bin.length;
 for(let i=0;i<uvs.length;i++){
  const uv=uvs[i]!;bin.set(new Uint8Array(uv.buffer),offset);
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:uv.byteLength});doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:5126,count:3,type:'VEC2'});
  doc.meshes[0].primitives[i].attributes.TEXCOORD_0=doc.accessors.length-1;offset+=uv.byteLength;
 }
 doc.buffers[0].byteLength=bin.length;doc.samplers=[{magFilter:9728,minFilter:9728,wrapS:10497,wrapT:10497}];doc.textures=[{source:0,sampler:0}];
 if(pngBytes){if(!pngBytes.length)throw Error('empty PNG');bin.set(pngBytes,imageOffset);doc.bufferViews.push({buffer:0,byteOffset:imageOffset,byteLength:pngBytes.length});doc.images=[{bufferView:doc.bufferViews.length-1,mimeType:'image/png'}];}
 else doc.images=[{uri:'surface.png'}];
 doc.extensionsUsed=['KHR_texture_transform'];doc.materials[0].pbrMetallicRoughness.baseColorTexture={index:0,extensions:{KHR_texture_transform:{offset:[control.offset??.25,0]}}};
 if(control.donorMaterial){const donor=structuredClone(doc.materials[0]);donor.pbrMetallicRoughness.baseColorFactor=[.2,.9,.3,1];donor.pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform.offset=[0,0];doc.materials.push(donor);doc.meshes[0].primitives[1].material=1;}
 const json=new TextEncoder().encode(JSON.stringify(doc)),pad=Math.ceil(json.length/4)*4,bytes=new Uint8Array(28+pad+bin.length),view=new DataView(bytes.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,bytes.length,true);view.setUint32(12,pad,true);view.setUint32(16,0x4e4f534a,true);
 bytes.fill(32,20,20+pad);bytes.set(json,20);view.setUint32(20+pad,bin.length,true);view.setUint32(24+pad,0x004e4942,true);bytes.set(bin,28+pad);return bytes;
}

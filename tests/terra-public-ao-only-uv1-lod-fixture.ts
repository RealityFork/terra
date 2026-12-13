import { parseGLB } from '../src/terra/gltf/glb.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';
import { aoUv1Fixture } from './terra-public-ao-uv1-fixture.ts';

export type AoOnlyLodVariant='uv1'|'reference'|'off'|'missing'|'malformed'|'requires-uv0';
/** Reducible chart + source-only triangle, with only UV1 AO and a real black/white R texture. */
export function aoOnlyUv1LodFixture(variant:AoOnlyLodVariant='uv1'):Uint8Array {
 const source=parseGLB(uv0UnderUv1LodGpuFixture()),aoSource=parseGLB(aoUv1Fixture('uv1'));
 if(!source.bin||!aoSource.bin)throw new Error('Missing fixture BIN');
 const doc=structuredClone(source.json) as Record<string,any>,aoDoc=aoSource.json as Record<string,any>;
 const image=aoDoc.images[0],imageView=aoDoc.bufferViews[image.bufferView];
 const png=aoSource.bin.subarray(imageView.byteOffset??0,(imageView.byteOffset??0)+imageView.byteLength);
 const imageOffset=Math.ceil(source.bin.length/4)*4,bin=new Uint8Array(Math.ceil((imageOffset+png.length)/4)*4);
 bin.set(source.bin);bin.set(png,imageOffset);doc.buffers[0].byteLength=bin.length;
 doc.bufferViews.push({buffer:0,byteOffset:imageOffset,byteLength:png.length});
 doc.images=[{bufferView:doc.bufferViews.length-1,mimeType:'image/png'}];
 doc.samplers=[{minFilter:9728,magFilter:9728,wrapS:10497,wrapT:10497}];doc.textures=[{source:0,sampler:0}];
 const material=doc.materials[0],pbr=material.pbrMetallicRoughness;
 delete pbr.baseColorTexture;delete pbr.metallicRoughnessTexture;pbr.metallicFactor=0;pbr.roughnessFactor=.8;
 delete material.normalTexture;delete material.emissiveTexture;material.emissiveFactor=[0,0,0];
 material.occlusionTexture={index:0,texCoord:0,strength:variant==='off'?0:1,
  extensions:{KHR_texture_transform:{texCoord:variant==='reference'?0:1,offset:[.125,0]}}};
 for(const primitive of doc.meshes[0].primitives){
  const attrs=primitive.attributes;
  if(variant==='reference'){attrs.TEXCOORD_0=attrs.TEXCOORD_1;delete attrs.TEXCOORD_1;}else delete attrs.TEXCOORD_0;
 }
 const attrs=doc.meshes[0].primitives[0].attributes;
 if(variant==='missing')delete attrs.TEXCOORD_1;
 if(variant==='malformed')doc.accessors[attrs.TEXCOORD_1].type='SCALAR';
 if(variant==='requires-uv0')pbr.baseColorTexture={index:0,texCoord:0};
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4,out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);view.setUint32(12,padded,true);
 view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);view.setUint32(20+padded,bin.length,true);
 view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

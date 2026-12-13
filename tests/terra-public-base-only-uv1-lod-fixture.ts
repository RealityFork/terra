import { parseGLB } from '../src/terra/gltf/glb.ts';
import { aoOnlyUv1LodFixture } from './terra-public-ao-only-uv1-lod-fixture.ts';
import { uv0UnderUv1LodGpuFixture } from './terra-public-uv0-under-uv1-lod-fixture.ts';

export type BaseOnlyLodVariant='core'|'override'|'reference'|'wrong-uv'|'off'|'missing'|'malformed'|'requires-uv0';
/** Reducible, mirrored OPAQUE instances with one base color texture and a UV0 reference. */
export function baseOnlyUv1LodFixture(variant:BaseOnlyLodVariant='override'):Uint8Array{
 const source=parseGLB(aoOnlyUv1LodFixture(variant==='reference'?'reference':'uv1'));
 const original=parseGLB(uv0UnderUv1LodGpuFixture());if(!source.bin)throw new Error('Missing BIN');
 const doc=structuredClone(source.json) as Record<string,any>,old=original.json as Record<string,any>,mat=doc.materials[0],pbr=mat.pbrMetallicRoughness;
 delete mat.occlusionTexture;pbr.baseColorTexture={index:0,texCoord:variant==='core'?1:0,
   extensions:{KHR_texture_transform:{...(variant==='core'?{}:{texCoord:variant==='reference'||variant==='wrong-uv'?0:1}),offset:[.125,0]}}};
 if(variant==='off')delete pbr.baseColorTexture;
 if(variant==='wrong-uv')for(let i=0;i<doc.meshes[0].primitives.length;i++)
   doc.meshes[0].primitives[i].attributes.TEXCOORD_0=old.meshes[0].primitives[i].attributes.TEXCOORD_0;
 const attrs=doc.meshes[0].primitives[0].attributes;
 if(variant==='missing')delete attrs.TEXCOORD_1;
 if(variant==='malformed')doc.accessors[attrs.TEXCOORD_1].type='SCALAR';
 if(variant==='requires-uv0')mat.occlusionTexture={index:0,texCoord:0,strength:1};
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4,out=new Uint8Array(28+padded+source.bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);view.setUint32(12,padded,true);
 view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);view.setUint32(20+padded,source.bin.length,true);
 view.setUint32(24+padded,0x004e4942,true);out.set(source.bin,28+padded);return out;
}

import { parseGLB } from '../src/terra/gltf/glb.ts';
import { mixedSidedShadowFixture } from './terra-public-mixed-sided-lod-shadow-fixture.ts';

export type CombinedUv1Control = 'baseline'|'wrong-base'|'wrong-normal'|'wrong-ao'|'flat-normal'|'ao-off'|'no-transform';
/** UV0 plus offset UV1, authored tangent and separate unchanged UV0-only caster. */
export function combinedUv1ShadowFixture(control:CombinedUv1Control='baseline',reverseCaster=false):Uint8Array {
 const source=parseGLB(mixedSidedShadowFixture({reverseCaster}));if(!source.bin)throw new Error('Missing BIN');
 const doc=structuredClone(source.json) as Record<string,any>,old=source.bin;
 const parts:Uint8Array[]=[old];let length=old.length;
 const cache=new Map<number,number>();
 for(const mesh of doc.meshes)for(const primitive of mesh.primitives){
   if(primitive.material===1)continue;
   const index=primitive.attributes.TEXCOORD_0;
   let uvIndex=cache.get(index);
   if(uvIndex===undefined){
     const a=doc.accessors[index],v=doc.bufferViews[a.bufferView],src=new DataView(old.buffer,old.byteOffset,old.byteLength);
     if(a.componentType!==5126||a.type!=='VEC2')throw new Error('Expected float UV0');
     const uv=new Float32Array(a.count*2);
     for(let i=0;i<a.count;i++){const offset=(v.byteOffset??0)+(a.byteOffset??0)+i*(v.byteStride??8);
       uv[2*i]=src.getFloat32(offset,true)+.31;uv[2*i+1]=src.getFloat32(offset+4,true)+.23;}
     const offset=Math.ceil(length/4)*4;if(offset>length)parts.push(new Uint8Array(offset-length));
     parts.push(new Uint8Array(uv.buffer));length=offset+uv.byteLength;
     doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:uv.byteLength,target:34962});
     doc.accessors.push({bufferView:doc.bufferViews.length-1,componentType:5126,count:a.count,type:'VEC2'});
     uvIndex=doc.accessors.length-1;cache.set(index,uvIndex!);
   }
   primitive.attributes.TEXCOORD_1=uvIndex;
 }
 for(const index of [0,2]){
   const m=doc.materials[index];
   m.pbrMetallicRoughness.baseColorTexture={index:1,texCoord:0,extensions:{KHR_texture_transform:{offset:[.11,.03],texCoord:control==='wrong-base'?0:1}}};
   for(const [key,wrong] of [['normalTexture','wrong-normal'],['occlusionTexture','wrong-ao']] as const){
     const tex=m[key];tex.texCoord=0;tex.extensions??={};tex.extensions.KHR_texture_transform??={};
     tex.extensions.KHR_texture_transform.texCoord=control===wrong?0:1;
     if(control==='no-transform')tex.extensions.KHR_texture_transform.offset=[0,0];
   }
   if(control==='flat-normal')m.normalTexture.scale=0;
   if(control==='ao-off')m.occlusionTexture.strength=0;
   if(control==='no-transform')m.pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform.offset=[0,0];
 }
 const bin=new Uint8Array(Math.ceil(length/4)*4);let cursor=0;for(const part of parts){bin.set(part,cursor);cursor+=part.length;}
 doc.buffers[0].byteLength=bin.length;
 const json=new TextEncoder().encode(JSON.stringify(doc)),padded=Math.ceil(json.length/4)*4,out=new Uint8Array(28+padded+bin.length),view=new DataView(out.buffer);
 view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);view.setUint32(12,padded,true);
 view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);view.setUint32(20+padded,bin.length,true);
 view.setUint32(24+padded,0x004e4942,true);out.set(bin,28+padded);return out;
}

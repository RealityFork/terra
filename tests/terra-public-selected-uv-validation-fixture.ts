import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';
export type SelectedUvVariant='valid'|'texture-off'|'negative-uv'|'bad-texture-index';

/** Two valid glTF scenes; scene 1 selects an unsupported but valid TEXCOORD_2 material. */
export function selectedUvValidationFixture(variant:SelectedUvVariant='valid'):Uint8Array {
  const source=parseGLB(buildViewerPbrTextureUvFixtureGlb());if(!source.bin)throw new Error('Missing BIN');
  const doc=structuredClone(source.json) as Record<string,any>;
  const normal=new Float32Array([0,0,1,0,0,1,0,0,1]),offset=(source.bin.byteLength+3)&~3;
  const binary=new Uint8Array(offset+normal.byteLength);binary.set(new Uint8Array(source.bin));binary.set(new Uint8Array(normal.buffer),offset);
  const viewIndex=doc.bufferViews.length;doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:normal.byteLength,target:34962});
  const normalIndex=doc.accessors.length;doc.accessors.push({bufferView:viewIndex,componentType:5126,count:3,type:'VEC3'});
  const original=doc.meshes[0].primitives[0];
  const attrs={...original.attributes,NORMAL:normalIndex};
  doc.meshes=[{primitives:[{...structuredClone(original),attributes:attrs,material:0}]},
    {primitives:[{...structuredClone(original),attributes:{...attrs,TEXCOORD_2:original.attributes.TEXCOORD_0},material:1}]}];
  const base={baseColorFactor:[1,1,1,1],metallicFactor:0,roughnessFactor:1};
  doc.materials=[{pbrMetallicRoughness:{...base,...(variant==='texture-off'?{}:{baseColorTexture:{index:1,texCoord:0}})}},
    {pbrMetallicRoughness:{...base,baseColorTexture:{index:variant==='bad-texture-index'?99:1,texCoord:variant==='negative-uv'?-1:2}}}];
  doc.samplers=[{magFilter:9728,minFilter:9728,wrapS:10497,wrapT:10497}];for(const texture of doc.textures)texture.sampler=0;
  doc.nodes=[{mesh:0},{mesh:1}];doc.scenes=[{nodes:[0]},{nodes:[1]}];doc.scene=0;
  delete doc.extensionsUsed;doc.buffers[0].byteLength=binary.length;
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=(json.length+3)&~3;
  const out=new Uint8Array(28+padded+binary.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,binary.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(binary,28+padded);return out;
}

import { parseGLB } from '../src/terra/gltf/glb.ts';
import { buildViewerPbrTextureUvFixtureGlb } from './support/terra/fixtures/viewer-pbr-texture-uv-fixture.ts';
export type BaseUv1Variant='uv1'|'reference'|'wrong-uv'|'no-transform'|'missing-uv1';

/** Override texCoord=1 plus transform versus baked transformed UV0; wrong controls retain identical geometry. */
export function baseUv1Fixture(variant:BaseUv1Variant):Uint8Array {
  const source=parseGLB(buildViewerPbrTextureUvFixtureGlb());
  if(!source.bin)throw new Error('Missing binary');
  const doc=structuredClone(source.json) as Record<string,any>, primitive=doc.meshes[0].primitives[0];
  const normals=new Float32Array([0,0,1,0,0,1,0,0,1]);
  const baked=new Float32Array([.625,0,2.625,0,.625,2]);
  const offset=(source.bin.byteLength+3)&~3, binary=new Uint8Array(offset+normals.byteLength+baked.byteLength);
  binary.set(new Uint8Array(source.bin));binary.set(new Uint8Array(normals.buffer),offset);binary.set(new Uint8Array(baked.buffer),offset+normals.byteLength);
  const normalView=doc.bufferViews.length,bakedView=normalView+1;
  doc.bufferViews.push({buffer:0,byteOffset:offset,byteLength:normals.byteLength,target:34962},{buffer:0,byteOffset:offset+normals.byteLength,byteLength:baked.byteLength,target:34962});
  primitive.attributes.NORMAL=doc.accessors.length;doc.accessors.push({bufferView:normalView,componentType:5126,count:3,type:'VEC3'});
  const bakedAccessor=doc.accessors.length;doc.accessors.push({bufferView:bakedView,componentType:5126,count:3,type:'VEC2'});
  if(variant==='reference')primitive.attributes.TEXCOORD_0=bakedAccessor;
  if(variant==='missing-uv1')delete primitive.attributes.TEXCOORD_1;
  const transform=variant==='reference'?undefined:variant==='wrong-uv'?{offset:[.125,0],texCoord:0}:
    {offset:[variant==='no-transform'?0:.125,0],texCoord:1};
  doc.materials=[{pbrMetallicRoughness:{baseColorFactor:[1,1,1,1],metallicFactor:0,roughnessFactor:1,
    baseColorTexture:{index:1,texCoord:0,...(transform?{extensions:{KHR_texture_transform:transform}}:{})}}}];
  doc.samplers=[{magFilter:9728,minFilter:9728,wrapS:10497,wrapT:10497}];
  for(const texture of doc.textures)texture.sampler=0;
  doc.buffers[0].byteLength=binary.byteLength;
  const json=new TextEncoder().encode(JSON.stringify(doc)),padded=(json.length+3)&~3;
  const out=new Uint8Array(28+padded+binary.length),view=new DataView(out.buffer);
  view.setUint32(0,0x46546c67,true);view.setUint32(4,2,true);view.setUint32(8,out.length,true);
  view.setUint32(12,padded,true);view.setUint32(16,0x4e4f534a,true);out.fill(32,20,20+padded);out.set(json,20);
  view.setUint32(20+padded,binary.length,true);view.setUint32(24+padded,0x004e4942,true);out.set(binary,28+padded);return out;
}

import test from 'node:test';
import assert from 'node:assert/strict';
import { inflateSync } from 'node:zlib';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { resolveGltfTextureTransform } from '../src/terra/gltf/materials/gltf-texture-transform.ts';
import { aoOnlyUv1LodFixture, type AoOnlyLodVariant } from './terra-public-ao-only-uv1-lod-fixture.ts';

test('AO-only LOD scenes isolate UV1, source-only primitive and invalid cases',()=>{
 const kinds:AoOnlyLodVariant[]=['uv1','reference','off','missing','malformed','requires-uv0'];
 const options={textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'} as const;
 const uv1=parseStaticSceneGLB(aoOnlyUv1LodFixture('uv1'),undefined,options),reference=parseStaticSceneGLB(aoOnlyUv1LodFixture('reference'),undefined,options);
 assert.deepEqual(reference.primitives[0]!.attributes.TEXCOORD_0!.values,uv1.primitives[0]!.attributes.TEXCOORD_1!.values);
 for(const kind of kinds){
  const data=aoOnlyUv1LodFixture(kind),parsed=parseGLB(data),doc=parsed.json as Record<string,any>,m=doc.materials[0],prims=doc.meshes[0].primitives;
  assert.equal(prims.length,2);assert.equal(doc.nodes.filter((node:any)=>node.mesh!==undefined).length,2);
  assert.equal(prims[0].attributes.TEXCOORD_0!==undefined,kind==='reference');
  assert.equal(prims[0].attributes.TEXCOORD_1===undefined,kind==='missing'||kind==='reference');
  assert.equal(resolveGltfTextureTransform(doc,m.occlusionTexture).texCoord,kind==='reference'?0:1);
  assert.equal(m.occlusionTexture.strength,kind==='off'?0:1);
  assert.equal(m.normalTexture,undefined);assert.equal(m.emissiveTexture,undefined);assert.equal(m.pbrMetallicRoughness.metallicFactor,0);
  assert.equal(m.pbrMetallicRoughness.baseColorTexture!==undefined,kind==='requires-uv0');
  if(kind==='malformed')assert.equal(doc.accessors[prims[0].attributes.TEXCOORD_1].type,'SCALAR');
  if(['uv1','reference','off'].includes(kind)){
   const scene=parseStaticSceneGLB(data,undefined,options);assert.equal(scene.scene.meshInstances.length,2);
   assert.ok(scene.primitives[0]!.indices.length>scene.primitives[1]!.indices.length);
  }
  if(kind==='uv1'){
   const v=doc.bufferViews[doc.images[0].bufferView],png=parsed.bin!.subarray(v.byteOffset,v.byteOffset+v.byteLength);
   const chunks:Uint8Array[]=[];let offset=8;while(offset<png.length){const len=new DataView(png.buffer,png.byteOffset+offset).getUint32(0);
    if(String.fromCharCode(...png.slice(offset+4,offset+8))==='IDAT')chunks.push(png.slice(offset+8,offset+8+len));offset+=len+12;}
   const pixels=inflateSync(Buffer.concat(chunks));assert.equal(pixels[1],0);assert.equal(pixels[5],255);
  }
 }
});

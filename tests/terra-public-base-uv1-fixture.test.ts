import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { baseUv1Fixture } from './terra-public-base-uv1-fixture.ts';

test('base UV1 override matches independently baked UV0, with distinct negative controls',()=>{
  const actual=parseGLB(baseUv1Fixture('uv1')), reference=parseGLB(baseUv1Fixture('reference'));
  assert.ok(actual.bin);assert.ok(reference.bin);
  const a=actual.json as Record<string,any>,r=reference.json as Record<string,any>;
  const read=(doc:Record<string,any>,bin:Uint8Array,index:number)=>{
    const accessor=doc.accessors[index],view=doc.bufferViews[accessor.bufferView];
    return Array.from(new Float32Array(bin.buffer,bin.byteOffset+(view.byteOffset??0)+(accessor.byteOffset??0),accessor.count*2));
  };
  const uv1=read(a,actual.bin,a.meshes[0].primitives[0].attributes.TEXCOORD_1);
  const baked=read(r,reference.bin,r.meshes[0].primitives[0].attributes.TEXCOORD_0);
  const tex=a.materials[0].pbrMetallicRoughness.baseColorTexture;
  assert.equal(tex.texCoord,0);assert.equal(tex.extensions.KHR_texture_transform.texCoord,1);
  assert.deepEqual(baked,uv1.map((v,i)=>v+(i%2===0?.125:0)));
  const missing=parseGLB(baseUv1Fixture('missing-uv1')).json as Record<string,any>;
  assert.equal(missing.meshes[0].primitives[0].attributes.TEXCOORD_1,undefined);
  const wrong=parseGLB(baseUv1Fixture('wrong-uv')).json as Record<string,any>;
  assert.equal(wrong.materials[0].pbrMetallicRoughness.baseColorTexture.extensions.KHR_texture_transform.texCoord,0);
});

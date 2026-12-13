import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';
import { hdrLodShadowFixture } from './terra-public-hdr-lod-shadow-fixture.ts';

test('HDR LOD numeric source is emissive [1,2,4] and shadow controls keep geometry', () => {
  const load=(numeric:boolean,back:boolean)=>parseStaticSceneGLB(hdrLodShadowFixture({numeric,back}),undefined,
    {textureHandling:'external',textureTransformHandling:'external',emissiveStrengthHandling:'external'});
  const numeric=load(true,false),front=load(false,false),back=load(false,true);
  assert.equal(numeric.scene.meshInstances.length,2);
  assert.equal(numeric.primitives.length,2);
  assert.deepEqual(Array.from(prepareTerraStaticRendererEmissiveMaterial(numeric.materials[0]!).evaluate()),[1,2,4]);
  assert.deepEqual(Array.from(numeric.materials[0]!.baseColorFactor),[0,0,0,1]);
  assert.equal(numeric.materials[0]!.metallicFactor,1);
  assert.deepEqual(front.primitives.map(p=>p.positions),back.primitives.map(p=>p.positions));
  assert.deepEqual(front.primitives[0]!.indices,back.primitives[0]!.indices);
  const a=front.primitives[1]!.indices,b=back.primitives[1]!.indices;
  for(let i=0;i<a.length;i+=3)assert.deepEqual([...b.slice(i,i+3)],[a[i],a[i+2],a[i+1]]);
});

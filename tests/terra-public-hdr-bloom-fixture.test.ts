import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { hdrBloomFixture } from './terra-public-hdr-bloom-fixture.ts';

test('bloom controls preserve two opaque instances and differ in marker emission',()=>{
  const bright=parseStaticSceneGLB(hdrBloomFixture(true),undefined,{emissiveStrengthHandling:'external'});
  const dark=parseStaticSceneGLB(hdrBloomFixture(false),undefined,{emissiveStrengthHandling:'external'});
  assert.equal(bright.scene.meshInstances.length,2);
  assert.equal(dark.scene.meshInstances.length,2);
  assert.ok(bright.materials.every(m=>m.alphaMode==='OPAQUE'));
  assert.deepEqual(bright.scene.meshInstances.map(i=>Array.from(i.node.worldMatrix)),dark.scene.meshInstances.map(i=>Array.from(i.node.worldMatrix)));
  assert.notDeepEqual(bright.materials[1],dark.materials[1]);
});

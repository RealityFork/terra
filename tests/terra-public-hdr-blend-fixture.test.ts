import test from 'node:test';
import assert from 'node:assert/strict';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { hdrBlendExpected, hdrBlendFixture } from './terra-public-hdr-blend-fixture.ts';

test('HDR blend fixture exposes distinct sorted layers, alpha controls and occluder', () => {
  assert.deepEqual(hdrBlendExpected({},true),[214,207,173]);
  assert.deepEqual(hdrBlendExpected({reverse:true},true),[205,212,165]);
  assert.notDeepEqual(hdrBlendExpected({},false),hdrBlendExpected({},true));
  for(const options of [{},{reverse:true},{nearAlpha:0},{nearAlpha:1},{occluder:true}]) {
    const scene=parseStaticSceneGLB(hdrBlendFixture(options),undefined,{emissiveStrengthHandling:'external'});
    assert.equal(scene.scene.meshInstances.length,options.occluder?4:3);
    assert.equal(scene.materials[1]!.alphaMode,'BLEND');
    assert.equal(scene.materials[2]!.alphaMode,'BLEND');
    assert.equal(scene.materials[0]!.alphaMode,'OPAQUE');
  }
});

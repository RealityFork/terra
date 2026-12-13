import test from 'node:test';
import assert from 'node:assert/strict';
import { buildTerraStaticRendererEmissiveFixture } from './terra-static-glb-renderer-emissive-strength-fixture.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { prepareTerraStaticRendererEmissiveMaterial } from '../src/terra/renderer/static/static-renderer-emissive-strength.ts';

test('HDR fixture supplies [1,2,4] linear emissive via glTF emissive strength', () => {
  const bytes=buildTerraStaticRendererEmissiveFixture({emissiveFactor:[0.25,0.5,1],strength:4,required:true,baseColor:[0,0,0,1]});
  const scene=parseStaticSceneGLB(bytes,undefined,{emissiveStrengthHandling:'external'});
  assert.equal(scene.primitives.length,1);
  assert.equal(scene.scene.meshInstances.length,2);
  assert.equal(scene.materials[0]!.alphaMode,'OPAQUE');
  assert.deepEqual(Array.from(prepareTerraStaticRendererEmissiveMaterial(scene.materials[0]!).evaluate()),[1,2,4]);
});

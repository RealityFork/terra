import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { parseStaticSceneGLB } from '../src/terra/gltf/gltf-static-scene.ts';
import { quantizedTangentLodFixture } from './terra-public-quantized-tangent-lod-fixture.ts';

test('quantized LOD controls retain scene, optional light and decoded tangent equivalence',()=>{
 const options={meshQuantizationHandling:'decode',textureHandling:'external',textureTransformHandling:'external',punctualLightsHandling:'external'} as const;
 const scenes=(['byte','short','float'] as const).map(kind=>parseStaticSceneGLB(quantizedTangentLodFixture(kind),undefined,options));
 const tangent=scenes[2]!.primitives[0]!.attributes.TANGENT!.values;
 for(const scene of scenes){
  assert.equal(scene.scene.meshInstances.length,2);assert.equal(scene.primitives.length,2);
  assert.equal(scene.primitives[0]!.attributes.TANGENT!.values.length,tangent.length);
  for(let i=0;i<tangent.length;i++)assert.ok(Math.abs(scene.primitives[0]!.attributes.TANGENT!.values[i]!-tangent[i]!)<1/32767);
  for(let i=0;i<tangent.length;i+=4)assert.deepEqual(Array.from(scene.primitives[0]!.attributes.TANGENT!.values.slice(i,i+4)),[1,0,0,1]);
  const normal=scene.primitives[0]!.normals!;for(let i=0;i<normal.length;i+=3)assert.deepEqual(Array.from(normal.slice(i,i+3)),[0,0,1]);
 }
 const doc=parseGLB(quantizedTangentLodFixture('byte')).json as Record<string,any>;
 assert.ok(doc.extensionsUsed.includes('KHR_lights_punctual'));assert.ok(!doc.extensionsRequired.includes('KHR_lights_punctual'));
 assert.equal(doc.extensions.KHR_lights_punctual.lights[0].intensity,150);
 const normal=doc.materials[0].normalTexture;
 const flat=(parseGLB(quantizedTangentLodFixture('byte',true)).json as Record<string,any>).materials[0].normalTexture;
 assert.ok(normal.scale>0);assert.equal(flat.scale,0);
});

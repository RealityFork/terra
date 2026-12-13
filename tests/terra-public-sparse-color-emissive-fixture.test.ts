import test from 'node:test';
import assert from 'node:assert/strict';
import {parseGLB} from '../src/terra/gltf/glb.ts';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {publicSparseColorEmissionFixture} from './terra-public-sparse-color-emissive-fixture.ts';
test('public fixture preserves real color attributes, donor emission and factor-only fallback',()=>{
 const png=new Uint8Array([1,2,3,4]),bytes=publicSparseColorEmissionFixture(png,png,{emission:.8}),doc=parseGLB(bytes).json as any;
 assert.equal(doc.meshes[0].primitives.length,2);assert.equal(doc.materials[1].pbrMetallicRoughness.baseColorTexture,undefined);
 assert.deepEqual(doc.materials[1].emissiveFactor,[.8,.4,.2]);assert.equal(doc.meshes[0].primitives[0].attributes.COLOR_0,doc.meshes[0].primitives[1].attributes.COLOR_0);
 const scene=parseStaticSceneGLB(bytes,undefined,{textureHandling:'external',textureTransformHandling:'external'}),colors=scene.primitives[1]!.attributes.COLOR_0!;
 assert.deepEqual(Array.from(colors.values.slice(129*3*4,(129*3+3)*4)),[1,0,0,1,0,1,0,1,0,0,1,1]);
 const textured=parseGLB(publicSparseColorEmissionFixture(png,png,{emission:0,texturedDonor:true})).json as any;
 assert.equal(textured.materials[1].pbrMetallicRoughness.baseColorTexture.index,0);
});

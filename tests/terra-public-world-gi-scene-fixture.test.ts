import test from 'node:test';
import assert from 'node:assert/strict';
import {parseStaticSceneGLB} from '../src/terra/gltf/gltf-static-scene.ts';
import {publicWorldGiSceneFixture} from './terra-public-world-gi-scene-fixture.ts';
test('fixture scenes exercise opaque+blend, opaque+mask and opaque-only selected draws',()=>{
 const bytes=publicWorldGiSceneFixture();
 const a=parseStaticSceneGLB(bytes,0),b=parseStaticSceneGLB(bytes,1),c=parseStaticSceneGLB(bytes,2);
 assert.deepEqual(a.scene.meshInstances.map(i=>i.meshIndex),[0,1]);
 assert.deepEqual(b.scene.meshInstances.map(i=>i.meshIndex),[0,2]);
 assert.deepEqual(c.scene.meshInstances.map(i=>i.meshIndex),[0]);
 assert.deepEqual(a.materials.map(m=>m.alphaMode),['OPAQUE','BLEND','MASK']);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { twoProgrammaticSceneA, twoProgrammaticSceneB } from './terra-public-two-programmatic-fixture.ts';

test('two different programmatic scenes use shared API and have distinct geometry and lights',()=>{
 const a=twoProgrammaticSceneA(), b=twoProgrammaticSceneB();
 assert.equal(a.meshes.length,1);assert.equal(b.meshes.length,2);
 assert.deepEqual(a.meshBindings.map(x=>x.meshIndex),[0,0]);assert.deepEqual(b.meshBindings.map(x=>x.meshIndex),[0,1]);
 const sa=snapshotTerraProgrammaticScene(a),sb=snapshotTerraProgrammaticScene(b);
 assert.equal(sa.parsed.scene.meshInstances.length,2);assert.equal(sb.parsed.scene.meshInstances.length,2);
 assert.equal(sa.lights[0]!.kind,'point');assert.equal(sb.lights[0]!.kind,'directional');
 assert.notDeepEqual(Array.from(sa.parsed.primitives[0]!.positions),Array.from(sb.parsed.primitives[0]!.positions));
 assert.deepEqual(Array.from(sb.parsed.scene.meshInstances[0]!.node.worldMatrix.slice(12,15)),[0,.5,0]);
});

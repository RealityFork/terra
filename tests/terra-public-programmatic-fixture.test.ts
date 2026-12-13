import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { programmaticGpuFixture } from './terra-public-programmatic-fixture.ts';

test('programmatic GPU scene has shared input mesh, scene light and detached parent snapshots',()=>{
 const source=programmaticGpuFixture(),snapshot=snapshotTerraProgrammaticScene(source),shifted=snapshotTerraProgrammaticScene(programmaticGpuFixture(.5,20));
 assert.equal(source.meshes.length,1);assert.deepEqual(source.meshBindings.map(binding=>binding.meshIndex),[0,0]);
 assert.equal(snapshot.parsed.scene.meshInstances.length,2);assert.equal(snapshot.lights.length,1);
 for(let i=0;i<2;i++)assert.equal(shifted.parsed.scene.meshInstances[i]!.node.worldMatrix[13]!-snapshot.parsed.scene.meshInstances[i]!.node.worldMatrix[13]!, .5);
 source.meshes[0]!.positions[0]=999;assert.notEqual(snapshot.parsed.primitives[0]!.positions[0],999);
 const bad=programmaticGpuFixture();bad.meshes[0]!.indices[0]=999;assert.throws(()=>snapshotTerraProgrammaticScene(bad),/index/i);
});

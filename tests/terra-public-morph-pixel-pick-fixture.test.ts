import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareTerraStaticMorphSkinScene } from '../src/terra/renderer/static/static-renderer-morph-skin-scene.ts';
import { morphPixelPickFixture } from './terra-public-morph-pixel-pick-fixture.ts';

test('overlap fixture has two independent supported skinned draws with reversible depth',()=>{
 const normal=prepareTerraStaticMorphSkinScene(morphPixelPickFixture(),{maxCpuBytes:64*1024*1024,maxDraws:4});
 const reversed=prepareTerraStaticMorphSkinScene(morphPixelPickFixture(true),{maxCpuBytes:64*1024*1024,maxDraws:4});
 assert.equal(normal.keys.length,2);assert.equal(reversed.keys.length,2);
 assert.deepEqual(normal.keys.map(draw=>draw.nodeIndex),[0,2]);
 assert.deepEqual(reversed.keys.map(draw=>draw.nodeIndex),[0,2]);
 const depths=(candidate:typeof normal)=>candidate.staticScene.scene.nodes.slice(0,4).map(node=>node.worldMatrix[14]);
 assert.deepEqual(depths(normal),[0,0,Math.fround(.3),Math.fround(.3)]);
 assert.deepEqual(depths(reversed),[Math.fround(.3),Math.fround(.3),0,0]);
});

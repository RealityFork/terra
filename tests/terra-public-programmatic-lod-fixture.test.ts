import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { programmaticLodFixture } from './terra-public-programmatic-lod-fixture.ts';

test('programmatic fixture has shared reducible grid, mirrored instance and source-only triangle',()=>{
 const input=programmaticLodFixture(),snapshot=snapshotTerraProgrammaticScene(input);
 assert.equal(input.meshes.length,2);assert.deepEqual(input.meshBindings.map(b=>b.meshIndex),[0,0,1]);
 assert.deepEqual(input.meshBindings.map(b=>b.materialIndex),[0,1,2]);assert.equal(input.meshBindings[1]!.node.worldMatrix[0],-.6499999761581421);
 assert.equal(snapshot.parsed.scene.meshInstances.length,3);assert.equal(snapshot.lights[0]!.kind,'point');
 const grid=snapshot.parsed.primitives.find(p=>p.indices.length===726)!;
 const sourceOnly=snapshot.parsed.primitives.find(p=>p.indices.length===3)!;
 assert.ok(grid&&sourceOnly);const levels=prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(grid),
  {targetTriangleCounts:viewerAttributeAwareLodTargets(grid.indices.length/3,'public-coarse')});
 assert.ok(levels.levels.length>1);assert.ok(levels.levels.slice(1).some(l=>l.indices.length<grid.indices.length));
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { lodGiFixture } from './terra-public-lod-gi-fixture.ts';

test('small scene has two reducible instances, one source-only blocker, and fits the sample budget',()=>{
 const input=lodGiFixture(),snap=snapshotTerraProgrammaticScene(input),gi=prepareViewerPatchGiScene(snap.parsed);
 const grid=snap.parsed.primitives[0]!,source=grid.indices.length/3;
 const levels=prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(grid),{targetTriangleCounts:viewerAttributeAwareLodTargets(source,'public-coarse')}).levels;
 assert.equal(source,18);assert.ok(levels.length>1,'grid must reduce');
 const reduced=Math.min(...levels.slice(1).map(level=>level.indices.length/3));
 assert.ok(reduced<source);assert.equal(gi.patches.length,41);
 assert.ok(gi.patches.length+2*reduced<=128);
 assert.equal(input.meshBindings.filter(binding=>binding.meshIndex===0).length,2);
 const donor=snap.parsed.primitives[1]!,donorLevels=prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(donor),
  {targetTriangleCounts:viewerAttributeAwareLodTargets(donor.indices.length/3,'public-coarse')}).levels;
 assert.equal(donorLevels.length,1,'both donor instances must remain source-only');
 assert.equal(input.meshes[2]!.indices.length,3);
 const blocker=input.meshes[2]!.positions,f=1/Math.tan(.5);
 const projectedX=[0,3,6].map(i=>128+128*f*blocker[i]!/(-blocker[i+2]!));
 assert.ok(Math.min(...projectedX)>97,'left ROI pixel centers 89.5–96.5 must stay outside blocker projection');
});

import test from 'node:test';
import assert from 'node:assert/strict';
import { snapshotTerraProgrammaticScene } from '../src/terra/renderer/static/static-renderer-programmatic-scene.ts';
import { prepareViewerPatchGiScene } from '../src/terra/viewer/viewer-patch-gi-scene-adapter.ts';
import { adaptStaticPrimitiveForAttributeAwareLod } from '../src/terra/gltf/gltf-attribute-aware-lod-adapter.ts';
import { prepareAttributeAwareLods } from '../src/terra/geometry/attribute-aware-lod-preparation.ts';
import { viewerAttributeAwareLodTargets } from '../src/terra/viewer/geometry/viewer-attribute-aware-lod-runtime.ts';
import { compactLodGiFixture } from './terra-public-compact-lod-gi-fixture.ts';

test('sparse mixed-depth shared instances fit the GI sample bound and actually reduce',()=>{
 const input=compactLodGiFixture(),snap=snapshotTerraProgrammaticScene(input),gi=prepareViewerPatchGiScene(snap.parsed);
 const grid=snap.parsed.primitives[0]!,source=grid.indices.length/3;
 const levels=prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(grid),
  {targetTriangleCounts:viewerAttributeAwareLodTargets(source,'public-coarse')}).levels;
 assert.equal(source,12);assert.ok(levels.length>1);assert.ok(levels.slice(1).some(l=>l.objectSpaceErrorBound>0));
 // CPU evaluation of the selector's conservative projection, using the coarsest prepared level.
 const error=levels[levels.length-1]!.objectSpaceErrorBound,radius=Math.hypot(.8,.8),focal=128/Math.tan(.5);
 const projected=(x:number,depth:number)=>{const expanded=radius+error+(Math.abs(x)+depth+radius+error+1)*.00001;
  const far=depth+expanded,near=depth-expanded;
  return focal*error*Math.hypot(far,Math.abs(x)+expanded,expanded)/(near*near)*1.00002+.00001;};
 assert.ok(projected(0,24)<5);assert.ok(projected(2,10)>5);
 assert.equal(gi.patches.length,57);assert.ok(gi.patches.length+4*source<=128);
 assert.deepEqual(input.meshBindings.slice(0,4).map(b=>b.node.worldMatrix[12]),[0,60,-2,2]);
 assert.deepEqual(input.meshBindings.slice(0,4).map(b=>b.node.worldMatrix[14]),[-24,10,-10,-10]);
 assert.ok(-10 + radius < .1,'second instance sphere is fully before the near plane');
 const donor=snap.parsed.primitives[1]!,donorLevels=prepareAttributeAwareLods(adaptStaticPrimitiveForAttributeAwareLod(donor),
  {targetTriangleCounts:viewerAttributeAwareLodTargets(donor.indices.length/3,'public-coarse')}).levels;
 assert.equal(donorLevels.length,1);assert.equal(input.meshes[2]!.indices.length,3);
 const f=1/Math.tan(.5), blocker=input.meshes[2]!.positions;
 const projectedX=[0,3,6].map(i=>128+128*f*blocker[i]!/(-blocker[i+2]!));
 assert.ok(Math.min(...projectedX)>83,'left ROI pixel centers 79.5–82.5 must not intersect blocker projection');
});

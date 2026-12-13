import test from 'node:test';
import assert from 'node:assert/strict';
import { SCREEN_DIFFUSE_VISIBILITY_WGSL, screenDiffuseVisibilityResult, validateScreenDiffuseVisibilityAdmission } from '../src/terra/gi/screen/screen-diffuse-visibility.ts';

test('visibility preserves known source, masks occlusion, and propagates unknown',()=>{
 const source=[2,.5,.25,1] as const;
 assert.deepEqual(screenDiffuseVisibilityResult(source,0),[2,.5,.25,1]);
 assert.deepEqual(screenDiffuseVisibilityResult(source,1),[0,0,0,1]);
 assert.deepEqual(screenDiffuseVisibilityResult(source,2),[0,0,0,0]);
 assert.deepEqual(screenDiffuseVisibilityResult([2,.5,.25,0],0),[0,0,0,0]);
 assert.deepEqual(screenDiffuseVisibilityResult([NaN,.5,.25,1],0),[0,0,0,0]);
 assert.match(SCREEN_DIFFUSE_VISIBILITY_WGSL,/terraTraceWorldBvh\(origin,normalize\(light\),epsilon,maxDistance/);
});
test('admission rejects incomplete coverage, stale revisions and insufficient ray distance',()=>{
 const revision={};
 const input={width:2,height:2,sceneRevision:revision,sourceRevision:revision,bvhRevision:revision,completeOpaqueCoverage:true,sceneMin:[0,0,0] as const,sceneMax:[1,1,1] as const,epsilon:.001,maxDistance:2};
 assert.doesNotThrow(()=>validateScreenDiffuseVisibilityAdmission(input));
 assert.throws(()=>validateScreenDiffuseVisibilityAdmission({...input,completeOpaqueCoverage:false}));
 assert.throws(()=>validateScreenDiffuseVisibilityAdmission({...input,bvhRevision:{}}));
 assert.throws(()=>validateScreenDiffuseVisibilityAdmission({...input,maxDistance:1}));
});

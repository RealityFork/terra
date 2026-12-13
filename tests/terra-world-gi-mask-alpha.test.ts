import test from 'node:test';
import assert from 'node:assert/strict';
import {classifyWorldGiMaskAlpha as classify,packWorldGiMaskRange} from '../src/terra/gi/world/world-gi-mask-alpha.ts';
import {WORLD_GI_MASK_MULTI_TRAVERSAL_WGSL} from '../src/terra/gi/world/world-gi-mask-traversal.ts';
test('MASK range uniform preserves identity and refuses unrepresentable or invalid intervals',()=>{
 const b=packWorldGiMaskRange({geometryId:5,materialId:3,material:{mode:'MASK',lower:.25,upper:.75,cutoff:.5}});
 assert.deepEqual(Array.from(new Uint32Array(b,0,4)),[5,3,1,1]);assert.deepEqual(Array.from(new Float32Array(b,16,4)),[.25,.75,.5,0]);
 assert.throws(()=>packWorldGiMaskRange({geometryId:5,materialId:3,material:{mode:'MASK',lower:.1,upper:.75,cutoff:.5}}),/f32/);
 assert.throws(()=>packWorldGiMaskRange({geometryId:5,materialId:3,material:{mode:'MASK',lower:.75,upper:.25,cutoff:.5}}),/interval/);
 assert.match(WORLD_GI_MASK_MULTI_TRAVERSAL_WGSL,/terraWorldGiMaskClassify/);
});
test('MASK bounds preserve glTF cutoff and refuse overlapping or malformed bounds',()=>{
 assert.equal(classify(0,.49,.5),'transparent');assert.equal(classify(.5,1,.5),'opaque');
 assert.equal(classify(.49,.5,.5),'unavailable');assert.equal(classify(0,1,.5),'unavailable');
 assert.equal(classify(0,0,0),'opaque');assert.equal(classify(0,.99,1),'transparent');
 for(const [a,b,c] of [[NaN,1,.5],[0,Infinity,.5],[.8,.2,.5],[-.01,.1,.5],[0,1,1.1]])assert.equal(classify(a!,b!,c!),'unavailable');
});

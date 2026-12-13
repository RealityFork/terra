import test from 'node:test';
import assert from 'node:assert/strict';
import {validateWorldGiSurfacePropagation,WORLD_GI_SURFACE_PROPAGATION_WGSL} from '../src/terra/gi/world/world-gi-surface-propagation.ts';

const valid={sourceCount:2,targetCount:3,rangeCount:2,radius:3,minNormalDot:.98,
 maxPlaneDistance:.05,endpointEpsilon:.001,maxBytes:100000,maxWork:1_000_000_000,maxDispatches:5};
test('propagation bounds all retained buffers and full traversal work',()=>{
 const actual=validateWorldGiSurfacePropagation(valid);
 assert.deepEqual(actual,{bytes:2*64+3*192+32,work:3*(2+2*131072),dispatches:5});
 assert.throws(()=>validateWorldGiSurfacePropagation({...valid,maxBytes:actual.bytes-1}),/budget/);
 assert.throws(()=>validateWorldGiSurfacePropagation({...valid,maxWork:actual.work-1}),/budget/);
 assert.throws(()=>validateWorldGiSurfacePropagation({...valid,maxDispatches:4}),/budget/);
});
test('invalid sizes and rounded epsilon fail before allocation',()=>{
 for(const patch of [{sourceCount:129},{targetCount:4097},{rangeCount:4097},{radius:0},
  {minNormalDot:1.1},{maxPlaneDistance:4},{endpointEpsilon:Number.MIN_VALUE},{endpointEpsilon:1.5},
  {maxWork:Number.MAX_SAFE_INTEGER+1}]){
  assert.throws(()=>validateWorldGiSurfacePropagation({...valid,...patch}),/invalid/);
 }
});
test('shader requires complete unobstructed traversal and valid same-identity source',()=>{
 assert.match(WORLD_GI_SURFACE_PROPAGATION_WGSL,/state.progress.w!=1u\|\|state.progress.z!=0u/);
 assert.match(WORLD_GI_SURFACE_PROPAGATION_WGSL,/s\.identity\.xyz!=receiver\.identity\.xyz/);
 assert.match(WORLD_GI_SURFACE_PROPAGATION_WGSL,/radiance.w==0.0\|\|radiance.w==1.0/);
});

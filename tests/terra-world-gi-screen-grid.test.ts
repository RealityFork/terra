import test from 'node:test';
import assert from 'node:assert/strict';
import {validateWorldGiScreenGrid,WORLD_GI_SCREEN_GRID_WGSL} from '../src/terra/gi/world/world-gi-screen-grid.ts';
const options={width:160,height:90,rangeCount:105,materialCount:16,maxBytes:10_000_000,maxWork:1_000_000_000_000,maxDispatches:300};
test('bounded screen grid accounts for both complete traversals',()=>{
 const result=validateWorldGiScreenGrid(options);
 assert.equal(result.count,14400);
 assert.equal(result.bytes,14400*(144+224+16)+144);
 assert.equal(result.work,14400*(2*105*131072+16*4096+16));
 assert.equal(result.dispatches,234);
 assert.throws(()=>validateWorldGiScreenGrid({...options,maxBytes:result.bytes-1}),/budget/);
 assert.throws(()=>validateWorldGiScreenGrid({...options,maxWork:result.work-1}),/budget/);
 assert.throws(()=>validateWorldGiScreenGrid({...options,maxDispatches:result.dispatches-1}),/budget/);
});
test('grid refuses invalid sizes and only fills screen misses',()=>{
 for(const patch of [{width:0},{height:1025},{rangeCount:1025},{materialCount:33},{width:NaN}]){
  assert.throws(()=>validateWorldGiScreenGrid({...options,...patch}),/invalid/);
 }
 assert.match(WORLD_GI_SCREEN_GRID_WGSL,/screen.w==0.0/);
 assert.match(WORLD_GI_SCREEN_GRID_WGSL,/r.receiverColor=vec4f\(a.rgb,1\)/);
 assert.match(WORLD_GI_SCREEN_GRID_WGSL,/r.output=vec4f\(0,0,0,2\)/);
});

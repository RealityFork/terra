import test from 'node:test';
import assert from 'node:assert/strict';
import {WORLD_GI_SCREEN_FIRST_WGSL} from '../src/terra/gi/world/world-gi-screen-first.ts';
test('screen kernel falls back to the original world traversal on screen miss',()=>{
 const screen=WORLD_GI_SCREEN_FIRST_WGSL.indexOf('let screen=terraTraceScreenDiffuse');
 const valid=WORLD_GI_SCREEN_FIRST_WGSL.indexOf('if(screen.w>=0.5)',screen);
 const world=WORLD_GI_SCREEN_FIRST_WGSL.indexOf('let first=terraTraceWorldBvh(origin,ray',valid);
 assert.ok(screen>=0&&valid>screen&&world>valid);
 assert.match(WORLD_GI_SCREEN_FIRST_WGSL,/@group\(3\) @binding\(3\) var<uniform> hybridParams/);
});

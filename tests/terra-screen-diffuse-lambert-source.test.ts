import test from 'node:test';
import assert from 'node:assert/strict';
import {SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL} from '../src/terra/gi/screen/screen-diffuse-lambert-source.ts';
import {SCREEN_DIFFUSE_SOURCE_WGSL} from '../src/terra/gi/screen/screen-diffuse-source.ts';

test('hybrid Lambert source retains the diagnostic ABI and stays separate from PBR',()=>{
 for(const name of ['terraScreenSourceVertex','terraScreenSourceFragment','sourceCamera','sourceMaterial','sourceModel','sourceLight']){
  assert.ok(SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL.includes(name),name);
  assert.ok(SCREEN_DIFFUSE_SOURCE_WGSL.includes(name),name);
 }
 assert.match(SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL,/cosine\/3\.141592653589793/);
 assert.ok(!SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL.includes('terraPbrFresnelSchlick'));
});

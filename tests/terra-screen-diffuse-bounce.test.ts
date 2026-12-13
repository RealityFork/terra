import test from 'node:test';
import assert from 'node:assert/strict';
import { composeScreenDiffuseShader } from '../src/terra/gi/screen/screen-diffuse-shader.ts';
import { estimateScreenDiffuseBounce, SCREEN_BOUNCE_MAX_RAYS, SCREEN_DIFFUSE_BOUNCE_WGSL } from '../src/terra/gi/screen/screen-diffuse-bounce.ts';

test('shader composition uses real newlines and both core functions',()=>{
 const shader=composeScreenDiffuseShader('@compute @workgroup_size(1) fn main() {}');
 assert.ok(shader.includes('terraTraceScreenDiffuse'));
 assert.ok(shader.includes('terraResolveScreenBounce'));
 assert.ok(shader.includes('\n@compute'));
 assert.equal(shader.includes(String.fromCharCode(92)+'n'),false);
 assert.throws(()=>composeScreenDiffuseShader(''),/entry point/);
});
test('cosine-weighted uniform incoming radiance produces Lambertian albedo times radiance',()=>{
 const l=[2,.5,1] as const,albedo=[.25,.6,.8] as const;
 const cosine=.8,pdf=cosine/Math.PI;
 const result=estimateScreenDiffuseBounce(albedo,[0,2,0],[{direction:[.6,.8,0],pdf,sourceRadiance:l}]);
 for(let i=0;i<3;i++)assert.ok(Math.abs(result[i]!-albedo[i]!*l[i]!)<1e-12);
 assert.match(SCREEN_DIFFUSE_BOUNCE_WGSL,/terraScreenBounceContribution/);
});
test('misses, hidden rays, back-facing rays and source energy remain distinct',()=>{
 const normal=[0,1,0] as const,albedo=[.5,.5,.5] as const;
 const hit={direction:[0,1,0] as const,pdf:1/Math.PI,sourceRadiance:[1,0,0] as const};
 assert.deepEqual(estimateScreenDiffuseBounce(albedo,normal,[hit,null]),[.25,0,0]);
 assert.deepEqual(estimateScreenDiffuseBounce(albedo,normal,[null,null]),[0,0,0]);
 assert.deepEqual(estimateScreenDiffuseBounce(albedo,normal,[{...hit,direction:[0,-1,0]}]),[0,0,0]);
 assert.deepEqual(estimateScreenDiffuseBounce(albedo,normal,[{...hit,sourceRadiance:[0,0,0]}]),[0,0,0]);
});
test('invalid inputs and unbounded sampling reject before integration',()=>{
 const hit={direction:[0,1,0] as const,pdf:1,sourceRadiance:[1,1,1] as const};
 assert.throws(()=>estimateScreenDiffuseBounce([1,1,1],[0,0,0],[hit]),/normal/);
 assert.throws(()=>estimateScreenDiffuseBounce([1,1,1],[0,1,0],[{...hit,pdf:0}]),/PDF/);
 assert.throws(()=>estimateScreenDiffuseBounce([1,1,1],[0,1,0],[{...hit,sourceRadiance:[-1,1,1]}]),/radiance/);
 assert.throws(()=>estimateScreenDiffuseBounce([1,1,1],[0,1,0],Array(SCREEN_BOUNCE_MAX_RAYS+1).fill(null)),/count/);
});

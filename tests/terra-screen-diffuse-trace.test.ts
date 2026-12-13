import test from 'node:test';
import assert from 'node:assert/strict';
import { Matrix4 } from 'three';
import { traceScreenDiffuseRay, SCREEN_DIFFUSE_TRACE_WGSL, type ScreenTraceInput } from '../src/terra/gi/screen/screen-diffuse-trace.ts';

function fixture():ScreenTraceInput{
 const near=.1,far=100,f=1;
 const projection=new Float32Array([f,0,0,0,0,f,0,0,0,0,far/(near-far),-1,0,0,near*far/(near-far),0]);
 const inverseProjection=new Float32Array(new Matrix4().fromArray(projection).invert().toArray());
 const z=(far/(near-far)*-2+near*far/(near-far))/2;
 return {width:2,height:2,depth:new Float32Array(4).fill(z),normal:new Float32Array([0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1]),
  radiance:new Float32Array([2,.5,.25,1,2,.5,.25,1,2,.5,.25,1,2,.5,.25,1]),
  projection,inverseProjection,origin:[0,0,-1],direction:[0,0,-1],stepLength:.26,thickness:.1,maxSteps:8};
}
test('perspective depth reconstructs first front-facing diffuse source',()=>{
 const result=traceScreenDiffuseRay(fixture());assert.deepEqual(result,{state:'hit',pixel:[1,1],radiance:[2,.5,.25]});
 assert.match(SCREEN_DIFFUSE_TRACE_WGSL,/textureLoad\(depthTex,pixel,0\)/);
});
test('background, offscreen, ambiguous overshoot and back-facing surfaces contribute no hit',()=>{
 const f=fixture();
 assert.equal(traceScreenDiffuseRay({...f,depth:new Float32Array(4).fill(1)}).state,'miss');
 assert.deepEqual(traceScreenDiffuseRay({...f,direction:[1,0,0],stepLength:2}),{state:'miss',reason:'offscreen'});
 assert.deepEqual(traceScreenDiffuseRay({...f,stepLength:.6,thickness:.1}),{state:'miss',reason:'occluded'});
 assert.deepEqual(traceScreenDiffuseRay({...f,origin:[0,0,-1.95],stepLength:.1}),{state:'miss',reason:'occluded'});
 const reversed=f.normal.slice();for(let i=0;i<reversed.length;i+=4)reversed[i+2]=-1;
 assert.deepEqual(traceScreenDiffuseRay({...f,normal:reversed}),{state:'miss',reason:'backface'});
});
test('invalid attachments, matrix, pixels and unbounded tracing fail closed',()=>{
 const f=fixture();
 assert.throws(()=>traceScreenDiffuseRay({...f,maxSteps:65}),/Invalid/);
 assert.throws(()=>traceScreenDiffuseRay({...f,origin:[0,0,-1e21]}),/Invalid/);
 assert.throws(()=>traceScreenDiffuseRay({...f,depth:new Float32Array(3)}),/Invalid/);
 assert.throws(()=>traceScreenDiffuseRay({...f,inverseProjection:new Float32Array(16)}),/inverse/);
 const depth=f.depth.slice();depth[3]=NaN;
 assert.deepEqual(traceScreenDiffuseRay({...f,depth}),{state:'miss',reason:'invalid'});
 const radiance=f.radiance.slice();radiance[12]=-1;
 assert.deepEqual(traceScreenDiffuseRay({...f,radiance}),{state:'miss',reason:'invalid'});
 const unknown=f.radiance.slice();unknown[15]=0;
 assert.deepEqual(traceScreenDiffuseRay({...f,radiance:unknown}),{state:'miss',reason:'invalid'});
 assert.match(SCREEN_DIFFUSE_TRACE_WGSL,/source\.w>=0\.5/);
});

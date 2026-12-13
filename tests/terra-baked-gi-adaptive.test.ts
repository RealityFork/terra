import test from 'node:test';
import assert from 'node:assert/strict';
import {refineSampleNoise} from '../src/terra/gi/adaptive.ts';
import type {SurfaceSample} from '../src/terra/gi/types.ts';

const sample=(x:number):SurfaceSample=>({domainId:0,uv:[x,0],position:[x,0,0],geometricNormal:[0,0,1],supportRadius:1,
 coefficients:new Float32Array(27),gradientU:new Float32Array(27),gradientV:new Float32Array(27),sampleCount:0});

test('adaptive sampling drops converged receivers, extends offsets and reports noise at the limit',async()=>{
 const stable=sample(0),noisy=sample(1),calls:{offset:number;count:number;batch:number;positions:number[]}[]=[];
 const result=await refineSampleNoise([stable,noisy],{
  async bakeSamples(samples,offset,count,batch){
   calls.push({offset,count,batch,positions:samples.map(s=>s.position[0])});
   return samples.map(s=>{const coefficients=new Float32Array(27);
    coefficients[0]=s===stable?1:1+(batch%2===0?.5:-.5);
    return {coefficients,sampleOffset:offset,sampleCount:count,batch};});
  },
 },1,{minSamples:16,maxSamples:64});
 assert.equal(stable.sampleCount,16);assert.equal(noisy.sampleCount,64);
 assert.deepEqual(result.unconverged,[noisy]);
 assert.ok(calls.filter(c=>c.offset>0).every(c=>c.positions.length===1&&c.positions[0]===1));
 assert.deepEqual([...new Set(calls.map(c=>c.offset))],[0,2,4]);
 assert.ok(Math.abs(noisy.coefficients[0]!-1)<1e-6);
});

test('adaptive sampling rejects incomplete backend data and preexisting accumulations',async()=>{
 const s=sample(0);
 await assert.rejects(()=>refineSampleNoise([s],{async bakeSamples(){return []; }},1,{minSamples:8,maxSamples:8}),/result length/);
 s.sampleCount=1;
 await assert.rejects(()=>refineSampleNoise([s],{async bakeSamples(){return []; }},1),/fresh samples/);
});

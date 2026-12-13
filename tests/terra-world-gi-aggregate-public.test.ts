import test from 'node:test';
import assert from 'node:assert/strict';
import {createTerraStaticGlbRenderer} from '../src/terra/renderer/static/static-glb-renderer.ts';
test('public aggregate opt-in boundary is checked before GPU access',async()=>{
 const canvas={getContext(){throw Error('unexpected context allocation');}} as unknown as HTMLCanvasElement;
 const base={maxPackedBytes:1024,multiRange:{maxTrianglesPerRange:1,maxRanges:1,maxGpuBuffers:7},sparseReceivers:{maxSamples:1,maxBytes:1024}};
 const accounting={documentAllowanceBytes:1,decodeWorkspaceBytes:1,rendererAllowanceBytes:1,transientAllowanceBytes:1};
 const make=(maxBytes:number,sceneAccounting?:typeof accounting&{allowLargeAggregate?:true})=>
  createTerraStaticGlbRenderer(canvas,{worldGiBvh:{...base,maxBytes,...(sceneAccounting?{sceneAccounting}:{})}});
 const gib=1024**3;
 await assert.rejects(make(8*gib),/WebGPU is unavailable/);
 await assert.rejects(make(8*gib+1),/multiRange limits/);
 for(const n of [8,9,10])await assert.rejects(make(n*gib,{...accounting,allowLargeAggregate:true}),/WebGPU is unavailable/);
 await assert.rejects(make(10*gib+1,{...accounting,allowLargeAggregate:true}),/multiRange limits/);
});

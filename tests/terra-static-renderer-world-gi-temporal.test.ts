import test from 'node:test';
import assert from 'node:assert/strict';
import { createStaticWorldGiTemporal } from '../src/terra/renderer/static/static-renderer-world-gi-temporal.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,COPY_DST:8,UNIFORM:64},GPUShaderStage:{COMPUTE:4}});
test('temporal GPU stages encode directions, global validation and accumulation in order and retire safely',async()=>{
 let release!:()=>void;const fence=new Promise<void>(r=>{release=r;});const events:string[]=[],buffers:any[]=[];
 const device:any={pushErrorScope(){},popErrorScope:async()=>null,createBindGroupLayout:()=>({}),createBindGroup:()=>({}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo:async()=>({messages:[]})}),createComputePipelineAsync:async(d:any)=>({entry:d.compute.entryPoint}),
  createBuffer(d:any){const b:any={size:d.size,destroyed:false,destroy(){b.destroyed=true;}};buffers.push(b);return b;},
  queue:{writeBuffer(){events.push('params');}},
 };
 const owner=await createStaticWorldGiTemporal(device,{records:{} as GPUBuffer,output:{} as GPUBuffer,count:2,stride:5,maxFrames:4,
  isCurrent:()=>true,raceDeviceLoss:<T>(p:Promise<T>)=>p,waitForRetirement:()=>fence});
 const encoder:any={clearBuffer(){events.push('clear');},beginComputePass(){return {setPipeline(p:any){events.push(p.entry);},setBindGroup(){},dispatchWorkgroups(){},end(){}};}};
 owner.before(encoder,0,true);owner.after(encoder);
 assert.deepEqual(events,['params','terraTemporalDirections','clear','terraTemporalValidate','terraTemporalAccumulate']);
 let done=false;const retiring=owner.dispose().then(()=>{done=true;});await Promise.resolve();assert.equal(done,false);assert.ok(buffers.every(b=>!b.destroyed));
 release();await retiring;assert.ok(buffers.every(b=>b.destroyed));
});
test('temporal cap rejects unsupported frame count',async()=>{
 const device={} as GPUDevice;
 await assert.rejects(createStaticWorldGiTemporal(device,{records:{} as GPUBuffer,output:{} as GPUBuffer,count:1,stride:5,maxFrames:65,
  isCurrent:()=>true,raceDeviceLoss:<T>(p:Promise<T>)=>p,waitForRetirement:async()=>{}}),/configuration/);
});

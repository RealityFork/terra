import test from 'node:test';
import assert from 'node:assert/strict';
import {createStaticScreenDiffuseVisibility} from '../src/terra/renderer/static/static-renderer-screen-diffuse-visibility.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('visibility owner enforces revision, queue transaction and retirement',async()=>{
 Object.assign(globalThis,{GPUShaderStage:{COMPUTE:4},GPUBufferUsage:{UNIFORM:1,COPY_DST:2}});
 let release!:()=>void;const retirement=new Promise<void>(r=>{release=r;});
 const bvh:any={nodes:{},triangleOrder:{},instanceOrder:{},geometries:{},positions:{},indices:{},instances:{},tlasRoot:0};
 const device:any={pushErrorScope(){},popErrorScope:async()=>null,createBindGroupLayout:()=>({}),createShaderModule:()=>({getCompilationInfo:async()=>({messages:[]})}),
  createPipelineLayout:()=>({}),createComputePipelineAsync:async()=>({}),createBuffer:()=>({destroy(){}}),createBindGroup:()=>({}),queue:{writeBuffer(){}}};
 const owner=await createStaticScreenDiffuseVisibility(device,{bvh,isCurrent:()=>true,raceDeviceLoss:p=>p,waitForRetirement:()=>retirement});
 const pass:any={setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}};
 const encoder:any={beginComputePass:()=>pass},revision={},attachments:any={revision,width:1,height:1,depth:{},normal:{},source:{},visible:{}};
 const frame={width:1,height:1,view:identity(),inverseView:identity(),projection:identity(),inverseProjection:identity(),viewProjection:identity()};
 const admission={width:1,height:1,sceneRevision:revision,sourceRevision:revision,bvhRevision:revision,completeOpaqueCoverage:true,sceneMin:[0,0,0] as const,sceneMax:[1,1,1] as const,epsilon:.001,maxDistance:10};
 const encode=()=>owner.encode(encoder,attachments,frame,admission,[0,0,1]);
 const transaction=encode();assert.throws(encode,/unavailable/);transaction.submitted();
 assert.throws(()=>owner.encode(encoder,attachments,frame,{...admission,bvhRevision:{}},[0,0,1]),/revision/);
 const next=encode();next.cancel();const close=owner.dispose();assert.throws(encode,/unavailable/);release();await close;
});

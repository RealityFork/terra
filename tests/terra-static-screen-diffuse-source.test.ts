import test from 'node:test';
import assert from 'node:assert/strict';
import {createStaticScreenDiffuseSource} from '../src/terra/renderer/static/static-renderer-screen-diffuse-source.ts';
const identity=()=>new Float32Array([1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1]);
test('source serializes uniform writes until submit and rejects encode during retirement',async()=>{
 Object.assign(globalThis,{GPUShaderStage:{VERTEX:1,FRAGMENT:2},GPUBufferUsage:{UNIFORM:1,COPY_DST:2}});
 let release!:()=>void;const retirement=new Promise<void>(r=>{release=r;});
 const buffer=()=>({destroy(){}});
 const device:any={pushErrorScope(){},popErrorScope:async()=>null,createBindGroupLayout:()=>({}),createShaderModule:()=>({getCompilationInfo:async()=>({messages:[]})}),
  createPipelineLayout:()=>({}),createRenderPipelineAsync:async()=>({}),createBuffer:buffer,createBindGroup:()=>({}),
  queue:{writeBuffer(){}}};
 const owner=await createStaticScreenDiffuseSource(device,{materialLayout:{} as any,modelLayout:{} as any,isCurrent:()=>true,
  raceDeviceLoss:p=>p,waitForRetirement:()=>retirement});
 const pass:any={setBindGroup(){},setPipeline(){},setVertexBuffer(){},setIndexBuffer(){},drawIndexed(){},end(){}};
 const encoder:any={beginRenderPass:()=>pass},revision={},attachments:any={revision,width:1,height:1,normal:{},source:{},depth:{}};
 const frame={width:1,height:1,view:identity(),inverseView:identity(),projection:identity(),inverseProjection:identity(),viewProjection:identity()};
 const draws:any=[{indexCount:3,vertex:{},index:{},material:{},model:{},mirrored:false}];
 const encode=()=>owner.encode(encoder,attachments,revision,frame,[0,0,1],[1,1,1],draws);
 const transaction=encode();assert.throws(encode,/pending/);transaction.submitted();
 const next=encode();next.cancel();const close=owner.dispose();assert.throws(encode,/unavailable/);release();await close;
});

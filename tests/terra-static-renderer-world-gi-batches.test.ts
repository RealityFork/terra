import test from 'node:test';
import assert from 'node:assert/strict';
import { parseGLB } from '../src/terra/gltf/glb.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';
import { createStaticWorldGiGpu } from '../src/terra/renderer/static/static-renderer-world-gi-gpu.ts';
import { worldGiTexturedFixture } from './terra-world-gi-textured-fixture.ts';
Object.assign(globalThis,{GPUBufferUsage:{STORAGE:128,COPY_DST:8,COPY_SRC:4,UNIFORM:64,MAP_READ:1},GPUShaderStage:{COMPUTE:4},GPUMapMode:{READ:1}});

test('multi-material GPU owner dispatches all donors before receivers with matching bindings',async()=>{
 const steps:Array<{entry:string;groups:any[]}> = [], buffers:any[]=[];
 const device:any={limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8},addEventListener(){},removeEventListener(){},
  pushErrorScope(){},popErrorScope:async()=>null,
  createBuffer(d:any){const data=new ArrayBuffer(d.size),b:any={size:d.size,usage:d.usage,data,getMappedRange:()=>data,unmap(){},destroy(){b.destroyed=true;}};buffers.push(b);return b;},
  createBindGroupLayout:()=>({}),createBindGroup:(d:any)=>({entries:d.entries}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo:async()=>({messages:[]})}),createComputePipelineAsync:async(d:any)=>({entry:d.compute.entryPoint}),
  queue:{writeBuffer(){}},
  createCommandEncoder:()=>({beginComputePass(){let step:any;return {setPipeline(p:any){step={entry:p.entry,groups:[]};steps.push(step);},setBindGroup(i:number,g:any){step.groups[i]=g;},dispatchWorkgroups(){},end(){}};},copyBufferToBuffer(){}}),
 };
 const doc=parseGLB(worldGiTexturedFixture(undefined,{donorMaterial:true})).json;
 const materials=resolveGltfMaterialDescriptors(doc,Array.isArray(doc.textures)?doc.textures.length:0,{textureTransformHandling:'external'}).materials;
 const texture=(id:number)=>({view:{id} as unknown as GPUTextureView,sampler:{} as GPUSampler,colorSpace:'srgb' as const});
 const batches=materials.map((material,id)=>({id,material,texture:texture(id)}));
 const geometry=new Uint32Array([0,0,0,1,3,0,0,0,1,3,3,1,3,1,0,0]),records=new Float32Array(56);
 records[10]=0;records[38]=1;
 const bvh:any={tlasRoot:0,nodes:{},triangleOrder:{},instanceOrder:{},geometries:{},positions:{},indices:{},instances:{}};
 const owner=await createStaticWorldGiGpu(device,{bvh,material:materials[0]!,records,whiteView:{} as GPUTextureView,
  whiteSampler:{} as GPUSampler,rasterLayout:{} as GPUBindGroupLayout,directBytes:400,
  textured:{uv:new Float32Array(12),geometry,texture:batches[0]!.texture,materials:batches},
  isCurrent:()=>true,waitForRetirement:async()=>{},raceDeviceLoss:<T>(p:Promise<T>)=>p});
 const frame=owner.encode(device.createCommandEncoder(),[0,1,0],[1,1,1],new Float32Array(100));
 assert.deepEqual(steps.map(x=>x.entry),['terraTexturedBounceTrace','terraWorldDonorMaterial','terraWorldDonorMaterial','terraWorldReceiverMaterial','terraWorldReceiverMaterial']);
 assert.notEqual(steps[1]!.groups[0],steps[2]!.groups[0]);
 assert.equal(steps[1]!.groups[0],steps[3]!.groups[0]);assert.equal(steps[2]!.groups[0],steps[4]!.groups[0]);
 frame.cancel();await owner.dispose();assert.ok(buffers.every(b=>b.destroyed));
});

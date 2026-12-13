import test from 'node:test';
import assert from 'node:assert/strict';
import { prepareStaticWorldGiBounce } from '../src/terra/renderer/static/static-renderer-world-gi-bounce.ts';
import { resolveGltfMaterialDescriptors } from '../src/terra/gltf/materials/gltf-materials.ts';

Object.assign(globalThis, {
 GPUBufferUsage: { STORAGE:128, COPY_DST:8, COPY_SRC:4, UNIFORM:64, MAP_READ:1 },
 GPUShaderStage: { COMPUTE:4 }, GPUMapMode: { READ:1 },
});
function mock(status: number) {
 const buffers: any[] = [];
 const copies: any[] = [];
 let retireCalls=0;
 const device = {
  lost:new Promise(() => {}), limits:{maxBindGroups:4,maxStorageBuffersPerShaderStage:8},
  createBuffer(d:any) {
   const data=new ArrayBuffer(d.size), b:any={data,destroyed:false,getMappedRange:()=>data,unmap(){},
    mapAsync:async()=>{},destroy(){b.destroyed=true;}};
   buffers.push(b);return b;
  },
  createBindGroupLayout:()=>({}),createBindGroup:()=>({}),createPipelineLayout:()=>({}),
  createShaderModule:()=>({getCompilationInfo:async()=>({messages:[]})}),
  createComputePipelineAsync:async()=>({}), pushErrorScope(){},popErrorScope:async()=>null,
  queue:{writeBuffer(buffer:any,offset:number,source:ArrayBuffer|ArrayBufferView){
   const view=source instanceof ArrayBuffer?new Uint8Array(source):new Uint8Array(source.buffer,source.byteOffset,source.byteLength);
   new Uint8Array(buffer.data,offset,view.length).set(view);
  },submit(){
   const work=buffers.find(b=>b.data.byteLength===80);
   new Float32Array(work.data).set([0.2,0.1,0.05,status],16);
   for(const c of copies)new Uint8Array(c.dst.data,c.do,c.size).set(new Uint8Array(c.src.data,c.so,c.size));
  }},
  createCommandEncoder:()=>({beginComputePass:()=>({setPipeline(){},setBindGroup(){},dispatchWorkgroups(){},end(){}}),
   copyBufferToBuffer(src:any,so:number,dst:any,d_o:number,size:number){copies.push({src,so,dst,do:d_o,size});},finish:()=>({})}),
 } as unknown as GPUDevice;
 const bvh:any={tlasRoot:0,nodes:{},triangleOrder:{},instanceOrder:{},geometries:{},positions:{},indices:{},instances:{}};
 const material=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{metallicFactor:0}}]},0).materials[0]!;
 return {device,buffers,options:{bvh,material,whiteView:{} as GPUTextureView,whiteSampler:{} as GPUSampler,
  records:new Float32Array(20),direction:[0,1,0] as const,irradiance:[1,1,1] as const,
  isCurrent:()=>true,waitForRetirement:async()=>{retireCalls++;},
  raceDeviceLoss:<T>(operation:Promise<T>)=>Promise.race([operation,device.lost.then(()=>{throw Error('device lost');})])},getRetireCalls:()=>retireCalls};
}
test('world GI bounce validates GPU status before publishing and retires buffers once',async()=>{
 const m=mock(1),out=await prepareStaticWorldGiBounce(m.device,m.options);
 assert.ok(m.buffers.every(b=>!b.destroyed));
 assert.equal(new Float32Array((out.surfaceBuffer as any).data)[3],1);
 await out.dispose();await out.dispose();
 assert.ok(m.buffers.every(b=>b.destroyed));assert.equal(m.getRetireCalls(),1);
});
test('ambiguous world GI result rejects and retires all GPU resources',async()=>{
 const m=mock(2);
 await assert.rejects(prepareStaticWorldGiBounce(m.device,m.options),/ambiguous/);
 assert.ok(m.buffers.every(b=>b.destroyed));assert.equal(m.getRetireCalls(),1);
});
test('device loss releases a pending shader compilation without waiting forever',async()=>{
 const m=mock(1);let lose!:()=>void;
 (m.device as any).lost=new Promise<void>(resolve=>{lose=resolve;});
 (m.device as any).createShaderModule=()=>({getCompilationInfo:()=>new Promise(()=>{})});
 const pending=prepareStaticWorldGiBounce(m.device,m.options);
 const rejected=assert.rejects(pending,/device lost/);
 lose();await rejected;
 assert.ok(m.buffers.every(b=>b.destroyed));assert.equal(m.getRetireCalls(),1);
});

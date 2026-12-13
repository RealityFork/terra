import test from 'node:test';
import assert from 'node:assert/strict';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
const material=resolveGltfMaterialDescriptors({textures:[{}],materials:[{pbrMetallicRoughness:{baseColorTexture:{index:0}},emissiveFactor:[.2,.3,.4]}]},1).materials[0]!;
const globals=globalThis as unknown as {GPUShaderStage:unknown;GPUBufferUsage:unknown};
globals.GPUShaderStage={COMPUTE:4};globals.GPUBufferUsage={UNIFORM:64,COPY_DST:8};
function setup(){
 let created=0,destroyed=0,entries:unknown;
 const device={createBindGroupLayout:()=>({}),createBuffer:(descriptor:{mappedAtCreation:boolean})=>{created++;assert.equal(descriptor.mappedAtCreation,true);const mapped=new ArrayBuffer(112);return {getMappedRange:()=>mapped,unmap(){},destroy(){destroyed++;}};},
  queue:{writeBuffer(){throw Error('uniform upload must not submit GPU work');}},createBindGroup:(x:{entries:unknown})=>{entries=x.entries;return {};}} as unknown as GPUDevice;
 const source={view:{} as GPUTextureView,sampler:{} as GPUSampler,colorSpace:'srgb' as const};
 const fallback={view:{} as GPUTextureView,sampler:{} as GPUSampler,colorSpace:'srgb' as const};
 const options={uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,textures:new Map([[0,source]]),whiteFallback:fallback};
 return {device,source,fallback,options,counts:()=>({created,destroyed}),entries:()=>entries as Array<{binding:number;resource:unknown}>};
}
test('uses scene texture and white fallback; destroys only owned uniform once',()=>{
 const f=setup(),result=createWorldGiSurfaceBindings(f.device,material,f.options);
 assert.equal(result.state,'ready');if(result.state!=='ready')return;
 assert.equal(f.entries()[1]!.resource,f.source.view);assert.equal(f.entries()[3]!.resource,f.fallback.view);
 result.destroy();result.destroy();assert.deepEqual(f.counts(),{created:1,destroyed:1});
});
test('missing real UV or texture rejects before allocating',()=>{
 const f=setup();assert.equal(createWorldGiSurfaceBindings(f.device,material,{...f.options,uv0:false}).state,'unavailable');
 assert.equal(createWorldGiSurfaceBindings(f.device,material,{...f.options,textures:new Map()}).state,'unavailable');
 assert.deepEqual(f.counts(),{created:0,destroyed:0});
});

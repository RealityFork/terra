import {validateWorldGiMultiRangeManifest,WORLD_GI_MULTI_PARAMS_BYTES,WORLD_GI_MULTI_STATE_BYTES,type WorldGiGpuRange} from './world-gi-bvh-multi-traversal.ts';
import type {WorldGiRangePlan} from './world-gi-bvh-ranges.ts';
import type {WorldGiMaskGpuRange} from './world-gi-bvh-multi-owner.ts';

/**
 * Immutable per-range bindings shared by the primary and shadow traversals.
 * Caller reserves all GPU/CPU resources before creation, holds the exact
 * complete manifest and source lease, and destroys only after fence or loss.
 * Each encode is bounded and its encoder must be discarded on any failure.
 */
export function createWorldGiPersistentRanges(device:GPUDevice,options:{
 readonly plan:WorldGiRangePlan;readonly entries:readonly WorldGiGpuRange[];
 /** mask-mip0 requires scene-owned MASK uniforms/textures/samplers on every range,
  * a MASK shader and its matching layout. Borrowed resources retire with the owner. */
 readonly layout?:'opaque'|'mask-mip0';
 readonly initPipeline:GPUComputePipeline;readonly tracePipeline:GPUComputePipeline;
 readonly bvhLayout:GPUBindGroupLayout;readonly stateLayout:GPUBindGroupLayout;
 readonly primary:GPUBuffer;readonly shadow:GPUBuffer;readonly rayCount:number;
 readonly maxDispatches:number;readonly maxParamsBytes:number;readonly isCurrent:()=>boolean;
 /** Diagnostic parity control; production groups the ordered dispatches in one pass. */
 readonly separatePasses?:boolean;
}){
 if(!device||!options||typeof options.isCurrent!=='function'||!options.isCurrent())throw Error('world GI range owner unavailable');
 validateWorldGiMultiRangeManifest(options.plan,options.entries);
 const mask=options.layout==='mask-mip0';
 if(options.layout!==undefined&&!['opaque','mask-mip0'].includes(options.layout))throw Error('unsupported world GI range layout');
 for(const entry of options.entries){const material=(entry as Partial<WorldGiMaskGpuRange>).mask;
  if(mask){if(!material?.uniform||material.uniform.size<32||(material.uniform.usage&GPUBufferUsage.UNIFORM)===0||!material.textureView||!material.sampler)
   throw Error('incomplete world GI MASK range');}
  else if(material)throw Error('MASK range requires alpha-aware layout');
 }
 if(mask&&(device.limits.maxSampledTexturesPerShaderStage<1||device.limits.maxSamplersPerShaderStage<1))throw Error('MASK texture limits unsupported');
 const count=options.entries.length,dispatches=count+1,bytes=count*WORLD_GI_MULTI_PARAMS_BYTES,rayCount=options.rayCount;
 if(!Number.isSafeInteger(rayCount)||rayCount<1||rayCount>65536||!Number.isSafeInteger(options.maxDispatches)||dispatches>options.maxDispatches||
    !Number.isSafeInteger(options.maxParamsBytes)||bytes>options.maxParamsBytes)throw Error('world GI range owner budget exceeded');
 const groups=Math.ceil(rayCount/64),stateBytes=rayCount*WORLD_GI_MULTI_STATE_BYTES;
 if(device.limits.maxBindGroups<2||device.limits.maxStorageBuffersPerShaderStage<8||groups>device.limits.maxComputeWorkgroupsPerDimension||
    stateBytes>device.limits.maxBufferSize||stateBytes>device.limits.maxStorageBufferBindingSize)throw Error('world GI range owner device limits exceeded');
 for(const state of [options.primary,options.shadow])if(!state||state.size<stateBytes||(state.usage&GPUBufferUsage.STORAGE)===0)throw Error('invalid world GI range state');
 for(const entry of options.entries)if(entry.tlasRoot*32+32>entry.buffers[0]!.size||
   entry.buffers.some(buffer=>buffer.size>device.limits.maxBufferSize||buffer.size>device.limits.maxStorageBufferBindingSize))throw Error('world GI range exceeds device limits');
 const uniforms:GPUBuffer[]=[],bvhGroups:GPUBindGroup[]=[],primaryGroups:GPUBindGroup[]=[],shadowGroups:GPUBindGroup[]=[];
 try{
  for(let ordinal=0;ordinal<count;ordinal++){
   const entry=options.entries[ordinal]!;
   const data=new Uint32Array([entry.tlasRoot,ordinal,count,entry.firstTriangle,entry.triangleCount,entry.geometryId,entry.primitiveId,1]);
   const uniform=device.createBuffer({label:'Terra persistent world GI range params',size:WORLD_GI_MULTI_PARAMS_BYTES,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
   uniforms.push(uniform);new Uint32Array(uniform.getMappedRange()).set(data);uniform.unmap();
   const maskEntry=mask?(entry as WorldGiMaskGpuRange).mask:undefined;
   bvhGroups.push(device.createBindGroup({layout:options.bvhLayout,entries:[...entry.buffers.map((buffer,binding)=>({binding,resource:{buffer}})),
    ...(maskEntry?[{binding:7,resource:{buffer:maskEntry.uniform}},{binding:8,resource:maskEntry.textureView},{binding:9,resource:maskEntry.sampler}]:[])]}));
   const make=(state:GPUBuffer)=>device.createBindGroup({layout:options.stateLayout,entries:[
    {binding:0,resource:{buffer:state,size:stateBytes}},{binding:1,resource:{buffer:uniform}}]});
   primaryGroups.push(make(options.primary));shadowGroups.push(make(options.shadow));
  }
  if(!options.isCurrent())throw Error('world GI range owner stale');
  let disposed=false;
  return {
   paramsBytes:bytes,dispatchCount:dispatches,
   encode(encoder:GPUCommandEncoder,kind:'primary'|'shadow'){
    if(disposed||!options.isCurrent())throw Error('world GI range owner unavailable');
    const stateGroups=kind==='primary'?primaryGroups:kind==='shadow'?shadowGroups:undefined;
    if(!stateGroups)throw Error('invalid world GI range phase');
    // Each WebGPU compute dispatch is its own ordered usage scope. Keep the
    // same manifest and state dependencies while avoiding per-range pass setup.
    let pass=encoder.beginComputePass({label:'Terra world GI multi-range traversal'});
    pass.setPipeline(options.initPipeline);pass.setBindGroup(0,bvhGroups[0]!);pass.setBindGroup(1,stateGroups[0]!);pass.dispatchWorkgroups(groups);
    if(options.separatePasses){pass.end();pass=encoder.beginComputePass({label:'Terra world GI range traversal'});}
    pass.setPipeline(options.tracePipeline);
    for(let i=0;i<count;i++){
     if(options.separatePasses&&i>0){pass.end();pass=encoder.beginComputePass({label:'Terra world GI range traversal'});pass.setPipeline(options.tracePipeline);}
     pass.setBindGroup(0,bvhGroups[i]!);pass.setBindGroup(1,stateGroups[i]!);pass.dispatchWorkgroups(groups);
    }
    pass.end();
   },
   disposeAfterFence(){if(!disposed){disposed=true;for(const buffer of uniforms)try{buffer.destroy();}catch{}}},
  };
 }catch(error){for(const buffer of uniforms)try{buffer.destroy();}catch{}throw error;}
}

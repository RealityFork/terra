import {validateWorldGiMultiRangeManifest,WORLD_GI_MULTI_PARAMS_BYTES,WORLD_GI_MULTI_STATE_BYTES,
 type WorldGiGpuRange} from './world-gi-bvh-multi-traversal.ts';
import type {WorldGiRangePlan} from './world-gi-bvh-ranges.ts';

/**
 * Encodes one batched query in an unsubmitted encoder. The owner is responsible
 * for provenanced range buffers, immutable scene/pose/rays, aggregate candidate
 * and retired memory admission, error scopes, and fencing the returned uniform
 * buffers after submit. On throw the entire encoder must be discarded.
 */
export function encodeWorldGiMultiRangeBatch(device:GPUDevice,encoder:GPUCommandEncoder,options:{
 readonly plan:WorldGiRangePlan;readonly entries:readonly WorldGiGpuRange[];
 readonly initPipeline:GPUComputePipeline;readonly tracePipeline:GPUComputePipeline;
 readonly bvhLayout:GPUBindGroupLayout;readonly stateLayout:GPUBindGroupLayout;
 /** Pre-populated per-ray records: origin/min and direction/max at byte offsets 80/96. */
 readonly state:GPUBuffer;readonly rayCount:number;readonly maxDispatches:number;readonly maxParamsBytes:number;
 readonly isCurrent:()=>boolean;
}):{readonly dispatchCount:number;readonly paramsBytes:number;disposeAfterFence():void}{
 if(!device||!encoder||!options||typeof options.isCurrent!=='function'||!options.isCurrent())throw Error('world GI multi-range scene unavailable');
 validateWorldGiMultiRangeManifest(options.plan,options.entries);
 const count=options.entries.length,dispatchCount=count+1,rayCount=options.rayCount;
 if(!Number.isSafeInteger(rayCount)||rayCount<1||rayCount>65536||
    !Number.isSafeInteger(options.maxDispatches)||dispatchCount>options.maxDispatches||
    !Number.isSafeInteger(options.maxParamsBytes)||count*WORLD_GI_MULTI_PARAMS_BYTES>options.maxParamsBytes)
  throw Error('world GI multi-range dispatch budget exceeded');
 const groups=Math.ceil(rayCount/64),stateBytes=rayCount*WORLD_GI_MULTI_STATE_BYTES,paramsBytes=count*WORLD_GI_MULTI_PARAMS_BYTES;
 if(!device.limits||device.limits.maxBindGroups<2||device.limits.maxStorageBuffersPerShaderStage<8||
    groups>device.limits.maxComputeWorkgroupsPerDimension||stateBytes>device.limits.maxBufferSize||
    stateBytes>device.limits.maxStorageBufferBindingSize)throw Error('world GI multi-range device limits exceeded');
 if(!options.state||options.state.size<stateBytes||(options.state.usage&0x80)===0)throw Error('invalid multi-range state storage');
 for(const entry of options.entries){
  if(entry.tlasRoot*32+32>entry.buffers[0]!.size||
     entry.buffers.some(b=>b.size>device.limits.maxBufferSize||b.size>device.limits.maxStorageBufferBindingSize))
   throw Error('world GI range exceeds device binding limits');
 }
 if(!options.isCurrent())throw Error('world GI multi-range scene changed');
 const owned:GPUBuffer[]=[];
 try{
  const bvhGroups:GPUBindGroup[]=[],stateGroups:GPUBindGroup[]=[];
  for(let ordinal=0;ordinal<count;ordinal++){
   const entry=options.entries[ordinal]!,data=new Uint32Array([entry.tlasRoot,ordinal,count,entry.firstTriangle,
    entry.triangleCount,entry.geometryId,entry.primitiveId,1]);
   const uniform=device.createBuffer({label:'Terra world GI range parameters',size:WORLD_GI_MULTI_PARAMS_BYTES,
    usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});owned.push(uniform);
   new Uint32Array(uniform.getMappedRange()).set(data);uniform.unmap();
   bvhGroups.push(device.createBindGroup({layout:options.bvhLayout,entries:entry.buffers.map((buffer,binding)=>({binding,resource:{buffer}}))}));
   stateGroups.push(device.createBindGroup({layout:options.stateLayout,entries:[
    {binding:0,resource:{buffer:options.state,size:stateBytes}},{binding:1,resource:{buffer:uniform}}]}));
  }
  if(!options.isCurrent())throw Error('world GI multi-range scene changed');
  let pass=encoder.beginComputePass({label:'Terra world GI multi-range init'});
  pass.setPipeline(options.initPipeline);pass.setBindGroup(0,bvhGroups[0]!);pass.setBindGroup(1,stateGroups[0]!);pass.dispatchWorkgroups(groups);pass.end();
  for(let i=0;i<count;i++){
   pass=encoder.beginComputePass({label:'Terra world GI range traversal'});
   pass.setPipeline(options.tracePipeline);pass.setBindGroup(0,bvhGroups[i]!);pass.setBindGroup(1,stateGroups[i]!);pass.dispatchWorkgroups(groups);pass.end();
  }
  let disposed=false;
  return {dispatchCount,paramsBytes,disposeAfterFence(){if(disposed)return;disposed=true;for(const buffer of owned)buffer.destroy();}};
 }catch(error){for(const buffer of owned)try{buffer.destroy();}catch{/* continue */}throw error;}
}

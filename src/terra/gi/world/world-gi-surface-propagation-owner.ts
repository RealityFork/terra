import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import {WORLD_GI_SURFACE_PROPAGATION_WGSL,validateWorldGiSurfacePropagation} from './world-gi-surface-propagation.ts';

/**
 * Private owner for the experimental propagation shader. The caller must
 * provide a complete same-generation traversal over exactly the supplied
 * state buffer and target count. Inputs, metadata, full BVH and material/light
 * revisions must remain immutable through submission and GPU retirement.
 * The callback is encoded between prepare and resolve in the same encoder.
 * No encoder may be submitted after disposeAfterFence or scene invalidation.
 */
export async function createWorldGiSurfacePropagation(device:GPUDevice,o:{
 readonly sources:GPUBuffer;readonly targets:GPUBuffer;readonly radiance:GPUBuffer;
 readonly states:GPUBuffer;readonly choices:GPUBuffer;readonly output:GPUBuffer;
 readonly sourceCount:number;readonly targetCount:number;readonly rangeCount:number;
 readonly radius:number;readonly minNormalDot:number;readonly maxPlaneDistance:number;readonly endpointEpsilon:number;
 readonly maxBytes:number;readonly maxWork:number;readonly maxDispatches:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(promise:Promise<T>)=>Promise<T>;
 readonly encodeCompleteTraversal:(encoder:GPUCommandEncoder)=>void;
}){
 const admission=validateWorldGiSurfacePropagation(o);
 if(!device||typeof o.isCurrent!=='function'||!o.isCurrent()||typeof o.raceDeviceLoss!=='function'||
    typeof o.encodeCompleteTraversal!=='function')throw Error('world GI propagation unavailable');
 const groups=Math.ceil(o.targetCount/64);
 if(device.limits.maxBindGroups<1||device.limits.maxStorageBuffersPerShaderStage<6||
    groups>device.limits.maxComputeWorkgroupsPerDimension)throw Error('world GI propagation device limits exceeded');
 const buffers=[o.sources,o.targets,o.radiance,o.states,o.choices,o.output];
 const sizes=[o.sourceCount*48,o.targetCount*48,o.sourceCount*16,o.targetCount*112,o.targetCount*16,o.targetCount*16];
 for(let i=0;i<buffers.length;i++){
  const b=buffers[i]!,size=sizes[i]!;
  if(!b||!(b.usage&GPUBufferUsage.STORAGE)||b.size<size||size>device.limits.maxBufferSize||
     size>device.limits.maxStorageBufferBindingSize)throw Error('world GI propagation buffer unavailable');
 }
 let params:GPUBuffer|undefined,disposed=false;
 try{
  const prepared=await screenScopedSetup(device,()=>{
   params=device.createBuffer({label:'Terra propagation immutable params',size:32,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
   const memory=params.getMappedRange();new Uint32Array(memory,0,4).set([o.sourceCount,o.targetCount,0,0]);
   new Float32Array(memory,16,4).set([o.radius,o.minNormalDot,o.maxPlaneDistance,o.endpointEpsilon]);params.unmap();
   const layout=device.createBindGroupLayout({entries:[
    ...buffers.map((_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:binding<3?'read-only-storage' as const:'storage' as const}})),
    {binding:6,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const,minBindingSize:32}},
   ]});
   const module=device.createShaderModule({code:WORLD_GI_SURFACE_PROPAGATION_WGSL});
   const pipelineLayout=device.createPipelineLayout({bindGroupLayouts:[layout]});
   const group=device.createBindGroup({layout,entries:[
    ...buffers.map((buffer,binding)=>({binding,resource:{buffer,size:sizes[binding]}})),
    {binding:6,resource:{buffer:params}},
   ]});
   return {module,pipelineLayout,group};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(prepared.module.getCompilationInfo());
  const errors=info.messages.filter(m=>m.type==='error');if(errors.length)throw Error(errors.map(e=>e.message).join('; '));
  const [prepare,resolve]=await Promise.all([
   o.raceDeviceLoss(device.createComputePipelineAsync({layout:prepared.pipelineLayout,compute:{module:prepared.module,entryPoint:'terraPropagationPrepare'}})),
   o.raceDeviceLoss(device.createComputePipelineAsync({layout:prepared.pipelineLayout,compute:{module:prepared.module,entryPoint:'terraPropagationResolve'}})),
  ]);
  if(!o.isCurrent())throw Error('world GI propagation became stale');
  return {
   admission,
   encode(encoder:GPUCommandEncoder){
    if(disposed||!o.isCurrent())throw Error('world GI propagation unavailable');
    const run=(pipeline:GPUComputePipeline)=>{const pass=encoder.beginComputePass({label:'Terra surface propagation'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,prepared.group);pass.dispatchWorkgroups(groups);pass.end();};
    run(prepare);o.encodeCompleteTraversal(encoder);run(resolve);
   },
   /** Call only after all encoders have been submitted and their fence settled. */
   disposeAfterFence(){if(!disposed){disposed=true;params?.destroy();params=undefined;}},
  };
 }catch(error){params?.destroy();throw error;}
}

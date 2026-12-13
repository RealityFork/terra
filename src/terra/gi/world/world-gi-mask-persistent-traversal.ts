import {WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL} from './world-gi-mask-textured-traversal.ts';
import {createWorldGiPersistentRanges} from './geometry/world-gi-bvh-multi-persistent.ts';
import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import type {WorldGiMultiGpuSnapshot} from './geometry/world-gi-bvh-multi-owner.ts';

/** Alpha-aware traversal used between the existing primary/shadow bounce
 * phases. Results use the unchanged 112B multi state consumed by the 36f
 * color/emission bounce. For each candidate, MASK samples base alpha at mip 0;
 * this is approximate versus raster implicit LOD. Cutoff ambiguity remains
 * status 2. The caller must reserve all snapshot, state, params and bind-group
 * resources and retain snapshot/texture source lease until the final fence or
 * device loss. Do not use the opaque traversal with this snapshot.
 *
 * racePreparation must reject on cancellation, stale scene or device loss,
 * observe late rejections, and not abandon already-submitted work. Encoders
 * must be discarded if any phase fails.
 */
export async function createWorldGiMaskPersistentTraversal(device:GPUDevice,options:{
 readonly snapshot:WorldGiMultiGpuSnapshot;readonly primary:GPUBuffer;readonly shadow:GPUBuffer;
 readonly rayCount:number;readonly maxDispatches:number;readonly maxParamsBytes:number;readonly closestHitPruning?:boolean;
 readonly isCurrent:()=>boolean;readonly racePreparation:<T>(operation:Promise<T>)=>Promise<T>;
}){
 if(!device||!options||!options.snapshot||options.snapshot.layout!=='mask-mip0'||
    options.snapshot.entries.length!==0||!options.snapshot.maskEntries?.length||
    (options.closestHitPruning!==undefined&&typeof options.closestHitPruning!=='boolean')||
    typeof options.isCurrent!=='function'||!options.isCurrent()||typeof options.racePreparation!=='function')
  throw Error('MASK traversal snapshot unavailable');
 let persistent:ReturnType<typeof createWorldGiPersistentRanges>|undefined;
 try{
  const setup=await screenScopedSetup(device,()=>{
   const bvhLayout=device.createBindGroupLayout({entries:[
    ...Array.from({length:7},(_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),
    {binding:7,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const}},
    {binding:8,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'float' as const}},
    {binding:9,visibility:GPUShaderStage.COMPUTE,sampler:{type:'filtering' as const}},
   ]});
   const stateLayout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage' as const}},
    {binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform' as const}},
   ]});
   const needle='terraTraceWorldBvh(state.origin.xyz,state.direction.xyz,state.origin.w,state.direction.w,multiParams.info.x)';
   const source=options.closestHitPruning?(()=>{
    if(WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL.split(needle).length!==2)throw Error('closest-hit traversal seam changed');
    // Certified range bounds allow pruning distances beyond an already found hit.
    return WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL.replace(needle,
     'terraTraceWorldBvh(state.origin.xyz,state.direction.xyz,state.origin.w,select(state.direction.w,state.distanceBary.x,state.progress.z==1u),multiParams.info.x)');
   })():WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL;
   const shader=device.createShaderModule({label:'Terra mip0 MASK world traversal',code:source});
   const layout=device.createPipelineLayout({bindGroupLayouts:[bvhLayout,stateLayout]});
   return {bvhLayout,stateLayout,shader,layout};
  },options.racePreparation);
  if(!options.isCurrent())throw Error('MASK traversal source changed');
  const info=await options.racePreparation(setup.shader.getCompilationInfo());
  const errors=info.messages.filter(message=>message.type==='error');
  if(errors.length)throw Error('MASK traversal shader invalid: '+errors.map(message=>message.message).join('; '));
  if(!options.isCurrent())throw Error('MASK traversal source changed');
  const pipelines=await options.racePreparation(Promise.all([
   device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.shader,entryPoint:'terraMultiInit'}}),
   device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.shader,entryPoint:'terraMultiTrace'}}),
  ]));
  if(!options.isCurrent())throw Error('MASK traversal source changed');
  await screenScopedSetup(device,()=>{
   persistent=createWorldGiPersistentRanges(device,{plan:options.snapshot.plan,entries:options.snapshot.maskEntries!,
    layout:'mask-mip0',initPipeline:pipelines[0]!,tracePipeline:pipelines[1]!,bvhLayout:setup.bvhLayout,stateLayout:setup.stateLayout,
    primary:options.primary,shadow:options.shadow,rayCount:options.rayCount,maxDispatches:options.maxDispatches,
    maxParamsBytes:options.maxParamsBytes,isCurrent:options.isCurrent});
  },options.racePreparation);
  if(!options.isCurrent())throw Error('MASK traversal source changed');
  const result=persistent!;
  return {
   paramsBytes:result.paramsBytes,dispatchCount:result.dispatchCount,
   encode(encoder:GPUCommandEncoder,phase:'primary'|'shadow'){result.encode(encoder,phase);},
   /** Call only after every encoder using these groups has retired or device loss. */
   disposeAfterFence(){result.disposeAfterFence();},
  };
 }catch(error){persistent?.disposeAfterFence();throw error;}
}

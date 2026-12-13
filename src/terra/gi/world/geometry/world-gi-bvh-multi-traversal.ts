import {WORLD_GI_BVH_TRAVERSAL_WGSL} from './world-gi-bvh-traversal.ts';
import type {WorldGiRangePlan,WorldGiTriangleRange} from './world-gi-bvh-ranges.ts';

/** One provenanced GPU range; owner retains all buffers until submitted work completes. */
export interface WorldGiGpuRange {
 readonly rangeId:number;readonly firstTriangle:number;readonly triangleCount:number;
 readonly geometryId:number;readonly primitiveId:number;readonly tlasRoot:number;
 readonly buffers:readonly GPUBuffer[];
}
export const WORLD_GI_MULTI_STATE_BYTES=112;
export const WORLD_GI_MULTI_PARAMS_BYTES=32;
export const WORLD_GI_MULTI_MAX_RANGES=4096;

/**
 * Metadata gate before dispatch. Packer/owner must independently validate that
 * the seven buffers really belong to the corresponding private range snapshot,
 * device limits, f32 bounds and generations; buffer identity cannot be inferred.
 */
export function validateWorldGiMultiRangeManifest(plan:WorldGiRangePlan,entries:readonly WorldGiGpuRange[]):void {
 if(!plan||!plan.plannedComplete||plan.uncovered.length||!Array.isArray(entries)||!entries.length||
    entries.length>WORLD_GI_MULTI_MAX_RANGES||entries.length!==plan.ranges.length)throw Error('incomplete world GI range coverage');
 const expected=new Map<number,WorldGiTriangleRange>(),groups=new Map<number,WorldGiTriangleRange[]>();
 for(const range of plan.ranges){
  if(!Number.isSafeInteger(range.rangeId)||range.rangeId<0||expected.has(range.rangeId)||
     !Number.isSafeInteger(range.firstTriangle)||range.firstTriangle<0||!Number.isSafeInteger(range.triangleCount)||
     range.triangleCount<1||range.firstTriangle+range.triangleCount>0x7fffffff)throw Error('invalid world GI range identity');
  expected.set(range.rangeId,range);const id=range.geometry.geometryId,group=groups.get(id)??[];group.push(range);groups.set(id,group);
 }
 for(const group of groups.values()){
  group.sort((a,b)=>a.firstTriangle-b.firstTriangle);const first=group[0]!,geometry=first.geometry;
  let next=0;for(const range of group){
   if(range.geometry!==geometry||range.firstTriangle!==next||range.instances.length!==first.instances.length||
      range.instances.some((instance,index)=>instance!==first.instances[index]))throw Error('range provenance or coverage mismatch');
   next+=range.triangleCount;
  }
  if(next!==geometry.indices.length/3)throw Error('incomplete primitive range coverage');
 }
 const seen=new Set<number>();
 for(const entry of entries){
  const range=expected.get(entry.rangeId);
  if(!range||seen.has(entry.rangeId)||entry.firstTriangle!==range.firstTriangle||entry.triangleCount!==range.triangleCount||
     entry.geometryId!==range.geometry.geometryId||entry.primitiveId!==range.geometry.primitiveId||
     !Number.isSafeInteger(entry.tlasRoot)||entry.tlasRoot<0||entry.tlasRoot>0x7fffffff||
     !Array.isArray(entry.buffers)||entry.buffers.length!==7)throw Error('invalid or duplicate GPU range');
  for(const b of entry.buffers)if(!b||!Number.isSafeInteger(b.size)||b.size<1||(b.usage&0x80)===0)throw Error('invalid GPU range buffer');
  seen.add(entry.rangeId);
 }
}

/**
 * group 0 = seven existing BVH storage buffers; group 1 binding 0 = mutable
 * array of 112-byte per-ray states, binding 1 = immutable 32-byte params for
 * THIS range dispatch. Each state must initially contain origin=(xyz,minDistance)
 * and direction=(xyz,maxDistance); init preserves them.
 * info=(tlasRoot,dispatchOrdinal,expectedCount,originalTriangleBase),
 * range=(triangleCount,geometryId,primitiveId,coverageVerified[0|1]).
 *
 * Dispatch ceil(rayCount/64) workgroups per dispatch: init once, then dispatch
 * every range in ordinal order, covering the entire batch. Dispatches may
 * share a compute pass. Each dispatch must bind its own immutable params buffer (never queue-write one
 * buffer between passes). Use a state only when progress.w=1: status 0=miss,
 * 1=hit, 2=unavailable. Missing/out-of-order/invalid ranges never yield a
 * completed miss. A verified host manifest and same ray/scene generation for
 * all dispatches are mandatory. No hardware ray tracing or GI is implied.
 */
export const WORLD_GI_MULTI_TRAVERSAL_WGSL=WORLD_GI_BVH_TRAVERSAL_WGSL+'\n'+/* wgsl */ `
struct TerraMultiRangeState {
 progress:vec4<u32>, ids:vec4<u32>, material:vec4<u32>, distanceBary:vec4<f32>, normal:vec4<f32>,
 origin:vec4<f32>, direction:vec4<f32>,
}
struct TerraMultiRangeParams { info:vec4<u32>, rangeInfo:vec4<u32> }
@group(1) @binding(0) var<storage,read_write> multiStates:array<TerraMultiRangeState>;
@group(1) @binding(1) var<uniform> multiParams:TerraMultiRangeParams;
fn terraMultiUnavailable(index:u32){
 multiStates[index].progress.z=2u;multiStates[index].progress.w=1u;
}
@compute @workgroup_size(64) fn terraMultiInit(@builtin(global_invocation_id) id:vec3<u32>){
 let index=id.x;if(index>=arrayLength(&multiStates)){return;}
 multiStates[index].progress=vec4<u32>(0u,multiParams.info.z,0u,0u);
 multiStates[index].ids=vec4<u32>(0u);multiStates[index].material=vec4<u32>(0u);
 multiStates[index].distanceBary=vec4<f32>(multiStates[index].direction.w,0.0,0.0,0.0);
 multiStates[index].normal=vec4<f32>(0.0);
 if(multiParams.info.z==0u||multiParams.info.z>4096u||multiParams.rangeInfo.w!=1u){terraMultiUnavailable(index);}
}
@compute @workgroup_size(64) fn terraMultiTrace(@builtin(global_invocation_id) id:vec3<u32>){
 let index=id.x;if(index>=arrayLength(&multiStates)){return;}
 let state=multiStates[index];if(state.progress.w!=0u){return;}
 if(multiParams.rangeInfo.w!=1u||multiParams.info.z!=state.progress.y||
    multiParams.info.y!=state.progress.x||multiParams.info.y>=multiParams.info.z||
    multiParams.rangeInfo.x==0u){terraMultiUnavailable(index);return;}
 let hit=terraTraceWorldBvh(state.origin.xyz,state.direction.xyz,state.origin.w,state.direction.w,multiParams.info.x);
 if(hit.status==2u){terraMultiUnavailable(index);return;}
 if(hit.status==1u){
  if(hit.geometryId!=multiParams.rangeInfo.y||hit.primitiveId!=multiParams.rangeInfo.z||
     hit.triangleId>=multiParams.rangeInfo.x||multiParams.info.w>0xffffffffu-hit.triangleId){terraMultiUnavailable(index);return;}
  if(state.progress.z==0u||hit.distance<state.distanceBary.x){
   multiStates[index].progress.z=1u;multiStates[index].ids=vec4<u32>(hit.instanceId,hit.geometryId,hit.primitiveId,multiParams.info.w+hit.triangleId);
   multiStates[index].material=vec4<u32>(hit.materialId,0u,0u,0u);multiStates[index].distanceBary=vec4<f32>(hit.distance,hit.barycentric);
   multiStates[index].normal=vec4<f32>(hit.normal,0.0);
  }
 }else if(hit.status!=0u){terraMultiUnavailable(index);return;}
 multiStates[index].progress.x=state.progress.x+1u;
 if(state.progress.x+1u==state.progress.y){multiStates[index].progress.w=1u;}
}
`;

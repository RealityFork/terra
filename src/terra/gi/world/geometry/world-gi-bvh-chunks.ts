import type {WorldGiBvhLimits,WorldGiBvhSnapshot} from './world-gi-bvh-builder.ts';
import {buildWorldGiBvhAsync,WorldGiWorkerCancelled,type WorldGiBvhWorkerLike} from './world-gi-bvh-worker.ts';
import {planWorldGiSceneSnapshot,snapshotWorldGiScene,type WorldGiSceneSnapshotSource,type WorldGiSnapshotPlan,type WorldGiSnapshotReservation} from './world-gi-bvh-scene-snapshot.ts';

export interface WorldGiChunk {
 readonly index:number;readonly source:WorldGiSceneSnapshotSource;readonly plan:WorldGiSnapshotPlan;
 /** Conservative packer requirement including validation arrays. */
 readonly packBytesUpperBound:number;
}
export interface WorldGiChunkCoverage {
 readonly chunks:readonly WorldGiChunk[];
 readonly opaqueGeometryCount:number;readonly coveredGeometryCount:number;
 readonly uncovered:readonly {geometryId:number;reason:string}[];
 readonly excludedBlendDraws:number;
 readonly complete:boolean;
}
function packedUpper(source:WorldGiSceneSnapshotSource,plan:WorldGiSnapshotPlan):number {
 const nodes=plan.nodeBufferBytes/32,t=plan.triangleCount,v=plan.vertexCount,i=plan.instanceCount,g=source.geometries.length;
 // 7 packed buffers plus the packer's simultaneous topology/coverage arrays.
 const n=plan.nodeBufferBytes+t*4+i*4+g*32+v*16+t*12+i*144+nodes+2*t+i;
 if(!Number.isSafeInteger(n))throw Error('chunk pack budget overflow');return n;
}
/**
 * Metadata-only admission. Each primitive and all its instances stay together.
 * Unadmitted geometry is explicit; incomplete coverage must never become a miss.
 */
export function planWorldGiChunks(source:WorldGiSceneSnapshotSource,options:{
 readonly limits:WorldGiBvhLimits;readonly maxPackedBytes:number;readonly maxChunks:number;
}):WorldGiChunkCoverage{
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||
    !Number.isSafeInteger(options.maxChunks)||options.maxChunks<1||options.maxChunks>65536||
    !Number.isSafeInteger(options.maxPackedBytes)||options.maxPackedBytes<1||options.maxPackedBytes>128*1024*1024)
  throw Error('invalid chunk planning input');
 if(source.maskDraws!==0)throw Error('world GI MASK is unsupported');
 if(!Number.isSafeInteger(source.excludedBlendDraws)||source.excludedBlendDraws<0)throw Error('invalid BLEND count');
 // The current greedy metadata planner is synchronous and quadratic in the
 // number of geometries; cap it until a worker/incremental planner replaces it.
 if(source.geometries.length>1024||source.instances.length>4096)throw Error('synchronous scene planning cap exceeded');
 const ids=new Set<number>(),groups=new Map<number,WorldGiSceneSnapshotSource['instances'][number][]>();
 for(const g of source.geometries){
  if(!Number.isSafeInteger(g.geometryId)||g.geometryId<0||ids.has(g.geometryId))throw Error('invalid geometry identity');
  ids.add(g.geometryId);groups.set(g.geometryId,[]);
 }
 const instanceIds=new Set<number>();
 for(const inst of source.instances){
  if(!Number.isSafeInteger(inst.instanceId)||inst.instanceId<0||instanceIds.has(inst.instanceId))throw Error('invalid instance identity');
  instanceIds.add(inst.instanceId);const list=groups.get(inst.geometryId);if(!list)throw Error('instance references unknown geometry');list.push(inst);
 }
 const chunks:WorldGiChunk[]=[],uncovered:{geometryId:number;reason:string}[]=[];
 let geometry:WorldGiSceneSnapshotSource['geometries'][number][]=[],instances:WorldGiSceneSnapshotSource['instances'][number][]=[];
 const candidate=(gs:typeof geometry,is:typeof instances)=>({geometries:gs,instances:is,excludedBlendDraws:source.excludedBlendDraws,maskDraws:0});
 function admitted(gs:typeof geometry,is:typeof instances):{plan:WorldGiSnapshotPlan;packed:number}{
  const value=candidate(gs,is),plan=planWorldGiSceneSnapshot(value,options.limits),packed=packedUpper(value,plan);
  if(packed>options.maxPackedBytes)throw Error('packed and validation budget exceeded');return {plan,packed};
 }
 function flush(){
  if(!geometry.length)return;
  const chunkSource=candidate(geometry,instances),{plan,packed}=admitted(geometry,instances);
  chunks.push({index:chunks.length,source:chunkSource,plan,packBytesUpperBound:packed});geometry=[];instances=[];
 }
 for(const g of source.geometries){
  const associated=groups.get(g.geometryId)!;
  if(!associated.length){uncovered.push({geometryId:g.geometryId,reason:'no matching instance'});continue;}
  try{admitted([g],associated);}catch(error){uncovered.push({geometryId:g.geometryId,reason:error instanceof Error?error.message:String(error)});continue;}
  if(geometry.length){try{admitted([...geometry,g],[...instances,...associated]);}catch{flush();}}
  if(chunks.length>=options.maxChunks){uncovered.push({geometryId:g.geometryId,reason:'chunk count budget exceeded'});continue;}
  geometry.push(g);instances.push(...associated);
 }
 flush();
 return {chunks,opaqueGeometryCount:source.geometries.length,coveredGeometryCount:source.geometries.length-uncovered.length,
  uncovered,excludedBlendDraws:source.excludedBlendDraws,complete:uncovered.length===0&&source.geometries.length>0};
}

/** A hit is definitive only if all scene chunks were successfully searched. */
export type WorldGiChunkHit<T>={readonly state:'hit';readonly distance:number;readonly value:T}|{readonly state:'miss'}|{readonly state:'unavailable';readonly reason:string};
export interface WorldGiChunkObservation<T>{readonly chunkIndex:number;readonly result:WorldGiChunkHit<T>}
/** Caller must also ensure all observations use the same scene/pose/ray snapshot. */
export function resolveWorldGiChunkHits<T>(coverage:Pick<WorldGiChunkCoverage,'complete'|'chunks'>,observations:readonly WorldGiChunkObservation<T>[]):WorldGiChunkHit<T>{
 if(!coverage.complete||observations.length!==coverage.chunks.length||observations.length===0)return {state:'unavailable',reason:'incomplete world geometry coverage'};
 const expected=new Set<number>(),seen=new Set<number>();
 for(const chunk of coverage.chunks){
  if(!Number.isSafeInteger(chunk.index)||chunk.index<0||expected.has(chunk.index))return {state:'unavailable',reason:'invalid chunk identities'};
  expected.add(chunk.index);
 }
 let best:Extract<WorldGiChunkHit<T>,{state:'hit'}>|undefined;
 for(const observation of observations){
  if(!Number.isSafeInteger(observation.chunkIndex)||!expected.has(observation.chunkIndex)||seen.has(observation.chunkIndex))
   return {state:'unavailable',reason:'missing, unknown or duplicate chunk observation'};
  seen.add(observation.chunkIndex);const result=observation.result;
  if(result.state==='unavailable')return result;
  if(result.state==='hit'){
   if(!Number.isFinite(result.distance)||result.distance<0)return {state:'unavailable',reason:'invalid hit distance'};
   if(!best||result.distance<best.distance)best=result;
  }else if(result.state!=='miss')return {state:'unavailable',reason:'invalid chunk result'};
 }
 return best??{state:'miss'};
}

/**
 * Sequential preparation seam for an integrated owner. Before calling, owner
 * admits active+retired+all staged GPU resources; reserveChunk additionally
 * covers the worker snapshot/output/packing overlap. stage must copy/upload
 * before resolving and may not retain snapshot arrays. On any failure rollback
 * disposes staged resources. Publication belongs to the owner, which must
 * recheck generation synchronously immediately before committing.
 */
export async function prepareWorldGiChunks(coverage:WorldGiChunkCoverage,limits:WorldGiBvhLimits,options:{
 readonly isCurrent:()=>boolean;readonly signal?:AbortSignal;
 readonly reserveChunk:(plan:WorldGiSnapshotPlan)=>WorldGiSnapshotReservation;
 readonly stage:(chunk:WorldGiChunk,snapshot:WorldGiBvhSnapshot)=>Promise<void>;
 readonly rollback:()=>Promise<void>|void;
 readonly workerFactory?:()=>WorldGiBvhWorkerLike;
}):Promise<void>{
 const current=()=>{if(options.signal?.aborted||!options.isCurrent())throw new WorldGiWorkerCancelled();};
 try{
  current();if(!coverage.chunks.length)throw Error('no admitted world GI chunks');
  for(const chunk of coverage.chunks){
   current();const staged=await snapshotWorldGiScene(chunk.source,limits,{isCurrent:options.isCurrent,signal:options.signal,reserve:options.reserveChunk});
   try{
    const snapshot=await buildWorldGiBvhAsync(staged.input,limits,{isCurrent:options.isCurrent,signal:options.signal,workerFactory:options.workerFactory});
    current();await options.stage(chunk,snapshot);current();
   }finally{staged.reservation.release();}
  }
  current();
 }catch(error){await options.rollback();throw error;}
}

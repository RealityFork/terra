import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';

/** A receiver subset is not a BVH coverage manifest. The caller must retain the
 * full immutable source and require a complete full-scene BVH for all rays.
 * Selection decisions are explicit per source instance and must come from the
 * production material/draw eligibility checks. Counts are triangle-instances,
 * not visible pixels, and unsupported geometry remains direct-rendered. */
export interface WorldGiReceiverView {
 readonly sceneGeneration:number;
 readonly fullSource:WorldGiSceneSnapshotSource;
 readonly receiverSource:WorldGiSceneSnapshotSource;
 readonly eligibleInstanceIds:readonly number[];
 readonly coverage:Readonly<{totalOpaqueTriangles:number;eligibleTriangles:number;unsupportedTriangles:number;
  eligibleDraws:number;unsupportedDraws:number;excludedBlendDraws:number;visibleCoverage:'unknown'}>;
 readonly logicalBytes:number;
}
export function createWorldGiReceiverView(source:WorldGiSceneSnapshotSource,eligible:readonly boolean[],options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly isCurrent:()=>boolean;
}):WorldGiReceiverView {
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||!Array.isArray(eligible)||
    !source.geometries.length||!source.instances.length||source.geometries.length>2048||source.instances.length>2048||
    source.instances.length!==eligible.length||source.maskDraws!==0||!Number.isSafeInteger(source.excludedBlendDraws)||source.excludedBlendDraws<0||
    !Number.isSafeInteger(options.sceneGeneration)||options.sceneGeneration<0||
    !Number.isSafeInteger(options.maxBytes)||options.maxBytes<0||typeof options.isCurrent!=='function')
  throw Error('invalid receiver view input');
 const logicalBytes=source.geometries.length*128+source.instances.length*256;
 if(logicalBytes>options.maxBytes)throw Error('receiver view budget exceeded');
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 const byId=new Map<number,WorldGiSceneSnapshotSource['geometries'][number]>();
 for(const geometry of source.geometries){
  if(!geometry||!Number.isSafeInteger(geometry.geometryId)||geometry.geometryId<0||byId.has(geometry.geometryId)||
     !(geometry.indices instanceof Uint32Array)||!geometry.indices.length||geometry.indices.length%3)
   throw Error('invalid receiver source geometry');
  byId.set(geometry.geometryId,geometry);
 }
 const seen=new Set<number>(),used=new Set<number>(),instances:WorldGiSceneSnapshotSource['instances'][number][]=[],ids:number[]=[];
 let total=0,chosen=0;
 for(let i=0;i<source.instances.length;i++){
  const instance=source.instances[i]!,geometry=byId.get(instance.geometryId),decision=eligible[i];
  if(!Number.isSafeInteger(instance.instanceId)||instance.instanceId<0||seen.has(instance.instanceId)||!geometry||typeof decision!=='boolean')
   throw Error('invalid receiver source instance');
  seen.add(instance.instanceId);const triangles=geometry.indices.length/3;total+=triangles;
  if(!Number.isSafeInteger(total))throw Error('receiver triangle count overflow');
  if(decision){instances.push(instance);ids.push(instance.instanceId);used.add(geometry.geometryId);chosen+=triangles;}
 }
 if(!instances.length)throw Error('no eligible receiver draws');
 const geometries=source.geometries.filter(g=>used.has(g.geometryId));
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 const receiverSource=Object.freeze({geometries:Object.freeze(geometries),instances:Object.freeze(instances),excludedBlendDraws:0,maskDraws:0});
 return Object.freeze({sceneGeneration:options.sceneGeneration,fullSource:source,receiverSource,eligibleInstanceIds:Object.freeze(ids),
  coverage:Object.freeze({totalOpaqueTriangles:total,eligibleTriangles:chosen,unsupportedTriangles:total-chosen,
   eligibleDraws:instances.length,unsupportedDraws:source.instances.length-instances.length,excludedBlendDraws:source.excludedBlendDraws,
   visibleCoverage:'unknown' as const}),logicalBytes});
}

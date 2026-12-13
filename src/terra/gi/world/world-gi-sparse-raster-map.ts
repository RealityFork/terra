import {TERRA_PATCH_GI_PBR_RASTER_SENTINEL} from '../patch/patch-gi-pbr-raster.ts';
import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import {prepareWorldGiReceiverSelection,type WorldGiReceiverSelection} from './world-gi-receiver-selection.ts';

/** Per original renderer draw, in source instance order. Every source vertex
 * index is repeated in triangle-corner order. patchIndices use production flat
 * shader IDs; 0xffffffff means direct-only. The caller must preserve exact
 * source geometry/instance identity, source lease and generation through
 * upload, assemble its production 16-float vertices and sequential indices,
 * and publish selection + map atomically. */
export interface WorldGiSparseRasterDraw {
 readonly instanceId:number;readonly geometryId:number;readonly primitiveId:number;readonly materialId:number;
 readonly sourceVertexIndices:Uint32Array;readonly patchIndices:Uint32Array;
}
export interface WorldGiSparseRasterMap {
 readonly selection:WorldGiReceiverSelection;readonly draws:readonly WorldGiSparseRasterDraw[];
 readonly logicalCpuBytes:number;readonly expandedGpuBytes:number;readonly expandedVertexCount:number;
}
/** Bounded CPU mapping; does not allocate GPU or retain source buffers.
 * Counts expanded CPU geometry, temporary index and mapping arrays, selection,
 * and GPU vertex/index/patch streams simultaneously. Caller must add active,
 * pending, retired scene and owner budgets, actual device binding/size limits,
 * and fence retirement. This intentionally fails closed on oversized scenes;
 * it is not a scalable spatial cache or a complete GI coverage claim. */
export function prepareWorldGiSparseRasterMap(source:WorldGiSceneSnapshotSource,options:{
 readonly sceneGeneration:number;readonly maxSamples:number;readonly maxCpuBytes:number;readonly maxGpuBytes:number;
 readonly maxWork:number;readonly albedoByMaterial:ReadonlyMap<number,readonly number[]>;readonly isCurrent:()=>boolean;
}):WorldGiSparseRasterMap {
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||
    !safe(options.maxCpuBytes,512*1024*1024)||!safe(options.maxGpuBytes,512*1024*1024)||
    !safe(options.maxWork,10_000_000)||!safe(options.maxSamples,128)||options.maxSamples<1||
    typeof options.isCurrent!=='function')throw Error('invalid sparse raster limits');
 const ng=source.geometries.length,ni=source.instances.length;
 if(!ng||!ni||ng>65536||ni>65536)throw Error('sparse raster draw cap exceeded');
 // Budget the metadata preflight itself before building its Map.
 const selectorBytes=ng*128+ni*128+options.maxSamples*512;
 if(!Number.isSafeInteger(selectorBytes)||selectorBytes>options.maxCpuBytes||ng+ni>options.maxWork)throw Error('sparse raster preflight budget exceeded');
 if(!options.isCurrent())throw Error('sparse raster stale');
 const geometries=new Map<number,WorldGiSceneSnapshotSource['geometries'][number]>();
 for(const g of source.geometries){
  if(!g||!safe(g.geometryId,0x7fffffff)||geometries.has(g.geometryId)||!(g.indices instanceof Uint32Array)||
     !g.indices.length||g.indices.length%3||!(g.positions instanceof Float32Array)||!g.positions.length||g.positions.length%3)throw Error('invalid sparse raster geometry');
  geometries.set(g.geometryId,g);
 }
 let triangles=0;
 for(const instance of source.instances){
  if(!instance||!safe(instance.geometryId,0x7fffffff))throw Error('invalid sparse raster instance');
  const g=geometries.get(instance.geometryId);if(!g)throw Error('missing sparse raster geometry');
  triangles+=g.indices.length/3;
  if(!safe(triangles,2_000_000))throw Error('sparse raster triangle cap exceeded');
 }
 // Mapping: 3 corners × 2 u32 = 24 B/triangle. Future expanded CPU vertices
 // and sequential indices: 192 + 12. GPU streams: 192 + 12 + 12 = 216.
 const logicalCpuBytes=selectorBytes+triangles*228,expandedGpuBytes=triangles*216;
 const work=ng+ni+options.maxSamples*128+triangles*4;
 if(!Number.isSafeInteger(logicalCpuBytes)||logicalCpuBytes>options.maxCpuBytes||
    !Number.isSafeInteger(expandedGpuBytes)||expandedGpuBytes>options.maxGpuBytes||work>options.maxWork)throw Error('sparse raster budget exceeded');
 const selection=prepareWorldGiReceiverSelection(source,{sceneGeneration:options.sceneGeneration,maxSamples:options.maxSamples,
  maxBytes:selectorBytes,maxWork:Math.min(options.maxWork,1_000_000),albedoByMaterial:options.albedoByMaterial,isCurrent:options.isCurrent});
 if(selection.totalTriangles!==triangles)throw Error('sparse raster source changed');
 const draws:WorldGiSparseRasterDraw[]=[];let sample=0;
 for(const instance of source.instances){
  const g=geometries.get(instance.geometryId)!;
  const sourceVertexIndices=new Uint32Array(g.indices.length),patchIndices=new Uint32Array(g.indices.length);
  patchIndices.fill(TERRA_PATCH_GI_PBR_RASTER_SENTINEL);
  let last=-1;
  while(sample<selection.receivers.length&&selection.receivers[sample]!.instanceId===instance.instanceId){
   const receiver=selection.receivers[sample]!;
   if(receiver.sampleId!==sample||receiver.geometryId!==g.geometryId||receiver.primitiveId!==g.primitiveId||
      receiver.materialId!==g.materialId||receiver.originalTriangleId<=last||receiver.originalTriangleId>=g.indices.length/3)
    throw Error('sparse raster sample identity mismatch');
   const base=receiver.originalTriangleId*3;patchIndices.fill(sample,base,base+3);last=receiver.originalTriangleId;sample++;
  }
  for(let i=0;i<g.indices.length;i++){
   const index=g.indices[i]!;if(index>=g.positions.length/3)throw Error('sparse raster index outside geometry');sourceVertexIndices[i]=index;
  }
  draws.push(Object.freeze({instanceId:instance.instanceId,geometryId:g.geometryId,primitiveId:g.primitiveId,materialId:g.materialId,sourceVertexIndices,patchIndices}));
 }
 if(sample!==selection.selectedCount||!options.isCurrent())throw Error('sparse raster mapping stale or incomplete');
 return Object.freeze({selection,draws:Object.freeze(draws),logicalCpuBytes,expandedGpuBytes,expandedVertexCount:triangles*3});
}

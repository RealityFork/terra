import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import {prepareWorldGiReceiverSelection,type WorldGiReceiverSelection} from './world-gi-receiver-selection.ts';

/** Sorted (originalTriangleId,sampleId) pairs per renderer draw. Source index
 * and vertex buffers remain untouched. The consumer must validate the exact
 * source/generation and draw identities before atomic publication; a missing
 * triangle maps to 0xffffffff and direct lighting only. The source lease,
 * active/candidate/retired budgets and GPU fence are owned by the caller.
 * This lookup does not itself supply a vertex-pulling pipeline or claim
 * pixel parity, visible-area coverage, or performance improvement. */
export interface WorldGiCompactLookupDraw {
 readonly instanceId:number;readonly geometryId:number;readonly primitiveId:number;readonly materialId:number;
 readonly triangleCount:number;readonly firstEntry:number;readonly entryCount:number;
}
export interface WorldGiCompactLookup {
 readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;
 readonly selection:WorldGiReceiverSelection;readonly draws:readonly WorldGiCompactLookupDraw[];
 /** Two u32 per entry: original triangle ID then sample ID. */
 readonly entries:Uint32Array;readonly logicalCpuBytes:number;readonly gpuLookupBytes:number;
}
/** Work O(draws+samples), independent of unselected triangle payload. The
 * conservative logical cap includes selector and lookup metadata, not JS heap
 * or the renderer's geometry, storage copies, shader/pipeline or GPU resources.
 * This helper inspects only selected triangles: the consumer must validate all
 * original indices and geometry before any GPU vertex pulling. */
export function prepareWorldGiCompactLookup(source:WorldGiSceneSnapshotSource,options:{
 readonly sceneGeneration:number;readonly maxSamples:number;readonly maxCpuBytes:number;readonly maxLookupGpuBytes:number;
 readonly maxWork:number;readonly albedoByMaterial:ReadonlyMap<number,readonly number[]>;readonly isCurrent:()=>boolean;
}):WorldGiCompactLookup {
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||
    !safe(options.maxSamples,128)||!options.maxSamples||!safe(options.maxCpuBytes,0x7fffffff)||
    !safe(options.maxLookupGpuBytes,0x7fffffff)||!safe(options.maxWork,1_000_000)||
    typeof options.isCurrent!=='function')throw Error('invalid compact lookup limits');
 const ng=source.geometries.length,ni=source.instances.length;
 // Keep this synchronous metadata pass bounded; larger sources need a Worker.
 if(!ng||ng>4096||!ni||ni>4096)throw Error('compact lookup draw cap exceeded');
 const selectorBytes=ng*128+ni*128+options.maxSamples*512;
 const logicalCpuBytes=selectorBytes+ni*128+options.maxSamples*16;
 const gpuLookupBytes=options.maxSamples*8,work=ng+ni*2+options.maxSamples*130;
 if(!Number.isSafeInteger(logicalCpuBytes)||logicalCpuBytes>options.maxCpuBytes||gpuLookupBytes>options.maxLookupGpuBytes||
    !Number.isSafeInteger(work)||work>options.maxWork)throw Error('compact lookup budget exceeded');
 if(!options.isCurrent())throw Error('compact lookup stale');
 const selection=prepareWorldGiReceiverSelection(source,{sceneGeneration:options.sceneGeneration,maxSamples:options.maxSamples,
  maxBytes:selectorBytes,maxWork:options.maxWork,albedoByMaterial:options.albedoByMaterial,isCurrent:options.isCurrent});
 const geos=new Map(source.geometries.map(g=>[g.geometryId,g]));
 const entries=new Uint32Array(selection.selectedCount*2),draws:WorldGiCompactLookupDraw[]=[];
 let sample=0;
 for(const instance of source.instances){
  const geo=geos.get(instance.geometryId);if(!geo)throw Error('compact lookup geometry unavailable');
  const firstEntry=sample;let last=-1;
  while(sample<selection.receivers.length&&selection.receivers[sample]!.instanceId===instance.instanceId){
   const r=selection.receivers[sample]!;
   if(r.sampleId!==sample||r.geometryId!==geo.geometryId||r.primitiveId!==geo.primitiveId||r.materialId!==geo.materialId||
      r.originalTriangleId<=last||r.originalTriangleId>=geo.indices.length/3)throw Error('compact lookup sample identity mismatch');
   entries[sample*2]=r.originalTriangleId;entries[sample*2+1]=sample;last=r.originalTriangleId;sample++;
  }
  draws.push(Object.freeze({instanceId:instance.instanceId,geometryId:geo.geometryId,primitiveId:geo.primitiveId,
   materialId:geo.materialId,triangleCount:geo.indices.length/3,firstEntry,entryCount:sample-firstEntry}));
 }
 if(sample!==selection.selectedCount||!options.isCurrent())throw Error('compact lookup stale or incomplete');
 return Object.freeze({sourceIdentity:source,sceneGeneration:options.sceneGeneration,selection,draws:Object.freeze(draws),
  entries,logicalCpuBytes,gpuLookupBytes:entries.byteLength});
}

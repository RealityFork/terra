import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import {prepareWorldGiBounceSamples} from '../../renderer/static/static-renderer-world-gi-samples.ts';

/** Selection is per original triangle INSTANCE, ordered by source.instances.
 * A source lease must keep all arrays and matrices immutable until return.
 * The caller must validate scene/pose generation on publication and build its
 * own raster map: unselected triangles get an explicit direct-only sentinel.
 * Coverage counts triangle instances, not visible pixels or surface area. This
 * is not a spatial interpolation or full-scene GI coverage guarantee. */
export interface WorldGiSelectedReceiver {
 readonly sampleId:number;readonly instanceId:number;readonly geometryId:number;
 readonly primitiveId:number;readonly originalTriangleId:number;readonly materialId:number;
}
export interface WorldGiReceiverSelection {
 readonly sceneGeneration:number;readonly totalTriangles:number;readonly selectedCount:number;
 readonly unselectedCount:number;readonly excludedBlendDraws:number;
 readonly receivers:readonly WorldGiSelectedReceiver[];readonly records:Float32Array;
 readonly logicalBytes:number;
}
const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
const fixed=(a:Float32Array|Uint32Array)=>{
 const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('fixed unshared scene buffers required');
 try{new Uint8Array(b,0,0);}catch{throw Error('detached scene buffer');}
};
/** Returns records in the exact 20-float production bounce format, plus IDs
 * to map the result back to the source draw and triangle. Work is O(geometry +
 * instances + selected), independent of unselected index payload length.
 * Produces factor-only 20-float records, not textured 112-byte records. The
 * caller must validate ALL scene materials before using this limited path.
 * maxBytes is a conservative LOGICAL reservation, not a JS heap limit. */
export function prepareWorldGiReceiverSelection(source:WorldGiSceneSnapshotSource,options:{
 readonly sceneGeneration:number;readonly maxSamples:number;readonly maxBytes:number;readonly maxWork:number;
 readonly albedoByMaterial:ReadonlyMap<number,readonly number[]>;readonly isCurrent:()=>boolean;
}):WorldGiReceiverSelection {
 if(!source||!options||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||
    !safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||!safe(options.maxSamples,128)||options.maxSamples<1||
    !safe(options.maxBytes,0x7fffffff)||!safe(options.maxWork,1_000_000)||typeof options.isCurrent!=='function'||
    !options.albedoByMaterial||typeof options.albedoByMaterial.get!=='function'||
    !safe(source.excludedBlendDraws,0x7fffffff)||source.maskDraws!==0)throw Error('invalid receiver selection input');
 const ng=source.geometries.length,ni=source.instances.length;
 if(!ng||!ni||ng>65536||ni>65536)throw Error('receiver source count cap exceeded');
 // Reserve before allocating Maps and arrays. Includes retained selection and
 // bounded intermediate records/tuples; separately budget raster and GPU.
 const logicalBytes=ng*128+ni*128+options.maxSamples*512;
 const work=ng+ni+options.maxSamples*128;
 if(!Number.isSafeInteger(logicalBytes)||logicalBytes>options.maxBytes||work>options.maxWork)throw Error('receiver selection budget exceeded');
 if(!options.isCurrent())throw Error('receiver selection stale');
 const geometry=new Map<number,WorldGiSceneSnapshotSource['geometries'][number]>();
 for(const g of source.geometries){
  if(!g||!safe(g.geometryId,0x7fffffff)||!safe(g.primitiveId,0x7fffffff)||!safe(g.materialId,0x7fffffff)||
     typeof g.doubleSided!=='boolean'||geometry.has(g.geometryId)||!(g.positions instanceof Float32Array)||
     !(g.indices instanceof Uint32Array)||!g.positions.length||g.positions.length%3||!g.indices.length||g.indices.length%3)throw Error('invalid receiver geometry');
  fixed(g.positions);fixed(g.indices);geometry.set(g.geometryId,g);
 }
 const ids=new Set<number>(),spans:Array<{start:number;end:number;instance:WorldGiSceneSnapshotSource['instances'][number];g:WorldGiSceneSnapshotSource['geometries'][number]}>=[];
 let total=0;
 for(const instance of source.instances){
  if(!instance||!safe(instance.instanceId,0x7fffffff)||ids.has(instance.instanceId)||!safe(instance.geometryId,0x7fffffff)||
     !(instance.model instanceof Float32Array)||instance.model.length!==16)throw Error('invalid receiver instance');
  fixed(instance.model);ids.add(instance.instanceId);const g=geometry.get(instance.geometryId);if(!g)throw Error('missing receiver geometry');
  const start=total;total+=g.indices.length/3;if(!safe(total,0x7fffffff))throw Error('receiver triangle count exceeded');spans.push({start,end:total,instance,g});
 }
 const count=Math.min(total,options.maxSamples),receivers:WorldGiSelectedReceiver[]=[],samples:Array<{position:[number,number,number];normal:[number,number,number]}>=[],colors:Array<readonly number[]>=[];
 let cursor=0;
 for(let i=0;i<count;i++){
  const ordinal=Math.floor((2*i+1)*total/(2*count));
  while(cursor<spans.length&&ordinal>=spans[cursor]!.end)cursor++;
  const span=spans[cursor];if(!span||ordinal<span.start)throw Error('receiver mapping failed');
  const {g,instance}=span,tri=ordinal-span.start,m=instance.model;
  const color=options.albedoByMaterial.get(g.materialId);
  if(!color||color.length!==3||color.some(v=>!Number.isFinite(v)||v<0||v>1))throw Error('unsupported receiver albedo');
  if([...m].some(v=>!Number.isFinite(v))||m[3]!==0||m[7]!==0||m[11]!==0||m[15]!==1)throw Error('invalid receiver transform');
  const det=m[0]!*(m[5]!*m[10]!-m[9]!*m[6]!)-m[4]!*(m[1]!*m[10]!-m[9]!*m[2]!)+m[8]!*(m[1]!*m[6]!-m[5]!*m[2]!);
  if(!Number.isFinite(det)||Math.abs(det)<1e-12)throw Error('singular receiver transform');
  const p:Array<[number,number,number]>=[];
  for(let k=0;k<3;k++){const index=g.indices[tri*3+k]!;if(index>=g.positions.length/3)throw Error('receiver index outside geometry');
   const x=g.positions[index*3]!,y=g.positions[index*3+1]!,z=g.positions[index*3+2]!;
   const v:[number,number,number]=[Math.fround(m[0]!*x+m[4]!*y+m[8]!*z+m[12]!),Math.fround(m[1]!*x+m[5]!*y+m[9]!*z+m[13]!),Math.fround(m[2]!*x+m[6]!*y+m[10]!*z+m[14]!)];
   if(v.some(x=>!Number.isFinite(x)||Math.abs(x)>10000))throw Error('receiver position outside bounds');p.push(v);
  }
  const a=p[0]!,b=p[1]!,c=p[2]!,ux=b[0]-a[0],uy=b[1]-a[1],uz=b[2]-a[2],vx=c[0]-a[0],vy=c[1]-a[1],vz=c[2]-a[2],sign=det<0?-1:1;
  const nx=sign*(uy*vz-uz*vy),ny=sign*(uz*vx-ux*vz),nz=sign*(ux*vy-uy*vx),length=Math.hypot(nx,ny,nz);
  if(!Number.isFinite(length)||length<1e-12)throw Error('degenerate receiver triangle');
  const normal:[number,number,number]=[Math.fround(nx/length),Math.fround(ny/length),Math.fround(nz/length)];
  const position:[number,number,number]=[0,1,2].map(j=>Math.fround((a[j]!+b[j]!+c[j]!)/3+normal[j]!*0.05)) as [number,number,number];
  samples.push({position,normal});colors.push(color);
  receivers.push(Object.freeze({sampleId:i,instanceId:instance.instanceId,geometryId:g.geometryId,primitiveId:g.primitiveId,originalTriangleId:tri,materialId:g.materialId}));
 }
 const records=prepareWorldGiBounceSamples(samples,[1,1,1]);
 colors.forEach((color,i)=>records.set(color,i*20+8));
 if(!options.isCurrent())throw Error('receiver selection stale');
 return Object.freeze({sceneGeneration:options.sceneGeneration,totalTriangles:total,selectedCount:count,unselectedCount:total-count,
  excludedBlendDraws:source.excludedBlendDraws,receivers:Object.freeze(receivers),records,logicalBytes});
}

import type {StaticPrimitive} from '../../../gltf/gltf-static-mesh.ts';
import type {WorldGiSceneSnapshotSource} from './world-gi-bvh-scene-snapshot.ts';

/** Detached UV/index payload for ORIGINAL geometry IDs and triangle IDs.
 * Caller must keep source + primitive attributes immutable under a scene lease
 * through this synchronous call, compare sourceIdentity and sceneGeneration to
 * the multi-range owner/plan, and retain all GPU inputs until fence or loss.
 * The separate original index buffer is mandatory: range BVH indices use
 * compact remapped vertex IDs. bytes counts payload only; budget CPU snapshot,
 * staging/upload, GPU, active/candidate/retired overlap separately. */
export type WorldGiOriginalUvSnapshot =
 | {readonly state:'ready';readonly sceneGeneration:number;readonly sourceIdentity:WorldGiSceneSnapshotSource;
    readonly uv:Float32Array;readonly indices:Uint32Array;readonly geometry:Uint32Array;readonly bytes:number}
 | {readonly state:'unavailable';readonly reason:string};

export function snapshotWorldGiOriginalUv0(source:WorldGiSceneSnapshotSource,entries:readonly {geometryId:number;primitive:StaticPrimitive}[],
 options:{sceneGeneration:number;maxBytes:number;isCurrent:()=>boolean}):WorldGiOriginalUvSnapshot {
 const no=(reason:string):WorldGiOriginalUvSnapshot=>({state:'unavailable',reason});
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!source||!Array.isArray(source.geometries)||!Array.isArray(entries)||!options||
    !safe(options.sceneGeneration,Number.MAX_SAFE_INTEGER)||!safe(options.maxBytes,128*1024*1024)||options.maxBytes<1||
    typeof options.isCurrent!=='function'||source.maskDraws!==0||
    !source.geometries.length||source.geometries.length>4096||entries.length!==source.geometries.length)return no('invalid source or budget');
 if(!options.isCurrent())return no('scene changed');
 let vertices=0,triangles=0;
 for(const g of source.geometries){
  if(!g||!(g.positions instanceof Float32Array)||!g.positions.length||g.positions.length%3||
     !(g.indices instanceof Uint32Array)||!g.indices.length||g.indices.length%3)return no('invalid source geometry');
  vertices+=g.positions.length/3;triangles+=g.indices.length/3;
  if(vertices>65536||triangles>32768)return no('synchronous UV snapshot cap exceeded');
 }
 const bytes=vertices*8+triangles*12+source.geometries.length*32;
 if(!safe(bytes,128*1024*1024)||bytes>options.maxBytes)return no('UV snapshot budget exceeded');
 const byId=new Map<number,StaticPrimitive>();
 for(const entry of entries){if(!entry||!safe(entry.geometryId,0x7fffffff)||byId.has(entry.geometryId)||!entry.primitive)return no('invalid geometry identity');byId.set(entry.geometryId,entry.primitive);}
 const fixed=(a:ArrayBufferView)=>{const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)return false;try{new Uint8Array(b,0,0);return true;}catch{return false;}};
 const uv=new Float32Array(vertices*2),indices=new Uint32Array(triangles*3),geometry=new Uint32Array(source.geometries.length*8),seen=new Set<number>();
 let vertexBase=0,indexBase=0;
 for(let i=0;i<source.geometries.length;i++){
  const g=source.geometries[i]!,p=byId.get(g.geometryId),count=g.positions.length/3;
  if(!safe(g.geometryId,0x7fffffff)||seen.has(g.geometryId)||!p||!safe(g.materialId,4095)||
     p.positions!==g.positions||p.indices!==g.indices||p.materialIndex!==g.materialId||p.primitiveIndex!==g.primitiveId||p.mode!==4||
     !fixed(p.positions)||!fixed(p.indices))return no('original geometry identity mismatch');
  seen.add(g.geometryId);
  const a=p.attributes.TEXCOORD_0;
  if(!a||!fixed(a.values)||a.componentsPerElement!==2||a.count!==count||a.values.length!==count*2||
     !((a.componentType===5126&&!a.normalized)||((a.componentType===5121||a.componentType===5123)&&a.normalized)))
   return no('missing or unsupported TEXCOORD_0');
  for(let j=0;j<g.indices.length;j++){const n=g.indices[j]!;if(n>=count)return no('original triangle index outside geometry');indices[indexBase+j]=n;}
  for(let j=0;j<count*2;j++){const x=a.values[j]!;if(!Number.isFinite(x)||!Number.isFinite(Math.fround(x)))return no('invalid UV');uv[vertexBase*2+j]=x;}
  geometry.set([g.geometryId,indexBase,vertexBase,g.indices.length/3,count,g.materialId,0,0],i*8);
  vertexBase+=count;indexBase+=g.indices.length;
 }
 if(!options.isCurrent())return no('scene changed');
 return Object.freeze({state:'ready',sceneGeneration:options.sceneGeneration,sourceIdentity:source,uv,indices,geometry,bytes});
}

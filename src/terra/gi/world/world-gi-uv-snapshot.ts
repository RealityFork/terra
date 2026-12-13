import type {StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import type {WorldGiBvhSnapshot} from './geometry/world-gi-bvh-builder.ts';

/** Private, detached GPU upload payload. Callers must not mutate its arrays. */
export type WorldGiUvSnapshot =
 | {readonly state:'ready';readonly sceneGeneration:number;readonly uv:Float32Array;readonly geometry:Uint32Array;readonly bytes:number}
 | {readonly state:'unavailable';readonly reason:string};

/**
 * Small synchronous opt-in seam: one original triangle-list primitive per BVH
 * geometry. Bounds precede payload scans/allocations. TexCoord 0 is decoded by
 * the existing glTF importer; UV1, missing attributes and material eligibility
 * are intentionally not inferred. The caller must hold an immutable scene lease.
 * Geometry records use 8 u32: ID, indexBase, uvBase, triangles, vertices, materialId, 0,0.
 * Index offsets match packWorldGiBvh's snapshot geometry order.
 */
export function snapshotWorldGiUv0(snapshot:WorldGiBvhSnapshot,entries:readonly {geometryId:number;primitive:StaticPrimitive}[],
 options:{sceneGeneration:number;maxBytes:number}):WorldGiUvSnapshot {
 const no=(reason:string):WorldGiUvSnapshot=>({state:'unavailable',reason});
 if(!snapshot||!Array.isArray(snapshot.geometries)||!Array.isArray(entries)||!options||
    !Number.isSafeInteger(options.sceneGeneration)||options.sceneGeneration<0||
    !Number.isSafeInteger(options.maxBytes)||options.maxBytes<1||
    snapshot.geometries.length<1||snapshot.geometries.length>4096||entries.length!==snapshot.geometries.length)
   return no('invalid snapshot or budget');
 let vertices=0,triangles=0;const geometryIds=new Set<number>();
 for(const g of snapshot.geometries){
  if(!Number.isSafeInteger(g.geometryId)||g.geometryId<0||g.geometryId>0x7fffffff||geometryIds.has(g.geometryId))return no('invalid BVH geometry identity');geometryIds.add(g.geometryId);
  if(!(g.positions instanceof Float32Array)||g.positions.length%4||!(g.indices instanceof Uint32Array)||g.indices.length%3)return no('invalid BVH geometry');
  vertices+=g.positions.length/4;triangles+=g.indices.length/3;
  if(vertices>65536||triangles>32768)return no('synchronous UV snapshot cap exceeded');
 }
 const bytes=vertices*8+snapshot.geometries.length*32;
 if(!Number.isSafeInteger(bytes)||bytes>options.maxBytes)return no('UV snapshot budget exceeded');
 const byId=new Map<number,StaticPrimitive>();
 for(const entry of entries){if(!entry||!Number.isSafeInteger(entry.geometryId)||entry.geometryId<0||byId.has(entry.geometryId)||!entry.primitive)return no('invalid geometry identity');byId.set(entry.geometryId,entry.primitive);}
 const fixed=(a:ArrayBufferView)=>a.buffer instanceof ArrayBuffer&&!(a.buffer as ArrayBuffer&{resizable?:boolean}).resizable;
 const uv=new Float32Array(vertices*2),geometry=new Uint32Array(snapshot.geometries.length*8);
 let vertexBase=0,indexBase=0;
 for(let i=0;i<snapshot.geometries.length;i++){
  const g=snapshot.geometries[i]!,p=byId.get(g.geometryId),count=g.positions.length/4;
  if(!p||!Number.isSafeInteger(g.materialId)||g.materialId<0||g.materialId>4095||p.materialIndex!==g.materialId||p.mode!==4||!fixed(p.positions)||!fixed(p.indices)||!fixed(g.positions)||!fixed(g.indices)||p.positions.length!==count*3||p.indices.length!==g.indices.length||
     p.primitiveIndex!==g.primitiveId)return no('primitive/BVH identity mismatch');
  const a=p.attributes.TEXCOORD_0;
  if(!a||!fixed(a.values)||a.componentsPerElement!==2||a.count!==count||a.values.length!==count*2||
    !((a.componentType===5126&&!a.normalized)||((a.componentType===5121||a.componentType===5123)&&a.normalized)))
   return no('missing or unsupported TEXCOORD_0');
  for(let j=0;j<p.indices.length;j++)if(p.indices[j]!==g.indices[j])return no('triangle indices differ from BVH');
  for(let j=0;j<count;j++){
   for(let k=0;k<3;k++)if(p.positions[j*3+k]!==g.positions[j*4+k])return no('positions differ from BVH');
   for(let k=0;k<2;k++){const x=a.values[j*2+k]!;if(!Number.isFinite(x)||!Number.isFinite(Math.fround(x)))return no('invalid UV');uv[(vertexBase+j)*2+k]=x;}
  }
  geometry.set([g.geometryId,indexBase,vertexBase,g.indices.length/3,count,g.materialId,0,0],i*8);
  vertexBase+=count;indexBase+=g.indices.length;
 }
 return {state:'ready',sceneGeneration:options.sceneGeneration,uv,geometry,bytes};
}

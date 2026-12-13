import type {StaticPrimitive} from '../../../gltf/gltf-static-mesh.ts';
import {invertWebGpuViewProjection} from '../../../interaction/cursor-ray.ts';
import type {WorldGiSceneSnapshotSource} from './world-gi-bvh-scene-snapshot.ts';

/** One actual renderer draw; instanceId identifies the draw, not just the node. */
export interface WorldGiSourceDraw {
 readonly primitive:StaticPrimitive;
 readonly instanceId:number;
 readonly model:Float32Array;
 readonly materialId:number;
 readonly doubleSided:boolean;
 readonly alphaMode:'OPAQUE'|'MASK'|'BLEND';
}
/**
 * Builds a narrow scene view without copying or transferring the scene-owned
 * geometry. The caller MUST hold a source lease and immutable geometry until
 * snapshotWorldGiScene settles, and invalidate/cancel on scene/pose changes.
 * Repeated references to the same primitive share a BLAS; IDs are stable only
 * within this returned scene generation. BLEND stays in ordinary rendering.
 */
export interface WorldGiMaskSceneGeometry {
 readonly geometryId:number;readonly primitive:StaticPrimitive;readonly materialId:number;
 readonly alphaMode:'OPAQUE'|'MASK';readonly doubleSided:boolean;
}
/** The manifest is valid only while the caller holds the immutable scene lease.
 * MASK consumers must use alpha-aware mip-0 traversal for every range; this is
 * approximate relative to raster implicit LOD. BLEND is excluded from BVH. */
export function createWorldGiMaskSceneSource(draws:readonly WorldGiSourceDraw[]){return buildWorldGiSceneSource(draws,true);}
export function createWorldGiSceneSource(draws:readonly WorldGiSourceDraw[]):WorldGiSceneSnapshotSource{return buildWorldGiSceneSource(draws,false).source;}
function buildWorldGiSceneSource(draws:readonly WorldGiSourceDraw[],alphaAware:boolean):{source:WorldGiSceneSnapshotSource;manifest:readonly WorldGiMaskSceneGeometry[]}{
 if(!Array.isArray(draws)||draws.length>65_536)throw Error('world GI scene draw count exceeds limit');
 const geometries:WorldGiSceneSnapshotSource['geometries'][number][]=[],instances:WorldGiSceneSnapshotSource['instances'][number][]=[];
 const seen=new Map<StaticPrimitive,{id:number;materialId:number;doubleSided:boolean;alphaMode:'OPAQUE'|'MASK'}>(),instanceIds=new Set<number>();
 const manifest:WorldGiMaskSceneGeometry[]=[];let excludedBlendDraws=0,maskDraws=0;
 for(const draw of draws){
  if(!draw||!draw.primitive||!Number.isSafeInteger(draw.instanceId)||draw.instanceId<0||draw.instanceId>0x7fffffff||
     !Number.isSafeInteger(draw.materialId)||draw.materialId<0||draw.materialId>0x7fffffff||typeof draw.doubleSided!=='boolean')throw Error('invalid world GI draw');
  if(instanceIds.has(draw.instanceId))throw Error('duplicate world GI draw identity');
  instanceIds.add(draw.instanceId);
  if(draw.alphaMode==='MASK'&&!alphaAware)throw Error('world GI MASK is unsupported');
  if(draw.alphaMode==='BLEND'){excludedBlendDraws++;continue;}
  if(draw.alphaMode!=='OPAQUE'&&draw.alphaMode!=='MASK')throw Error('invalid alpha mode');
  if(draw.alphaMode==='MASK')maskDraws++;
  const primitive=draw.primitive;
  if(!Number.isSafeInteger(primitive.primitiveIndex)||primitive.primitiveIndex<0||primitive.primitiveIndex>0x7fffffff||
     !(primitive.positions instanceof Float32Array)||!(primitive.indices instanceof Uint32Array))throw Error('invalid decoded primitive');
  let record=seen.get(primitive);
  if(record&&(record.materialId!==draw.materialId||record.doubleSided!==draw.doubleSided||record.alphaMode!==draw.alphaMode))throw Error('inconsistent shared primitive material');
  if(!record){
   record={id:geometries.length,materialId:draw.materialId,doubleSided:draw.doubleSided,alphaMode:draw.alphaMode};seen.set(primitive,record);
   manifest.push(Object.freeze({geometryId:record.id,primitive,materialId:draw.materialId,alphaMode:draw.alphaMode,doubleSided:draw.doubleSided}));
   geometries.push({geometryId:record.id,primitiveId:primitive.primitiveIndex,materialId:draw.materialId,doubleSided:draw.doubleSided,
    positions:primitive.positions,indices:primitive.indices});
  }
  const model=draw.model;
  if(!(model instanceof Float32Array)||model.length!==16||!(model.buffer instanceof ArrayBuffer)||
     (model.buffer as ArrayBuffer&{resizable?:boolean}).resizable===true)throw Error('invalid model matrix');
  const ownedModel=model.slice();
  if(ownedModel[3]!==0||ownedModel[7]!==0||ownedModel[11]!==0||ownedModel[15]!==1)throw Error('non-affine model matrix');
  const inverseModel=invertWebGpuViewProjection(ownedModel);
  instances.push({instanceId:draw.instanceId,geometryId:record.id,model:ownedModel,inverseModel});
 }
 if(!geometries.length)throw Error('world GI has no opaque geometry');
 return {source:{geometries,instances,excludedBlendDraws,maskDraws},manifest:Object.freeze(manifest)};
}

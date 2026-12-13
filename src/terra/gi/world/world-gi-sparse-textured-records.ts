import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import type {WorldGiReceiverSelection} from './world-gi-receiver-selection.ts';
import type {WorldGiPullingProductionDraw} from './world-gi-pulling-production-adapter.ts';

/** Convert selected source triangles to the production 28-float textured ABI.
 * Caller holds the immutable scene lease and reserves the returned CPU records,
 * their staging copy and GPU buffer, alongside active and retired resources.
 * UV is the original triangle centroid; actual texture transform and sampling
 * remain in the material shader. Missing/unselected triangles are not added. */
export function prepareWorldGiSparseTexturedRecords(source:WorldGiSceneSnapshotSource,
 draws:readonly WorldGiPullingProductionDraw[],selection:WorldGiReceiverSelection,options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly isCurrent:()=>boolean;
}):Float32Array {
 const count=selection?.selectedCount,bytes=count*28*4;
 if(!source||!Array.isArray(source.geometries)||!Array.isArray(source.instances)||!Array.isArray(draws)||
    draws.length!==source.instances.length||draws.length>2048||source.geometries.length>2048||
    !selection||!Number.isSafeInteger(count)||count<1||count>128||selection.sceneGeneration!==options.sceneGeneration||
    !Array.isArray(selection.receivers)||selection.receivers.length!==count||
    !(selection.records instanceof Float32Array)||selection.records.length!==count*20||
    !Number.isSafeInteger(options.maxBytes)||options.maxBytes<bytes||typeof options.isCurrent!=='function'||!options.isCurrent())
  throw Error('invalid sparse textured records or budget');
 const geometries=new Map(source.geometries.map(g=>[g.geometryId,g]));
 const instances=new Map(source.instances.map((i,index)=>[i.instanceId,{instance:i,draw:draws[index]}]));
 if(geometries.size!==source.geometries.length||instances.size!==source.instances.length)throw Error('duplicate source identity');
 const output=new Float32Array(count*28);
 for(let i=0;i<count;i++){
  const id=selection.receivers[i]!,item=instances.get(id.instanceId),geometry=geometries.get(id.geometryId),draw=item?.draw,p=draw?.primitive;
  if(id.sampleId!==i||!item||item.instance.geometryId!==id.geometryId||!geometry||!draw||!p||
     draw.instanceId!==id.instanceId||draw.materialId!==id.materialId||geometry.materialId!==id.materialId||
     geometry.primitiveId!==id.primitiveId||p.primitiveIndex!==id.primitiveId||p.materialIndex!==id.materialId||
     p.positions!==geometry.positions||p.indices!==geometry.indices||!Number.isSafeInteger(id.materialId)||id.materialId<0||id.materialId>4095||
     !Number.isSafeInteger(id.originalTriangleId)||id.originalTriangleId<0||id.originalTriangleId>=p.indices.length/3)
   throw Error('sparse textured receiver identity mismatch');
  const uv=p.attributes.TEXCOORD_0,vertices=p.positions.length/3;
  if(!uv||uv.count!==vertices||uv.componentsPerElement!==2||uv.values.length!==vertices*2||
     !((uv.componentType===5126&&!uv.normalized)||((uv.componentType===5121||uv.componentType===5123)&&uv.normalized)))
   throw Error('sparse textured receiver requires supported UV0');
  let u=0,v=0;
  for(let k=0;k<3;k++){
   const index=p.indices[id.originalTriangleId*3+k]!;
   if(index>=vertices)throw Error('sparse textured index out of bounds');
   const x=uv.values[index*2]!,y=uv.values[index*2+1]!;
   if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(Math.fround(x))||!Number.isFinite(Math.fround(y)))
    throw Error('invalid sparse textured UV0');
   u+=x/3;v+=y/3;
  }
  const from=i*20,to=i*28;
  for(let j=0;j<20;j++)if(!Number.isFinite(selection.records[from+j]!))throw Error('invalid selected receiver record');
  output.set(selection.records.subarray(from,from+8),to);
  output.set([u,v,id.materialId,0],to+8);
  output.set(selection.records.subarray(from+12,from+16),to+12);
 }
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 return output;
}

import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import type {WorldGiReceiverSelection} from './world-gi-receiver-selection.ts';
import type {WorldGiPullingProductionDraw} from './world-gi-pulling-production-adapter.ts';

/** Upgrade validated 28f sparse textured records to 36f color/emission ABI.
 * Borrowed original colors and UV geometry must share the full immutable scene
 * lease and source generation. sourceDirect remains zero until the trace pass.
 * Caller reserves output + upload/GPU and retains all owners through fence. */
export function prepareWorldGiSparseColorRecords(source:WorldGiSceneSnapshotSource,receiverSource:WorldGiSceneSnapshotSource,draws:readonly WorldGiPullingProductionDraw[],
 selection:WorldGiReceiverSelection,records:Float32Array,uv:{readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;readonly geometry:Uint32Array},
 colors:{readonly sourceIdentity:WorldGiSceneSnapshotSource;readonly sceneGeneration:number;readonly uvGeometryIdentity:Uint32Array;readonly colors:Float32Array},options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly isCurrent:()=>boolean;
}):Float32Array {
 const count=selection?.selectedCount;
 if(!source||!receiverSource||!selection||!uv||!colors||!options||!Array.isArray(draws)||!Array.isArray(source.instances)||!Array.isArray(source.geometries)||
    !Array.isArray(receiverSource.instances)||!Array.isArray(receiverSource.geometries)||draws.length!==receiverSource.instances.length||source.geometries.length>4096||draws.length>2048||
    !Number.isSafeInteger(count)||count<1||count>128||selection.receivers.length!==count||
    selection.sceneGeneration!==options.sceneGeneration||uv.sceneGeneration!==options.sceneGeneration||colors.sceneGeneration!==options.sceneGeneration||
    uv.sourceIdentity!==source||colors.sourceIdentity!==source||colors.uvGeometryIdentity!==uv.geometry||!(uv.geometry instanceof Uint32Array)||uv.geometry.length!==source.geometries.length*8||
    !(colors.colors instanceof Float32Array)||colors.colors.length%4||!(records instanceof Float32Array)||records.length!==count*28||
    !(selection.records instanceof Float32Array)||selection.records.length!==count*20||
    !Number.isSafeInteger(options.maxBytes)||options.maxBytes<count*36*4||typeof options.isCurrent!=='function'||!options.isCurrent())
  throw Error('invalid sparse color records or budget');
 const byId=new Map(source.geometries.map((g,i)=>[g.geometryId,{g,at:i*8}]));
 const byInstance=new Map(receiverSource.instances.map((instance,i)=>[instance.instanceId,{instance,draw:draws[i]}]));
 const fullInstances=new Set(source.instances),fullGeometries=new Set(source.geometries);
 if(byId.size!==source.geometries.length||byInstance.size!==receiverSource.instances.length||
    receiverSource.instances.some(instance=>!fullInstances.has(instance))||receiverSource.geometries.some(g=>!fullGeometries.has(g)))
  throw Error('duplicate or mismatched sparse color identity');
 const out=new Float32Array(count*36);
 for(let i=0;i<count;i++){
  const selected=selection.receivers[i]!,entry=byId.get(selected.geometryId),inst=byInstance.get(selected.instanceId),p=inst?.draw?.primitive,g=entry?.g;
  if(selected.sampleId!==i||!entry||!g||!inst||!p||inst.instance.geometryId!==selected.geometryId||
     inst.draw!.instanceId!==selected.instanceId||inst.draw!.materialId!==selected.materialId||g.materialId!==selected.materialId||
     g.primitiveId!==selected.primitiveId||p.primitiveIndex!==selected.primitiveId||p.materialIndex!==selected.materialId||
     p.positions!==g.positions||p.indices!==g.indices||!Number.isSafeInteger(selected.originalTriangleId)||
     selected.originalTriangleId<0||selected.originalTriangleId>=g.indices.length/3)throw Error('sparse color receiver identity mismatch');
  const meta=entry.at,base=uv.geometry[meta+2]!,countVertices=g.positions.length/3;
  if(uv.geometry[meta]!==g.geometryId||uv.geometry[meta+3]!==g.indices.length/3||uv.geometry[meta+4]!==countVertices||
     uv.geometry[meta+5]!==g.materialId||base+countVertices>colors.colors.length/4)throw Error('sparse color UV geometry mismatch');
  const attribute=p.attributes.TEXCOORD_0;
  if(!attribute||attribute.count!==countVertices||attribute.componentsPerElement!==2||attribute.values.length!==countVertices*2)throw Error('sparse color receiver UV unavailable');
  const color=[0,0,0,0];let u=0,v=0;
  for(let k=0;k<3;k++){
   const vertex=g.indices[selected.originalTriangleId*3+k]!;
   if(vertex>=countVertices)throw Error('sparse color index out of bounds');
   const x=attribute.values[vertex*2]!,y=attribute.values[vertex*2+1]!;
   if(!Number.isFinite(x)||!Number.isFinite(y))throw Error('invalid sparse receiver UV');u+=x/3;v+=y/3;
   for(let c=0;c<4;c++){const value=colors.colors[(base+vertex)*4+c]!;
    if(!Number.isFinite(value)||value<0||value>1)throw Error('invalid sparse vertex color');color[c]!+=value/3;}
  }
  const from=i*28,to=i*36;
  for(let k=0;k<28;k++)if(!Number.isFinite(records[from+k]!))throw Error('invalid sparse textured record');
  if(records[from+8]!==Math.fround(u)||records[from+9]!==Math.fround(v)||records[from+10]!==selected.materialId||
     records.subarray(from+16,from+28).some(value=>value!==0)||
     records.subarray(from,from+8).some((value,k)=>!Object.is(value,selection.records[i*20+k]))||
     records.subarray(from+12,from+16).some((value,k)=>!Object.is(value,selection.records[i*20+12+k])))
   throw Error('sparse textured receiver record mismatch');
  out.set(records.subarray(from,from+28),to);out.set(color,to+28);
 }
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 return out;
}

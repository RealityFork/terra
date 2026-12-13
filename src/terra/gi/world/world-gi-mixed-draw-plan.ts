import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import type {WorldGiPullingProductionDraw} from './world-gi-pulling-production-adapter.ts';
import {createWorldGiReceiverView,type WorldGiReceiverView} from './world-gi-receiver-view.ts';

/** Renderer-owned material eligibility must be evaluated before this function.
 * Full OPAQUE source must also have a complete BVH: receiver filtering never
 * removes blockers. Draw identities/materials/transforms remain scene-owned and
 * must be held immutable under a lease and rechecked by renderer before encode.
 * OPAQUE order below is the original scene order. BLEND ids are unsorted:
 * renderer must use its existing transparent sorting/composition path. */
export function prepareWorldGiMixedDrawPlan(source:WorldGiSceneSnapshotSource,
 draws:readonly WorldGiPullingProductionDraw[],eligible:readonly boolean[],options:{
 readonly sceneGeneration:number;readonly maxBytes:number;readonly isCurrent:()=>boolean;
}):Readonly<{fullSource:WorldGiSceneSnapshotSource;sceneGeneration:number;receiverView:WorldGiReceiverView|null;
 opaque:readonly Readonly<{instanceId:number;mode:'pulling'|'direct'}>[];blendInstanceIds:readonly number[];
 logicalBytes:number}> {
 if(!source||!options||!Array.isArray(draws)||!Array.isArray(eligible)||!Array.isArray(source.instances)||
    !Array.isArray(source.geometries)||draws.length!==eligible.length||draws.length>2048||
    !Number.isSafeInteger(options.sceneGeneration)||options.sceneGeneration<0||
    !Number.isSafeInteger(options.maxBytes)||options.maxBytes<0||source.maskDraws!==0||typeof options.isCurrent!=='function')
  throw Error('invalid mixed world GI draw plan');
 const logicalBytes=draws.length*128+source.instances.length*256+source.geometries.length*128;
 if(!Number.isSafeInteger(logicalBytes)||logicalBytes>options.maxBytes)throw Error('mixed draw plan budget exceeded');
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 const instances=new Map(source.instances.map(i=>[i.instanceId,i])),geometries=new Map(source.geometries.map(g=>[g.geometryId,g]));
 if(instances.size!==source.instances.length||geometries.size!==source.geometries.length)throw Error('duplicate mixed source identity');
 const opaque:Array<Readonly<{instanceId:number;mode:'pulling'|'direct'}>>=[],blendInstanceIds:number[]=[],decisions:boolean[]=[],seen=new Set<number>();
 for(let i=0;i<draws.length;i++){
  const d:WorldGiPullingProductionDraw=draws[i]!,mode=d?.material?.parameters.alphaMode;
  if(!d||d.instanceId!==i||!d.drawIdentity||typeof d.drawIdentity!=='object'||typeof eligible[i]!=='boolean'||
     !(d.model instanceof Float32Array)||d.model.length!==16)throw Error('invalid mixed draw identity');
  if(mode==='BLEND'){
   if(!d.blend||eligible[i]||instances.has(i))throw Error('invalid BLEND mapping');
   blendInstanceIds.push(i);continue;
  }
  if(mode!=='OPAQUE'||d.blend)throw Error('unsupported mixed material mode');
  const instance=instances.get(i),geometry=instance&&geometries.get(instance.geometryId),p=d.primitive;
  if(!instance||!geometry||seen.has(i)||!p||geometry.positions!==p.positions||geometry.indices!==p.indices||
     geometry.primitiveId!==p.primitiveIndex||geometry.materialId!==d.materialId||
     (p.materialIndex===undefined?(d.material.sourceIndex!==null||eligible[i]):(p.materialIndex!==d.materialId||d.material.sourceIndex!==d.materialId))||
     geometry.doubleSided!==d.doubleSided||
     instance.model.length!==16||d.model.some((value,j)=>!Object.is(value,instance.model[j])))
   throw Error('mixed opaque source identity mismatch');
  seen.add(i);opaque.push(Object.freeze({instanceId:i,mode:eligible[i]?'pulling':'direct'}));
 }
 if(seen.size!==source.instances.length||blendInstanceIds.length!==source.excludedBlendDraws)
  throw Error('incomplete mixed draw coverage');
 // Source instance ordering can differ from draw ordering; map by stable ID.
 for(const instance of source.instances)decisions.push(eligible[instance.instanceId]!);
 const any=decisions.some(Boolean);
 const receiverView=any?createWorldGiReceiverView(source,decisions,{sceneGeneration:options.sceneGeneration,
  maxBytes:logicalBytes-draws.length*128,isCurrent:options.isCurrent}):null;
 if(!options.isCurrent())throw new DOMException('Scene changed','AbortError');
 return Object.freeze({fullSource:source,sceneGeneration:options.sceneGeneration,receiverView,
  opaque:Object.freeze(opaque),blendInstanceIds:Object.freeze(blendInstanceIds),logicalBytes});
}

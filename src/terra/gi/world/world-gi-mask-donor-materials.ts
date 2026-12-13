import {prepareWorldGiMaterialBatches} from '../../renderer/static/static-renderer-world-gi-materials.ts';
import {validateWorldGiMultiRangeManifest} from './geometry/world-gi-bvh-multi-traversal.ts';
import type {WorldGiMultiGpuSnapshot} from './geometry/world-gi-bvh-multi-owner.ts';
import type {WorldGiMaskSceneGeometry} from './geometry/world-gi-bvh-scene-adapter.ts';

type BatchArgs=Parameters<typeof prepareWorldGiMaterialBatches>;

/** Builds shade-only batches after alpha-aware candidate traversal has accepted
 * the hit. MASK becomes OPAQUE only in temporary shading descriptors; the
 * original scene descriptor and raster path are not changed. Caller must use
 * the same immutable scene generation, complete MASK mip-0 traversal for
 * primary and shadow, and retain all borrowed scene resources through fence.
 * This is approximate versus raster implicit LOD, not exact alpha visibility. */
export function prepareWorldGiMaskDonorBatches(input:{
 readonly snapshot:WorldGiMultiGpuSnapshot;readonly manifest:readonly WorldGiMaskSceneGeometry[];
 readonly generation:number;readonly ids:BatchArgs[0];readonly materials:BatchArgs[1];
 readonly rawDocument:BatchArgs[2];readonly textures:BatchArgs[3];readonly options:NonNullable<BatchArgs[4]>;
}):ReturnType<typeof prepareWorldGiMaterialBatches>{
 const {snapshot,manifest,ids,materials}=input;
 if(!snapshot||snapshot.layout!=='mask-mip0'||snapshot.generation!==input.generation||snapshot.entries.length!==0||
    !snapshot.maskEntries?.length||!snapshot.plan.plannedComplete||!Array.isArray(manifest)||!Array.isArray(ids))
  throw Error('MASK donor traversal unavailable');
 validateWorldGiMultiRangeManifest(snapshot.plan,snapshot.maskEntries);
 const geometry=new Map(manifest.map(m=>[m.geometryId,m]));
 if(geometry.size!==manifest.length)throw Error('MASK donor geometry duplicate');
 const required=new Set<number>();
 for(const range of snapshot.plan.ranges){
  const m=geometry.get(range.geometry.geometryId),g=range.geometry;
  if(!m||m.materialId!==g.materialId||m.primitive.positions!==g.positions||m.primitive.indices!==g.indices||
     m.primitive.primitiveIndex!==g.primitiveId||m.doubleSided!==g.doubleSided)throw Error('MASK donor geometry unavailable');
  const descriptor=materials[m.materialId];
  if(!descriptor||descriptor.sourceIndex!==m.materialId||descriptor.parameters.alphaMode!==m.alphaMode)throw Error('MASK donor material identity unavailable');
  required.add(m.materialId);
 }
 if(required.size!==ids.length||ids.some(id=>!required.has(id)))throw Error('MASK donor material coverage incomplete');
 const shades=materials.map(material=>material?.parameters.alphaMode==='MASK'
  ?{...material,parameters:{...material.parameters,alphaMode:'OPAQUE' as const}}:material);
 return prepareWorldGiMaterialBatches(ids,shades,input.rawDocument,input.textures,input.options);
}

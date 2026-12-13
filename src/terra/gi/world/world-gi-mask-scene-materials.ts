import type {StaticMaterial,StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import type {WorldGiSceneSnapshotSource} from './geometry/world-gi-bvh-scene-snapshot.ts';
import type {WorldGiMaskSceneGeometry} from './geometry/world-gi-bvh-scene-adapter.ts';
import type {WorldGiMaskRangeSource} from './geometry/world-gi-bvh-multi-owner.ts';
import type {WorldGiTriangleRange} from './geometry/world-gi-bvh-ranges.ts';

/** Prepare a complete per-geometry material mapping for alpha-aware mip-0
 * traversal. The caller pins all scene buffers/materials/textures for the
 * source generation through GPU retirement and must provide views/samplers
 * corresponding to the exact requested scene texture (or a white fallback).
 * This is an approximation relative to raster implicit LOD. UV transforms,
 * UV sets other than 0, unknown texture info and absent required UV fail closed.
 */
export function createWorldGiMaskMaterialResolver(input:{
 readonly source:WorldGiSceneSnapshotSource;readonly manifest:readonly WorldGiMaskSceneGeometry[];
 readonly materials:readonly StaticMaterial[];readonly generation:number;readonly uncertaintyBand:number;
 readonly textureForMaterial:(materialId:number,textureIndex:number|null)=>{readonly textureView:GPUTextureView;readonly sampler:GPUSampler};
}):(range:WorldGiTriangleRange,generation:number)=>WorldGiMaskRangeSource{
 const {source,manifest,materials}=input;
 if(!source||!Array.isArray(manifest)||!Array.isArray(materials)||manifest.length!==source.geometries.length||
    manifest.length>65536||!Number.isSafeInteger(input.generation)||input.generation<0||
    !Number.isFinite(input.uncertaintyBand)||input.uncertaintyBand<=0||input.uncertaintyBand>.5||
    typeof input.textureForMaterial!=='function')throw Error('MASK material manifest unavailable');
 const byId=new Map<number,{geometry:WorldGiSceneSnapshotSource['geometries'][number];primitive:StaticPrimitive;value:WorldGiMaskRangeSource}>();
 const maskIds=new Set<number>();
 for(let i=0;i<manifest.length;i++){
  const entry=manifest[i]!,geometry=source.geometries[i]!,primitive=entry?.primitive,material=materials[entry?.materialId];
  if(!entry||!geometry||!primitive||entry.geometryId!==geometry.geometryId||entry.materialId!==geometry.materialId||
     geometry.primitiveId!==primitive.primitiveIndex||geometry.positions!==primitive.positions||geometry.indices!==primitive.indices||
     geometry.doubleSided!==entry.doubleSided||byId.has(entry.geometryId)||!material||material.alphaMode!==entry.alphaMode||
     material.doubleSided!==entry.doubleSided||primitive.materialIndex!==entry.materialId)
   throw Error('MASK material identity unavailable');
  if(entry.alphaMode==='MASK')maskIds.add(entry.geometryId);
  const info=material.textureInfos?.baseColor??null;
  let textureIndex:number|null=null;
  if(info){
   const keys=Object.keys(info);
   if(keys.some(k=>k!=='index'&&k!=='texCoord')||!Number.isSafeInteger(info.index)||Number(info.index)<0||
      (info.texCoord!==undefined&&info.texCoord!==0))throw Error('MASK texture info unsupported');
   textureIndex=Number(info.index);
  }
  const uv=primitive.attributes.TEXCOORD_0,color=primitive.attributes.COLOR_0,count=primitive.positions.length/3;
  if(entry.alphaMode==='MASK'&&(!uv||uv.componentsPerElement!==2||uv.count!==count||!(uv.values instanceof Float64Array)))
   throw Error('MASK TEXCOORD_0 unavailable');
  if(color&&((color.componentsPerElement!==3&&color.componentsPerElement!==4)||color.count!==count||!(color.values instanceof Float64Array)))
   throw Error('MASK COLOR_0 unavailable');
  const texture=input.textureForMaterial(entry.materialId,textureIndex);
  if(!texture?.textureView||!texture.sampler)throw Error('MASK texture or sampler unavailable');
  const factor=material.baseColorFactor[3];
  if(!Number.isFinite(factor)||!Number.isFinite(material.alphaCutoff))throw Error('MASK alpha material unavailable');
  const value:WorldGiMaskRangeSource=Object.freeze({mode:entry.alphaMode,uv0:uv?.values,
   ...(color?{color0:{values:color.values,components:color.componentsPerElement as 3|4}}:{}),
   factorAlpha:factor!,cutoff:material.alphaCutoff,uncertaintyBand:input.uncertaintyBand,
   textureView:texture.textureView,sampler:texture.sampler});
  byId.set(entry.geometryId,{geometry,primitive,value});
 }
 let masks=0;for(const instance of source.instances){if(!byId.has(instance.geometryId))throw Error('MASK instance coverage incomplete');if(maskIds.has(instance.geometryId))masks++;}
 if(masks!==source.maskDraws)throw Error('MASK geometry coverage incomplete');
 return (range,generation)=>{
  const record=byId.get(range.geometry.geometryId);
  if(generation!==input.generation||!record||range.geometry!==record.geometry||
     range.geometry.positions!==record.primitive.positions||range.geometry.indices!==record.primitive.indices)
   throw Error('MASK range source changed');
  return record.value;
 };
}

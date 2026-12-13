import type {StaticSceneGLB} from '../../gltf/gltf-static-scene.ts';
import type {TerraPatchGiPbrRasterScene} from '../patch/patch-gi-pbr-raster.ts';
import type {TerraPatchGiSurfaceSample} from '../patch/patch-diffuse-gi-interpolation.ts';
import {prepareWorldGiBounceSamples} from '../../renderer/static/static-renderer-world-gi-samples.ts';

/**
 * Build the two-pass record stream from an independently validated world-only
 * receiver raster. Existing patch-GI texture gates must not be relaxed.
 * Every flat patch ID is matched to its original triangle and its real UV0;
 * sampler transforms remain GPU material state, not baked into these values.
 */
export function prepareWorldGiTexturedReceiverRecords(scene:StaticSceneGLB,raster:TerraPatchGiPbrRasterScene,
 samples:readonly TerraPatchGiSurfaceSample[]):Float32Array {
 if(!scene||!raster||!Array.isArray(scene.primitives)||!Array.isArray(raster.draws)||
    !Number.isSafeInteger(raster.patchCount)||raster.patchCount<1||raster.patchCount>128||
    !Array.isArray(samples)||samples.length!==raster.patchCount)throw Error('invalid world GI textured receiver input');
 const base=prepareWorldGiBounceSamples(samples,[1,1,1]);
 const records=new Float32Array(raster.patchCount*28),seen=new Uint8Array(raster.patchCount);
 for(const draw of raster.draws){
  const found=scene.primitives.filter(p=>p.meshIndex===draw.meshIndex&&p.primitiveIndex===draw.primitiveIndex);
  if(found.length!==1)throw Error('receiver primitive identity mismatch');
  const primitive=found[0]!,attr=primitive.attributes.TEXCOORD_0,vertexCount=primitive.positions.length/3;
  if(!Number.isSafeInteger(primitive.materialIndex)||primitive.materialIndex!<0||primitive.materialIndex!>4095)throw Error('invalid receiver material ID');
  if(!attr||attr.count!==vertexCount||attr.componentsPerElement!==2||attr.values.length!==vertexCount*2||
     !((attr.componentType===5126&&!attr.normalized)||((attr.componentType===5121||attr.componentType===5123)&&attr.normalized)))
    throw Error('receiver TEXCOORD_0 missing or unsupported');
  const triangles=primitive.indices.length/3;
  if(!Number.isSafeInteger(triangles)||draw.patchCount!==triangles||draw.vertices.length!==triangles*3*16||
    draw.patchIndices.length!==triangles*3||draw.firstPatchIndex+triangles>raster.patchCount)throw Error('receiver raster triangle mismatch');
  for(let triangle=0;triangle<triangles;triangle++){
   const patch=draw.firstPatchIndex+triangle;
   if(seen[patch])throw Error('duplicate receiver patch');seen[patch]=1;
   let u=0,v=0;
   for(let corner=0;corner<3;corner++){
    const k=triangle*3+corner,index=primitive.indices[k]!;
    if(index>=vertexCount||draw.patchIndices[k]!==patch)throw Error('receiver index mismatch');
    const x=attr.values[index*2]!,y=attr.values[index*2+1]!;
    if(!Number.isFinite(x)||!Number.isFinite(y)||!Number.isFinite(Math.fround(x))||!Number.isFinite(Math.fround(y))||
       draw.vertices[k*16+6]!==Math.fround(x)||draw.vertices[k*16+7]!==Math.fround(y))
      throw Error('receiver UV does not match source');
    u+=x/3;v+=y/3;
   }
   const from=patch*20,to=patch*28;
   records.set(base.subarray(from,from+8),to);
   records.set([u,v,primitive.materialIndex!,0],to+8);
   records.set(base.subarray(from+12,from+16),to+12);
  }
 }
 if(seen.some(x=>x===0))throw Error('incomplete receiver patch coverage');
 return records;
}

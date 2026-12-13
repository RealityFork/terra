import type {StaticMaterial,StaticPrimitive} from '../../gltf/gltf-static-mesh.ts';
import {resolveGltfTextureTransform} from '../../gltf/materials/gltf-texture-transform.ts';

/** Geometry gate only; caller separately validates selected extension/material
 * metadata and scene-owned sRGB views before using this for world bounce. */
export function validateWorldGiBaseColorGeometry(material:StaticMaterial|undefined,primitive:StaticPrimitive):void {
 if(!material||material.alphaMode!=='OPAQUE'||material.doubleSided||material.metallicFactor!==0||
    material.emissiveFactor.some(x=>x!==0)||material.iorSpecular)
  throw Error('world textured geometry requires single-sided non-emissive diffuse OPAQUE material');
 const t=material.textureInfos;
 if(!t?.baseColor||t.metallicRoughness||t.normal||t.occlusion||t.emissive)
  throw Error('world textured geometry requires baseColor texture only');
 const transform=resolveGltfTextureTransform({extensionsUsed:['KHR_texture_transform']},t.baseColor);
 if(transform.texCoord!==0)throw Error('world textured geometry requires effective TEXCOORD_0');
 const uv=primitive.attributes.TEXCOORD_0,count=primitive.positions.length/3;
 if(!uv||uv.componentsPerElement!==2||uv.count!==count||uv.values.length!==count*2||
    !((uv.componentType===5126&&!uv.normalized)||((uv.componentType===5121||uv.componentType===5123)&&uv.normalized))||
    !uv.values.every(v=>Number.isFinite(v)&&Number.isFinite(Math.fround(v))))
  throw Error('world textured geometry requires valid TEXCOORD_0');
}

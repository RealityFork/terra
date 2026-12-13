import {WORLD_GI_MULTI_TRAVERSAL_WGSL} from './geometry/world-gi-bvh-multi-traversal.ts';

/** Experimental approximate MASK traversal: every BVH candidate is alpha
 * tested inline, so coincident transparent/opaque triangles are retained.
 * Packed positions binding 4 is array<32B {position:vec4f,uvAlpha:vec4f}>.
 * Range group 0 binding 7=32B uniform, 8=baseColor texture, 9=sampler;
 * group 1 remains the existing state+params. Storage binding count stays 8.
 *
 * identity=(geometryId,materialId,mode,provenanceValidated), mode 0 opaque,
 * 1 MASK; params=(baseColorFactorAlpha,alphaCutoff,uncertaintyBand,0).
 * UV0 and vertex alpha use barycentric interpolation; alpha uses the original
 * sampler and explicit mip 0. This is an approximation and can differ from
 * raster implicit LOD and near-edge floating point behavior. Values in the
 * configurable cutoff band produce unavailable; missing/unsupported inputs
 * must be rejected by the owner before dispatch, never treated as opaque.
 * Texture/sampler/material/packed vertex data must share one immutable scene
 * generation and remain borrowed until GPU fence or device loss.
 * Not yet wired into the public renderer. */
const oldDeclaration='@group(0) @binding(4) var<storage,read> worldPositions:array<vec4<f32>>;';
const oldLoad='     let p0=worldPositions[p.x];let p1=worldPositions[p.y];let p2=worldPositions[p.z];';
const hit='     if(hit.valid!=0u){';
function once(source:string,needle:string,replacement:string){
 if(source.split(needle).length!==2)throw Error('MASK textured traversal ABI changed');
 return source.replace(needle,replacement);
}
let shader=once(WORLD_GI_MULTI_TRAVERSAL_WGSL,oldDeclaration,`
struct TerraMaskVertex {position:vec4<f32>,uvAlpha:vec4<f32>}
struct TerraMaskTextureParams {identity:vec4<u32>,params:vec4<f32>}
@group(0) @binding(4) var<storage,read> worldPositions:array<TerraMaskVertex>;
@group(0) @binding(7) var<uniform> worldMaskTextureParams:TerraMaskTextureParams;
@group(0) @binding(8) var worldMaskTexture:texture_2d<f32>;
@group(0) @binding(9) var worldMaskSampler:sampler;
`);
shader=once(shader,oldLoad,`     let v0=worldPositions[p.x];let v1=worldPositions[p.y];let v2=worldPositions[p.z];
     let p0=v0.position;let p1=v1.position;let p2=v2.position;`);
shader=once(shader,hit,`     if(hit.valid!=0u){
      if(instance.info.z!=worldMaskTextureParams.identity.x||geometry.materialId!=worldMaskTextureParams.identity.y||
         worldMaskTextureParams.identity.w!=1u||worldMaskTextureParams.identity.z>1u){answer.status=2u;return answer;}
      if(worldMaskTextureParams.identity.z==1u){
       let bary=hit.barycentric;
       let uv=v0.uvAlpha.xy*bary.x+v1.uvAlpha.xy*bary.y+v2.uvAlpha.xy*bary.z;
       let vertexAlpha=v0.uvAlpha.z*bary.x+v1.uvAlpha.z*bary.y+v2.uvAlpha.z*bary.z;
       let parameters=worldMaskTextureParams.params;
       if(any(!(abs(uv)<vec2<f32>(1e20)))||!(vertexAlpha>=0.0&&vertexAlpha<=1.0)||
          !(parameters.x>=0.0&&parameters.x<=1.0&&parameters.y>=0.0&&parameters.y<=1.0&&parameters.z>0.0&&parameters.z<=0.5)){
        answer.status=2u;return answer;
       }
       let alpha=textureSampleLevel(worldMaskTexture,worldMaskSampler,uv,0.0).a*parameters.x*vertexAlpha;
       if(!(alpha>=0.0&&alpha<=1.0)||abs(alpha-parameters.y)<=parameters.z){answer.status=2u;return answer;}
       if(alpha<parameters.y){continue;}
      }`);
export const WORLD_GI_MASK_TEXTURED_MULTI_TRAVERSAL_WGSL=shader;

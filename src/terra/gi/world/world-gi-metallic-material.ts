import type {GltfMaterialDescriptor,GltfTextureInfoDescriptor} from '../../gltf/materials/gltf-materials.ts';
import {WORLD_GI_MULTI_MATERIAL_SHADE_WGSL} from './world-gi-multi-material-bounce.ts';

/** Narrow MR sampling input. Views and samplers are borrowed from a fenced scene
 * lease. The host must prove actual linear-UNORM provenance; WebGPU views do not
 * reveal their formats. This is a diffuse-only approximation, not full PBR. */
export interface WorldGiLinearMrBinding {readonly view:GPUTextureView;readonly sampler:GPUSampler;readonly colorSpace:'linear'}
export type WorldGiMetallicPlan={readonly state:'ready';readonly uniform:Float32Array;readonly textureIndex:number|null}|
 {readonly state:'unavailable';readonly reason:string};
export function prepareWorldGiMetallicMaterial(material:GltfMaterialDescriptor,options:{readonly uv0:boolean;readonly mip:number}):WorldGiMetallicPlan {
 const no=(reason:string):WorldGiMetallicPlan=>({state:'unavailable',reason});
 if(!material||!options||material.parameters.alphaMode!=='OPAQUE')return no('only OPAQUE materials are supported');
 const factor=material.parameters.pbrMetallicRoughness.metallicFactor,texture=material.textures.metallicRoughness;
 if(!Number.isFinite(factor)||factor<0||factor>1||!Number.isFinite(options.mip)||options.mip<0||!Number.isFinite(Math.fround(options.mip)))
  return no('invalid metallic factor or mip');
 if(texture===undefined)return no('metallic texture descriptor unavailable');
 let row0=[1,0,0,0],row1=[0,1,0,0];
 if(texture!==null){
  const t=texture as GltfTextureInfoDescriptor;
  if(!Number.isSafeInteger(t.index)||t.index<0||t.colorSpace!=='linear'||t.texCoord!==0||!options.uv0)return no('metallic texture requires linear view and UV0');
  const transform=t.textureTransform;
  if(transform){
   if(transform.texCoord!==0||!Number.isFinite(transform.rotation)||transform.offset.length!==2||transform.scale.length!==2||
      ![...transform.offset,...transform.scale].every(Number.isFinite))return no('unsupported metallic UV transform');
   const c=Math.cos(transform.rotation),s=Math.sin(transform.rotation);
   row0=[c*transform.scale[0],-s*transform.scale[1],transform.offset[0],0];
   row1=[s*transform.scale[0],c*transform.scale[1],transform.offset[1],0];
  }
 }
 const uniform=new Float32Array([...row0,...row1,factor,options.mip,0,0]);
 if(!Array.from(uniform).every(Number.isFinite))return no('metallic parameters exceed float32');
 return {state:'ready',uniform,textureIndex:texture?.index??null};
}
export type WorldGiMetallicBindings={readonly state:'ready';readonly layout:GPUBindGroupLayout;readonly group:GPUBindGroup;destroy():void}|
 {readonly state:'unavailable';readonly reason:string};
/** White linear UNORM fallback must contain B=1. Caller budgets the 48-byte
 * uniform and fences its destruction together with all borrowed scene views. */
export function createWorldGiMetallicBindings(device:GPUDevice,material:GltfMaterialDescriptor,options:{
 readonly uv0:boolean;readonly mip:number;readonly textures:ReadonlyMap<number,WorldGiLinearMrBinding>;
 readonly whiteFallback:Pick<WorldGiLinearMrBinding,'view'|'sampler'>;readonly layout?:GPUBindGroupLayout;
}):WorldGiMetallicBindings {
 const no=(reason:string):WorldGiMetallicBindings=>({state:'unavailable',reason});
 if(!device||!options?.textures||!options.whiteFallback?.view||!options.whiteFallback?.sampler)return no('missing metallic scene bindings');
 const plan=prepareWorldGiMetallicMaterial(material,options);if(plan.state!=='ready')return plan;
 const binding=plan.textureIndex===null?options.whiteFallback:options.textures.get(plan.textureIndex);
 if(!binding||!binding.view||!binding.sampler||(plan.textureIndex!==null&&options.textures.get(plan.textureIndex)?.colorSpace!=='linear'))
  return no('missing linear metallic texture binding');
 let uniform:GPUBuffer|undefined;
 try{
  const layout=options.layout??device.createBindGroupLayout({label:'Terra metallic source compute',entries:[
   {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:48}},
   {binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'float'}},
   {binding:2,visibility:GPUShaderStage.COMPUTE,sampler:{type:'filtering'}},
  ]});
  uniform=device.createBuffer({label:'Terra metallic factors',size:48,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
  new Float32Array(uniform.getMappedRange()).set(plan.uniform);uniform.unmap();
  const group=device.createBindGroup({label:'Terra metallic scene binding',layout,entries:[
   {binding:0,resource:{buffer:uniform}},{binding:1,resource:binding.view},{binding:2,resource:binding.sampler}]});
  const owned=uniform;let done=false;return {state:'ready',layout,group,destroy(){if(!done){done=true;owned.destroy();}}};
 }catch(error){uniform?.destroy();return no(error instanceof Error?error.message:String(error));}
}

/** Group 2 consumes one scene material per existing donor/receiver batch.
 * Existing group 0 remains base/emissive; group 1 remains records/UV/geometry.
 * Each phase applies its own diffuse fraction once. This does not evaluate
 * specular/Fresnel, normal maps, ambient or indirect history. */
export const WORLD_GI_METALLIC_MATERIAL_WGSL=/* wgsl */ `
struct TerraMetallicMaterial {row0:vec4<f32>,row1:vec4<f32>,params:vec4<f32>}
@group(2) @binding(0) var<uniform> terraMetallicParams:TerraMetallicMaterial;
@group(2) @binding(1) var terraMetallicTexture:texture_2d<f32>;
@group(2) @binding(2) var terraMetallicSampler:sampler;
fn terraDiffuseFraction(uv:vec2<f32>)->f32 {
 let a=vec3<f32>(uv,1.0);
 let transformed=vec2<f32>(dot(terraMetallicParams.row0.xyz,a),dot(terraMetallicParams.row1.xyz,a));
 let blue=textureSampleLevel(terraMetallicTexture,terraMetallicSampler,transformed,terraMetallicParams.params.y).b;
 return 1.0-clamp(terraMetallicParams.params.x*blue,0.0,1.0);
}
`;
const donor='let donor=material.base.rgb*power*(cosine/3.141592653589793);';
const receiver='let result=receiver.base.rgb*r.baryCos.xyz;';
if(WORLD_GI_MULTI_MATERIAL_SHADE_WGSL.split(donor).length!==2||WORLD_GI_MULTI_MATERIAL_SHADE_WGSL.split(receiver).length!==2)
 throw Error('World GI material shader seam changed');
export const WORLD_GI_METALLIC_MULTI_MATERIAL_SHADE_WGSL=WORLD_GI_METALLIC_MATERIAL_WGSL+'\n'+WORLD_GI_MULTI_MATERIAL_SHADE_WGSL
 .replace(donor,'let donor=material.base.rgb*power*(cosine/3.141592653589793)*terraDiffuseFraction(uv);')
 .replace(receiver,'let result=receiver.base.rgb*r.baryCos.xyz*terraDiffuseFraction(r.receiverUv.xy);');

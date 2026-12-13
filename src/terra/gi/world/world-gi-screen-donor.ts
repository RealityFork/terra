import {WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL} from './world-gi-color-emissive-bounce.ts';
import {createWorldGiSurfaceBindings,type WorldGiSurfaceTextureBinding} from './world-gi-surface-material-bindings.ts';
import {createWorldGiMetallicBindings,type WorldGiLinearMrBinding} from './world-gi-metallic-material.ts';
import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';
import type {GltfMaterialDescriptor} from '../../gltf/materials/gltf-materials.ts';

/** Resolve a validated donor batch to incoming radiance; the full-resolution
 * receiver albedo is applied later during reconstruction. */
const receiver='@compute @workgroup_size(64) fn terraWorldReceiverMaterial(';
const cut=WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.indexOf(receiver);
if(cut<0||WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.indexOf(receiver,cut+1)>=0)throw Error('world donor shader seam changed');
const donorSource=WORLD_GI_COLOR_EMISSIVE_SHADE_WGSL.slice(0,cut);
const donorWrite='batchRecords[index].baryCos=vec4<f32>(donor,cosine);batchRecords[index].hitIds.w=1u;';
if(donorSource.split(donorWrite).length!==2)throw Error('world donor reflectance seam changed');
// Screen-space receivers do not use receiverUv after donor shading. Preserve the
// hit surface's diffuse reflectance there for the optional multi-bounce pass.
const donorWithReflectance=donorSource.replace(donorWrite,
 donorWrite+'batchRecords[index].receiverUv=vec4<f32>(material.base.rgb*terraDiffuseFraction(uv),1.0);');
export const WORLD_GI_SCREEN_DONOR_WGSL=donorWithReflectance+`
@compute @workgroup_size(64) fn terraWorldIncomingResolve(@builtin(global_invocation_id) id:vec3u){
 let i=id.x;if(i>=batchParams.info.x||i>=arrayLength(&batchRecords)){return;}
 let r=batchRecords[i];if(r.hitIds.z==0u||r.hitIds.w==3u){return;}
 if(r.hitIds.w!=1u||any(!(abs(r.baryCos.xyz)<vec3f(1e20)))||any(r.baryCos.xyz<vec3f(0))){
  terraMaterialInvalid(i);return;
 }
 batchRecords[i].output=vec4f(r.baryCos.xyz,1);batchRecords[i].hitIds.w=2u;
}
`;

export type WorldGiScreenDonorMaterial=Readonly<{id:number;material:GltfMaterialDescriptor;
 texture:WorldGiSurfaceTextureBinding|null;emissiveTexture?:WorldGiSurfaceTextureBinding|null;
 metallicTexture?:WorldGiLinearMrBinding|null}>;

/** Binds original glTF UV/color/indices and material textures after the
 * caller's complete alpha-aware primary and shadow traversals. Geometry,
 * textures and source generation must be retained unchanged through fence.
 * Surface normal maps are not sampled by this diffuse donor approximation.
 */
export async function createWorldGiScreenDonor(device:GPUDevice,o:{
 readonly records:GPUBuffer;readonly count:number;readonly uv:Float32Array;readonly indices:Uint32Array;
 readonly geometry:Uint32Array;readonly colors:Float32Array;readonly materials:readonly WorldGiScreenDonorMaterial[];
 readonly whiteView:GPUTextureView;readonly whiteSampler:GPUSampler;readonly maxBytes:number;
 readonly isCurrent:()=>boolean;readonly raceDeviceLoss:<T>(p:Promise<T>)=>Promise<T>;readonly waitForRetirement:()=>Promise<void>;
}){
 const n=o.count,ids=new Set<number>(),needed=new Set<number>();
 if(!device||!Number.isSafeInteger(n)||n<1||n>65536||!o.isCurrent()||!o.records||
    o.records.size<n*144||(o.records.usage&GPUBufferUsage.STORAGE)===0||
    !(o.uv instanceof Float32Array)||!o.uv.length||o.uv.length%2||
    !(o.indices instanceof Uint32Array)||!o.indices.length||o.indices.length%3||
    !(o.geometry instanceof Uint32Array)||!o.geometry.length||o.geometry.length%8||
    !(o.colors instanceof Float32Array)||o.colors.length!==o.uv.length*2||
    !Array.isArray(o.materials)||!o.materials.length||o.materials.length>32||!o.whiteView||!o.whiteSampler)
  throw Error('world screen donor inputs unavailable');
 for(let i=0;i<o.geometry.length;i+=8)needed.add(o.geometry[i+5]!);
 for(const material of o.materials){
  if(!Number.isSafeInteger(material.id)||material.id<0||material.id>4095||ids.has(material.id))throw Error('invalid donor material identity');
  ids.add(material.id);
 }
 if(needed.size!==ids.size||[...needed].some(id=>!ids.has(id)))throw Error('incomplete donor material manifest');
 const bytes=o.uv.byteLength+o.indices.byteLength+o.geometry.byteLength+o.colors.byteLength+o.materials.length*(32+256);
 const limit=Math.min(device.limits.maxBufferSize,device.limits.maxStorageBufferBindingSize);
 if(!Number.isSafeInteger(o.maxBytes)||bytes>o.maxBytes||[o.uv,o.indices,o.geometry,o.colors].some(a=>a.byteLength>limit)||
    device.limits.maxBindGroups<3||device.limits.maxStorageBuffersPerShaderStage<5)throw Error('world screen donor budget exceeded');
 const buffers:GPUBuffer[]=[],surfaces:Array<Extract<ReturnType<typeof createWorldGiSurfaceBindings>,{state:'ready'}>>=[],
  metallic:Array<Extract<ReturnType<typeof createWorldGiMetallicBindings>,{state:'ready'}>>=[];
 let wrote=false,pending=false,closing=false,disposal:Promise<void>|undefined;
 const dispose=()=>{if(pending)throw Error('donor frame pending');closing=true;return disposal??=(async()=>{
  if(wrote)await o.waitForRetirement();for(const b of surfaces)b.destroy();for(const b of metallic)b.destroy();for(const b of buffers)b.destroy();
 })();};
 try{
  const setup=await screenScopedSetup(device,()=>{
   const upload=(array:Float32Array|Uint32Array,label:string)=>{const b=device.createBuffer({size:array.byteLength,
    usage:GPUBufferUsage.STORAGE,label,mappedAtCreation:true});buffers.push(b);
    new Uint8Array(b.getMappedRange()).set(new Uint8Array(array.buffer,array.byteOffset,array.byteLength));b.unmap();return b;};
   const uv=upload(o.uv,'Terra donor UV'),indices=upload(o.indices,'Terra donor indices'),
    geometry=upload(o.geometry,'Terra donor geometry'),colors=upload(o.colors,'Terra donor colors');
   const layout=device.createBindGroupLayout({entries:[
    {binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},
    ...[1,2,3].map(binding=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}})),
    {binding:4,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform',minBindingSize:32}},
    {binding:5,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage'}}]});
   let surfaceLayout:GPUBindGroupLayout|undefined,metalLayout:GPUBindGroupLayout|undefined;
   const batches=o.materials.map(item=>{
    const textures=new Map<number,WorldGiSurfaceTextureBinding>();
    const base=item.material.textures.baseColor,emissive=item.material.textures.emissive;
    if(base){if(!item.texture)throw Error('donor base texture unavailable');textures.set(base.index,item.texture);}
    if(emissive){if(!item.emissiveTexture)throw Error('donor emission texture unavailable');
     const previous=textures.get(emissive.index);if(previous&&(previous.view!==item.emissiveTexture.view||previous.sampler!==item.emissiveTexture.sampler))throw Error('inconsistent donor texture');textures.set(emissive.index,item.emissiveTexture);}
    const surface=createWorldGiSurfaceBindings(device,item.material,{uv0:true,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,
     textures,whiteFallback:{view:o.whiteView,sampler:o.whiteSampler},...(surfaceLayout?{layout:surfaceLayout}:{})});
    if(surface.state!=='ready')throw Error(surface.reason);surfaces.push(surface);surfaceLayout=surface.layout;
    const mrTextures=new Map<number,WorldGiLinearMrBinding>(),mr=item.material.textures.metallicRoughness;
    if(mr&&item.metallicTexture)mrTextures.set(mr.index,item.metallicTexture);
    const metal=createWorldGiMetallicBindings(device,item.material,{uv0:true,mip:0,textures:mrTextures,
     whiteFallback:{view:o.whiteView,sampler:o.whiteSampler},...(metalLayout?{layout:metalLayout}:{})});
    if(metal.state!=='ready')throw Error(metal.reason);metallic.push(metal);metalLayout=metal.layout;
    const params=device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});buffers.push(params);
    const group=device.createBindGroup({layout,entries:[{binding:0,resource:{buffer:o.records}},{binding:1,resource:{buffer:uv}},
     {binding:2,resource:{buffer:geometry}},{binding:3,resource:{buffer:indices}},{binding:4,resource:{buffer:params}},{binding:5,resource:{buffer:colors}}]});
    return {id:item.id,surface:surface.group,metal:metal.group,group,params};
   });
   if(!surfaceLayout||!metalLayout)throw Error('donor layouts unavailable');
   const module=device.createShaderModule({label:'Terra world donor surface radiance',code:WORLD_GI_SCREEN_DONOR_WGSL});
   return {batches,module,layout:device.createPipelineLayout({bindGroupLayouts:[surfaceLayout,layout,metalLayout]})};
  },o.raceDeviceLoss);
  const info=await o.raceDeviceLoss(setup.module.getCompilationInfo()),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
  const [donor,resolve]=await o.raceDeviceLoss(Promise.all([
   device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.module,entryPoint:'terraWorldDonorMaterial'}}),
   device.createComputePipelineAsync({layout:setup.layout,compute:{module:setup.module,entryPoint:'terraWorldIncomingResolve'}})]));
  if(!o.isCurrent())throw Error('world screen donor stale');
  return {
   bytes,materialCount:o.materials.length,
   encode(encoder:GPUCommandEncoder,irradiance:readonly [number,number,number]){
    if(closing||pending||!o.isCurrent()||!irradiance||irradiance.length!==3||irradiance.some(x=>!Number.isFinite(x)||x<0||x>65504))
     throw Error('world donor frame unavailable');
    pending=true;
    try{
     for(const batch of setup.batches){const data=new ArrayBuffer(32);new Uint32Array(data).set([n,o.geometry.length/8,batch.id,0]);
      new Float32Array(data).set(irradiance,4);device.queue.writeBuffer(batch.params,0,data);wrote=true;}
     const pass=encoder.beginComputePass({label:'Terra world donor materials'});pass.setPipeline(donor);
     for(const batch of setup.batches){pass.setBindGroup(0,batch.surface);pass.setBindGroup(1,batch.group);pass.setBindGroup(2,batch.metal);pass.dispatchWorkgroups(Math.ceil(n/64));}
     pass.setPipeline(resolve);pass.setBindGroup(0,setup.batches[0]!.surface);pass.setBindGroup(1,setup.batches[0]!.group);
     pass.setBindGroup(2,setup.batches[0]!.metal);pass.dispatchWorkgroups(Math.ceil(n/64));pass.end();
     let settled=false;return {submitted(){if(!settled){settled=true;pending=false;}},cancel(){if(!settled){settled=true;pending=false;}}};
    }catch(error){pending=false;throw error;}
   },dispose,
  };
 }catch(error){await dispose();throw error;}
}

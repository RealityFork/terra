import sh from './sh.wgsl?raw';
import trace from './trace.wgsl?raw';
import bake from './bake.wgsl?raw';
import {packGiBvh,type GpuGiTriangle} from './gpu-geometry.ts';
import {assertSH9,type SH9,type SurfaceSample,type Vec3} from './types.ts';

/** Restricted GPU baker: constant Lambert materials, emissive triangles,
 * one directional delta light, a constant environment, and optional albedo textures. No PBR. */
export interface LambertBakeScene {
 triangles:readonly GpuGiTriangle[];
 materials:readonly {albedo:Vec3;emission?:Vec3;emissionTwoSided?:boolean;baseColorLayer?:number}[];
 /** Linear-sampled albedo texture array; use an sRGB view for sRGB source data. */
 albedoTexture?:{view:GPUTextureView;sampler:GPUSampler;layers:number};
 environment:Vec3;
 /** Limit environment radiance to the hemisphere above world Y=0. */
 environmentUpperHemisphere?:boolean;
 sunDirection:Vec3;
 sunIrradiance:Vec3;
 /** Maximum diffuse scattering events after the root receiver. */
 maxBounces?:number;
 /** Required if any triangle has a GPU alpha mask. Atlas layers share a
  * sampler; caller retains these GPU objects until baker disposal. */
 alpha?:{view:GPUTextureView;sampler:GPUSampler};
}
/** Select a root integral without changing continuation paths. */
export type GiBakeComponent = 'combined' | 'reflected' | 'sources';
export interface GiSampleAccumulation {
 coefficients:SH9;sampleOffset:number;sampleCount:number;batch:number;
}
function validColor(c:Vec3,max:number){return c.length===3&&c.every(x=>Number.isFinite(x)&&x>=0&&x<=max);}
function uploadStorage(device:GPUDevice,data:ArrayBuffer,label:string):GPUBuffer {
 const buffer=device.createBuffer({label,size:data.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});
 new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));buffer.unmap();return buffer;
}
/** Combine contiguous results from the same independently scrambled batch. */
export function mergeGiAccumulations(a:GiSampleAccumulation,b:GiSampleAccumulation):GiSampleAccumulation {
 assertSH9(a.coefficients);assertSH9(b.coefficients);
 if(a.batch!==b.batch||a.sampleOffset+a.sampleCount!==b.sampleOffset||
  !Number.isSafeInteger(a.sampleCount)||a.sampleCount<1||!Number.isSafeInteger(b.sampleCount)||b.sampleCount<1)
  throw new RangeError('GI batches must be contiguous and share a scramble');
 const total=a.sampleCount+b.sampleCount,out=new Float32Array(27);
 for(let i=0;i<27;i++)out[i]=(a.coefficients[i]!*a.sampleCount+b.coefficients[i]!*b.sampleCount)/total;
 return {coefficients:out,sampleOffset:a.sampleOffset,sampleCount:total,batch:a.batch};
}
export async function createGiLambertBaker(device:GPUDevice,scene:LambertBakeScene){
 const maxBounces=scene?.maxBounces??32;
 if(!Number.isSafeInteger(maxBounces)||maxBounces<1||maxBounces>32)throw new RangeError('invalid GI bounce limit');
 if(!device||!scene||!scene.triangles.length||!scene.materials.length||
  !validColor(scene.environment,10000)||!validColor(scene.sunIrradiance,10000)||
  !scene.sunDirection.every(Number.isFinite)||Math.abs(Math.hypot(...scene.sunDirection)-1)>1e-5)
  throw new TypeError('invalid restricted GI bake scene');
 if(scene.albedoTexture&&(!Number.isSafeInteger(scene.albedoTexture.layers)||scene.albedoTexture.layers<1||
  scene.albedoTexture.layers>device.limits.maxTextureArrayLayers))throw new RangeError('invalid GI albedo texture layer count');
 for(const material of scene.materials){
  if(Object.keys(material).some(k=>!['albedo','emission','emissionTwoSided','baseColorLayer'].includes(k))||!validColor(material.albedo,1)||
   (material.baseColorLayer!==undefined&&(!scene.albedoTexture||!Number.isSafeInteger(material.baseColorLayer)||material.baseColorLayer<0||material.baseColorLayer>=scene.albedoTexture.layers))||
   (material.emission!==undefined&&!validColor(material.emission,10000))||
   (material.emissionTwoSided!==undefined&&typeof material.emissionTwoSided!=='boolean'))
   throw new TypeError('only constant Lambert albedo and emission are supported');
 }
 for(const t of scene.triangles){
  if(!Number.isInteger(t.materialId)||t.materialId<0||t.materialId>=scene.materials.length||[...t.p0,...t.p1,...t.p2].some(v=>!Number.isFinite(v)||Math.abs(v)>10000))
   throw new RangeError('unsupported bake triangle material or world bounds');
  if(t.gpuAlpha&&!scene.alpha)throw new Error('alpha mask atlas and sampler are required');
  if(scene.materials[t.materialId]!.baseColorLayer!==undefined&&!t.gpuUv)throw new Error('textured GI material requires per-triangle material UVs');
 }
 const environment:Vec3=[...scene.environment],sunDirection:Vec3=[...scene.sunDirection],sunIrradiance:Vec3=[...scene.sunIrradiance];
 const sources:{triangle?:GpuGiTriangle;emission:Vec3;area:number;twoSided:boolean}[]=[];
 if(environment.some(x=>x>0))sources.push({emission:environment,area:0,twoSided:false});
 for(const triangle of scene.triangles){
  const material=scene.materials[triangle.materialId]!,emission:Vec3=material.emission??[0,0,0];
  if(!emission.some(x=>x>0))continue;
  const p0=triangle.p0.map(Math.fround),p1=triangle.p1.map(Math.fround),p2=triangle.p2.map(Math.fround);
  const a=[p1[0]!-p0[0]!,p1[1]!-p0[1]!,p1[2]!-p0[2]!],b=[p2[0]!-p0[0]!,p2[1]!-p0[1]!,p2[2]!-p0[2]!];
  const area=.5*Math.hypot(a[1]!*b[2]!-a[2]!*b[1]!,a[2]!*b[0]!-a[0]!*b[2]!,a[0]!*b[1]!-a[1]!*b[0]!);
  if(!Number.isFinite(area)||area<=1e-12)throw new Error('emissive triangle has zero area');
  sources.push({triangle,emission,area,twoSided:material.emissionTwoSided??false});
 }
 if(sources.length>0xffffff)throw new RangeError('too many GI sources');
 const packed=packGiBvh(scene.triangles),limits=device.limits;
 if(packed.nodes.byteLength>limits.maxStorageBufferBindingSize||packed.triangles.byteLength>limits.maxStorageBufferBindingSize||
  packed.nodes.byteLength>limits.maxBufferSize||packed.triangles.byteLength>limits.maxBufferSize||
  scene.materials.length*48>Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize)||
  Math.max(1,sources.length)*80>Math.min(limits.maxStorageBufferBindingSize,limits.maxBufferSize)||
  limits.maxComputeInvocationsPerWorkgroup<64||limits.maxComputeWorkgroupStorageSize<9472)
  throw new RangeError('GI baker exceeds GPU limits');
 const owned:GPUBuffer[]=[],ownedTextures:GPUTexture[]=[];
 let busy=false,closed=false;
 try{
  const nodeBuffer=uploadStorage(device,packed.nodes,'GI bake BVH nodes');owned.push(nodeBuffer);
  const triangleBuffer=uploadStorage(device,packed.triangles,'GI bake triangles');owned.push(triangleBuffer);
  const materialData=new ArrayBuffer(scene.materials.length*48),materialFloats=new Float32Array(materialData),materialUint=new Uint32Array(materialData);
  scene.materials.forEach((m,i)=>{materialFloats.set(m.albedo,i*12);materialFloats.set(m.emission??[0,0,0],i*12+4);materialUint[i*12+8]=m.baseColorLayer??0xffffffff;});
  const materialBuffer=uploadStorage(device,materialData,'GI bake Lambert materials');owned.push(materialBuffer);
  const sourceData=new ArrayBuffer(Math.max(1,sources.length)*80),view=new DataView(sourceData);
  sources.forEach((s,i)=>{
   const offset=i*80;
   if(s.triangle){
    [s.triangle.p0,s.triangle.p1,s.triangle.p2].forEach((p,j)=>p.forEach((v,k)=>view.setFloat32(offset+j*16+k*4,v,true)));
    view.setFloat32(offset+12,s.area,true);view.setUint32(offset+64,1,true);
    view.setUint32(offset+68,s.triangle.id,true);view.setUint32(offset+72,s.twoSided?1:0,true);
   }
   s.emission.forEach((v,k)=>view.setFloat32(offset+48+k*4,v,true));
  });
  const sourceBuffer=uploadStorage(device,sourceData,'GI bake light sources');owned.push(sourceBuffer);
  let alpha=scene.alpha;
  if(!alpha){const texture=device.createTexture({label:'GI opaque alpha fallback',size:[1,1,1],format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});ownedTextures.push(texture);
   device.queue.writeTexture({texture},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1,1]);
   alpha={view:texture.createView({dimension:'2d-array'}),sampler:device.createSampler()};}
  let albedoTexture=scene.albedoTexture;
  if(!albedoTexture){
   const texture=device.createTexture({label:'GI albedo fallback',size:[1,1,1],format:'rgba8unorm',
    usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});ownedTextures.push(texture);
   device.queue.writeTexture({texture},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1,1]);
   albedoTexture={view:texture.createView({dimension:'2d-array'}),sampler:device.createSampler(),layers:1};
  }
  const module=device.createShaderModule({label:'Terra restricted Lambert GI bake',code:sh+'\n'+trace+'\n'+bake});
  const info=await module.getCompilationInfo(),errors=info.messages.filter(m=>m.type==='error');
  if(errors.length)throw new Error('GI bake WGSL: '+errors.map(m=>m.message).join('; '));
  const pipeline=await device.createComputePipelineAsync({layout:'auto',compute:{module,entryPoint:'giBake'}});
  const group0=device.createBindGroup({layout:pipeline.getBindGroupLayout(0),entries:[
   {binding:0,resource:{buffer:nodeBuffer}},{binding:1,resource:{buffer:triangleBuffer}},
   {binding:2,resource:alpha.view},{binding:3,resource:alpha.sampler}]});
  return {
   /** Returns irradiance SH means for this exact offset/count, not totals.
    * Merge contiguous results explicitly with mergeGiAccumulations. */
   async bakeSamples(samples:readonly SurfaceSample[],sampleOffset:number,sampleCount:number,batch:number,
    component:GiBakeComponent='combined'):Promise<GiSampleAccumulation[]>{
    const componentId = {combined:0, reflected:1, sources:2}[component];
    if(componentId===undefined)throw new RangeError('invalid GI bake component');
    if(closed||busy)throw Error('GI baker is closed or busy');
    if(!samples.length||samples.length>limits.maxComputeWorkgroupsPerDimension||
     !Number.isSafeInteger(sampleOffset)||sampleOffset<0||!Number.isSafeInteger(sampleCount)||sampleCount<1||sampleCount>16384||
     sampleOffset+sampleCount>0x100000000||!Number.isSafeInteger(batch)||batch<0||batch>7||
     samples.length*160>limits.maxStorageBufferBindingSize||samples.length*160>limits.maxBufferSize)
     throw new RangeError('invalid GI bake sample range or GPU budget');
    for(const s of samples)if(!s.position.every(v=>Number.isFinite(v)&&Math.abs(v)<=10000)||
     !s.geometricNormal.every(Number.isFinite)||Math.hypot(...s.geometricNormal)<1e-8)
     throw new TypeError('invalid GI receiver position or geometric normal');
    busy=true;const temporary:GPUBuffer[]=[];
    try{
     const points=new Float32Array(samples.length*8);
     samples.forEach((s,i)=>{points.set(s.position,i*8);points[i*8+3]=1;points.set(s.geometricNormal,i*8+4);});
     const pointBuffer=uploadStorage(device,points.buffer,'GI bake points');temporary.push(pointBuffer);
     const output=device.createBuffer({label:'GI bake SH results',size:samples.length*160,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC});temporary.push(output);
     const read=device.createBuffer({label:'GI bake readback',size:samples.length*160,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});temporary.push(read);
     const params=new ArrayBuffer(64),u=new Uint32Array(params),f=new Float32Array(params);
     u.set([sampleOffset,sampleCount,batch,sources.length]);f.set(environment,4);f[7]=componentId;f.set(sunDirection,8);f[11]=scene.environmentUpperHemisphere ? 1 : 0;f.set(sunIrradiance,12);f[15]=maxBounces;
     const uniform=device.createBuffer({label:'GI bake parameters',size:64,usage:GPUBufferUsage.UNIFORM|GPUBufferUsage.COPY_DST});temporary.push(uniform);
     device.queue.writeBuffer(uniform,0,params);
     const group1=device.createBindGroup({layout:pipeline.getBindGroupLayout(1),entries:[
      {binding:0,resource:{buffer:materialBuffer}},{binding:1,resource:{buffer:pointBuffer}},
      {binding:2,resource:{buffer:output}},{binding:3,resource:{buffer:uniform}},{binding:4,resource:{buffer:sourceBuffer}},
      {binding:5,resource:albedoTexture.view},{binding:6,resource:albedoTexture.sampler}]});
     const encoder=device.createCommandEncoder(),pass=encoder.beginComputePass({label:'Terra Lambert GI bake'});
     pass.setPipeline(pipeline);pass.setBindGroup(0,group0);pass.setBindGroup(1,group1);pass.dispatchWorkgroups(samples.length);pass.end();
     encoder.copyBufferToBuffer(output,0,read,0,samples.length*160);device.queue.submit([encoder.finish()]);
     await read.mapAsync(GPUMapMode.READ);
     const data=read.getMappedRange().slice(0);read.unmap();
     const floats=new Float32Array(data),uints=new Uint32Array(data),results:GiSampleAccumulation[]=[];
     for(let i=0;i<samples.length;i++){
      const base=i*40;
      if(uints[base+36]!==0||uints[base+37]!==sampleCount||uints[base+38]!==sampleOffset||uints[base+39]!==batch)
       throw new Error(`GPU GI bake: invalid state at receiver ${i}: ${uints.subarray(base+36,base+40).join('/')}, expected 0/${sampleCount}/${sampleOffset}/${batch}`);
      const coefficients=new Float32Array(27);
      for(let k=0;k<9;k++)for(let c=0;c<3;c++)coefficients[k*3+c]=floats[base+k*4+c]!;
      assertSH9(coefficients);results.push({coefficients,sampleOffset,sampleCount,batch});
     }return results;
    }finally{for(const buffer of temporary)buffer.destroy();busy=false;}
   },
   dispose(){if(busy)throw Error('cannot dispose GI baker during a bake');if(closed)return;closed=true;
    for(const buffer of owned)buffer.destroy();for(const texture of ownedTextures)texture.destroy();},
  };
 }catch(error){for(const buffer of owned)buffer.destroy();for(const texture of ownedTextures)texture.destroy();throw error;}
}

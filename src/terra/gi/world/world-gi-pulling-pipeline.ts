import {createTerraPatchGiPbrRasterSdrShader} from '../patch/patch-gi-pbr-raster.ts';
import {WORLD_GI_COMPACT_LOOKUP_WGSL} from './world-gi-compact-lookup-wgsl.ts';
import {screenScopedSetup} from '../../renderer/static/static-renderer-screen-scopes.ts';

/** Complete source validation before upload. Work is bounded explicitly and
 * runs synchronously, so large inputs should be checked in a Worker. A caller
 * must keep these exact bytes immutable through GPU upload and use a source
 * identity/generation lease; this check cannot inspect already-created GPU
 * buffer contents. CPU/GPU active and retired allocations are caller budgets. */
export function validateWorldGiPullingGeometry(vertices:Float32Array,indices:Uint32Array,limits:{
 readonly maxBytes:number;readonly maxWork:number;
}):{readonly vertexCount:number;readonly indexCount:number;readonly bytes:number}{
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!(vertices instanceof Float32Array)||!(indices instanceof Uint32Array)||!limits||
    !vertices.length||vertices.length%16||!indices.length||indices.length%3||
    !safe(limits.maxBytes,512*1024*1024)||!safe(limits.maxWork,20_000_000))
  throw Error('invalid pulling geometry');
 const fixed=(a:ArrayBufferView)=>{const b=a.buffer;if(!(b instanceof ArrayBuffer)||(b as ArrayBuffer&{resizable?:boolean}).resizable===true)return false;
  try{new Uint8Array(b,0,0);return true;}catch{return false;}};
 if(!fixed(vertices)||!fixed(indices))throw Error('pulling geometry must be fixed and unshared');
 const bytes=vertices.byteLength+indices.byteLength,work=vertices.length+indices.length,vertexCount=vertices.length/16;
 if(!Number.isSafeInteger(bytes)||bytes>limits.maxBytes||work>limits.maxWork)throw Error('pulling geometry budget exceeded');
 for(const v of vertices)if(!Number.isFinite(v))throw Error('nonfinite pulling vertex');
 for(const i of indices)if(i>=vertexCount)throw Error('pulling index outside vertex buffer');
 return Object.freeze({vertexCount,indexCount:indices.length,bytes});
}

/** Replace only the production patch raster vertex fetch; position, normals,
 * material/fragment arithmetic and draw order remain production code. Caller
 * binds original 64-byte interleaved vertices and u32 indices as STORAGE and
 * issues draw(indexCount, 1, 0, 0), not drawIndexed. Original buffers, lookup,
 * sample stream, model, and material must be immutable and generation-matched
 * until the GPU fence. Caller validates all source indices/attributes first.
 * This experimental UV0 OPAQUE seam does not support UV1 or deforming meshes.
 */
export function createWorldGiPullingShader(base=createTerraPatchGiPbrRasterSdrShader()):string {
 const marker='fn vertexMain(input: VertexInput) -> VertexOutput {\n  var output: VertexOutput;';
 if(!base.includes(marker)||!base.includes('  output.patchIndex = input.patchIndex;')||
    base.includes('@group(3) @binding(2)'))throw Error('production raster shader seam unavailable');
 const header=`
struct TerraPullParams { counts:vec4<u32>, sample:vec4<u32> }
@group(3) @binding(3) var<storage,read> terraPullVertices:array<vec4<f32>>;
@group(3) @binding(4) var<storage,read> terraPullIndices:array<u32>;
@group(3) @binding(5) var<uniform> terraPullParams:TerraPullParams;
`;
 const entry=`fn vertexMain(@builtin(vertex_index) corner:u32) -> VertexOutput {
  var output: VertexOutput;
  // Host rejects malformed geometry; this guard avoids an out-of-bounds read.
  if(corner>=terraPullParams.counts.y||corner>=arrayLength(&terraPullIndices)){
    output.clipPosition=vec4<f32>(2.0,2.0,2.0,1.0);return output;
  }
  let vertex=terraPullIndices[corner];
  let vectors=arrayLength(&terraPullVertices);
  if(vertex>=terraPullParams.counts.x||vertex>=vectors/4u){
    output.clipPosition=vec4<f32>(2.0,2.0,2.0,1.0);return output;
  }
  let v0=terraPullVertices[vertex*4u];let v1=terraPullVertices[vertex*4u+1u];
  let v2=terraPullVertices[vertex*4u+2u];let v3=terraPullVertices[vertex*4u+3u];
  var input:VertexInput;
  input.position=v0.xyz;input.normal=vec3<f32>(v0.w,v1.xy);
  input.uv=v1.zw;input.tangent=v2;input.color=v3;
  input.patchIndex=terraCompactSampleId(corner/3u,terraPullParams.counts.z,
    terraPullParams.counts.w,terraPullParams.counts.y/3u,terraPullParams.sample.x);`;
 return header+'\n'+WORLD_GI_COMPACT_LOOKUP_WGSL+'\n'+base.replace(marker,entry);
}

/** Group3 binds GI output, compact lookup, original packed vertex/index storage,
 * and one immutable per-draw uniform. Optional binding 1 can be supplied for a
 * separately composed production direct-light shader. */
export function createWorldGiPullingLayout(device:GPUDevice,includeDirectLights=false):GPUBindGroupLayout {
 if(device.limits.maxBindGroups<4||device.limits.maxStorageBuffersPerShaderStage<3)
  throw Error('vertex pulling exceeds device binding limits');
 return device.createBindGroupLayout({entries:[
  {binding:0,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage'}},
  ...(includeDirectLights?[{binding:1,visibility:GPUShaderStage.FRAGMENT,buffer:{type:'read-only-storage' as const}}]:[]),
  {binding:2,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
  {binding:3,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
  {binding:4,visibility:GPUShaderStage.VERTEX,buffer:{type:'read-only-storage'}},
  {binding:5,visibility:GPUShaderStage.VERTEX,buffer:{type:'uniform',minBindingSize:32}},
 ]});
}

/** Bounded pipeline factory; layouts 0-2 and shader composition are supplied
 * by renderer. The shader has no vertex-buffer slots. Async caller must handle
 * validation/device loss and defer resource destruction until a fence. */
export async function createWorldGiPullingPipeline(device:GPUDevice,options:{
 readonly sceneLayout:GPUBindGroupLayout;readonly materialLayout:GPUBindGroupLayout;readonly modelLayout:GPUBindGroupLayout;
 readonly pullingLayout:GPUBindGroupLayout;readonly format:GPUTextureFormat;readonly depthFormat:GPUTextureFormat;
 readonly frontFace:GPUFrontFace;readonly cullMode:GPUCullMode;readonly shader?:string;
 readonly raceDeviceLoss?:<T>(promise:Promise<T>)=>Promise<T>;
}):Promise<GPURenderPipeline>{
 if(device.limits.maxBindGroups<4||device.limits.maxStorageBuffersPerShaderStage<3)throw Error('vertex pulling exceeds device binding limits');
 const race=options.raceDeviceLoss??(<T>(p:Promise<T>)=>p);
 const module=await screenScopedSetup(device,()=>device.createShaderModule({code:createWorldGiPullingShader(options.shader)}),race);
 const info=await race(module.getCompilationInfo());const errors=info.messages.filter(m=>m.type==='error');
 if(errors.length)throw Error(errors.map(m=>m.message).join('; '));
 const layout=await screenScopedSetup(device,()=>device.createPipelineLayout({bindGroupLayouts:[
  options.sceneLayout,options.materialLayout,options.modelLayout,options.pullingLayout]}),race);
 return race(device.createRenderPipelineAsync({layout,
  vertex:{module,entryPoint:'vertexMain',buffers:[]},fragment:{module,entryPoint:'fragmentMain',targets:[{format:options.format}]},
  primitive:{topology:'triangle-list',frontFace:options.frontFace,cullMode:options.cullMode},
  depthStencil:{format:options.depthFormat,depthWriteEnabled:true,depthCompare:'less'}}));
}

/** Only the immutable 32-byte uniform is allocated here. Buffers are borrowed;
 * caller validates compact table provenance and retains all inputs to fence. */
export function createWorldGiPullingDrawBinding(device:GPUDevice,layout:GPUBindGroupLayout,o:{
 readonly radiance:GPUBuffer;readonly lookup:GPUBuffer;readonly vertices:GPUBuffer;readonly indices:GPUBuffer;
 readonly directLights?:GPUBuffer;readonly vertexCount:number;readonly indexCount:number;readonly firstEntry:number;readonly entryCount:number;readonly sampleCount:number;
 readonly maxExtraBytes:number;
}):{readonly group:GPUBindGroup;readonly indexCount:number;disposeAfterFence():void}{
 const safe=(n:number,max:number)=>Number.isSafeInteger(n)&&n>=0&&n<=max;
 if(!safe(o.vertexCount,0x3fffffff)||!o.vertexCount||!safe(o.indexCount,0xffffffff)||!o.indexCount||o.indexCount%3||
    !safe(o.firstEntry,0xffffffff)||!safe(o.entryCount,128)||!safe(o.sampleCount,128)||!o.sampleCount||o.entryCount>o.sampleCount||
    !safe(o.maxExtraBytes,0x7fffffff)||o.maxExtraBytes<32)throw Error('invalid vertex pulling draw');
 const max=device.limits.maxStorageBufferBindingSize;
 for(const b of [o.radiance,o.lookup,o.vertices,o.indices,...(o.directLights?[o.directLights]:[])])
  if(!b||!(b.usage&GPUBufferUsage.STORAGE)||b.size<4||b.size>max||b.size>device.limits.maxBufferSize)
   throw Error('vertex pulling storage buffer is unavailable or exceeds device limit');
 if(o.vertexCount*64>o.vertices.size||o.indexCount*4>o.indices.size||o.sampleCount*16>o.radiance.size||
    (o.firstEntry+o.entryCount)*8>o.lookup.size)throw Error('vertex pulling buffer is too small');
 const data=new Uint32Array([o.vertexCount,o.indexCount,o.firstEntry,o.entryCount,o.sampleCount,0,0,0]);
 const uniform=device.createBuffer({size:32,usage:GPUBufferUsage.UNIFORM,mappedAtCreation:true});
 try{
  new Uint32Array(uniform.getMappedRange()).set(data);uniform.unmap();
  const group=device.createBindGroup({layout,entries:[
   {binding:0,resource:{buffer:o.radiance}},...(o.directLights?[{binding:1,resource:{buffer:o.directLights}}]:[]),{binding:2,resource:{buffer:o.lookup}},{binding:3,resource:{buffer:o.vertices}},
   {binding:4,resource:{buffer:o.indices}},{binding:5,resource:{buffer:uniform}},
  ]});
  let disposed=false;return {group,indexCount:o.indexCount,disposeAfterFence(){if(!disposed){disposed=true;uniform.destroy();}}};
 }catch(error){uniform.destroy();throw error;}
}

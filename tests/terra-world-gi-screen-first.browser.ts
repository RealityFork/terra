import {SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL} from '../src/terra/gi/screen/screen-diffuse-lambert-source.ts';
import {WORLD_GI_SCREEN_FIRST_WGSL} from '../src/terra/gi/world/world-gi-screen-first.ts';
import {resolveGltfMaterialDescriptors} from '../src/terra/gltf/materials/gltf-materials.ts';
import {createWorldGiSurfaceBindings} from '../src/terra/gi/world/world-gi-surface-material-bindings.ts';
import {buildWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-builder.ts';
import {packWorldGiBvh} from '../src/terra/gi/world/geometry/world-gi-bvh-pack.ts';
import {traceWorldGiBruteForce} from './support/terra/world-gi-bvh-oracle.ts';
import {SCREEN_DIFFUSE_VISIBILITY_WGSL} from '../src/terra/gi/screen/screen-diffuse-visibility.ts';
import {SCREEN_DIFFUSE_TRACE_WGSL} from '../src/terra/gi/screen/screen-diffuse-trace.ts';

const button=document.querySelector<HTMLButtonElement>('#run')!,result=document.querySelector<HTMLPreElement>('#result')!;
const identity=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const check=(ok:boolean,message:string)=>{if(!ok)throw Error(message);};
const close=(a:number,b:number,tolerance=.005)=>Math.abs(a-b)<=tolerance;
button.onclick=async()=>{
 button.disabled=true;result.dataset.state='running';result.textContent='RUNNING';
 let device:GPUDevice|undefined;const buffers:GPUBuffer[]=[],textures:GPUTexture[]=[];const pending=new Set<Promise<unknown>>();const owners:Array<{destroy():void}>=[];
 let submitted=false,retired=false;
 const tracked=<T>(p:Promise<T>)=>{pending.add(p);void p.finally(()=>pending.delete(p)).catch(()=>{});return p;};
 const wait=async<T>(p:Promise<T>,label:string):Promise<T>=>{
  let timer:ReturnType<typeof setTimeout>|undefined;
  try{return await Promise.race([tracked(p),new Promise<never>((_,reject)=>{timer=setTimeout(()=>reject(Error(label+' timeout')),30000);})]);}
  finally{if(timer!==undefined)clearTimeout(timer);}
 };
 try{
  const adapter=await wait(navigator.gpu.requestAdapter(),'adapter');check(!!adapter,'WebGPU adapter unavailable');
  const opening=adapter!.requestDevice();void opening.then(d=>{if(retired)d.destroy();},()=>{});
  device=await wait(opening,'device');const d=device;d.pushErrorScope('validation');
  const makeBuffer=(values:Float32Array,usage:GPUBufferUsageFlags)=>{const b=d.createBuffer({size:values.byteLength,usage,mappedAtCreation:true});new Float32Array(b.getMappedRange()).set(values);b.unmap();buffers.push(b);return b;};
  const vp=identity.slice();vp[14]=1.5;
  const camera=makeBuffer(new Float32Array([...vp,...identity,0,0,0,1]),GPUBufferUsage.UNIFORM);
  const material=makeBuffer(new Float32Array([.8,.4,.2,1]),GPUBufferUsage.UNIFORM);
  const model=makeBuffer(new Float32Array([...identity,...identity,1,0,0,0]),GPUBufferUsage.UNIFORM);
  const verts=makeBuffer(new Float32Array([-1,-1,-1,0,0,1, 1,-1,-1,0,0,1, 0,1,-1,0,0,1]),GPUBufferUsage.VERTEX);
  const q=Math.SQRT1_2;
  const lights=[[q,0,q,0,8,8,8,0],[q,0,q,0,0,0,0,0]].map(x=>makeBuffer(new Float32Array(x),GPUBufferUsage.UNIFORM));
  const shader=d.createShaderModule({code:SCREEN_DIFFUSE_LAMBERT_SOURCE_WGSL});
  const info=await wait(shader.getCompilationInfo(),'compile');check(!info.messages.some(m=>m.type==='error'),info.messages.map(m=>m.message).join('; '));
  const pipeline=d.createRenderPipeline({layout:'auto',vertex:{module:shader,entryPoint:'terraScreenSourceVertex',buffers:[{arrayStride:24,attributes:[{shaderLocation:0,offset:0,format:'float32x3'},{shaderLocation:1,offset:12,format:'float32x3'}]}]},fragment:{module:shader,entryPoint:'terraScreenSourceFragment',targets:[{format:'rgba16float'},{format:'rgba16float'}]},primitive:{topology:'triangle-list',cullMode:'back'},depthStencil:{format:'depth32float',depthWriteEnabled:true,depthCompare:'less'}});
  const bind=(i:number,b:GPUBuffer)=>d.createBindGroup({layout:pipeline.getBindGroupLayout(i),entries:[{binding:0,resource:{buffer:b}}]});
  const fixed=[bind(0,camera),bind(1,material),bind(2,model)],lightGroups=lights.map(b=>bind(3,b));
  const makeTexture=(format:GPUTextureFormat)=>{const t=d.createTexture({size:[16,16],format,usage:GPUTextureUsage.RENDER_ATTACHMENT|GPUTextureUsage.TEXTURE_BINDING});textures.push(t);return t;};
  const normal=makeTexture('rgba16float'),radiance=makeTexture('rgba16float'),depth=makeTexture('depth32float');
  const visible=d.createTexture({size:[16,16],format:'rgba16float',usage:GPUTextureUsage.STORAGE_BINDING|GPUTextureUsage.TEXTURE_BINDING});textures.push(visible);
  const build=(shift:number)=>buildWorldGiBvh({geometries:[{geometryId:0,primitiveId:0,materialId:0,doubleSided:false,
   positions:new Float32Array([1+shift,-4,2,1+shift,4,2,6+shift,-4,2]),indices:new Uint32Array([0,1,2])},
   {geometryId:1,primitiveId:1,materialId:0,doubleSided:false,positions:new Float32Array([-1,-1,-1,1,-1,-1,0,1,-1]),indices:new Uint32Array([0,1,2])}],
   instances:[{instanceId:0,geometryId:0,model:new Float32Array(identity),inverseModel:new Float32Array(identity)},{instanceId:1,geometryId:1,model:new Float32Array(identity),inverseModel:new Float32Array(identity)}],excludedBlendDraws:0,maskDraws:0},
   {maxBytes:100000,maxTriangles:16,maxInstances:4,maxNodeBufferBytes:100000,leafSize:1});
  const clearScene=build(2.5),blockedScene=build(0);
  check(!traceWorldGiBruteForce(clearScene,[0,0,-1],[q,0,q],.001,10),'clear oracle hit');
  check(!!traceWorldGiBruteForce(blockedScene,[0,0,-1],[q,0,q],.001,10),'blocked oracle missed');
  const pack=(scene:ReturnType<typeof buildWorldGiBvh>)=>{const data=packWorldGiBvh(scene,{maxBytes:100000,maxBufferBytes:d.limits.maxStorageBufferBindingSize});
   const input=[data.nodes,data.triangleOrder,data.instanceOrder,data.geometries,data.positions,data.indices,data.instances].map(a=>{const b=d.createBuffer({size:a.byteLength,usage:GPUBufferUsage.STORAGE,mappedAtCreation:true});new Uint8Array(b.getMappedRange()).set(new Uint8Array(a));b.unmap();buffers.push(b);return b;});return {input,root:data.tlasRoot};};
  const clear=pack(clearScene),blocked=pack(blockedScene);
  const visibilityShader=d.createShaderModule({code:SCREEN_DIFFUSE_VISIBILITY_WGSL});
  const visibilityInfo=await wait(visibilityShader.getCompilationInfo(),'visibility compile');check(!visibilityInfo.messages.some(m=>m.type==='error'),visibilityInfo.messages.map(m=>m.message).join('; '));
  const visibility=await wait(d.createComputePipelineAsync({layout:'auto',compute:{module:visibilityShader,entryPoint:'terraScreenVisibility'}}),'visibility pipeline');
  const inputs=(packed:typeof clear)=>d.createBindGroup({layout:visibility.getBindGroupLayout(0),entries:packed.input.map((b,binding)=>({binding,resource:{buffer:b}}))});
  const groups=[inputs(clear),inputs(blocked)];
  const parameters=(root:number)=>{const data=new ArrayBuffer(176),floats=new Float32Array(data),uints=new Uint32Array(data);const inv=identity.slice();inv[14]=-1.5;floats.set(inv);floats.set(identity,16);floats.set([q,0,q,0],32);floats.set([.001,10,0,0],36);uints[40]=root;return makeBuffer(new Float32Array(data),GPUBufferUsage.UNIFORM);};
  const params=[parameters(clear.root),parameters(blocked.root),parameters(0xffffffff),parameters(clear.root),parameters(clear.root),parameters(0xffffffff),parameters(clear.root)];
  const visibilityGroups=params.map(b=>d.createBindGroup({layout:visibility.getBindGroupLayout(1),entries:[{binding:0,resource:depth.createView()},{binding:1,resource:normal.createView()},{binding:2,resource:radiance.createView()},{binding:3,resource:visible.createView()},{binding:4,resource:{buffer:b}}]}));
  const white=d.createTexture({size:[1,1],format:'rgba8unorm',usage:GPUTextureUsage.TEXTURE_BINDING|GPUTextureUsage.COPY_DST});textures.push(white);
  d.queue.writeTexture({texture:white},new Uint8Array([255,255,255,255]),{bytesPerRow:4},[1,1]);submitted=true;
  const worldMaterial=resolveGltfMaterialDescriptors({materials:[{pbrMetallicRoughness:{baseColorFactor:[.8,.4,.2,1],metallicFactor:0}}]},0).materials[0]!;
  const bridge=createWorldGiSurfaceBindings(d,worldMaterial,{uv0:false,uv1:false,emissiveStrength:1,baseMip:0,emissiveMip:0,textures:new Map(),whiteFallback:{view:white.createView(),sampler:d.createSampler()}});
  if(bridge.state!=='ready')throw Error('world material unavailable '+bridge.reason);owners.push(bridge);
  const worldShader=d.createShaderModule({code:WORLD_GI_SCREEN_FIRST_WGSL});
  const bvhLayout=d.createBindGroupLayout({entries:clear.input.map((_,binding)=>({binding,visibility:GPUShaderStage.COMPUTE,buffer:{type:'read-only-storage' as const}}))});
  const workLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,buffer:{type:'storage'}},{binding:1,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const hybridLayout=d.createBindGroupLayout({entries:[{binding:0,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'depth'}},{binding:1,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},{binding:2,visibility:GPUShaderStage.COMPUTE,texture:{sampleType:'unfilterable-float'}},{binding:3,visibility:GPUShaderStage.COMPUTE,buffer:{type:'uniform'}}]});
  const hybridParams=(offscreen:boolean)=>{const data=new ArrayBuffer(208),f=new Float32Array(data),u=new Uint32Array(data);const view=identity.slice();if(offscreen)view[12]=10;const projection=identity.slice();projection[14]=1.5;const inverse=identity.slice();inverse[14]=-1.5;f.set(view,0);f.set(projection,16);f.set(inverse,32);f[48]=.25;f[49]=.1;u[50]=8;return makeBuffer(f,GPUBufferUsage.UNIFORM);};
  const hybridUniform=[hybridParams(false),hybridParams(true)];
  const hybridGroups=hybridUniform.map(b=>d.createBindGroup({layout:hybridLayout,entries:[{binding:0,resource:depth.createView()},{binding:1,resource:normal.createView()},{binding:2,resource:visible.createView()},{binding:3,resource:{buffer:b}}]}));
  const world=await wait(d.createComputePipelineAsync({layout:d.createPipelineLayout({bindGroupLayouts:[bvhLayout,bridge.layout,workLayout,hybridLayout]}),compute:{module:worldShader,entryPoint:'terraWorldBounce'}}),'hybrid pipeline');
  const worldGroups=[clear,blocked].map(packed=>d.createBindGroup({layout:bvhLayout,entries:packed.input.map((b,binding)=>({binding,resource:{buffer:b}}))}));
  const probe=d.createShaderModule({code:SCREEN_DIFFUSE_TRACE_WGSL+`
@group(0) @binding(0) var depthTex:texture_depth_2d;
@group(0) @binding(1) var normals:texture_2d<f32>;
@group(0) @binding(2) var radiance:texture_2d<f32>;
@group(0) @binding(3) var<storage,read_write> output:array<vec4<f32>>;
@compute @workgroup_size(1) fn main(){
 let c=vec2<i32>(8,8);let b=vec2<i32>(0,0);
 output[0]=textureLoad(normals,c,0);output[1]=textureLoad(radiance,c,0);
 output[2]=vec4<f32>(textureLoad(depthTex,c,0),textureLoad(depthTex,b,0),textureLoad(normals,b,0).w,textureLoad(radiance,b,0).w);
 var projection=mat4x4<f32>();projection[0]=vec4<f32>(1,0,0,0);projection[1]=vec4<f32>(0,1,0,0);projection[2]=vec4<f32>(0,0,1,0);projection[3]=vec4<f32>(0,0,1.5,1);
 var inverse=projection;inverse[3]=vec4<f32>(0,0,-1.5,1);
 let params=TerraScreenTraceParams(projection,inverse,.25,.1,8u,0u);
 output[3]=terraTraceScreenDiffuse(depthTex,normals,radiance,params,vec3<f32>(0,0,-.5),vec3<f32>(0,0,-1));
 output[4]=terraTraceScreenDiffuse(depthTex,normals,radiance,params,vec3<f32>(0,0,-.5),vec3<f32>(1,0,0));
}`});
  const compute=d.createComputePipeline({layout:'auto',compute:{module:probe,entryPoint:'main'}});
  const readbacks:GPUBuffer[]=[],worldReadbacks:GPUBuffer[]=[];const encoder=d.createCommandEncoder();
  for(let i=0;i<7;i++){
   const storage=d.createBuffer({size:80,usage:GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC}),read=d.createBuffer({size:80,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(storage,read);readbacks.push(read);
   const pass=encoder.beginRenderPass({colorAttachments:[normal,radiance].map(t=>({view:t.createView(),clearValue:{r:0,g:0,b:0,a:0},loadOp:'clear' as const,storeOp:'store' as const})),depthStencilAttachment:{view:depth.createView(),depthClearValue:1,depthLoadOp:'clear',depthStoreOp:'store'}});
   pass.setPipeline(pipeline);fixed.forEach((g,j)=>pass.setBindGroup(j,g));pass.setBindGroup(3,lightGroups[i===3?1:0]!);pass.setVertexBuffer(0,verts);pass.draw(3);pass.end();
   const visibilityPass=encoder.beginComputePass();visibilityPass.setPipeline(visibility);visibilityPass.setBindGroup(0,groups[i===1?1:0]!);visibilityPass.setBindGroup(1,visibilityGroups[i]!);visibilityPass.dispatchWorkgroups(2,2);visibilityPass.end();
   const group=d.createBindGroup({layout:compute.getBindGroupLayout(0),entries:[{binding:0,resource:depth.createView()},{binding:1,resource:normal.createView()},{binding:2,resource:visible.createView()},{binding:3,resource:{buffer:storage}}]});
   const cp=encoder.beginComputePass();cp.setPipeline(compute);cp.setBindGroup(0,group);cp.dispatchWorkgroups(1);cp.end();encoder.copyBufferToBuffer(storage,0,read,0,80);
   const ray=i===4?[-4/Math.sqrt(17),0,-1/Math.sqrt(17)]:[0,0,-1];
   const record=new Float32Array([i===4?2:0,0,-.5,0, ...ray,0, .5,.5,.5,0, ...ray,0, 0,0,0,0]);
   const work=makeBuffer(record,GPUBufferUsage.STORAGE|GPUBufferUsage.COPY_SRC),paramData=new ArrayBuffer(64),f=new Float32Array(paramData),u=new Uint32Array(paramData);
   u[0]=(i===5||i===6)?0xffffffff:(i===1?blocked.root:clear.root);u[1]=1;f.set([q,0,q],4);f.set(i===3?[0,0,0]:[8,8,8],8);f[12]=.001;f[13]=10;
   const param=makeBuffer(f,GPUBufferUsage.UNIFORM),worldRead=d.createBuffer({size:80,usage:GPUBufferUsage.COPY_DST|GPUBufferUsage.MAP_READ});buffers.push(worldRead);worldReadbacks.push(worldRead);
   const workGroup=d.createBindGroup({layout:workLayout,entries:[{binding:0,resource:{buffer:work}},{binding:1,resource:{buffer:param}}]});
   const wp=encoder.beginComputePass();wp.setPipeline(world);wp.setBindGroup(0,worldGroups[i===1?1:0]!);wp.setBindGroup(1,bridge.group);wp.setBindGroup(2,workGroup);wp.setBindGroup(3,hybridGroups[0]!);wp.dispatchWorkgroups(1);wp.end();encoder.copyBufferToBuffer(work,0,worldRead,0,80);
  }
  d.queue.submit([encoder.finish()]);submitted=true;
  await wait(d.queue.onSubmittedWorkDone(),'fence');
  const errors=await wait(d.popErrorScope(),'validation scope');check(!errors,errors?.message??'GPU validation error');
  const values:number[][]=[];
  for(const b of readbacks){await wait(b.mapAsync(GPUMapMode.READ),'readback');values.push([...new Float32Array(b.getMappedRange().slice(0))]);b.unmap();}
  for(const v of values){check(close(v[2]!,1)&&close(v[3]!,1),'normal incorrect');check(close(v[8]!,.5)&&close(v[9]!,1)&&v[10]===0&&v[11]===0,'depth/background incorrect');}
  const worlds:number[][]=[];for(const b of worldReadbacks){await wait(b.mapAsync(GPUMapMode.READ),'world readback');worlds.push([...new Float32Array(b.getMappedRange().slice(0)).slice(16,20)]);b.unmap();}
  const expected=[.8,.4,.2].map(x=>x*8*q/Math.PI);
  check(expected.every((x,i)=>close(values[0]![4+i]!,x)),'clear linear diffuse mismatch '+values[0]!.slice(4,7));
  check(values[0]![7]===1&&values[0]![15]===1,'clear visibility/trace missing');
  check(values[1]!.slice(4,7).every(x=>x===0)&&values[1]![7]===1&&values[1]![15]===1,'blocker was not observed');
  check(values[2]!.slice(4,8).every(x=>x===0)&&values[2]!.slice(12,16).every(x=>x===0),'invalid BVH did not yield unknown/miss');
  check(values[3]!.slice(4,7).every(x=>x===0)&&values[3]![7]===1&&values[3]![15]===1,'off-light control incorrect');
  check(values.every(v=>v.slice(16,20).every(x=>x===0)),'offscreen trace must miss');
  for(const i of [0,2,4,6])check(worlds[i]![3]===(i===0||i===6?3:1)&&worlds[i]!.slice(0,3).every((x,j)=>close(x,expected[j]!*.5,.004)),'screen hit/fallback mismatch '+JSON.stringify({i,world:worlds[i]}));
  check(worlds[1]![3]===3&&worlds[1]!.slice(0,3).every(x=>x===0),'blocked screen result incorrect');
  check(worlds[3]![3]===3&&worlds[3]!.slice(0,3).every(x=>x===0),'light off incorrect');
  check(worlds[5]![3]===2&&worlds[5]!.slice(0,3).every(x=>x===0),'invalid world fallback must stay invalid');
  result.dataset.state='pass';result.textContent=JSON.stringify({state:'PASS',worlds,screenClear:values[0]!.slice(12,16),screenUnknown:values[2]!.slice(12,16),scope:'synthetic single-sample screen-first kernel; offscreen/unknown world fallback, not public integration'},null,2);
 }catch(e){result.dataset.state='fail';result.textContent='FAIL '+String(e);}
 finally{
  retired=true;
  if(device){
   await Promise.allSettled([...pending]);
   if(submitted){try{await device.queue.onSubmittedWorkDone();}catch{await device.lost.catch(()=>{});}}
   owners.forEach(o=>o.destroy());buffers.forEach(b=>b.destroy());textures.forEach(t=>t.destroy());device.destroy();
  }else await Promise.allSettled([...pending]);
  button.disabled=false;
 }
};
